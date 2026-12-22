use super::*;

#[async_trait]
impl EpisodeStore for SqliteMemory {
    async fn last_episode_bound(&self, session_id: &str) -> anyhow::Result<Option<EpisodeBound>> {
        let row = sqlx::query(
            "SELECT end_event_id, end_time FROM episodes
             WHERE session_id = ?
             ORDER BY COALESCE(end_event_id, 0) DESC, end_time DESC LIMIT 1",
        )
        .bind(session_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|row| EpisodeBound {
            end_event_id: row.try_get::<Option<i64>, _>("end_event_id").ok().flatten(),
            end_time: row.try_get::<String, _>("end_time").ok(),
        }))
    }

    async fn latest_episode_ends(&self) -> anyhow::Result<Vec<(String, String)>> {
        let rows: Vec<(String, Option<String>)> =
            sqlx::query_as("SELECT session_id, MAX(end_time) FROM episodes GROUP BY session_id")
                .fetch_all(&self.pool)
                .await?;
        Ok(rows
            .into_iter()
            .filter_map(|(session_id, end)| end.map(|end| (session_id, end)))
            .collect())
    }

    /// Insert the episode with the event span it covers, then embed its
    /// summary and project it into the memory index. Multiple episodes per
    /// session are allowed (mid-session ones for long conversations, then a
    /// final one when the session goes idle).
    async fn record_session_episode(
        &self,
        episode: &crate::episodes::SessionEpisode,
    ) -> anyhow::Result<i64> {
        let (start_event_id, end_event_id) = self
            .message_event_bounds(&episode.session_id, episode.start_time, episode.end_time)
            .await?;
        let topics_json = serde_json::to_string(&episode.topics).ok();
        let result = sqlx::query(
            "INSERT INTO episodes
                (session_id, summary, topics, emotional_tone, outcome, importance,
                 recall_count, message_count, start_time, end_time, created_at,
                 channel_id, start_event_id, end_event_id)
             VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(&episode.session_id)
        .bind(&episode.summary)
        .bind(&topics_json)
        .bind(&episode.emotional_tone)
        .bind(&episode.outcome)
        .bind(episode.importance)
        .bind(episode.message_count as i32)
        .bind(episode.start_time.to_rfc3339())
        .bind(episode.end_time.to_rfc3339())
        .bind(chrono::Utc::now().to_rfc3339())
        .bind(&episode.channel_id)
        .bind(start_event_id)
        .bind(end_event_id)
        .execute(&self.pool)
        .await?;
        if result.rows_affected() == 0 {
            tracing::info!(session_id = %episode.session_id, "Episode insert returned 0 rows affected");
            let existing: Option<(i64,)> = sqlx::query_as(
                "SELECT id FROM episodes WHERE session_id = ? ORDER BY created_at DESC LIMIT 1",
            )
            .bind(&episode.session_id)
            .fetch_optional(&self.pool)
            .await?;
            return Ok(existing.map(|(id,)| id).unwrap_or(0));
        }
        let episode_id = result.last_insert_rowid();
        if let Ok(embedding) = self.embedding_service.embed(episode.summary.clone()).await {
            sqlx::query("UPDATE episodes SET embedding = ? WHERE id = ?")
                .bind(encode_embedding(&embedding))
                .bind(episode_id)
                .execute(&self.pool)
                .await?;
            // Keep the canonical span and the embedding index in sync with
            // the legacy episode column.
            let _ = self.project_episode_memory(episode_id).await;
        }
        Ok(episode_id)
    }

    async fn project_episode_memory(&self, episode_id: i64) -> anyhow::Result<()> {
        SqliteMemory::project_episode_memory(self, episode_id).await
    }

    async fn get_relevant_episodes(
        &self,
        query: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<Episode>> {
        // Delegate to inherent method
        SqliteMemory::get_relevant_episodes(self, query, limit).await
    }

    async fn get_relevant_episodes_for_channel(
        &self,
        query: &str,
        limit: usize,
        channel_id: Option<&str>,
    ) -> anyhow::Result<Vec<Episode>> {
        // For channel-scoped retrieval, unknown legacy provenance is not
        // authorization to expose an episode in every channel.
        let visible = |stored: &Option<String>| match (stored, channel_id) {
            (None, None) => true,
            (Some(stored), Some(current)) => self.channels.same_channel(stored, current),
            _ => false,
        };
        if query.trim().is_empty() {
            let rows: Vec<(i64, Option<String>)> =
                sqlx::query_as("SELECT id, channel_id FROM episodes ORDER BY created_at DESC")
                    .fetch_all(&self.pool)
                    .await?;
            let newest: Vec<i64> = rows
                .into_iter()
                .filter(|(_, channel)| visible(channel))
                .map(|(id, _)| id)
                .take(limit)
                .collect();
            return self.episodes_in_order(&newest).await;
        }
        let rows: Vec<(i64, i32, Option<String>)> =
            sqlx::query_as(ranking::CHANNEL_EPISODE_CANDIDATES)
                .fetch_all(&self.pool)
                .await?;
        let candidates = rows
            .into_iter()
            .filter(|(_, _, channel)| visible(channel))
            .map(|(id, recalls, _)| (id, recalls))
            .collect();
        self.best_episodes(query, limit, candidates).await
    }

    async fn get_relevant_episodes_for_session(
        &self,
        query: &str,
        limit: usize,
        session_id: &str,
    ) -> anyhow::Result<Vec<Episode>> {
        if query.trim().is_empty() {
            let newest: Vec<i64> = sqlx::query_scalar(
                "SELECT id FROM episodes WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
            )
            .bind(session_id)
            .bind(limit as i64)
            .fetch_all(&self.pool)
            .await?;
            return self.episodes_in_order(&newest).await;
        }
        let candidates = sqlx::query_as(
            "SELECT id, COALESCE(recall_count, 0) FROM episodes WHERE session_id = ?",
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await?;
        self.best_episodes(query, limit, candidates).await
    }
}

#[cfg(test)]
mod bound_tests {
    use super::*;

    async fn memory() -> SqliteMemory {
        let pool = sqlx::sqlite::SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        migrate(&pool).await.unwrap();
        SqliteMemory::new(pool, Arc::new(crate::HashEmbedder::new(384)))
    }

    async fn episode(memory: &SqliteMemory, session: &str, end: &str, end_event: Option<i64>) {
        sqlx::query(
            "INSERT INTO episodes (session_id, summary, importance, message_count,
                                   start_time, end_time, created_at, end_event_id)
             VALUES (?1, 'summary', 0.5, 5, ?2, ?2, ?2, ?3)",
        )
        .bind(session)
        .bind(end)
        .bind(end_event)
        .execute(&memory.pool)
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn a_session_is_bounded_by_its_last_episode() {
        let memory = memory().await;
        assert_eq!(memory.last_episode_bound("s1").await.unwrap(), None);
        episode(&memory, "s1", "2026-01-02T00:00:00+00:00", None).await;
        assert_eq!(
            memory.last_episode_bound("s1").await.unwrap(),
            Some(EpisodeBound {
                end_event_id: None,
                end_time: Some("2026-01-02T00:00:00+00:00".into()),
            })
        );
        // A recorded event bound outranks a later end time without one.
        episode(&memory, "s1", "2026-01-01T00:00:00+00:00", Some(7)).await;
        episode(&memory, "s1", "2026-01-03T00:00:00+00:00", None).await;
        let bound = memory.last_episode_bound("s1").await.unwrap().unwrap();
        assert_eq!(bound.end_event_id, Some(7));
    }

    #[tokio::test]
    async fn latest_ends_take_the_newest_per_session() {
        let memory = memory().await;
        episode(&memory, "s1", "2026-01-01T00:00:00+00:00", None).await;
        episode(&memory, "s1", "2026-01-05T00:00:00+00:00", None).await;
        episode(&memory, "s\"2", "2026-01-02T00:00:00+00:00", None).await;
        let mut ends = memory.latest_episode_ends().await.unwrap();
        ends.sort();
        assert_eq!(
            ends,
            [
                ("s\"2".to_string(), "2026-01-02T00:00:00+00:00".to_string()),
                ("s1".to_string(), "2026-01-05T00:00:00+00:00".to_string()),
            ]
        );
    }
}
