use super::*;

#[async_trait]
impl crate::state::types::DynamicCliAgentStore for SqliteStateStore {
    async fn save_dynamic_cli_agent(
        &self,
        agent: &crate::state::types::DynamicCliAgent,
    ) -> anyhow::Result<i64> {
        let result = sqlx::query(
            "INSERT INTO dynamic_cli_agents (name, command, args_json, description, timeout_secs, max_output_chars, enabled, created_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
             ON CONFLICT(name) DO UPDATE SET command=excluded.command, args_json=excluded.args_json,
             description=excluded.description, timeout_secs=excluded.timeout_secs,
             max_output_chars=excluded.max_output_chars, enabled=excluded.enabled",
        )
        .bind(&agent.name)
        .bind(&agent.command)
        .bind(&agent.args_json)
        .bind(&agent.description)
        .bind(agent.timeout_secs.map(|v| v as i64))
        .bind(agent.max_output_chars.map(|v| v as i64))
        .bind(agent.enabled)
        .execute(&self.pool)
        .await?;
        Ok(result.last_insert_rowid())
    }

    async fn list_dynamic_cli_agents(
        &self,
    ) -> anyhow::Result<Vec<crate::state::types::DynamicCliAgent>> {
        let rows = sqlx::query(
            "SELECT id, name, command, args_json, description, timeout_secs, max_output_chars, enabled, created_at
             FROM dynamic_cli_agents ORDER BY created_at ASC",
        )
        .fetch_all(&self.pool)
        .await?;

        let mut agents = Vec::new();
        for row in rows {
            agents.push(crate::state::types::DynamicCliAgent {
                id: row.get::<i64, _>("id"),
                name: row.get::<String, _>("name"),
                command: row.get::<String, _>("command"),
                args_json: row.get::<String, _>("args_json"),
                description: row.get::<String, _>("description"),
                timeout_secs: row.get::<Option<i64>, _>("timeout_secs").map(|v| v as u64),
                max_output_chars: row
                    .get::<Option<i64>, _>("max_output_chars")
                    .map(|v| v as usize),
                enabled: row.get::<bool, _>("enabled"),
                created_at: row.get::<String, _>("created_at"),
            });
        }
        Ok(agents)
    }

    async fn delete_dynamic_cli_agent(&self, id: i64) -> anyhow::Result<()> {
        sqlx::query("DELETE FROM dynamic_cli_agents WHERE id = ?")
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    async fn update_dynamic_cli_agent(
        &self,
        agent: &crate::state::types::DynamicCliAgent,
    ) -> anyhow::Result<()> {
        sqlx::query(
            "UPDATE dynamic_cli_agents SET command = ?, args_json = ?, description = ?, timeout_secs = ?, max_output_chars = ?, enabled = ? WHERE id = ?",
        )
        .bind(&agent.command)
        .bind(&agent.args_json)
        .bind(&agent.description)
        .bind(agent.timeout_secs.map(|v| v as i64))
        .bind(agent.max_output_chars.map(|v| v as i64))
        .bind(agent.enabled)
        .bind(agent.id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn log_cli_agent_start(
        &self,
        task_id: Option<&str>,
        session_id: &str,
        agent_name: &str,
        prompt_summary: &str,
        working_dir: Option<&str>,
    ) -> anyhow::Result<i64> {
        let result = sqlx::query(
            "INSERT INTO cli_agent_invocations (task_id, session_id, agent_name, prompt_summary, working_dir, started_at)
             VALUES (?, ?, ?, ?, ?, datetime('now'))",
        )
        .bind(task_id)
        .bind(session_id)
        .bind(agent_name)
        .bind(prompt_summary)
        .bind(working_dir)
        .execute(&self.pool)
        .await?;
        Ok(result.last_insert_rowid())
    }

    async fn log_cli_agent_complete(
        &self,
        id: i64,
        exit_code: Option<i32>,
        output_summary: &str,
        success: bool,
        duration_secs: f64,
    ) -> anyhow::Result<()> {
        sqlx::query(
            "UPDATE cli_agent_invocations SET completed_at = datetime('now'), exit_code = ?, output_summary = ?, success = ?, duration_secs = ? WHERE id = ?",
        )
        .bind(exit_code)
        .bind(output_summary)
        .bind(success)
        .bind(duration_secs)
        .bind(id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn note_cli_agent_run(
        &self,
        id: i64,
        run_id: &str,
        mode: Option<&str>,
    ) -> anyhow::Result<()> {
        sqlx::query("UPDATE cli_agent_invocations SET run_id = ?, mode = ? WHERE id = ?")
            .bind(run_id)
            .bind(mode)
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    async fn note_cli_agent_task(&self, id: i64, task: &str) -> anyhow::Result<()> {
        sqlx::query("UPDATE cli_agent_invocations SET task = ? WHERE id = ?")
            .bind(task)
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    async fn set_cli_agent_thread(&self, id: i64, thread: &str) -> anyhow::Result<()> {
        sqlx::query("UPDATE cli_agent_invocations SET thread_id = ? WHERE id = ?")
            .bind(thread)
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    async fn set_cli_agent_keeps_session(&self, id: i64, kept: bool) -> anyhow::Result<()> {
        sqlx::query("UPDATE cli_agent_invocations SET keeps_session = ? WHERE id = ?")
            .bind(i64::from(kept))
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    async fn set_cli_agent_run_tag(&self, id: i64, run_tag: &str) -> anyhow::Result<()> {
        sqlx::query("UPDATE cli_agent_invocations SET run_tag = ? WHERE id = ?")
            .bind(run_tag)
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    async fn set_cli_agent_session(&self, id: i64, agent_session: &str) -> anyhow::Result<()> {
        sqlx::query("UPDATE cli_agent_invocations SET agent_session_id = ? WHERE id = ?")
            .bind(agent_session)
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    async fn save_team(&self, team: &aidaemon_tools::services::TeamRecord) -> anyhow::Result<()> {
        let now = chrono::Utc::now().timestamp_millis();
        // Takes the write lock up front: see src/state/write_transaction_tests.rs.
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        sqlx::query(
            "INSERT INTO team_boards (tree_id, session_id, lead_agent, created_at_ms, updated_at_ms, data)
             VALUES (?, ?, ?, ?, ?, ?)
             ON CONFLICT(tree_id) DO UPDATE SET
                updated_at_ms = excluded.updated_at_ms, data = excluded.data,
                lead_agent = excluded.lead_agent",
        )
        .bind(&team.tree_id)
        .bind(&team.session_id)
        .bind(&team.lead_agent)
        .bind(now)
        .bind(now)
        .bind(&team.data)
        .execute(&mut *tx)
        .await?;
        for (peer_id, data) in &team.members {
            sqlx::query(
                "INSERT INTO team_members (tree_id, peer_id, data) VALUES (?, ?, ?)
                 ON CONFLICT(tree_id, peer_id) DO UPDATE SET data = excluded.data",
            )
            .bind(&team.tree_id)
            .bind(peer_id)
            .bind(data)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    async fn add_team_post(
        &self,
        post: &aidaemon_tools::services::TeamPostRecord,
    ) -> anyhow::Result<()> {
        sqlx::query(
            "INSERT OR IGNORE INTO team_posts (tree_id, seq, lead_run, at_ms, data) VALUES (?, ?, ?, ?, ?)",
        )
        .bind(&post.tree_id)
        .bind(post.seq as i64)
        .bind(&post.lead_run)
        .bind(post.at_ms.map(|at| at as i64))
        .bind(&post.data)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn is_team_member_run(&self, session_id: &str, runs: &[&str]) -> anyhow::Result<bool> {
        if runs.is_empty() {
            return Ok(false);
        }
        let marks = vec!["?"; runs.len()].join(", ");
        // `marks` is only placeholders; every value is bound.
        let sql = format!(
            "SELECT 1 FROM team_members m JOIN team_boards b ON b.tree_id = m.tree_id
             WHERE b.session_id = ? AND m.peer_id != ?
               AND json_extract(m.data, '$.run_id') IN ({marks})
             LIMIT 1"
        );
        let mut query = sqlx::query_scalar::<_, i64>(sqlx::AssertSqlSafe(sql))
            .bind(session_id)
            .bind(aidaemon_coding_agents::peer::ROOT_PEER_ID);
        for run in runs {
            query = query.bind(*run);
        }
        Ok(query.fetch_optional(&self.pool).await?.is_some())
    }

    async fn conversation_team(
        &self,
        session_id: &str,
        lead_agent: &str,
        max_posts: usize,
    ) -> anyhow::Result<Option<aidaemon_tools::services::SavedTeam>> {
        use aidaemon_tools::services::{SavedTeam, TeamPostRecord, TeamRecord};
        use sqlx::Row;
        let Some(board) = sqlx::query(
            "SELECT tree_id, data FROM team_boards WHERE session_id = ? AND lead_agent = ?
             ORDER BY updated_at_ms DESC, rowid DESC LIMIT 1",
        )
        .bind(session_id)
        .bind(lead_agent)
        .fetch_optional(&self.pool)
        .await?
        else {
            return Ok(None);
        };
        let tree_id: String = board.get("tree_id");
        let members =
            sqlx::query("SELECT peer_id, data FROM team_members WHERE tree_id = ? ORDER BY rowid")
                .bind(&tree_id)
                .fetch_all(&self.pool)
                .await?
                .into_iter()
                .map(|row| {
                    (
                        row.get::<String, _>("peer_id"),
                        row.get::<String, _>("data"),
                    )
                })
                .collect();
        let mut posts: Vec<TeamPostRecord> = sqlx::query(
            "SELECT seq, lead_run, at_ms, data FROM team_posts WHERE tree_id = ?
             ORDER BY seq DESC LIMIT ?",
        )
        .bind(&tree_id)
        .bind(max_posts as i64)
        .fetch_all(&self.pool)
        .await?
        .into_iter()
        .map(|row| TeamPostRecord {
            tree_id: tree_id.clone(),
            seq: row.get::<i64, _>("seq") as u64,
            lead_run: row.get("lead_run"),
            at_ms: row.get::<Option<i64>, _>("at_ms").map(|at| at as u64),
            data: row.get("data"),
        })
        .collect();
        posts.reverse();
        Ok(Some(SavedTeam {
            team: TeamRecord {
                tree_id,
                session_id: session_id.to_string(),
                lead_agent: lead_agent.to_string(),
                data: board.get("data"),
                members,
            },
            posts,
        }))
    }

    async fn record_cli_agent_event(
        &self,
        id: i64,
        seq: i64,
        kind: &str,
        data: &str,
    ) -> anyhow::Result<()> {
        let per_run;
        let data = if kind == "usage" {
            per_run = self.usage_for_this_run(id, data).await?;
            per_run.as_deref().unwrap_or(data)
        } else {
            data
        };
        sqlx::query(
            "INSERT INTO cli_agent_events (invocation_id, seq, kind, data) VALUES (?, ?, ?, ?)",
        )
        .bind(id)
        .bind(seq)
        .bind(kind)
        .bind(data)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn cli_agent_run(
        &self,
        run_id: &str,
    ) -> anyhow::Result<Option<aidaemon_tools::services::CliAgentRun>> {
        use sqlx::Row;
        let row = sqlx::query(
            "SELECT id, session_id, agent_name, agent_session_id, working_dir, prompt_summary, task,
                    output_summary, success, COALESCE(keeps_session, 0) AS keeps_session, thread_id,
                    run_tag, started_at
             FROM cli_agent_invocations WHERE run_id = ? ORDER BY id DESC LIMIT 1",
        )
        .bind(run_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|row| aidaemon_tools::services::CliAgentRun {
            invocation: row.get("id"),
            session_id: row
                .get::<Option<String>, _>("session_id")
                .unwrap_or_default(),
            agent_name: row.get("agent_name"),
            agent_session: row.get("agent_session_id"),
            working_dir: row.get("working_dir"),
            prompt_summary: row.get("prompt_summary"),
            task: row.get("task"),
            output_summary: row.get("output_summary"),
            success: row.get("success"),
            keeps_session: row.get::<i64, _>("keeps_session") != 0,
            thread: row.get("thread_id"),
            run_tag: row.get("run_tag"),
            started_at: row.get("started_at"),
        }))
    }

    async fn latest_cli_agent_run_in_thread(
        &self,
        session_id: &str,
        thread: &str,
    ) -> anyhow::Result<Option<String>> {
        let run: Option<String> = sqlx::query_scalar(
            "SELECT run_id FROM cli_agent_invocations
             WHERE session_id = ? AND (run_id = ? OR thread_id = ?) AND run_id IS NOT NULL
             ORDER BY id DESC LIMIT 1",
        )
        .bind(session_id)
        .bind(thread)
        .bind(thread)
        .fetch_optional(&self.pool)
        .await?;
        Ok(run)
    }

    async fn latest_kept_cli_agent_run_in_thread(
        &self,
        session_id: &str,
        thread: &str,
    ) -> anyhow::Result<Option<String>> {
        let run: Option<String> = sqlx::query_scalar(
            "SELECT run_id FROM cli_agent_invocations
             WHERE session_id = ? AND (run_id = ? OR thread_id = ?)
               AND COALESCE(keeps_session, 0) != 0
               AND agent_session_id IS NOT NULL AND run_id IS NOT NULL
             ORDER BY id DESC LIMIT 1",
        )
        .bind(session_id)
        .bind(thread)
        .bind(thread)
        .fetch_optional(&self.pool)
        .await?;
        Ok(run)
    }

    async fn latest_kept_cli_agent_run(
        &self,
        session_id: &str,
        agent_name: &str,
    ) -> anyhow::Result<Option<String>> {
        let run: Option<String> = sqlx::query_scalar(
            "SELECT run_id FROM cli_agent_invocations
             WHERE session_id = ? AND agent_name = ? AND COALESCE(keeps_session, 0) != 0
               AND agent_session_id IS NOT NULL AND run_id IS NOT NULL
             ORDER BY id DESC LIMIT 1",
        )
        .bind(session_id)
        .bind(agent_name)
        .fetch_optional(&self.pool)
        .await?;
        Ok(run)
    }

    async fn latest_cli_agent_run_by(
        &self,
        session_id: &str,
        agent_name: &str,
    ) -> anyhow::Result<Option<String>> {
        let run: Option<String> = sqlx::query_scalar(
            "SELECT run_id FROM cli_agent_invocations
             WHERE session_id = ? AND agent_name = ? AND run_id IS NOT NULL
             ORDER BY id DESC LIMIT 1",
        )
        .bind(session_id)
        .bind(agent_name)
        .fetch_optional(&self.pool)
        .await?;
        Ok(run)
    }

    async fn get_cli_agent_events(
        &self,
        id: i64,
    ) -> anyhow::Result<Vec<aidaemon_tools::services::CliAgentEvent>> {
        use sqlx::Row;
        let rows = sqlx::query(
            // By `seq`, then in the order kept: the daemon's own record of a
            // hand-off takes the asker's latest `seq` and goes after it.
            "SELECT seq, at, kind, data FROM cli_agent_events WHERE invocation_id = ? ORDER BY seq, id",
        )
        .bind(id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|row| aidaemon_tools::services::CliAgentEvent {
                seq: row.get("seq"),
                at: row.get("at"),
                kind: row.get("kind"),
                data: row.get("data"),
            })
            .collect())
    }

    async fn get_cli_agent_invocations(
        &self,
        limit: usize,
    ) -> anyhow::Result<Vec<crate::state::types::CliAgentInvocation>> {
        let rows = sqlx::query(
            "SELECT id, task_id, session_id, agent_name, prompt_summary, working_dir, started_at, completed_at, exit_code, output_summary, success, duration_secs
             FROM cli_agent_invocations ORDER BY started_at DESC LIMIT ?",
        )
        .bind(limit as i64)
        .fetch_all(&self.pool)
        .await?;

        let mut invocations = Vec::new();
        for row in rows {
            invocations.push(crate::state::types::CliAgentInvocation {
                id: row.get::<i64, _>("id"),
                task_id: row.get::<Option<String>, _>("task_id"),
                session_id: row.get::<String, _>("session_id"),
                agent_name: row.get::<String, _>("agent_name"),
                prompt_summary: row.get::<String, _>("prompt_summary"),
                working_dir: row.get::<Option<String>, _>("working_dir"),
                started_at: row.get::<String, _>("started_at"),
                completed_at: row.get::<Option<String>, _>("completed_at"),
                exit_code: row.get::<Option<i32>, _>("exit_code"),
                output_summary: row.get::<Option<String>, _>("output_summary"),
                success: row.get::<Option<bool>, _>("success"),
                duration_secs: row.get::<Option<f64>, _>("duration_secs"),
            });
        }
        Ok(invocations)
    }

    async fn cleanup_stale_cli_agent_invocations(&self, max_age_hours: i64) -> anyhow::Result<u64> {
        if max_age_hours <= 0 {
            return Ok(0);
        }
        let note = format!(
            "Auto-closed stale invocation (no completion recorded; older than {} hour(s)).",
            max_age_hours
        );
        let result = sqlx::query(
            "UPDATE cli_agent_invocations
             SET completed_at = datetime('now'),
                 exit_code = NULL,
                 output_summary = ?,
                 success = 0,
                 duration_secs = (julianday('now') - julianday(started_at)) * 86400.0
             WHERE completed_at IS NULL
               AND started_at < datetime('now', '-' || ? || ' hours')",
        )
        .bind(note)
        .bind(max_age_hours)
        .execute(&self.pool)
        .await?;
        Ok(result.rows_affected())
    }
}

impl SqliteStateStore {
    /// A run's `usage` as that run's own. An agent that reports cost reports
    /// its session's running total (Claude Code's `total_cost_usd` grows
    /// across `--resume`; probed 2026-11-29), while its token counts are the
    /// run's. A resumed run's cost is what the session's total grew by since
    /// the session's previous run; the total is kept as `session_cost_usd`.
    /// `None`: `data` stays as it is.
    async fn usage_for_this_run(&self, id: i64, data: &str) -> anyhow::Result<Option<String>> {
        let Ok(mut usage) = serde_json::from_str::<serde_json::Value>(data) else {
            return Ok(None);
        };
        let Some(total) = usage.get("cost_usd").and_then(serde_json::Value::as_f64) else {
            return Ok(None);
        };
        let previous: Option<String> = sqlx::query_scalar(
            "SELECT e.data
             FROM cli_agent_invocations this
             JOIN cli_agent_invocations i
               ON i.agent_session_id = this.agent_session_id
              AND i.agent_name = this.agent_name
              AND i.id < this.id
             JOIN cli_agent_events e ON e.invocation_id = i.id AND e.kind = 'usage'
             WHERE this.id = ? AND this.agent_session_id IS NOT NULL
             ORDER BY i.id DESC, e.id DESC
             LIMIT 1",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;
        let previous_total = previous
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .and_then(|prev| {
                prev.get("session_cost_usd")
                    .or_else(|| prev.get("cost_usd"))
                    .and_then(serde_json::Value::as_f64)
            });
        let run_cost = match previous_total {
            // A total that shrank is a new session under the same id.
            Some(before) if before <= total => total - before,
            _ => total,
        };
        if let Some(object) = usage.as_object_mut() {
            object.insert("cost_usd".into(), serde_json::json!(run_cost));
            object.insert("session_cost_usd".into(), serde_json::json!(total));
        }
        Ok(Some(usage.to_string()))
    }
}
