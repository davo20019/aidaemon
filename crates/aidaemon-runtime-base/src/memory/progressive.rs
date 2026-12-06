//! Progressive extraction on daemon turns: the full memory system extracts
//! and writes the facts ([`extract_progressive`]); the daemon's event log is
//! its provenance and flight recorder.
//!
//! [`extract_progressive`]: aidaemon_memory::full::writer::extract_progressive

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;

use aidaemon_memory::full::writer::{ExtractionProvenance, ExtractionRecord, ExtractionRun};

use aidaemon_core::ChannelVisibility;
use aidaemon_events::{Event, EventStore, EventType};
use aidaemon_tools::semantics::UserRole;

use crate::llm::gateway::SideCallGateway;
use crate::llm::side_calls::SideCall;

/// Run progressive fact extraction in the background, with the daemon's
/// event log as provenance.
#[allow(clippy::too_many_arguments)]
pub fn spawn_progressive_extraction(
    side_calls: SideCallGateway,
    fast_model: String,
    store: Arc<dyn aidaemon_memory::stores::MemoryStores>,
    event_store: Arc<EventStore>,
    source_task_id: String,
    user_text: String,
    assistant_response: String,
    channel_id: Option<String>,
    visibility: ChannelVisibility,
    user_role: UserRole,
    run_started_at: chrono::DateTime<chrono::Utc>,
    project: Option<(
        Arc<aidaemon_memory::project::ProjectNotes>,
        aidaemon_core::ProjectRef,
    )>,
    connector_origins: Vec<String>,
) {
    tokio::spawn(async move {
        if !aidaemon_memory::progressive::may_extract(user_role, visibility) {
            return;
        }
        if !side_calls.has_model() {
            tracing::debug!("Progressive extraction skipped: no model is connected");
            return;
        }
        let provider = side_calls.provider(SideCall::ProgressiveExtraction);
        let pool = event_store.pool();
        // The side-call gateway picks the model; `fast_model` is not sent.
        aidaemon_memory::full::writer::extract_progressive(
            provider,
            &fast_model,
            store,
            Some(Arc::new(EventProvenance(event_store))),
            ExtractionRun {
                task_id: source_task_id,
                user_text,
                reply: assistant_response,
                channel_id,
                visibility,
                user_role,
                run_started_at,
                project,
            },
        )
        .await;
        if !connector_origins.is_empty() {
            tag_extracted_facts_with_origins(&pool, &connector_origins, run_started_at).await;
        }
    });
}

async fn tag_extracted_facts_with_origins(
    pool: &sqlx::SqlitePool,
    origins: &[String],
    since: chrono::DateTime<chrono::Utc>,
) {
    use aidaemon_memory::origin::{
        GOOGLE_DERIVED_TTL_DAYS, OriginRecordKind, OriginStore, OriginTag,
    };
    let has_table: bool = sqlx::query_scalar::<_, i64>(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'memory_origin_tags'",
    )
    .fetch_one(pool)
    .await
    .unwrap_or(0)
        > 0;
    if !has_table {
        return;
    }
    let since_rfc = since.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let since_sqlite = since.format("%Y-%m-%d %H:%M:%S").to_string();
    let fact_ids: Vec<i64> = sqlx::query_scalar(
        "SELECT id FROM facts WHERE created_at >= ?1 OR created_at >= ?2 OR updated_at >= ?1 OR updated_at >= ?2",
    )
    .bind(&since_rfc)
    .bind(&since_sqlite)
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    if fact_ids.is_empty() {
        return;
    }
    let now = chrono::Utc::now();
    let origin_store = aidaemon_memory::SqliteOriginStore::new(pool.clone());
    for origin in origins {
        let trimmed = origin.trim();
        if trimmed.is_empty() {
            continue;
        }
        for id in &fact_ids {
            let tag = if trimmed == "google" || trimmed.starts_with("google:") {
                aidaemon_memory::origin::origin_tag_for_google_derived(
                    OriginRecordKind::Fact,
                    id.to_string(),
                    trimmed,
                    now,
                )
            } else {
                let created_at = now.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
                let expires_at = (now + chrono::Duration::days(GOOGLE_DERIVED_TTL_DAYS))
                    .to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
                OriginTag::new(
                    OriginRecordKind::Fact,
                    id.to_string(),
                    trimmed,
                    created_at,
                    Some(expires_at),
                )
            };
            if let Err(error) = origin_store.tag_origin(tag).await {
                tracing::warn!(origin = trimmed, fact_id = id, %error, "Failed to tag extracted fact origin");
            }
        }
    }
}

/// The event log as extraction provenance: the task's user message is
/// projected as the facts' source, and every background memory write gets a
/// flight-recorder entry (which facts, from which excerpt, into which
/// channel).
struct EventProvenance(Arc<EventStore>);

#[async_trait]
impl ExtractionProvenance for EventProvenance {
    async fn source_event(&self, task_id: &str) -> anyhow::Result<Option<i64>> {
        self.0
            .project_selected_user_message_memory_span_for_task(task_id)
            .await
    }

    async fn record(&self, record: ExtractionRecord) -> anyhow::Result<()> {
        let event = Event::new(
            "background:progressive_extraction",
            EventType::DecisionPoint,
            json!({
                "code": "memory_write",
                "decision_type": "memory_write",
                "severity": "info",
                "summary": format!("Progressive extraction stored {} fact(s)", record.facts.len()),
                "metadata": {
                    "source": "progressive",
                    "source_task_id": record.source_task_id,
                    "source_event_id": record.source_event_id,
                    "channel_id": record.channel_id,
                    "project_facts": record
                        .facts
                        .iter()
                        .filter(|fact| fact["scope"] == "project")
                        .count(),
                    "facts": record.facts,
                    "source_excerpt": record.source_excerpt,
                },
            }),
        );
        self.0.append(event).await?;
        Ok(())
    }
}
