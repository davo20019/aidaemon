//! The `ToolCall` record every call gets before it runs, for the
//! dispatcher's calls and the calls the kernel runs itself (the memory
//! system's tools, `skip_learning`) alike: one recorder, so a run's records
//! cover everything it may have changed (`TaskStartData::call_record_coverage`).

use aidaemon_core as sdk;
use aidaemon_events::payloads::{ToolCallData, ToolCallDeclaredEffects};
use aidaemon_events::{EventEmitter, EventType};
use aidaemon_tools::semantics::ToolMutationEffects;
use async_trait::async_trait;
use serde_json::Value;
use std::sync::Arc;
use tracing::warn;

/// One call's record, as it is about to run.
pub struct CallRecord<'a> {
    pub emitter: &'a EventEmitter,
    pub session_id: &'a str,
    /// The task the call is ledgered on (a fenced mandate worker's).
    pub ledger_task_id: &'a str,
    pub turn_id: &'a str,
    pub call_id: &'a str,
    pub name: &'a str,
    pub arguments: Value,
    pub declared: Option<ToolCallDeclaredEffects>,
    pub idempotency_key: Option<String>,
}

/// Store a call's `ToolCall` record. `Ok` once it is stored, and for a
/// read-only call whose record failed (repeating it changes nothing);
/// `Err` with the store's error for a call that may change something (not
/// read-only by its declared effects, or with none declared): it must not
/// run.
pub async fn emit_call_record(record: CallRecord<'_>) -> Result<(), String> {
    let mut call_data = ToolCallData::from_tool_call(
        record.call_id.to_string(),
        record.name.to_string(),
        record.arguments,
        Some(record.ledger_task_id.to_string()),
    )
    .with_policy_metadata(record.idempotency_key, None, None);
    call_data.turn_id = Some(record.turn_id.to_string());
    call_data.declared_effects = record.declared;
    // A test seam only adds a failure a test arms (nothing is armed
    // otherwise); the store's own write is the same in every build.
    let recorded = if injected_record_failure(record.session_id) {
        Err(anyhow::anyhow!("injected call record failure"))
    } else {
        record.emitter.emit(EventType::ToolCall, call_data).await
    };
    let Err(error) = recorded else {
        return Ok(());
    };
    if record.declared.is_some_and(|effects| effects.read_only) {
        warn!(task_id = record.ledger_task_id, %error, "SDK engine: could not record a read-only tool call; running it");
        return Ok(());
    }
    warn!(
        task_id = record.ledger_task_id,
        tool = %record.name,
        %error,
        "SDK engine: could not record a tool call that may change something; not running it"
    );
    Err(error.to_string())
}

/// Whether a test armed a record failure for `session_id` (the test seam's
/// check; nothing is ever armed outside tests).
fn injected_record_failure(session_id: &str) -> bool {
    #[cfg(any(test, feature = "testing"))]
    {
        return super::tool_calls::call_record_seam::fails(session_id);
    }
    #[allow(unreachable_code)]
    {
        let _ = session_id;
        false
    }
}

/// What the model reads when a call was refused because its record could
/// not be stored (the dispatcher's result; a kernel-run tool's
/// [`sdk::ToolError`] gets the kernel's own `Error:` prefix).
pub fn unrecorded_call_refusal(name: &str, error: &str) -> String {
    format!("Error: {}", unrecorded_call_reason(name, error))
}

/// Why a call was refused because its record could not be stored.
fn unrecorded_call_reason(name: &str, error: &str) -> String {
    format!(
        "`{name}` was not run: the call could not be recorded before running it \
         ({error}), and a call that may change something runs only once it is \
         recorded. Nothing was done."
    )
}

/// How a kernel-run tool's calls are declared in their records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelToolRecord {
    /// A memory system's tool: read-only per its own annotations for the
    /// call; anything else is a memory write.
    Memory,
    /// A tool that writes the agent's own memory state whatever its
    /// annotations say (`skip_learning` records the turn's learning
    /// consent, though the kernel sees it as read-only).
    MemoryWrite,
}

/// Where a kernel-run tool's records go: the turn's emitter, session,
/// ledger task and turn.
#[derive(Clone)]
pub struct KernelCallLedger {
    pub emitter: EventEmitter,
    pub session_id: String,
    pub ledger_task_id: String,
    pub turn_id: String,
}

/// A tool the kernel runs itself, not through the daemon's dispatcher,
/// whose every call writes the same `ToolCall` record the dispatcher's
/// calls do, before it runs (fail-closed for a call that may change
/// something). Everything else is the inner tool's.
pub struct RecordedKernelTool {
    inner: Arc<dyn sdk::Tool>,
    record: KernelToolRecord,
    ledger: KernelCallLedger,
}

impl RecordedKernelTool {
    pub fn new(
        inner: Arc<dyn sdk::Tool>,
        record: KernelToolRecord,
        ledger: KernelCallLedger,
    ) -> Self {
        Self {
            inner,
            record,
            ledger,
        }
    }

    /// The effects a call of this tool declares in its record.
    pub fn declared_effects(&self, arguments: &Value) -> ToolCallDeclaredEffects {
        let annotations = self.inner.annotations_for(arguments);
        let read_only = match self.record {
            KernelToolRecord::Memory => annotations.read_only,
            KernelToolRecord::MemoryWrite => false,
        };
        ToolCallDeclaredEffects {
            read_only,
            egress: annotations.egress,
            destructive: annotations.destructive,
            mutation_effects: if read_only {
                ToolMutationEffects::NONE
            } else {
                ToolMutationEffects::MEMORY_WRITE
            },
            spawns_child_agents: false,
        }
    }
}

#[async_trait]
impl sdk::Tool for RecordedKernelTool {
    fn spec(&self) -> sdk::ToolSpec {
        self.inner.spec()
    }

    fn annotations(&self) -> sdk::ToolAnnotations {
        self.inner.annotations()
    }

    fn annotations_for(&self, arguments: &Value) -> sdk::ToolAnnotations {
        self.inner.annotations_for(arguments)
    }

    fn source_trust(&self, arguments: &Value) -> sdk::SourceTrust {
        self.inner.source_trust(arguments)
    }

    fn outbound(&self, arguments: &Value) -> sdk::Outbound {
        self.inner.outbound(arguments)
    }

    fn validate(&self, arguments: &Value) -> Result<(), String> {
        self.inner.validate(arguments)
    }

    fn timeout(&self) -> Option<std::time::Duration> {
        self.inner.timeout()
    }

    fn access(&self, arguments: &Value) -> sdk::AccessManifest {
        self.inner.access(arguments)
    }

    fn effects(&self, arguments: &Value) -> sdk::CallEffects {
        self.inner.effects(arguments)
    }

    fn concurrent_peers(&self) -> usize {
        self.inner.concurrent_peers()
    }

    fn suspends(&self) -> bool {
        self.inner.suspends()
    }

    async fn resume_child(
        &self,
        child: sdk::RunState,
        resolution: sdk::Resolution,
        ctx: &sdk::ToolContext,
    ) -> sdk::ToolResult {
        self.inner.resume_child(child, resolution, ctx).await
    }

    async fn call(&self, arguments: Value, ctx: &sdk::ToolContext) -> sdk::ToolResult {
        let name = self.inner.spec().name;
        let declared = self.declared_effects(&arguments);
        emit_call_record(CallRecord {
            emitter: &self.ledger.emitter,
            session_id: &self.ledger.session_id,
            ledger_task_id: &self.ledger.ledger_task_id,
            turn_id: &self.ledger.turn_id,
            call_id: &ctx.call_id,
            name: &name,
            arguments: arguments.clone(),
            declared: Some(declared),
            idempotency_key: None,
        })
        .await
        .map_err(|error| sdk::ToolError(unrecorded_call_reason(&name, &error)))?;
        self.inner.call(arguments, ctx).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_core::Tool as _;
    use aidaemon_events::EventStore;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const SESSION: &str = "synthetic-recorded-session";
    const TASK: &str = "synthetic-recorded-task";

    /// A memory system's tool: `recall` reads, anything else saves.
    struct SyntheticMemoryTool {
        runs: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl sdk::Tool for SyntheticMemoryTool {
        fn spec(&self) -> sdk::ToolSpec {
            sdk::ToolSpec {
                name: "synthetic_memory".into(),
                description: "Synthetic memory tool".into(),
                parameters: serde_json::json!({"type": "object"}),
            }
        }

        fn annotations(&self) -> sdk::ToolAnnotations {
            sdk::ToolAnnotations::default()
        }

        fn annotations_for(&self, arguments: &Value) -> sdk::ToolAnnotations {
            // Machine format: the synthetic tool's own JSON action field.
            if arguments["action"] == "recall" {
                sdk::ToolAnnotations::READ_ONLY
            } else {
                self.annotations()
            }
        }

        async fn call(&self, _arguments: Value, _ctx: &sdk::ToolContext) -> sdk::ToolResult {
            self.runs.fetch_add(1, Ordering::SeqCst);
            Ok(sdk::ToolOutput::text("done"))
        }
    }

    async fn store() -> (Arc<EventStore>, tempfile::TempPath) {
        let db = tempfile::NamedTempFile::new().unwrap().into_temp_path();
        let pool = sqlx::SqlitePool::connect(&format!("sqlite:{}", db.display()))
            .await
            .unwrap();
        let store = EventStore::on_paths(
            pool,
            aidaemon_tools::LexicalPaths::daemon_host(),
            Arc::new(crate::history::HistoryEventHost),
        )
        .await
        .unwrap();
        (Arc::new(store), db)
    }

    fn ledger(store: &Arc<EventStore>, session: &str) -> KernelCallLedger {
        KernelCallLedger {
            emitter: EventEmitter::new(store.clone(), session),
            session_id: session.to_string(),
            ledger_task_id: TASK.to_string(),
            turn_id: "synthetic-turn".to_string(),
        }
    }

    async fn recorded_calls(store: &EventStore, session: &str) -> Vec<ToolCallData> {
        store
            .query_events_by_types(session, &[EventType::ToolCall], 16)
            .await
            .unwrap()
            .into_iter()
            .map(|event| serde_json::from_value(event.data).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn memory_calls_are_recorded_before_they_run() {
        let (store, _db) = store().await;
        let runs = Arc::new(AtomicUsize::new(0));
        let tool = RecordedKernelTool::new(
            Arc::new(SyntheticMemoryTool { runs: runs.clone() }),
            KernelToolRecord::Memory,
            ledger(&store, SESSION),
        );
        tool.call(
            serde_json::json!({"action": "save", "fact": "Alice Rivera likes tea"}),
            &sdk::ToolContext::new(SESSION, "call-save"),
        )
        .await
        .unwrap();
        tool.call(
            serde_json::json!({"action": "recall"}),
            &sdk::ToolContext::new(SESSION, "call-recall"),
        )
        .await
        .unwrap();
        assert_eq!(runs.load(Ordering::SeqCst), 2);
        let calls = recorded_calls(&store, SESSION).await;
        let save = calls
            .iter()
            .find(|call| call.tool_call_id == "call-save")
            .expect("the save is recorded");
        let effects = save.declared_effects.expect("declared effects");
        assert!(!effects.read_only);
        assert_eq!(effects.mutation_effects, ToolMutationEffects::MEMORY_WRITE);
        assert_eq!(save.task_id.as_deref(), Some(TASK));
        assert_eq!(save.turn_id.as_deref(), Some("synthetic-turn"));
        let recall = calls
            .iter()
            .find(|call| call.tool_call_id == "call-recall")
            .expect("the recall is recorded");
        let effects = recall.declared_effects.expect("declared effects");
        assert!(effects.read_only);
        assert!(effects.mutation_effects.is_empty());
    }

    #[tokio::test]
    async fn skip_learning_is_recorded_as_a_memory_write() {
        let (store, _db) = store().await;
        let learning = aidaemon_policies::TurnLearning::default();
        let tool = RecordedKernelTool::new(
            Arc::new(crate::turn::opt_out::SkipLearningTool::new(
                learning.clone(),
                EventEmitter::new(store.clone(), SESSION),
                TASK.to_string(),
                "synthetic-turn".to_string(),
            )),
            KernelToolRecord::MemoryWrite,
            ledger(&store, SESSION),
        );
        // The kernel sees it as read-only; its record does not.
        assert!(tool.annotations().read_only);
        tool.call(
            serde_json::json!({}),
            &sdk::ToolContext::new(SESSION, "call-skip"),
        )
        .await
        .unwrap();
        assert!(!learning.allowed());
        let calls = recorded_calls(&store, SESSION).await;
        let skip = calls
            .iter()
            .find(|call| call.tool_call_id == "call-skip")
            .expect("skip_learning is recorded");
        let effects = skip.declared_effects.expect("declared effects");
        assert!(!effects.read_only);
        assert_eq!(effects.mutation_effects, ToolMutationEffects::MEMORY_WRITE);
    }

    /// A memory save whose record cannot be stored does not run; a recall
    /// still does.
    #[tokio::test]
    async fn an_unrecorded_memory_write_is_refused() {
        let session = "synthetic-recorded-failing-session";
        let (store, _db) = store().await;
        let runs = Arc::new(AtomicUsize::new(0));
        let tool = RecordedKernelTool::new(
            Arc::new(SyntheticMemoryTool { runs: runs.clone() }),
            KernelToolRecord::Memory,
            ledger(&store, session),
        );
        super::super::tool_calls::call_record_seam::fail_records(session);
        let save = tool
            .call(
                serde_json::json!({"action": "save"}),
                &sdk::ToolContext::new(session, "call-save"),
            )
            .await;
        let recall = tool
            .call(
                serde_json::json!({"action": "recall"}),
                &sdk::ToolContext::new(session, "call-recall"),
            )
            .await;
        super::super::tool_calls::call_record_seam::clear(session);
        let refusal = save.expect_err("an unrecorded save is refused");
        assert!(refusal.0.contains("was not run"), "{}", refusal.0);
        assert!(recall.is_ok());
        assert_eq!(runs.load(Ordering::SeqCst), 1, "only the recall ran");
        assert!(recorded_calls(&store, session).await.is_empty());
    }
}
