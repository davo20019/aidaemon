//! Background runs, the invocation log, checks and run cards.

use super::*;

#[test]
fn background_cli_completion_reengages_the_original_outcome() {
    let followup = CliAgentTool::build_background_reengagement_followup(
        "codex",
        "abc12345",
        "Investigate the failure",
        "completed",
        "The root cause is in scheduler.rs",
    );

    assert!(followup.starts_with("[Background command completed]"));
    assert!(followup.contains("Runtime task ID: abc12345"));
    assert!(followup.contains("previous unfinished request"));
    assert!(followup.contains("complete every remaining implementation"));
    assert!(followup.contains("The root cause is in scheduler.rs"));
}

#[tokio::test]
async fn test_async_mode_returns_immediately() {
    let (tool, _db) = setup_bash_tool().await;

    let start = Instant::now();
    let result = tool
            .call(
                r#"{"action":"run","tool":"bash-agent","prompt":"sleep 2; echo async-done","async_mode":true}"#,
            )
            .await
            .unwrap();
    let elapsed = start.elapsed();

    // Should return immediately (< 1s) with a task_id
    assert!(
        elapsed < Duration::from_secs(1),
        "Async mode took {:?} — not returning immediately",
        elapsed
    );
    assert!(
        result.contains("started in background"),
        "Expected background message, got: {}",
        result
    );
    assert!(
        result.contains("task_id="),
        "Expected task_id in response, got: {}",
        result
    );
}

#[tokio::test]
async fn test_async_mode_check_shows_result() {
    let (tool, _db) = setup_bash_tool().await;

    // Start a longer async task so it's still running when we check
    let result = tool
            .call(
                r#"{"action":"run","tool":"bash-agent","prompt":"echo async-check-test; sleep 5","async_mode":true}"#,
            )
            .await
            .unwrap();

    // Extract task_id from "task_id=XXXX)"
    let task_id = result
        .split("task_id=")
        .nth(1)
        .unwrap()
        .split(')')
        .next()
        .unwrap();

    // Give it a moment to produce output
    tokio::time::sleep(Duration::from_millis(500)).await;

    // Check on the task — should still be running
    let check_args = format!(r#"{{"action":"check","task_id":"{}"}}"#, task_id);
    let check_result = tool.call(&check_args).await.unwrap();

    assert!(
        check_result.contains("async-check-test")
            || check_result.contains("still running")
            || check_result.contains("finished"),
        "Expected task output or status, got: {}",
        check_result
    );

    // Cancel to clean up
    let cancel_args = format!(r#"{{"action":"cancel","task_id":"{}"}}"#, task_id);
    tool.call(&cancel_args).await.unwrap();
}

// -----------------------------------------------------------------------
// Cancel test
// -----------------------------------------------------------------------

#[tokio::test]
async fn test_run_logs_invocation() {
    let db_file = tempfile::NamedTempFile::new().unwrap();
    let state = Arc::new(TestStore::open(db_file.path().to_str().unwrap()).await);
    let state_clone = state.clone();

    let mut tools_map = HashMap::new();
    tools_map.insert(
        "echo".to_string(),
        CliToolEntry {
            command: "echo".to_string(),
            args: vec![],
            description: "".to_string(),
            timeout: Duration::from_secs(10),
            max_output_chars: 10000,
            is_dynamic: false,
        },
    );

    let tool = CliAgentTool {
        conversation_worktrees: false,
        conversation_worktree_limit: 15,
        worktree_setup: HashMap::new(),
        context_facts: None,
        project_notes: None,
        backend: aidaemon_tools::testing::active_execution_backend(),
        tools: Arc::new(std::sync::RwLock::new(tools_map)),
        tool_names: Arc::new(std::sync::RwLock::new(vec!["echo".to_string()])),
        running: Arc::new(Mutex::new(HashMap::new())),
        completed: Arc::new(Mutex::new(HashMap::new())),
        working_dir_claims: Arc::new(std::sync::Mutex::new(HashMap::new())),
        claims_changed: Arc::new(tokio::sync::Notify::new()),
        state: state as Arc<dyn CliAgentStore>,
        default_timeout: Duration::from_secs(10),
        background_timeout: Duration::from_secs(DEFAULT_BACKGROUND_TIMEOUT_SECS),
        idle_timeout: Duration::from_secs(DEFAULT_IDLE_TIMEOUT_SECS),
        default_max_output: 10000,
        max_concurrent: 3,
        concurrency_limiter: Arc::new(Semaphore::new(3)),
        hub: OnceLock::new(),
        runs: OnceLock::new(),
        plan_store: OnceLock::new(),
        agent: OnceLock::new(),
        reengagements: Arc::new(Mutex::new(HashMap::new())),
        coding_agents: aidaemon_coding_agents::CodingAgents::builtin(),
        permissions: Arc::new(OnceLock::new()),
        peer_coord: OnceLock::new(),
        draining: Arc::new(AtomicBool::new(false)),
    };

    // Run a command
    tool.call_with_status_under_contract(
        r#"{"action":"run","tool":"echo","prompt":"log test"}"#,
        None,
        false,
        false,
        &aidaemon_tools::testing::call_facts("sess1"),
    )
    .await
    .unwrap();

    // Check invocations were logged
    let invocations = state_clone.get_cli_agent_invocations(10).await.unwrap();
    assert!(
        !invocations.is_empty(),
        "Expected at least one invocation logged"
    );
    assert_eq!(invocations[0].agent_name, "echo");
    assert!(invocations[0].prompt_summary.contains("log test"));
    assert_eq!(invocations[0].success, Some(true));
    assert!(invocations[0].duration_secs.is_some());
}

#[tokio::test]
async fn test_timeout_run_still_logs_completion() {
    let db_file = tempfile::NamedTempFile::new().unwrap();
    let state = Arc::new(TestStore::open(db_file.path().to_str().unwrap()).await);
    let state_clone = state.clone();

    let mut tools_map = HashMap::new();
    tools_map.insert(
        "bash".to_string(),
        CliToolEntry {
            command: "bash".to_string(),
            args: vec!["-c".to_string()],
            description: "".to_string(),
            timeout: Duration::from_millis(50),
            max_output_chars: 10000,
            is_dynamic: false,
        },
    );

    let tool = CliAgentTool {
        conversation_worktrees: false,
        conversation_worktree_limit: 15,
        worktree_setup: HashMap::new(),
        context_facts: None,
        project_notes: None,
        backend: aidaemon_tools::testing::active_execution_backend(),
        tools: Arc::new(std::sync::RwLock::new(tools_map)),
        tool_names: Arc::new(std::sync::RwLock::new(vec!["bash".to_string()])),
        running: Arc::new(Mutex::new(HashMap::new())),
        completed: Arc::new(Mutex::new(HashMap::new())),
        working_dir_claims: Arc::new(std::sync::Mutex::new(HashMap::new())),
        claims_changed: Arc::new(tokio::sync::Notify::new()),
        state: state as Arc<dyn CliAgentStore>,
        default_timeout: Duration::from_secs(10),
        background_timeout: Duration::from_secs(DEFAULT_BACKGROUND_TIMEOUT_SECS),
        idle_timeout: Duration::from_secs(DEFAULT_IDLE_TIMEOUT_SECS),
        default_max_output: 10000,
        max_concurrent: 3,
        concurrency_limiter: Arc::new(Semaphore::new(3)),
        hub: OnceLock::new(),
        runs: OnceLock::new(),
        plan_store: OnceLock::new(),
        agent: OnceLock::new(),
        reengagements: Arc::new(Mutex::new(HashMap::new())),
        coding_agents: aidaemon_coding_agents::CodingAgents::builtin(),
        permissions: Arc::new(OnceLock::new()),
        peer_coord: OnceLock::new(),
        draining: Arc::new(AtomicBool::new(false)),
    };

    // Run a command that will exceed the short timeout and be moved to background,
    // but should still eventually be logged as completed in the DB.
    let resp = tool
        .call_with_status_under_contract(
            r#"{"action":"run","tool":"bash","prompt":"sleep 0.2; echo done"}"#,
            None,
            false,
            false,
            &aidaemon_tools::testing::call_facts("sess1"),
        )
        .await
        .unwrap();
    assert!(
        resp.contains("Moved to background") || resp.contains("still running"),
        "expected background/timeout response, got: {}",
        resp
    );

    // Allow the child to finish and the completion logger to flush to SQLite.
    tokio::time::sleep(Duration::from_millis(500)).await;

    let invocations = state_clone.get_cli_agent_invocations(10).await.unwrap();
    assert!(!invocations.is_empty(), "Expected invocation logged");
    assert_eq!(invocations[0].agent_name, "bash");
    assert_eq!(
        invocations[0].success,
        Some(true),
        "Expected background invocation to be marked successful"
    );
    assert!(
        invocations[0].completed_at.is_some(),
        "Expected completed_at to be set"
    );
    assert!(
        invocations[0].duration_secs.unwrap_or(0.0) > 0.0,
        "Expected a positive duration"
    );
}

#[tokio::test]
async fn test_background_delegated_run_persists_structured_task_result() {
    let (tool, _db) = setup_bash_tool().await;
    {
        let mut tools = tool.tools.write().unwrap();
        tools.get_mut("bash-agent").unwrap().timeout = Duration::from_millis(50);
    }

    let goal = Goal::new_finite("Patch the current repo safely", "sess-bg");
    tool.state.create_goal(&goal).await.unwrap();

    let task = Task {
        id: uuid::Uuid::new_v4().to_string(),
        goal_id: goal.id.clone(),
        description: "Run a delegated CLI task in the background".to_string(),
        status: "claimed".to_string(),
        priority: "high".to_string(),
        task_order: 1,
        parallel_group: None,
        depends_on: None,
        agent_id: Some("task-lead".to_string()),
        context: None,
        result: None,
        error: None,
        blocker: None,
        idempotent: true,
        retry_count: 0,
        max_retries: 3,
        created_at: chrono::Utc::now().to_rfc3339(),
        started_at: None,
        completed_at: None,
    };
    tool.state.create_task(&task).await.unwrap();

    let resp = tool
            .call_with_status_under_contract(r#"{"action":"run","tool":"bash-agent","prompt":"sleep 0.2; echo delegated-background-ok"}"#, None, false, false, &ToolCallContext {
                    goal_id: Some(goal.id.clone()),
                    task_id: Some(task.id.clone()),
                    ..aidaemon_tools::testing::call_facts("sess-bg")
                })
            .await
            .unwrap();
    assert!(
        resp.contains("Moved to background") || resp.contains("still running"),
        "expected timeout/background handoff, got: {}",
        resp
    );

    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    let updated_task = loop {
        let current = tool.state.get_task(&task.id).await.unwrap().unwrap();
        if current.status != "running" && current.status != "claimed" {
            break current;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "delegated task did not persist a terminal outcome before the deadline"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    };
    assert_eq!(updated_task.status, "completed");
    let context: serde_json::Value =
        serde_json::from_str(updated_task.context.as_deref().unwrap()).unwrap();
    assert_eq!(
        context["executor_result"]["task_outcome"].as_str(),
        Some("task_done")
    );
    assert!(
        updated_task
            .result
            .as_deref()
            .unwrap_or("")
            .contains("delegated-background-ok"),
        "expected delegated background result to be persisted, got: {:?}",
        updated_task.result
    );
}

#[tokio::test]
async fn test_background_cli_check_returns_result_after_reap() {
    let db_file = tempfile::NamedTempFile::new().unwrap();
    let state = Arc::new(TestStore::open(db_file.path().to_str().unwrap()).await);

    let mut tools_map = HashMap::new();
    tools_map.insert(
        "bash".to_string(),
        CliToolEntry {
            command: "bash".to_string(),
            args: vec!["-c".to_string()],
            description: "".to_string(),
            timeout: Duration::from_millis(50),
            max_output_chars: 10000,
            is_dynamic: false,
        },
    );

    let tool = CliAgentTool {
        conversation_worktrees: false,
        conversation_worktree_limit: 15,
        worktree_setup: HashMap::new(),
        context_facts: None,
        project_notes: None,
        backend: aidaemon_tools::testing::active_execution_backend(),
        tools: Arc::new(std::sync::RwLock::new(tools_map)),
        tool_names: Arc::new(std::sync::RwLock::new(vec!["bash".to_string()])),
        running: Arc::new(Mutex::new(HashMap::new())),
        completed: Arc::new(Mutex::new(HashMap::new())),
        working_dir_claims: Arc::new(std::sync::Mutex::new(HashMap::new())),
        claims_changed: Arc::new(tokio::sync::Notify::new()),
        state: state as Arc<dyn CliAgentStore>,
        default_timeout: Duration::from_secs(10),
        background_timeout: Duration::from_secs(DEFAULT_BACKGROUND_TIMEOUT_SECS),
        idle_timeout: Duration::from_secs(DEFAULT_IDLE_TIMEOUT_SECS),
        default_max_output: 10000,
        max_concurrent: 3,
        concurrency_limiter: Arc::new(Semaphore::new(3)),
        hub: OnceLock::new(),
        runs: OnceLock::new(),
        plan_store: OnceLock::new(),
        agent: OnceLock::new(),
        reengagements: Arc::new(Mutex::new(HashMap::new())),
        coding_agents: aidaemon_coding_agents::CodingAgents::builtin(),
        permissions: Arc::new(OnceLock::new()),
        peer_coord: OnceLock::new(),
        draining: Arc::new(AtomicBool::new(false)),
    };

    let resp = tool
        .call_with_status_under_contract(
            r#"{"action":"run","tool":"bash","prompt":"sleep 0.2; echo cli-reap-ok"}"#,
            None,
            false,
            false,
            &aidaemon_tools::testing::call_facts("sess1"),
        )
        .await
        .unwrap();
    let task_id = extract_task_id_from_background_message(&resp);

    // Let it finish so next call reaps before check.
    tokio::time::sleep(Duration::from_millis(500)).await;

    let check = tool
        .call_with_status_under_contract(
            &format!(r#"{{"action":"check","task_id":"{}"}}"#, task_id),
            None,
            false,
            false,
            &aidaemon_tools::testing::call_facts("sess1"),
        )
        .await
        .unwrap();
    assert!(check.contains("cli-reap-ok"));
    assert!(check.contains("finished"));
}

#[tokio::test]
async fn check_with_wrong_id_recovers_only_session_task() {
    let (tool, _db) = setup_bash_tool().await;
    let started = tool
            .call_with_status_under_contract(r#"{"action":"run","tool":"bash-agent","prompt":"echo recovered-result","async_mode":true}"#, None, false, false, &aidaemon_tools::testing::call_facts("session-recover"))
            .await
            .unwrap();
    let real_task_id = extract_task_id_from_background_message(&started);
    tokio::time::sleep(Duration::from_millis(300)).await;

    let recovered = tool
        .call_with_status_under_contract(
            r#"{"action":"check","task_id":"provider-thread-uuid"}"#,
            None,
            false,
            false,
            &aidaemon_tools::testing::call_facts("session-recover"),
        )
        .await
        .unwrap();

    assert!(recovered.contains("Recovered the only recent CLI task"));
    assert!(recovered.contains(&format!("task_id={real_task_id}")));
    assert!(recovered.contains("recovered-result"));
}

/// The outcome comes from what the call did: a finished agent whose own
/// output says "still running" or "moved to background" is not a
/// background handoff, and an async start is one.
#[tokio::test]
async fn background_outcome_is_typed_not_read_from_the_output() {
    let (tool, _db) = setup_bash_tool().await;
    let finished = tool
            .outcome_with_facts(
                r#"{"action":"run","tool":"bash-agent","prompt":"echo 'the server is still running. Moved to background earlier.'"}"#,
                None,
                false,
                &aidaemon_tools::testing::call_facts("session-typed-finish"),
            )
            .await
            .unwrap();
    assert!(
        finished.output.contains("still running"),
        "{}",
        finished.output
    );
    assert_ne!(
        finished.metadata.outcome_status,
        Some(ToolOutcomeStatus::Backgrounded),
        "{}",
        finished.output
    );
    assert!(!finished.metadata.background_started);

    let started = tool
            .outcome_with_facts(
                r#"{"action":"run","tool":"bash-agent","prompt":"sleep 0.2; echo later","async_mode":true}"#,
                None,
                false,
                &aidaemon_tools::testing::call_facts("session-typed-async"),
            )
            .await
            .unwrap();
    assert_eq!(
        started.metadata.outcome_status,
        Some(ToolOutcomeStatus::Backgrounded)
    );
    assert!(started.metadata.background_started);
}

/// A run that changed its write roots is an untyped change: the items
/// it names are settled by it, and without a claim the runtime may give
/// it to the one item in progress.
#[tokio::test]
#[cfg_attr(windows, ignore = "Unix shell agent; the typing is platform-neutral")]
async fn a_run_that_changed_its_folder_settles_the_items_it_names() {
    let (tool, _db) = setup_bash_tool().await;
    for (claim, session) in [
        (true, "session-cli-claim"),
        (false, "session-cli-unclaimed"),
    ] {
        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path().to_string_lossy().to_string();
        let mut args = json!({
            "action": "run",
            "tool": "bash-agent",
            "prompt": format!("echo site > {root}/index.html"),
            "working_dir": root,
            "workspace_mode": "read_write",
            "write_paths": [root],
        });
        if claim {
            args["checklist_items"] = json!([1]);
        }
        let outcome = tool
            .outcome_with_facts(
                &args.to_string(),
                None,
                false,
                &aidaemon_tools::testing::call_facts(session),
            )
            .await
            .unwrap();
        assert!(dir.path().join("index.html").exists(), "{}", outcome.output);
        let semantics = &outcome.metadata.semantics;
        assert!(semantics.mutates_state(), "{}", outcome.output);
        if claim {
            assert_eq!(outcome.metadata.checklist_items, vec![1]);
            assert!(
                semantics
                    .mutation_effects
                    .intersects(aidaemon_tools::semantics::ToolMutationEffects::UNSPECIFIED)
            );
        } else {
            assert!(outcome.metadata.checklist_items.is_empty());
            assert!(outcome.metadata.changes_untyped);
        }
    }
}

fn started_task_id(output: &str) -> String {
    output
        .split("task_id=")
        .nth(1)
        .unwrap()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .next()
        .unwrap()
        .to_string()
}

/// A check waits for a task about to finish and returns its result, typed
/// as settling the launch; a check of a task that outlasts the wait stays
/// a nonterminal background observation that settles nothing.
#[tokio::test]
async fn check_waits_for_the_task_and_types_its_end() {
    let (tool, _db) = setup_bash_tool().await;
    let facts = aidaemon_tools::testing::call_facts("session-check-wait");
    let started = tool
            .outcome_with_facts(
                r#"{"action":"run","tool":"bash-agent","prompt":"sleep 0.1; echo waited-result","async_mode":true}"#,
                None,
                false,
                &facts,
            )
            .await
            .unwrap();
    assert!(started.metadata.background_started);
    assert!(!started.metadata.background_settled);
    let task_id = started_task_id(&started.output);

    let check = tool
        .outcome_with_facts(
            &format!(r#"{{"action":"check","task_id":"{task_id}"}}"#),
            None,
            false,
            &facts,
        )
        .await
        .unwrap();
    assert!(check.output.contains("waited-result"), "{}", check.output);
    assert!(check.metadata.background_settled, "{}", check.output);
    assert!(!check.metadata.background_started);

    let slow = tool
            .outcome_with_facts(
                r#"{"action":"run","tool":"bash-agent","prompt":"sleep 5; echo never","async_mode":true}"#,
                None,
                false,
                &facts,
            )
            .await
            .unwrap();
    let slow_id = started_task_id(&slow.output);
    let waited = Instant::now();
    let running = tool
        .outcome_with_facts(
            &format!(r#"{{"action":"check","task_id":"{slow_id}"}}"#),
            None,
            false,
            &facts,
        )
        .await
        .unwrap();
    assert!(
        waited.elapsed() >= CHECK_WAIT,
        "check returned before its wait"
    );
    assert!(
        running.output.contains("still running"),
        "{}",
        running.output
    );
    assert!(!running.metadata.background_settled);
    assert!(!running.metadata.completion_notifications_enabled);

    let cancel = tool
        .outcome_with_facts(
            &format!(r#"{{"action":"cancel","task_id":"{slow_id}"}}"#),
            None,
            false,
            &facts,
        )
        .await
        .unwrap();
    assert!(cancel.metadata.background_settled, "{}", cancel.output);
}

#[tokio::test]
async fn missing_check_is_a_typed_negative_result() {
    let (tool, _db) = setup_echo_tool().await;
    let outcome = tool
        .outcome_with_facts(
            r#"{"action":"check","task_id":"missing"}"#,
            None,
            false,
            &aidaemon_tools::testing::call_facts("empty-session"),
        )
        .await
        .unwrap();

    assert_eq!(
        outcome.metadata.outcome_status,
        Some(ToolOutcomeStatus::CompletedWithNegativeResult)
    );
    assert!(
        outcome
            .output
            .contains("do not treat this lookup miss as completion")
    );
}

#[tokio::test]
async fn async_run_reports_background_metadata_and_notifications() {
    let (tool, _db) = setup_bash_tool().await;
    let outcome = tool
        .outcome_with_facts(
            r#"{"action":"run","tool":"bash-agent","prompt":"sleep 2","async_mode":true}"#,
            None,
            false,
            &aidaemon_tools::testing::call_facts("session-background"),
        )
        .await
        .unwrap();

    assert_eq!(
        outcome.metadata.outcome_status,
        Some(ToolOutcomeStatus::Backgrounded)
    );
    assert!(outcome.metadata.background_started);
    assert!(outcome.metadata.completion_notifications_enabled);

    tool.handle_cancel_all("session-background").await.unwrap();
}

/// A background CLI run is listed for its chat's running work, under
/// the turn that started it, and stopping it reads the process back as
/// ended.
#[tokio::test]
async fn a_background_cli_run_is_listed_for_its_chat_and_stops() {
    use crate::tools::traits::ToolSemantics as _;
    let (tool, _db) = setup_bash_tool().await;
    let facts = ToolCallContext {
        task_id: Some("turn-cli".to_string()),
        ..aidaemon_tools::testing::call_facts("session-cli-jobs")
    };
    tool.outcome_with_facts(
        r#"{"action":"run","tool":"bash-agent","prompt":"sleep 30","async_mode":true}"#,
        None,
        false,
        &facts,
    )
    .await
    .unwrap();
    let jobs = tool.background_jobs("session-cli-jobs").await;
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    // Named by what it is, never by its prompt.
    assert_eq!(jobs[0].title, "bash-agent coding agent", "{jobs:?}");
    assert_eq!(jobs[0].task_id.as_deref(), Some("turn-cli"));
    assert!(tool.background_jobs("another-session").await.is_empty());
    assert!(tool.stop_background_job(&jobs[0].key).await);
    assert!(tool.background_jobs("session-cli-jobs").await.is_empty());
}

/// A continuation runtime that counts how often a run's end wakes it.
#[derive(Default)]
struct CountingRuntime(std::sync::atomic::AtomicUsize);

#[async_trait::async_trait]
impl ConversationRuntime for CountingRuntime {
    async fn continue_conversation(
        &self,
        _request: ConversationRequest,
    ) -> anyhow::Result<aidaemon_channels::ports::AgentResponseEnvelope> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        anyhow::bail!("not answered in this test")
    }

    async fn record_continuation_delivery(
        &self,
        _session_id: &str,
        _delivery: aidaemon_events::ResponseDeliveryData,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

/// Live 2026-11-23: the owner pressed Stop on a background Codex run in
/// the app; its card said "Stopped by you", then its chat woke up and
/// started the work again. A run the owner stopped ends on its card and
/// wakes nothing.
#[tokio::test]
async fn a_run_the_owner_stops_does_not_wake_its_chat() {
    let (tool, _db) = setup_bash_tool().await;
    let runs = Arc::new(crate::run_state::RunStates::default());
    tool.set_runs(runs.clone());
    let counting = Arc::new(CountingRuntime::default());
    let runtime: Arc<dyn ConversationRuntime> = counting.clone();
    tool.set_agent(Arc::downgrade(&runtime));
    let facts = aidaemon_tools::testing::call_facts("app:synthetic-stop");
    tool.outcome_with_facts(
        r#"{"action":"run","tool":"bash-agent","prompt":"sleep 30","async_mode":true}"#,
        None,
        false,
        &facts,
    )
    .await
    .unwrap();
    let jobs = tool.background_jobs("app:synthetic-stop").await;
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    let run_id = runs
        .for_chat("app:synthetic-stop")
        .into_iter()
        .next()
        .expect("its run")
        .id;
    // The app's Stop: the run is marked as the owner's stop, then ended.
    runs.owner_stopping(&run_id);
    assert!(tool.stop_background_job(&jobs[0].key).await);
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while std::time::Instant::now() < deadline
        && !runs
            .for_chat("app:synthetic-stop")
            .iter()
            .any(crate::run_state::RunState::stopped_by_owner)
    {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // Long enough for a continuation to have started.
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(counting.0.load(std::sync::atomic::Ordering::SeqCst), 0);
}

/// A CLI agent left running in the background is a run on its turn's
/// one card: the reply names it in plain words (never the prompt), its
/// latest output line is its step (never "(N min)"), it settles to its
/// final header, and its result follows without the header.
#[tokio::test]
async fn a_background_agent_shows_one_card_that_settles() {
    let (tool, _db) = setup_bash_tool().await;
    let chat = aidaemon_channels::testing::CardChat::new("telegram:synthetic-agent").await;
    tool.set_hub(chat.outbound());
    let facts = aidaemon_tools::testing::call_facts("telegram:synthetic-agent");
    let output = chat
            .turn(
                |tx| {
                    tool.call_with_status_under_contract(
                        r#"{"action":"run","tool":"bash-agent","prompt":"echo working-on-it; sleep 4; echo agent-done","description":"tidy the notes","async_mode":true}"#,
                        Some(tx),
                        false,
                        false,
                        &facts,
                    )
                },
                |output| {
                    output
                        .as_ref()
                        .map(|output| output.lines().next().unwrap_or("").to_string())
                        .unwrap_or_default()
                },
            )
            .await
            .unwrap();
    assert!(
        output.starts_with("Started in the background: tidy the notes."),
        "{output}"
    );
    assert!(
        chat.wait_for(Duration::from_secs(10), |text| text
            .starts_with("⏳ Running in the background: tidy the notes")
            && text.contains("of output so far"))
            .await,
        "{:#?}",
        chat.shown().await
    );
    assert!(
        chat.wait_for(Duration::from_secs(20), |text| text.contains("agent-done")
            && !text.contains("in the background:"))
            .await,
        "{:#?}",
        chat.shown().await
    );
    chat.assert_one_settled_card(
        "✅ Finished in the background: tidy the notes",
        "agent-done",
    )
    .await;
    for text in chat.shown().await {
        assert!(
            !text.contains("sleep 4"),
            "the prompt is never echoed: {text}"
        );
    }
}

/// A continuation that never gets its slot (another one holds it, as
/// live 2026-11-13).
struct PendingRuntime;

#[async_trait::async_trait]
impl ConversationRuntime for PendingRuntime {
    async fn continue_conversation(
        &self,
        _request: ConversationRequest,
    ) -> anyhow::Result<aidaemon_channels::ports::AgentResponseEnvelope> {
        std::future::pending().await
    }

    async fn record_continuation_delivery(
        &self,
        _session_id: &str,
        _delivery: aidaemon_events::ResponseDeliveryData,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

/// A launched agent's output is read into typed events: its session id
/// is kept, each event is kept in order with each permission decision,
/// and its latest step is its run's activity, in words that never carry
/// a command line.
#[tokio::test]
async fn a_coding_agents_events_are_kept_and_its_step_is_its_runs_activity() {
    let db = tempfile::NamedTempFile::new().unwrap();
    let store = Arc::new(TestStore::open(db.path().to_str().unwrap()).await);
    let runs = Arc::new(crate::run_state::RunStates::default());
    runs.begin("cli-agent-r1", "app:synthetic-events", "Claude Code", None);
    let agent = aidaemon_coding_agents::CodingAgents::builtin().for_program("claude");
    let mut recorder = crate::tools::cli_agent_events::AgentEventRecorder::new(
        agent,
        store.clone() as Arc<dyn CliAgentStore>,
        7,
        runs.clone(),
        "cli-agent-r1".to_string(),
    );
    recorder
        .read(r#"{"type":"system","subtype":"init","session_id":"sess-synthetic","model":"m"}"#)
        .await;
    recorder
            .read(r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"SECRET=abc cargo test -q"}}]}}"#)
            .await;
    assert_eq!(
        runs.get("cli-agent-r1").unwrap().activity.as_deref(),
        Some("Running cargo")
    );
    let judge = recorder.judging(Arc::new(aidaemon_coding_agents::AllowAll));
    judge
        .judge(aidaemon_coding_agents::AgentAction::ReachHost {
            host: "github.com".into(),
        })
        .await;
    recorder
            .read(r#"{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"t1","is_error":false}]}}"#)
            .await;
    recorder
            .read(r#"{"type":"result","is_error":false,"total_cost_usd":0.1,"usage":{"input_tokens":1,"output_tokens":2}}"#)
            .await;
    assert_eq!(
        *store.sessions.lock().unwrap(),
        vec![(7, "sess-synthetic".to_string())]
    );
    let events = store.events.lock().unwrap().clone();
    let kinds: Vec<(i64, &str)> = events
        .iter()
        .map(|(_, seq, kind, _)| (*seq, kind.as_str()))
        .collect();
    assert_eq!(
        kinds,
        vec![
            (1, "session"),
            (2, "step"),
            (3, "permission"),
            (4, "step_ended"),
            (5, "usage"),
            (6, "reported"),
            (7, "turn_ended"),
        ]
    );
    assert!(events.iter().all(|(invocation, ..)| *invocation == 7));
    assert!(!events[1].3.contains("SECRET"), "{}", events[1].3);
    assert!(
        events[2].3.contains("\"outcome\":\"allowed\""),
        "{}",
        events[2].3
    );
}

/// A run its turn waits on has a record like a background one: it is
/// listed in its chat while it runs and ends there with how it ended.
#[tokio::test]
async fn a_waited_on_cli_run_has_a_record_in_its_chat() {
    let (tool, _db) = setup_bash_tool().await;
    let runs = Arc::new(crate::run_state::RunStates::default());
    tool.set_runs(runs.clone());
    let facts = aidaemon_tools::testing::call_facts("app:synthetic-waited");
    let out = tool
        .call_with_status_under_contract(
            r#"{"action":"run","tool":"bash-agent","prompt":"echo reviewed"}"#,
            None,
            false,
            false,
            &facts,
        )
        .await
        .unwrap();
    assert!(out.contains("reviewed"), "{out}");
    let mut chat = Vec::new();
    for _ in 0..100 {
        chat = runs.for_chat("app:synthetic-waited");
        if chat.iter().any(|run| run.phase.is_terminal()) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(chat.len(), 1, "{chat:?}");
    assert!(!chat[0].background);
    assert_eq!(chat[0].phase, crate::run_state::RunPhase::Succeeded);
}

/// Live 2026-11-13: two codex runs, one refused `ddev` by its sandbox,
/// both read "Done" under "All 2 done". A run that changed nothing it
/// was sent to change ends Failed with a typed reason; the card's
/// header and total come from the runs' phases; each is named from its
/// task; and the card settles the moment the programs end, though the
/// parent's continuation turn never gets its slot.
#[tokio::test]
async fn a_refused_cli_run_ends_failed_and_the_card_agrees_at_once() {
    let (tool, _db) = setup_bash_tool().await;
    let chat = aidaemon_channels::testing::CardChat::new("telegram:synthetic-refused").await;
    tool.set_hub(chat.outbound());
    let runtime: Arc<dyn ConversationRuntime> = Arc::new(PendingRuntime);
    tool.set_agent(Arc::downgrade(&runtime));
    let projects = tempfile::TempDir::new().unwrap();
    let drupal = projects.path().join("claude-drupal-7");
    let wordpress = projects.path().join("claude-wordpress-7");
    let facts = aidaemon_tools::testing::call_facts("telegram:synthetic-refused");
    let installs = json!({
        "action": "run",
        "tool": "bash-agent",
        "title": format!("Install Drupal in {}", drupal.display()),
        "prompt": "echo '<h1>Claude</h1>' > index.html; echo installed",
        "new_folders": [drupal.display().to_string()],
        "async_mode": true
    })
    .to_string();
    let refused = json!({
        "action": "run",
        "tool": "bash-agent",
        "title": "Install WordPress",
        "prompt": "echo 'zsh:1: operation not permitted: ddev'; echo 'Installation blocked.'",
        "new_folders": [wordpress.display().to_string()],
        "async_mode": true
    })
    .to_string();
    let outputs = chat
        .turn(
            |tx| async {
                let first = tool
                    .call_with_status_under_contract(
                        &installs,
                        Some(tx.clone()),
                        false,
                        false,
                        &facts,
                    )
                    .await
                    .unwrap();
                let second = tool
                    .call_with_status_under_contract(&refused, Some(tx), false, false, &facts)
                    .await
                    .unwrap();
                (first, second)
            },
            |_| "Both are running.".to_string(),
        )
        .await;
    assert!(
        outputs
            .0
            .starts_with("Started in the background: Install Drupal in claude-drupal-7."),
        "{outputs:?}"
    );
    assert!(
        outputs
            .1
            .starts_with("Started in the background: Install WordPress."),
        "{outputs:?}"
    );
    let settled = |text: &str| {
        text.contains("✅ Finished in the background: Install Drupal in claude-drupal-7")
            && text.contains("❌ Failed in the background: Install WordPress")
            && text.contains("The last of them ended")
            && text.contains("1 failed")
    };
    assert!(
        chat.wait_for(Duration::from_secs(20), settled).await,
        "{:#?}",
        chat.shown().await
    );
    for text in chat.shown().await {
        assert!(!text.contains("All 2 done"), "{text}");
        assert!(!text.contains("coding agent"), "{text}");
    }
    // The run worked in the folder made for it; the refused run's
    // folder, still empty, was given back.
    assert!(drupal.join("index.html").exists());
    assert!(!wordpress.exists());
    drop(runtime);
}

/// A finished sync run that did not do its work is a failed call.
#[tokio::test]
async fn a_sync_cli_run_that_changed_nothing_is_a_failed_call() {
    let (tool, _db) = setup_bash_tool().await;
    let projects = tempfile::TempDir::new().unwrap();
    let site = projects.path().join("site");
    let args = json!({
        "action": "run",
        "tool": "bash-agent",
        "title": "Install the site",
        "prompt": "echo 'Installation blocked by the sandbox.'",
        "new_folders": [site.display().to_string()]
    })
    .to_string();
    let outcome = tool.call_with_status_outcome(&args, None).await.unwrap();
    assert!(
        outcome
            .output
            .starts_with("ERROR: CLI agent 'bash-agent' did not do its work."),
        "{}",
        outcome.output
    );
    assert!(
        outcome.output.contains("nothing was changed"),
        "{}",
        outcome.output
    );
    assert_eq!(
        outcome.metadata.outcome_status,
        Some(ToolOutcomeStatus::FailedPermanent)
    );
}

/// A run's answer is what its agent's adapter read from its typed final
/// event: Claude Code's report in `structured_output`, as the report's
/// text, never the JSON it also writes as `result`.
#[tokio::test]
async fn a_runs_answer_is_its_adapters_typed_report() {
    let db = tempfile::NamedTempFile::new().unwrap();
    let store = Arc::new(TestStore::open(db.path().to_str().unwrap()).await);
    let runs = Arc::new(crate::run_state::RunStates::default());
    runs.begin("cli-agent-r2", "app:synthetic-report", "Claude Code", None);
    let agent = aidaemon_coding_agents::CodingAgents::builtin().for_program("claude");
    let mut recorder = crate::tools::cli_agent_events::AgentEventRecorder::new(
        agent,
        store.clone() as Arc<dyn CliAgentStore>,
        8,
        runs.clone(),
        "cli-agent-r2".to_string(),
    );
    assert_eq!(recorder.reported_text(), None);
    let report = serde_json::json!({
        "summary": "Renamed the button to Send.",
        "changed_files": ["form.html"],
        "checks": [],
        "open_questions": [],
        "needs_owner": false,
    });
    let last = serde_json::json!({
        "type": "result",
        "result": report.to_string(),
        "structured_output": report,
    });
    recorder.read(&last.to_string()).await;
    assert_eq!(
        recorder.reported_text().as_deref(),
        Some("Renamed the button to Send.\n\nChanged files:\n- form.html")
    );
}

/// A run that may write anywhere in its folder (no write paths, as in a
/// conversation set to the agent) is watched over that folder: a file it
/// writes is seen as its change, and one that only answers is not a run
/// that fell short.
#[tokio::test]
#[cfg_attr(windows, ignore = "Unix shell agent; the typing is platform-neutral")]
async fn a_whole_folder_run_is_watched_over_its_folder() {
    let (tool, _db) = setup_bash_tool().await;
    let dir = tempfile::TempDir::new().unwrap();
    let root = dir.path().to_string_lossy().to_string();
    let wrote = json!({
        "action": "run",
        "tool": "bash-agent",
        "prompt": format!("echo ok > {root}/heron.txt"),
        "working_dir": root,
        "workspace_mode": "read_write",
    });
    let outcome = tool
        .outcome_with_facts(
            &wrote.to_string(),
            None,
            false,
            &aidaemon_tools::testing::call_facts("session-cli-whole"),
        )
        .await
        .unwrap();
    assert!(dir.path().join("heron.txt").exists(), "{}", outcome.output);
    assert!(
        outcome.metadata.semantics.mutates_state(),
        "{}",
        outcome.output
    );

    let answered = json!({
        "action": "run",
        "tool": "bash-agent",
        "prompt": "echo 'Nothing to change.'",
        "working_dir": root,
        "workspace_mode": "read_write",
    });
    let outcome = tool
        .outcome_with_facts(
            &answered.to_string(),
            None,
            false,
            &aidaemon_tools::testing::call_facts("session-cli-whole-answer"),
        )
        .await
        .unwrap();
    assert!(!outcome.output.starts_with("ERROR:"), "{}", outcome.output);
}

#[tokio::test]
async fn a_check_on_a_failed_background_run_reads_as_failed_with_why() {
    let (tool, _db) = setup_bash_tool().await;
    let started = tool
        .call(
            r#"{"action":"run","tool":"bash-agent","prompt":"echo synthetic-failure-note >&2; exit 3","async_mode":true}"#,
        )
        .await
        .unwrap();
    let task_id = started_task_id(&started);
    let check = format!(r#"{{"action":"check","task_id":"{task_id}"}}"#);
    let mut result = String::new();
    for _ in 0..100 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        result = tool.call(&check).await.unwrap();
        if !result.contains("still running") {
            break;
        }
    }
    assert!(
        result.contains("failed after") && !result.contains("finished after"),
        "a failed run reads as failed: {result}"
    );
    // And its outcome is a failure, not a successful check.
    assert_eq!(
        cli_agent_outcome("check", result, false, false, false)
            .metadata
            .outcome_status,
        Some(ToolOutcomeStatus::FailedPermanent)
    );
}

/// While a coding agent says it left work running (Claude Code waiting on a
/// background CI watch), its silence is waiting, not a stall: the run's
/// idle clock pauses until the list it reports is empty again.
#[tokio::test]
async fn a_coding_agent_waiting_on_its_background_work_is_not_idle() {
    let db = tempfile::NamedTempFile::new().unwrap();
    let store = Arc::new(TestStore::open(db.path().to_str().unwrap()).await);
    let runs = Arc::new(crate::run_state::RunStates::default());
    runs.begin(
        "cli-agent-bg",
        "app:synthetic-background",
        "Claude Code",
        None,
    );
    let agent = aidaemon_coding_agents::CodingAgents::builtin().for_program("claude");
    let mut recorder = crate::tools::cli_agent_events::AgentEventRecorder::new(
        agent,
        store as Arc<dyn CliAgentStore>,
        0,
        runs,
        "cli-agent-bg".to_string(),
    );
    assert!(!recorder.waiting_on_its_work());
    recorder
        .read(r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"b1","task_type":"local_bash","description":"Wait for CI on a synthetic commit","start_time":1700000000000}]}"#)
        .await;
    assert!(recorder.waiting_on_its_work());
    // Its turn ending while the work runs does not end the wait.
    recorder
        .read(r#"{"type":"result","is_error":false,"usage":{"input_tokens":1,"output_tokens":2}}"#)
        .await;
    assert!(recorder.waiting_on_its_work());
    recorder
        .read(r#"{"type":"system","subtype":"background_tasks_changed","tasks":[]}"#)
        .await;
    assert!(!recorder.waiting_on_its_work());
}

/// A silent background CLI agent that exceeds `idle_timeout` is stopped and
/// settled with `RunFailure::NoProgress`.
#[tokio::test]
async fn background_idle_timeout_stops_silent_run_with_no_progress() {
    let (mut tool, _db) = setup_bash_tool().await;
    tool.idle_timeout = Duration::from_millis(200);
    tool.background_timeout = Duration::from_secs(30);
    let runs = Arc::new(crate::run_state::RunStates::default());
    tool.set_runs(runs.clone());

    let chat = "app:synthetic-idle-timeout";
    let started = tool
        .call_with_status_under_contract(
            r#"{"action":"run","tool":"bash-agent","prompt":"sleep 30","async_mode":true}"#,
            None,
            false,
            false,
            &aidaemon_tools::testing::call_facts(chat),
        )
        .await
        .unwrap();
    let task_id = started_task_id(&started);

    tool.wait_for_finish(&task_id, Duration::from_secs(5)).await;
    let verdict = tool
        .running
        .lock()
        .await
        .get(&task_id)
        .and_then(|agent| agent.verdict.get().cloned())
        .expect("silent run should finish and record its verdict");
    assert!(!verdict.success);
    assert!(verdict.text.contains("no output"), "{}", verdict.text);
    let check = tool.handle_check(&task_id, chat).await.unwrap();
    assert!(
        check.contains("no output") && check.contains("failed"),
        "expected idle timeout failure message, got: {check}"
    );
}

/// A noisy runaway background CLI agent that exceeds `background_timeout` is
/// stopped and settled as failed.
#[tokio::test]
async fn background_execution_timeout_stops_runaway_run() {
    let (mut tool, _db) = setup_bash_tool().await;
    {
        let mut tools = tool.tools.write().unwrap();
        tools.get_mut("bash-agent").unwrap().timeout = Duration::from_millis(50);
    }
    tool.background_timeout = Duration::from_millis(250);
    tool.idle_timeout = Duration::from_secs(30);
    let runs = Arc::new(crate::run_state::RunStates::default());
    tool.set_runs(runs.clone());

    let chat = "app:synthetic-bg-timeout";
    let started = tool
        .call_with_status_under_contract(
            r#"{"action":"run","tool":"bash-agent","prompt":"i=0; while true; do i=$((i+1)); echo tick-$i; sleep 0.03; done","async_mode":true}"#,
            None,
            false,
            false,
            &aidaemon_tools::testing::call_facts(chat),
        )
        .await
        .unwrap();
    let task_id = started_task_id(&started);

    tool.wait_for_finish(&task_id, Duration::from_secs(5)).await;
    let verdict = tool
        .running
        .lock()
        .await
        .get(&task_id)
        .and_then(|agent| agent.verdict.get().cloned())
        .expect("runaway run should finish and record its verdict");
    assert!(!verdict.success);
    assert!(
        verdict.text.contains("background execution limit"),
        "{}",
        verdict.text
    );
    let check = tool.handle_check(&task_id, chat).await.unwrap();
    assert!(
        check.contains("background execution limit") && check.contains("failed"),
        "expected background timeout failure message, got: {check}"
    );
}

/// A read-write `cli_agent` run launched inside a `SpawnFamily` activates
/// coordination and commits its modified files to the shared coordination
/// ledger so sibling sub-agents and `unverified_shared_files` see them.
#[tokio::test]
async fn read_write_cli_run_registers_in_spawn_family_coordination_ledger() {
    let (tool, _db) = setup_bash_tool().await;
    let dir = tempfile::TempDir::new().unwrap();
    let root = dir.path().to_string_lossy().to_string();
    let file_path = dir.path().join("shared.txt").to_string_lossy().to_string();
    std::fs::write(&file_path, "initial\n").unwrap();

    let family = crate::authority::SpawnFamily::new(Default::default());
    assert!(
        family.active_coordination().is_none(),
        "coordination starts inactive with a single member"
    );
    let mut facts = aidaemon_tools::testing::call_facts("app:synthetic-coord");
    facts
        .extensions
        .insert(crate::authority::InheritedAuthority {
            authority: aidaemon_core::Authority::full(),
            owner_level: None,
            task_access: None,
            mode_session: None,
            untrusted_context: false,
            origin_request: None,
            origin_answers: None,
            origin_trusted: true,
            trusted_roots: Vec::new(),
            declined: Vec::new(),
            shared_declines: None,
            learning: None,
            spawn_family: Some(family.clone()),
            child_declaration: None,
            parent_run: None,
            known_resources: Default::default(),
            card_title: None,
            card_steps: Vec::new(),
            lineage: Vec::new(),
            parent_task: None,
        });

    // Seed an earlier write by a sibling sub-agent on the same file.
    let coord = family.coordination();
    coord.add_member(crate::coordination::Member {
        session: "sub-agent-1".to_string(),
        parent: "app:synthetic-coord".to_string(),
        mission: "sibling".to_string(),
        specialist: Some("code".to_string()),
        scope: vec![file_path.clone()],
        running: true,
    });
    coord.test_write(
        "sub-agent-1",
        &file_path,
        Some(b"initial\n"),
        b"sibling-line\n",
    );
    std::fs::write(&file_path, "sibling-line\n").unwrap();

    let args = json!({
        "action": "run",
        "tool": "bash-agent",
        "prompt": format!("printf 'sibling-line\\ncli-line\\n' > '{file_path}'; echo done"),
        "working_dir": root,
        "write_paths": [file_path],
    });
    let outcome = tool
        .outcome_with_facts(&args.to_string(), None, false, &facts)
        .await
        .unwrap();
    assert!(outcome.output.contains("done"), "{}", outcome.output);

    // Coordination is now active and knows both writers touched `shared.txt`.
    let active = family
        .active_coordination()
        .expect("CLI agent joining family should activate coordination");
    assert!(
        active.tracked_paths().contains(&file_path),
        "changed file should be tracked in coordination ledger"
    );
    let shared = active.unverified_shared_files();
    assert!(
        shared.iter().any(|path| path == &file_path),
        "file edited by both a sub-agent and cli_agent should be flagged as unverified_shared_files: {shared:?}"
    );
}

#[tokio::test]
async fn shutdown_drain_refuses_new_launches_and_stops_running_agent() {
    let (tool, _db_file) = setup_bash_tool().await;
    let resp = tool
        .call_with_status_under_contract(
            r#"{"action":"run","tool":"bash-agent","prompt":"sleep 30","async":true}"#,
            None,
            false,
            false,
            &aidaemon_tools::testing::call_facts("sess-drain"),
        )
        .await
        .unwrap();
    let task_id = extract_task_id_from_background_message(&resp);
    assert!(!task_id.is_empty(), "{resp}");

    // Wait briefly for the process handle to be registered.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let running = tool.running.lock().await;
        if running
            .get(&task_id)
            .is_some_and(|agent| agent.process.handle().is_some())
        {
            break;
        }
        drop(running);
        assert!(
            tokio::time::Instant::now() < deadline,
            "background agent never registered its process handle"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let report = tool.shutdown_drain(Duration::from_millis(200)).await;
    assert_eq!(report.running, 1, "{report:?}");
    assert_eq!(report.terminated, 1, "{report:?}");
    assert!(tool.is_draining());

    // Subsequent launches are refused cleanly once draining.
    let refused = tool
        .call_with_status_under_contract(
            r#"{"action":"run","tool":"bash-agent","prompt":"echo nope"}"#,
            None,
            false,
            false,
            &aidaemon_tools::testing::call_facts("sess-drain"),
        )
        .await
        .unwrap();
    assert!(refused.contains("shutting down"), "{refused}");
}

/// A hosted agent whose `stalled_error` fires from a stderr error stops before
/// `idle_timeout` and settles with `RunFailure::Errored` carrying the agent's
/// error rather than `RunFailure::NoProgress`.
#[cfg(unix)]
#[tokio::test]
async fn stalled_host_stderr_error_stops_run_with_errored_instead_of_no_progress() {
    use aidaemon_coding_agents::{
        ActionJudge, AgentHost, CodingAgent, HostAnswers, HostStarter, Launch, PermissionMode,
        Plan, PromptPlacement, RunRequest,
    };

    struct StallingHost {
        stalled: std::sync::Mutex<Option<String>>,
    }

    #[async_trait::async_trait]
    impl AgentHost for StallingHost {
        async fn on_line(&self, line: &str) -> Vec<String> {
            vec![line.to_string()]
        }

        fn on_stderr_line(&self, line: &str) {
            if let Some(error) = line.strip_prefix("FATAL_STREAM_ERROR: ")
                && let Ok(mut slot) = self.stalled.lock()
            {
                *slot = Some(error.to_string());
            }
        }

        fn answers(&self) -> HostAnswers {
            HostAnswers::default()
        }

        fn unfinished(&self) -> bool {
            true
        }

        fn stalled_error(&self) -> Option<String> {
            self.stalled.lock().ok().and_then(|slot| slot.clone())
        }

        async fn close(&self) {}
    }

    struct StallingStarter;

    #[async_trait::async_trait]
    impl HostStarter for StallingStarter {
        async fn start(
            self: Box<Self>,
            _stdin: tokio::process::ChildStdin,
            _judge: Arc<dyn ActionJudge>,
            _prompt: &str,
        ) -> Arc<dyn AgentHost> {
            Arc::new(StallingHost {
                stalled: std::sync::Mutex::new(None),
            })
        }
    }

    struct StallingAgent;

    impl CodingAgent for StallingAgent {
        fn name(&self) -> &str {
            "Synthetic Stalling Agent"
        }

        fn launches(&self, program: &str) -> bool {
            program == "bash"
        }

        fn modes(&self) -> &[PermissionMode] {
            &[PermissionMode::FullAccess]
        }

        fn can_run(&self, _mode: PermissionMode, _read_only: bool, _can_host: bool) -> bool {
            true
        }

        fn prepare(&self, _request: &RunRequest<'_>, _launch: &mut Launch) -> Result<Plan, String> {
            Ok(Plan {
                prompt: PromptPlacement::LastArgument,
                host: Some(Box::new(StallingStarter)),
                ..Plan::plain()
            })
        }
    }

    #[derive(Default)]
    struct TerminalObserver(std::sync::Mutex<Vec<aidaemon_channels::turns::RunChange>>);

    impl aidaemon_channels::turns::TurnObserver for TerminalObserver {
        fn turn_started(&self, _turn: &aidaemon_channels::turns::TurnStart<'_>) {}
        fn turn_status(
            &self,
            _session_id: &str,
            _turn: u64,
            _update: &aidaemon_tools::status::StatusUpdate,
        ) {
        }
        fn turn_finished(&self, _turn: &aidaemon_channels::turns::TurnFinish<'_>) {}
        fn run_changed(&self, change: &aidaemon_channels::turns::RunChange) {
            self.0.lock().unwrap().push(change.clone());
        }
    }

    let (mut tool, _db) = setup_bash_tool().await;
    tool.coding_agents = tool.coding_agents.clone().preferring(StallingAgent);
    // Long idle timeout: only the host's `stalled_error` can stop the run quickly.
    tool.idle_timeout = Duration::from_secs(60);
    tool.background_timeout = Duration::from_secs(60);
    let runs = Arc::new(crate::run_state::RunStates::default());
    let watch = aidaemon_channels::turns::TurnWatch::default();
    let observer = Arc::new(TerminalObserver::default());
    watch.set(observer.clone());
    runs.report_to(watch);
    tool.set_runs(runs.clone());

    let chat = "app:synthetic-stalled-error";
    let started = tool
        .call_with_status_under_contract(
            r#"{"action":"run","tool":"bash-agent","prompt":"echo 'FATAL_STREAM_ERROR: Free usage limit reached.' >&2; sleep 30","async_mode":true}"#,
            None,
            false,
            false,
            &aidaemon_tools::testing::call_facts(chat),
        )
        .await
        .unwrap();
    let task_id = started_task_id(&started);

    tool.wait_for_finish(&task_id, Duration::from_secs(5)).await;
    let verdict = tool
        .running
        .lock()
        .await
        .get(&task_id)
        .and_then(|agent| agent.verdict.get().cloned())
        .expect("stalled run should finish and record its verdict");
    assert!(!verdict.success);
    assert!(
        verdict.text.contains("Free usage limit reached."),
        "expected provider error in verdict, got: {}",
        verdict.text
    );
    let run_id = cli_run_id(&task_id);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    let terminal = loop {
        let found = observer
            .0
            .lock()
            .unwrap()
            .iter()
            .rev()
            .find(|change| change.id == run_id && change.view.phase.is_terminal())
            .cloned();
        if let Some(change) = found {
            break change;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "stalled run never reported a terminal RunChange"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(terminal.view.phase, crate::run_state::RunPhase::Failed);
    assert_eq!(
        terminal.view.reason.as_deref(),
        Some("It stopped on an error: Free usage limit reached.")
    );
    assert!(terminal.view.out_of_usage.is_none());
}

/// A continuation runtime that keeps every run result entered in a chat's
/// history.
#[derive(Default)]
struct RecordingRuntime(std::sync::Mutex<Vec<(String, crate::spawn::RunResultRecord)>>);

#[async_trait::async_trait]
impl ConversationRuntime for RecordingRuntime {
    async fn continue_conversation(
        &self,
        _request: ConversationRequest,
    ) -> anyhow::Result<aidaemon_channels::ports::AgentResponseEnvelope> {
        anyhow::bail!("not answered in this test")
    }

    async fn record_continuation_delivery(
        &self,
        _session_id: &str,
        _delivery: aidaemon_events::ResponseDeliveryData,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    async fn record_run_result(
        &self,
        session_id: &str,
        result: &crate::spawn::RunResultRecord,
    ) -> anyhow::Result<()> {
        self.0
            .lock()
            .unwrap()
            .push((session_id.to_string(), result.clone()));
        Ok(())
    }
}

async fn recorded_result(
    recording: &RecordingRuntime,
) -> Option<(String, crate::spawn::RunResultRecord)> {
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while std::time::Instant::now() < deadline {
        if let Some(found) = recording.0.lock().unwrap().first().cloned() {
            return Some(found);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    None
}

/// Live 2026-12-04: a thread run's answer was kept only in the in-memory
/// window, so a restart lost it and a later agent read the owner's thread
/// question as unanswered. Every run's end enters its chat's history
/// through the runtime, under the run's id, typed by how it ended.
#[tokio::test]
async fn a_background_runs_result_enters_its_chats_history_under_its_run() {
    let (tool, _db) = setup_bash_tool().await;
    let runs = Arc::new(crate::run_state::RunStates::default());
    tool.set_runs(runs.clone());
    let recording = Arc::new(RecordingRuntime::default());
    let runtime: Arc<dyn ConversationRuntime> = recording.clone();
    tool.set_agent(Arc::downgrade(&runtime));
    let facts = aidaemon_tools::testing::call_facts("app:synthetic-result");
    tool.outcome_with_facts(
        r#"{"action":"run","tool":"bash-agent","prompt":"echo synthetic-answer","async_mode":true}"#,
        None,
        false,
        &facts,
    )
    .await
    .unwrap();
    let run_id = runs
        .for_chat("app:synthetic-result")
        .into_iter()
        .next()
        .expect("its run")
        .id;
    let (chat, result) = recorded_result(&recording).await.expect("its result");
    assert_eq!(chat, "app:synthetic-result");
    assert_eq!(result.run, run_id);
    assert_eq!(
        result.outcome,
        aidaemon_events::conversation::AgentRunOutcome::Succeeded
    );
    assert!(result.report.contains("synthetic-answer"), "{result:?}");
    // Exactly one record per run.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(recording.0.lock().unwrap().len(), 1);
}

/// A run the owner stopped wakes nothing, but its end is still on record,
/// as stopped, so a receipt naming it finds how it ended.
#[tokio::test]
async fn a_run_the_owner_stops_is_on_record_as_stopped() {
    let (tool, _db) = setup_bash_tool().await;
    let runs = Arc::new(crate::run_state::RunStates::default());
    tool.set_runs(runs.clone());
    let recording = Arc::new(RecordingRuntime::default());
    let runtime: Arc<dyn ConversationRuntime> = recording.clone();
    tool.set_agent(Arc::downgrade(&runtime));
    let facts = aidaemon_tools::testing::call_facts("app:synthetic-stopped");
    tool.outcome_with_facts(
        r#"{"action":"run","tool":"bash-agent","prompt":"sleep 30","async_mode":true}"#,
        None,
        false,
        &facts,
    )
    .await
    .unwrap();
    let jobs = tool.background_jobs("app:synthetic-stopped").await;
    let run_id = runs
        .for_chat("app:synthetic-stopped")
        .into_iter()
        .next()
        .expect("its run")
        .id;
    runs.owner_stopping(&run_id);
    assert!(tool.stop_background_job(&jobs[0].key).await);
    let (_, result) = recorded_result(&recording).await.expect("its result");
    assert_eq!(result.run, run_id);
    assert_eq!(
        result.outcome,
        aidaemon_events::conversation::AgentRunOutcome::Stopped
    );
}

/// A delegated caller (a goal run's task lead: its grants are the goal's
/// origin chat's) is awaited through its own reply: a run past its
/// foreground timeout is waited out, not moved to the background with a
/// notice that would reach no one waiting on it.
#[tokio::test]
async fn a_delegated_run_past_its_timeout_stays_in_the_foreground() {
    let (tool, _db) = setup_bash_tool().await;
    {
        let mut tools = tool.tools.write().unwrap();
        tools.get_mut("bash-agent").unwrap().timeout = Duration::from_millis(50);
    }
    let goal = Goal::new_finite(
        "Publish the synthetic post",
        "telegram:synthetic-goal-origin",
    );
    tool.state.create_goal(&goal).await.unwrap();
    let delegated = ToolCallContext {
        goal_id: Some(goal.id.clone()),
        grant_session: "telegram:synthetic-goal-origin".into(),
        ..aidaemon_tools::testing::call_facts("specialist:task_lead:synthetic-lead")
    };

    let outcome = tool
        .outcome_with_facts(
            r#"{"action":"run","tool":"bash-agent","prompt":"sleep 0.3; echo delegated-foreground-ok"}"#,
            None,
            false,
            &delegated,
        )
        .await
        .unwrap();

    assert!(!outcome.metadata.background_started, "{}", outcome.output);
    assert!(!outcome.metadata.completion_notifications_enabled);
    assert_eq!(
        outcome.metadata.outcome_status,
        Some(ToolOutcomeStatus::Succeeded),
        "{}",
        outcome.output
    );
    assert!(
        outcome.output.contains("delegated-foreground-ok"),
        "{}",
        outcome.output
    );
}

/// A foreground run is its caller's: when the caller's run is cancelled
/// (its wait is dropped), the agent's process is stopped with it, not left
/// running with nothing tracking it.
#[tokio::test]
async fn a_cancelled_callers_foreground_run_is_stopped() {
    let (tool, _db) = setup_bash_tool().await;
    let marker = tempfile::tempdir().unwrap();
    let finished = marker.path().join("finished");
    let delegated = ToolCallContext {
        grant_session: "telegram:synthetic-goal-origin".into(),
        ..aidaemon_tools::testing::call_facts("specialist:task_lead:synthetic-lead")
    };
    let prompt = format!("sleep 2; touch {}", finished.display());
    let call =
        serde_json::json!({"action": "run", "tool": "bash-agent", "prompt": prompt}).to_string();
    let dropped = tokio::time::timeout(
        Duration::from_millis(700),
        tool.outcome_with_facts(&call, None, false, &delegated),
    )
    .await;
    assert!(
        dropped.is_err(),
        "the run should still be going when cancelled"
    );
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert!(
        !finished.exists(),
        "the cancelled caller's foreground run kept running"
    );
}

/// A chat sub-agent's own `async_mode` request runs in the foreground too:
/// its parent reads its reply, not a notice to the sub-agent's session.
#[tokio::test]
async fn a_delegated_async_request_runs_in_the_foreground() {
    let (tool, _db) = setup_bash_tool().await;
    let delegated = ToolCallContext {
        grant_session: "telegram:synthetic-owner-chat".into(),
        ..aidaemon_tools::testing::call_facts("sub-agent:synthetic-child")
    };

    let outcome = tool
        .outcome_with_facts(
            r#"{"action":"run","tool":"bash-agent","prompt":"echo sub-agent-foreground-ok","async_mode":true}"#,
            None,
            false,
            &delegated,
        )
        .await
        .unwrap();

    assert!(!outcome.metadata.background_started, "{}", outcome.output);
    assert!(
        outcome.output.contains("sub-agent-foreground-ok"),
        "{}",
        outcome.output
    );
}

/// A delegated goal run's coding agent (a task lead: its grants are the
/// goal's origin chat's) keeps its caller's session: the run is listed and
/// checked under the task lead's session, never as the origin chat's own
/// work.
#[tokio::test]
async fn a_delegated_goal_run_is_listed_under_its_callers_session_not_the_goal_chat() {
    use crate::tools::traits::ToolSemantics as _;
    const LEAD: &str = "specialist:task_lead:synthetic-lead";
    const ORIGIN: &str = "telegram:synthetic-goal-origin";
    let (tool, _db) = setup_bash_tool().await;
    let goal = Goal::new_finite("Publish the synthetic post", ORIGIN);
    tool.state.create_goal(&goal).await.unwrap();
    let delegated = ToolCallContext {
        goal_id: Some(goal.id.clone()),
        grant_session: ORIGIN.into(),
        ..aidaemon_tools::testing::call_facts(LEAD)
    };

    let run = tool.outcome_with_facts(
        r#"{"action":"run","tool":"bash-agent","prompt":"sleep 1; echo delegated-listing-ok"}"#,
        None,
        false,
        &delegated,
    );
    let listed = async {
        let runs = tool.run_handles().runs;
        let mut listed = Vec::new();
        for _ in 0..200 {
            listed = runs.for_chat(LEAD);
            if !listed.is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(listed.len(), 1, "the run is the task lead's own work");
        assert!(
            runs.for_chat(ORIGIN).is_empty(),
            "the goal's origin chat does not list the delegated run"
        );
        assert!(tool.background_jobs(ORIGIN).await.is_empty());
        listed[0]
            .id
            .strip_prefix(cli_run_id("").as_str())
            .expect("a coding agent's run id")
            .to_string()
    };
    let (outcome, task_id) = tokio::join!(run, listed);
    let outcome = outcome.unwrap();
    assert!(
        outcome.output.contains("delegated-listing-ok"),
        "{}",
        outcome.output
    );

    let invocations = tool.state.get_cli_agent_invocations(8).await.unwrap();
    assert_eq!(invocations.len(), 1);
    assert_eq!(invocations[0].session_id, LEAD);

    // The task lead's own check finds its run.
    let checked = tool
        .outcome_with_facts(
            &format!(r#"{{"action":"check","task_id":"{task_id}"}}"#),
            None,
            false,
            &delegated,
        )
        .await
        .unwrap();
    assert!(
        checked.output.contains("delegated-listing-ok"),
        "{}",
        checked.output
    );
}
