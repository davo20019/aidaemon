//! Background launches past the concurrency cap wait in line for a slot.

use super::*;

/// Records every run change, as the app is told of them.
#[derive(Default)]
struct Watcher(std::sync::Mutex<Vec<aidaemon_channels::turns::RunChange>>);

impl aidaemon_channels::turns::TurnObserver for Watcher {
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

impl Watcher {
    /// Whether the app was told run `task_id` started: running, no longer
    /// queued, after it was told it waited.
    fn told_started(&self, task_id: &str) -> bool {
        let id = cli_run_id(task_id);
        let changes = self.0.lock().unwrap();
        let mut waited = false;
        changes
            .iter()
            .filter(|change| change.id == id)
            .any(|change| {
                waited |= change.queued;
                waited && !change.queued && change.view.phase == crate::run_state::RunPhase::Running
            })
    }

    /// What the app was last told of run `task_id`.
    fn last(&self, task_id: &str) -> Option<aidaemon_channels::turns::RunChange> {
        let id = cli_run_id(task_id);
        self.0
            .lock()
            .unwrap()
            .iter()
            .rev()
            .find(|change| change.id == id)
            .cloned()
    }

    /// Wait up to `secs` for run `task_id` to end, as the app is told.
    async fn ended(&self, task_id: &str, secs: u64) -> aidaemon_channels::turns::RunChange {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(secs);
        loop {
            let last = self.last(task_id).expect("the app was told of the run");
            if last.view.phase.is_terminal() || tokio::time::Instant::now() >= deadline {
                return last;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

/// A tool with room for one agent at a time, its runs reported to a
/// watcher.
async fn one_slot_tool() -> (
    CliAgentTool,
    Arc<crate::run_state::RunStates>,
    Arc<Watcher>,
    tempfile::NamedTempFile,
) {
    let (mut tool, db) = setup_bash_tool().await;
    tool.max_concurrent = 1;
    tool.concurrency_limiter = Arc::new(Semaphore::new(1));
    let runs = Arc::new(crate::run_state::RunStates::default());
    let watch = aidaemon_channels::turns::TurnWatch::default();
    let watcher = Arc::new(Watcher::default());
    watch.set(watcher.clone());
    runs.report_to(watch);
    tool.set_runs(runs.clone());
    (tool, runs, watcher, db)
}

async fn launch(tool: &CliAgentTool, chat: &str, args: &str) -> String {
    tool.call_with_status_under_contract(
        args,
        None,
        false,
        false,
        &aidaemon_tools::testing::call_facts(chat),
    )
    .await
    .unwrap()
}

/// The task ids of the invocations logged so far, oldest first: one per
/// agent process started.
async fn started_task_ids(tool: &CliAgentTool) -> Vec<String> {
    let mut ids: Vec<String> = tool
        .state
        .get_cli_agent_invocations(64)
        .await
        .unwrap()
        .into_iter()
        .filter_map(|invocation| invocation.task_id)
        .collect();
    ids.reverse();
    ids
}

/// The background runs on record for `chat` (what a restart would report),
/// by run id.
async fn on_record(tool: &CliAgentTool, chat: &str) -> Vec<String> {
    let mut ids: Vec<String> = tool
        .state
        .background_spawns_for_session(chat)
        .await
        .unwrap()
        .into_iter()
        .map(|spawn| spawn.id)
        .collect();
    ids.sort();
    ids
}

/// Every slot taken, a background launch is accepted at once: it has its
/// task id and its record (reading "Waiting for a free slot"), and it starts
/// by itself, in the order launches came in, once a running one ends.
#[tokio::test]
async fn a_background_launch_past_the_cap_waits_and_starts_when_a_slot_frees() {
    let (tool, runs, watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-queue";

    let first = launch(
        &tool,
        chat,
        r#"{"action":"run","tool":"bash-agent","prompt":"sleep 2; echo first-done","async_mode":true}"#,
    )
    .await;
    assert!(first.contains("started in background"), "{first}");
    let first_id = extract_task_id_from_background_message(&first);

    let second = launch(
        &tool,
        chat,
        r#"{"action":"run","tool":"bash-agent","prompt":"echo second-done","async_mode":true}"#,
    )
    .await;
    assert!(
        second.starts_with("Started in the background")
            && second.contains("is queued (task_id=")
            && second.contains("next in line")
            && second.contains("starts by itself"),
        "{second}"
    );
    let second_id = extract_task_id_from_background_message(&second);

    let third = launch(
        &tool,
        chat,
        r#"{"action":"run","tool":"bash-agent","prompt":"echo third-done","async_mode":true}"#,
    )
    .await;
    assert!(third.contains("1 queued ahead of it"), "{third}");
    let third_id = extract_task_id_from_background_message(&third);

    // Queued: a run on record, waiting, with no process started.
    let waiting = runs.get(&cli_run_id(&second_id)).unwrap();
    assert_eq!(waiting.phase, crate::run_state::RunPhase::Running);
    assert_eq!(waiting.activity.as_deref(), Some(WAITING_FOR_SLOT));
    assert!(waiting.agent.is_some(), "{waiting:?}");
    assert!(waiting.queued, "{waiting:?}");
    // The app's row reads "<agent> · Waiting for a free slot", and the run
    // reads as not started yet, not as working.
    let told = watcher.last(&second_id).unwrap();
    assert_eq!(told.activity.as_deref(), Some(WAITING_FOR_SLOT));
    assert!(told.agent.is_some(), "{told:?}");
    assert!(told.queued, "{told:?}");
    // The run that got a slot at once never waited.
    assert!(!runs.get(&cli_run_id(&first_id)).unwrap().queued);
    assert!(!watcher.last(&first_id).unwrap().queued);
    assert_eq!(started_task_ids(&tool).await, vec![first_id.clone()]);
    let check = tool.handle_check(&second_id, chat).await.unwrap();
    assert!(check.contains("is queued"), "{check}");
    // Running and queued alike, each is on record until its process ends.
    let mut expected: Vec<String> = [&first_id, &second_id, &third_id]
        .iter()
        .map(|id| cli_run_id(id))
        .collect();
    expected.sort();
    assert_eq!(on_record(&tool, chat).await, expected);
    let listed = tool.handle_list().await.unwrap();
    assert!(
        listed.contains("queued, waiting for a free slot"),
        "{listed}"
    );

    // Each ends as an immediate launch does, the queued ones in order.
    for id in [&first_id, &second_id, &third_id] {
        let run = watcher.ended(id, 20).await;
        assert_eq!(
            run.view.phase,
            crate::run_state::RunPhase::Succeeded,
            "{run:?}"
        );
        assert_eq!(run.activity, None, "{run:?}");
        assert!(!run.queued, "{run:?}");
    }
    // Each queued one was told it started once it got its slot.
    assert!(watcher.told_started(&second_id));
    assert!(watcher.told_started(&third_id));
    assert_eq!(
        started_task_ids(&tool).await,
        vec![first_id, second_id.clone(), third_id]
    );
    assert!(on_record(&tool, chat).await.is_empty());
    let result = tool.handle_check(&second_id, chat).await.unwrap();
    assert!(result.contains("second-done"), "{result}");
}

/// A follow-up the owner sends a session whose run still works lines up
/// behind it: on record at once, reading as not started (queued) and what
/// it waits for, and no longer queued once it leaves the wait.
#[tokio::test]
async fn a_follow_up_behind_its_threads_working_run_reads_as_queued() {
    let (tool, runs, watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-thread-wait";
    let first = launch(
        &tool,
        chat,
        r#"{"action":"run","tool":"bash-agent","prompt":"sleep 2; echo first-done","async_mode":true}"#,
    )
    .await;
    let first_id = extract_task_id_from_background_message(&first);
    let call_id = "follow-up-synthetic-thread-wait";
    crate::helper_run::mark_owner_follow_up(call_id);
    let facts = ToolCallContext {
        session_id: chat.to_string(),
        tool_call_id: Some(call_id.to_string()),
        ..Default::default()
    };
    let follow_up = tool
        .call_with_status_under_contract(
            &json!({
                "action": "run",
                "continue_run": cli_run_id(&first_id),
                "prompt": "echo follow-up",
                "async_mode": true,
            })
            .to_string(),
            None,
            false,
            false,
            &facts,
        )
        .await
        .unwrap();
    let follow_id = extract_task_id_from_background_message(&follow_up);
    let waiting = runs.get(&cli_run_id(&follow_id)).unwrap();
    assert_eq!(waiting.phase, crate::run_state::RunPhase::Running);
    assert!(waiting.queued, "{waiting:?}");
    assert!(
        waiting
            .activity
            .as_deref()
            .is_some_and(|words| words.starts_with("Waiting for")),
        "{waiting:?}"
    );
    assert!(watcher.last(&follow_id).unwrap().queued);
    // The run it waits behind works, and never read as queued.
    assert!(!runs.get(&cli_run_id(&first_id)).unwrap().queued);

    watcher.ended(&first_id, 20).await;
    let run = watcher.ended(&follow_id, 20).await;
    assert!(run.view.phase.is_terminal(), "{run:?}");
    assert!(!run.queued, "{run:?}");
}

/// A queued run the owner stops before it starts never runs: it ends
/// Stopped by the owner, its working-dir claim (taken when it was accepted,
/// so a run that would change the same files is refused up front) is
/// released, and its place in line is free.
#[tokio::test]
async fn a_queued_run_stopped_before_it_starts_never_runs_and_frees_its_claim() {
    use crate::tools::traits::ToolSemantics as _;
    let (tool, runs, watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-queue-stop";
    let dir = tempfile::TempDir::new().unwrap();
    let dir_path = dir.path().to_string_lossy().to_string();
    let normalized = CliAgentTool::normalize_working_dir(&tool.backend, &dir_path)
        .await
        .unwrap();

    let first = launch(
        &tool,
        chat,
        r#"{"action":"run","tool":"bash-agent","prompt":"sleep 30","async_mode":true}"#,
    )
    .await;
    let first_id = extract_task_id_from_background_message(&first);
    let queued = launch(
        &tool,
        chat,
        &format!(
            r#"{{"action":"run","tool":"bash-agent","prompt":"touch never-ran","working_dir":"{dir_path}","async_mode":true}}"#
        ),
    )
    .await;
    assert!(queued.contains("is queued"), "{queued}");
    let queued_id = extract_task_id_from_background_message(&queued);
    assert!(lock_claims(&tool.working_dir_claims).contains_key(&normalized));

    // A run that would change the same files is refused up front.
    let conflicting = launch(
        &tool,
        chat,
        &format!(
            r#"{{"action":"run","tool":"bash-agent","prompt":"echo second","working_dir":"{dir_path}","async_mode":true}}"#
        ),
    )
    .await;
    assert!(
        conflicting.contains("BLOCKED") && conflicting.contains(&queued_id),
        "{conflicting}"
    );

    // The owner's Stop, as the app sends it.
    let jobs = tool.background_jobs(chat).await;
    assert!(jobs.iter().any(|job| job.key == queued_id), "{jobs:?}");
    runs.owner_stopping(&cli_run_id(&queued_id));
    assert!(tool.stop_background_job(&queued_id).await);

    let run = watcher.ended(&queued_id, 5).await;
    assert_eq!(
        run.view.phase,
        crate::run_state::RunPhase::Stopped,
        "{run:?}"
    );
    assert!(run.view.stopped_by_owner, "{run:?}");
    // Ended, it no longer reads as waiting to start.
    assert!(!run.queued, "{run:?}");
    assert!(!lock_claims(&tool.working_dir_claims).contains_key(&normalized));
    assert!(
        !on_record(&tool, chat)
            .await
            .contains(&cli_run_id(&queued_id))
    );

    // Its place is free: once the running one ends, the next launch starts
    // at once, and the stopped one never does.
    tool.handle_cancel(&first_id).await.unwrap();
    let next = launch(
        &tool,
        chat,
        r#"{"action":"run","tool":"bash-agent","prompt":"echo next","async_mode":true}"#,
    )
    .await;
    assert!(next.contains("started in background"), "{next}");
    let next_id = extract_task_id_from_background_message(&next);
    assert_eq!(
        watcher.ended(&next_id, 20).await.view.phase,
        crate::run_state::RunPhase::Succeeded
    );
    assert_eq!(started_task_ids(&tool).await, vec![first_id, next_id]);
    assert!(!dir.path().join("never-ran").exists());
}

/// The coordinator cancels a queued run with `action="cancel"`: it is told
/// the run never started, and the run ends Stopped (not by the owner).
#[tokio::test]
async fn cancelling_a_queued_run_says_it_never_started() {
    let (tool, _runs, watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-queue-cancel";
    launch(
        &tool,
        chat,
        r#"{"action":"run","tool":"bash-agent","prompt":"sleep 30","async_mode":true}"#,
    )
    .await;
    let queued = launch(
        &tool,
        chat,
        r#"{"action":"run","tool":"bash-agent","prompt":"echo never","async_mode":true}"#,
    )
    .await;
    let queued_id = extract_task_id_from_background_message(&queued);

    let cancelled = tool
        .call(&format!(r#"{{"action":"cancel","task_id":"{queued_id}"}}"#))
        .await
        .unwrap();
    assert!(cancelled.contains("before it started"), "{cancelled}");
    let run = watcher.ended(&queued_id, 5).await;
    assert_eq!(
        run.view.phase,
        crate::run_state::RunPhase::Stopped,
        "{run:?}"
    );
    assert!(!run.view.stopped_by_owner, "{run:?}");
    assert_eq!(started_task_ids(&tool).await.len(), 1);

    tool.handle_cancel_all(chat).await.unwrap();
}

/// A queued run's time is counted from when its process started, not from
/// when it was queued.
#[tokio::test]
async fn a_started_queued_run_counts_its_time_from_its_start() {
    let (tool, _runs, _watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-queue-time";
    launch(
        &tool,
        chat,
        r#"{"action":"run","tool":"bash-agent","prompt":"sleep 1","async_mode":true}"#,
    )
    .await;
    let queued = launch(
        &tool,
        chat,
        r#"{"action":"run","tool":"bash-agent","prompt":"sleep 5","async_mode":true}"#,
    )
    .await;
    let queued_id = extract_task_id_from_background_message(&queued);
    assert_eq!(
        tool.running.lock().await[&queued_id].process.started_at(),
        None
    );
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let (accepted, since) = loop {
        {
            let running = tool.running.lock().await;
            let agent = &running[&queued_id];
            if agent.process.started_at().is_some() {
                break (agent.accepted_at, agent.running_since());
            }
        }
        assert!(tokio::time::Instant::now() < deadline, "it never started");
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert!(
        since.duration_since(accepted) >= Duration::from_millis(500),
        "its time starts when it started, after its wait"
    );
    tool.handle_cancel_all(chat).await.unwrap();
}

/// Set `chat` to a coding agent: each owner message goes to it directly.
async fn set_direct(tool: &CliAgentTool, chat: &str) {
    crate::session_model::set(
        tool.state.as_ref(),
        chat,
        &crate::session_model::SessionModelSetting {
            agent: Some("bash-agent".to_string()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
}

/// A launch in `dir` of `prompt`, in the background.
fn in_dir(dir: &str, prompt: &str) -> String {
    format!(
        r#"{{"action":"run","tool":"bash-agent","prompt":"{prompt}","working_dir":"{dir}","async_mode":true}}"#
    )
}

/// In a conversation set to a coding agent, a message sent while another
/// run works in the same folder waits for it: accepted at once with its
/// record reading which agent it waits on, no process started, and it
/// starts by itself once the first run ends.
#[tokio::test]
async fn a_direct_agent_launch_in_a_taken_folder_waits_and_starts_when_it_frees() {
    let (tool, runs, watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-direct-folder";
    set_direct(&tool, chat).await;
    let dir = tempfile::TempDir::new().unwrap();
    let dir_path = dir.path().to_string_lossy().to_string();

    let first = launch(&tool, chat, &in_dir(&dir_path, "sleep 2; echo first-done")).await;
    assert!(first.contains("started in background"), "{first}");
    let first_id = extract_task_id_from_background_message(&first);

    let second = launch(&tool, chat, &in_dir(&dir_path, "echo second-done")).await;
    assert!(
        !second.contains("BLOCKED")
            && second.contains("is queued (task_id=")
            && second.contains("waits for it to finish")
            && second.contains("starts by itself"),
        "{second}"
    );
    let second_id = extract_task_id_from_background_message(&second);

    let holder = tool.agent_named("bash-agent").unwrap().name().to_string();
    let waiting = runs.get(&cli_run_id(&second_id)).unwrap();
    assert_eq!(waiting.phase, crate::run_state::RunPhase::Running);
    assert_eq!(
        waiting.activity.as_deref(),
        Some(format!("Waiting for {holder} to finish in this folder").as_str())
    );
    assert!(waiting.queued, "{waiting:?}");
    assert_eq!(started_task_ids(&tool).await, vec![first_id.clone()]);
    let listed = tool.handle_list().await.unwrap();
    assert!(
        listed.contains(&format!("waiting for {holder} to finish in its folder")),
        "{listed}"
    );

    for id in [&first_id, &second_id] {
        let run = watcher.ended(id, 20).await;
        assert_eq!(
            run.view.phase,
            crate::run_state::RunPhase::Succeeded,
            "{run:?}"
        );
        assert_eq!(run.activity, None, "{run:?}");
    }
    // Once the folder freed, it was told it started.
    assert!(watcher.told_started(&second_id));
    assert_eq!(
        started_task_ids(&tool).await,
        vec![first_id, second_id.clone()]
    );
    let result = tool.handle_check(&second_id, chat).await.unwrap();
    assert!(result.contains("second-done"), "{result}");
}

/// A direct-agent launch stopped while it waits for its folder never
/// starts, and holds no claim on the folder.
#[tokio::test]
async fn a_direct_agent_launch_stopped_while_it_waits_for_its_folder_never_runs() {
    let (tool, runs, watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-direct-folder-stop";
    set_direct(&tool, chat).await;
    let dir = tempfile::TempDir::new().unwrap();
    let dir_path = dir.path().to_string_lossy().to_string();

    let first = launch(&tool, chat, &in_dir(&dir_path, "sleep 30")).await;
    let first_id = extract_task_id_from_background_message(&first);
    let waiting = launch(&tool, chat, &in_dir(&dir_path, "touch never-ran")).await;
    assert!(waiting.contains("is queued"), "{waiting}");
    let waiting_id = extract_task_id_from_background_message(&waiting);

    runs.owner_stopping(&cli_run_id(&waiting_id));
    assert!(tool.stop_background_job(&waiting_id).await);
    let run = watcher.ended(&waiting_id, 5).await;
    assert_eq!(
        run.view.phase,
        crate::run_state::RunPhase::Stopped,
        "{run:?}"
    );
    assert!(
        lock_claims(&tool.working_dir_claims)
            .values()
            .flatten()
            .all(|claim| claim.task_id != waiting_id)
    );

    tool.handle_cancel(&first_id).await.unwrap();
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert_eq!(started_task_ids(&tool).await, vec![first_id]);
    assert!(!dir.path().join("never-ran").exists());
}

/// Outside a conversation set to a coding agent (the model delegating), a
/// launch in a folder another run holds is still refused.
#[tokio::test]
async fn a_delegated_launch_in_a_taken_folder_is_still_refused() {
    let (tool, _runs, _watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-delegated-folder";
    let dir = tempfile::TempDir::new().unwrap();
    let dir_path = dir.path().to_string_lossy().to_string();

    let first = launch(&tool, chat, &in_dir(&dir_path, "sleep 30")).await;
    let first_id = extract_task_id_from_background_message(&first);
    let second = launch(&tool, chat, &in_dir(&dir_path, "echo second")).await;
    assert!(
        second.contains("BLOCKED") && second.contains(&first_id),
        "{second}"
    );
    assert_eq!(started_task_ids(&tool).await, vec![first_id.clone()]);
    tool.handle_cancel(&first_id).await.unwrap();
}

/// A folder waiter in a subfolder must not jump ahead of an earlier waiter
/// targeting the enclosing parent folder, whereas an earlier waiter with a
/// disjoint `write_paths` scope does not block a later waiter.
#[tokio::test]
async fn folder_waiter_blocks_subfolder_waiter_but_allows_disjoint_write_paths() {
    let (tool, _runs, _watcher, _db) = one_slot_tool().await;
    let claims = tool.working_dir_claims.clone();
    let notify = tool.claims_changed.clone();

    // Seed an earlier waiter waiting on the parent folder `/w/synthetic`.
    let earlier_shared = RunShared::default();
    *earlier_shared.folder_wait.lock().unwrap() = Some("bash-agent".to_string());
    let earlier_call = RunCall {
        task_id: "early-parent".to_string(),
        tool_name: "bash-agent".to_string(),
        session_id: "app:synthetic-wait-order".to_string(),
        goal_id: None,
        delegated_task_id: None,
        label: "parent task".to_string(),
        short_summary: "parent".to_string(),
        async_mode: true,
        status_tx: None,
        grant_session: "app:synthetic-wait-order".to_string(),
        new_folders: Vec::new(),
        began: chrono::Utc::now(),
        owner_follow_up: false,
        direct_agent: true,
        own_agent: true,
        fresh_session: false,
        is_peer_run: false,
        continues_session: false,
        peer_binding: None,
        device_cap: None,
        origin: None,
    };
    let earlier_at = Instant::now() - Duration::from_secs(5);
    let later_shared = RunShared::default();
    *later_shared.folder_wait.lock().unwrap() = Some("bash-agent".to_string());
    let later_at = Instant::now();
    {
        let mut table = tool.running.lock().await;
        table.insert(
            "early-parent".to_string(),
            tracked(
                &earlier_call,
                &earlier_shared,
                earlier_at,
                Some("/w/synthetic".to_string()),
                WriteScope::Whole,
                4096,
            ),
        );
        table.insert(
            "later-sub".to_string(),
            tracked(
                &RunCall {
                    task_id: "later-sub".to_string(),
                    ..earlier_call.clone()
                },
                &later_shared,
                later_at,
                Some("/w/synthetic/src".to_string()),
                WriteScope::Whole,
                4096,
            ),
        );
        table.insert(
            "later-disjoint".to_string(),
            tracked(
                &RunCall {
                    task_id: "later-disjoint".to_string(),
                    ..earlier_call.clone()
                },
                &later_shared,
                later_at,
                Some("/w/synthetic".to_string()),
                WriteScope::Paths(vec!["/w/synthetic/b.md".to_string()]),
                4096,
            ),
        );
    }

    // Later waiter targeting a subfolder `/w/synthetic/src` collides with
    // `/w/synthetic` (Whole), so it must wait.
    let sub_wait = FolderWait {
        dir: "/w/synthetic/src".to_string(),
        writes: WriteScope::Whole,
        prompt_summary: "sub".to_string(),
        behind: FolderHolder::here("bash-agent"),
    };
    assert!(
        matches!(
            try_take_folder(
                &tool.running,
                &claims,
                &notify,
                "later-sub",
                "bash-agent",
                &sub_wait,
            )
            .await,
            FolderTurn::Waits(_)
        ),
        "subfolder waiter should wait behind earlier parent-folder waiter"
    );

    // Replace the earlier waiter with a narrow `write_paths` scope on `a.md`.
    tool.running.lock().await.insert(
        "early-parent".to_string(),
        tracked(
            &earlier_call,
            &earlier_shared,
            earlier_at,
            Some("/w/synthetic".to_string()),
            WriteScope::Paths(vec!["/w/synthetic/a.md".to_string()]),
            4096,
        ),
    );

    // A later waiter targeting disjoint `/w/synthetic/b.md` does NOT collide
    // and can take the folder immediately.
    let disjoint_wait = FolderWait {
        dir: "/w/synthetic".to_string(),
        writes: WriteScope::Paths(vec!["/w/synthetic/b.md".to_string()]),
        prompt_summary: "disjoint".to_string(),
        behind: FolderHolder::here("bash-agent"),
    };
    let turn = try_take_folder(
        &tool.running,
        &claims,
        &notify,
        "later-disjoint",
        "bash-agent",
        &disjoint_wait,
    )
    .await;
    assert!(
        matches!(turn, FolderTurn::Taken(_)),
        "disjoint write_paths waiter should not be blocked by earlier narrow waiter"
    );
}

/// When a direct-agent follow-up wakes from waiting on its folder, it
/// refreshes and resumes the prior run's session even if `RunState::ended_at`
/// has not yet been stamped, as long as durable completion (`output_summary`)
/// is recorded.
#[tokio::test]
async fn folder_queued_direct_run_refreshes_session_before_ended_at_is_stamped() {
    let (tool, runs, _watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-direct-refresh";
    set_direct(&tool, chat).await;
    let dir = tempfile::TempDir::new().unwrap();
    let dir_path = dir.path().to_string_lossy().to_string();

    // Register a fake `claude` tool so `prepare` supports `resume`.
    {
        let mut tools = tool.tools.write().unwrap();
        tools.insert(
            "claude".to_string(),
            CliToolEntry {
                command: "claude".to_string(),
                args: vec!["-p".to_string()],
                description: "Synthetic Claude".to_string(),
                timeout: Duration::from_secs(10),
                max_output_chars: 10_000,
                is_dynamic: false,
            },
        );
    }

    // Record an earlier kept run in SQLite whose durable completion is saved,
    // while `RunState` in memory still has `ended_at == None`.
    let earlier_task = "first123";
    let earlier_run = cli_run_id(earlier_task);
    let inv_id = tool
        .state
        .log_cli_agent_start(
            Some(earlier_task),
            chat,
            "claude",
            "first turn",
            Some(&dir_path),
        )
        .await
        .unwrap();
    tool.state
        .note_cli_agent_run(inv_id, &earlier_run, Some("checked"))
        .await
        .unwrap();
    tool.state
        .set_cli_agent_keeps_session(inv_id, true)
        .await
        .unwrap();
    tool.state
        .set_cli_agent_session(inv_id, "sess-synthetic-42")
        .await
        .unwrap();
    tool.state
        .log_cli_agent_complete(inv_id, Some(0), "first turn done", true, 1.0)
        .await
        .unwrap();

    // Leave `RunState::ended_at` unstamped (still Running in the registry).
    runs.begin(&earlier_run, chat, "first turn", None);
    assert!(runs.get(&earlier_run).unwrap().ended_at.is_none());

    // Prepare a fresh second launch (before the first had finished).
    let mut prep = prepared_claude_run(&tool, &dir_path, "second turn");
    let call = direct_claude_call(chat, "second456", "second turn");

    // The peer endpoint's guard: dropping it revokes the run's MCP token.
    struct DropFlag(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let mcp_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    prep.mcp_guard = Some(Box::new(DropFlag(mcp_dropped.clone())));
    // Queued while it looked like a new session: history was put first.
    let prefix = "## Prior conversation\nuser: first turn\n\n## Current request\n";
    prep.prior_context = Some(prefix.to_string());
    prep.final_prompt = format!("{prefix}second turn");

    super::super::queue::refresh_direct_session(
        &tool.run_handles(),
        &tool.running,
        &call,
        &mut prep,
        Some(&tool),
    )
    .await;
    assert!(
        !mcp_dropped.load(std::sync::atomic::Ordering::SeqCst),
        "re-preparing a queued launch must keep its peer MCP endpoint alive"
    );
    let handed_off = prep.take_keep_alive();
    assert!(handed_off.is_some(), "the watcher gets the peer guard");
    drop(handed_off);
    assert!(mcp_dropped.load(std::sync::atomic::Ordering::SeqCst));

    assert_eq!(
        prep.final_prompt, "second turn",
        "a continued session already holds the history"
    );
    assert!(prep.prior_context.is_none());
    let continued = prep
        .continues
        .expect("should resume earlier kept session even before ended_at is stamped");
    assert_eq!(continued.run, earlier_run);
    assert_eq!(continued.agent_session, "sess-synthetic-42");
    assert!(
        prep.args
            .windows(2)
            .any(|w| w[0] == "--resume" && w[1] == "sess-synthetic-42"),
        "re-prepared args should resume the session: {:?}",
        prep.args
    );
    assert!(
        !prep.args.iter().any(|arg| arg == "--json-schema"),
        "direct_agent refresh must not attach the 3-sentence report schema: {:?}",
        prep.args
    );
}

/// A direct-agent run that waited for its folder never goes on in a
/// session its agent kept in another folder (the conversation moved into
/// its own worktree, or out of it): it keeps its new session and the
/// conversation brief it was prepared with, as the send path decides.
#[tokio::test]
async fn folder_queued_direct_run_never_resumes_a_session_from_another_folder() {
    let (tool, _runs, _watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-direct-moved";
    set_direct(&tool, chat).await;
    let checkout = tempfile::TempDir::new().unwrap();
    let worktree = tempfile::TempDir::new().unwrap();
    let checkout_path = checkout.path().to_string_lossy().to_string();
    let worktree_path = worktree.path().to_string_lossy().to_string();
    {
        let mut tools = tool.tools.write().unwrap();
        tools.insert(
            "claude".to_string(),
            CliToolEntry {
                command: "claude".to_string(),
                args: vec!["-p".to_string()],
                description: "Synthetic Claude".to_string(),
                timeout: Duration::from_secs(10),
                max_output_chars: 10_000,
                is_dynamic: false,
            },
        );
    }
    // The agent's latest kept session ran in the checkout.
    let inv_id = tool
        .state
        .log_cli_agent_start(
            Some("ranthere1"),
            chat,
            "claude",
            "first turn",
            Some(&checkout_path),
        )
        .await
        .unwrap();
    tool.state
        .note_cli_agent_run(inv_id, &cli_run_id("ranthere1"), Some("checked"))
        .await
        .unwrap();
    tool.state
        .set_cli_agent_keeps_session(inv_id, true)
        .await
        .unwrap();
    tool.state
        .set_cli_agent_session(inv_id, "sess-synthetic-checkout")
        .await
        .unwrap();
    tool.state
        .log_cli_agent_complete(inv_id, Some(0), "first turn done", true, 1.0)
        .await
        .unwrap();

    // This run works in the conversation's worktree now, briefed.
    let mut prep = prepared_claude_run(&tool, &worktree_path, "second turn");
    let call = direct_claude_call(chat, "movedrun2", "second turn");
    let prefix = "## Prior conversation\nuser: first turn\n\n## Current request\n";
    prep.prior_context = Some(prefix.to_string());
    prep.final_prompt = format!("{prefix}second turn");

    super::super::queue::refresh_direct_session(
        &tool.run_handles(),
        &tool.running,
        &call,
        &mut prep,
        Some(&tool),
    )
    .await;
    assert!(prep.continues.is_none(), "{:?}", prep.continues);
    assert_eq!(prep.prior_context.as_deref(), Some(prefix));
    assert!(
        prep.final_prompt.starts_with(prefix),
        "{}",
        prep.final_prompt
    );
    assert!(
        !prep.args.iter().any(|arg| arg == "sess-synthetic-checkout"),
        "{:?}",
        prep.args
    );

    // The same folder, named another way: its session goes on.
    let mut again = prepared_claude_run(&tool, &format!("{checkout_path}/"), "third turn");
    super::super::queue::refresh_direct_session(
        &tool.run_handles(),
        &tool.running,
        &direct_claude_call(chat, "samedir3", "third turn"),
        &mut again,
        Some(&tool),
    )
    .await;
    assert_eq!(
        again.continues.map(|continued| continued.agent_session),
        Some("sess-synthetic-checkout".to_string())
    );
}

/// A message to the conversation's agent while its latest run there still
/// works goes on after that run, in its session (one that resumes), never
/// in a new session beside it; once the run ended it goes on as usual, and
/// an agent that starts every run anew (no session to go on in) starts
/// beside it.
#[tokio::test]
async fn a_message_to_a_working_agent_goes_on_after_its_run() {
    let (tool, runs, _watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-working-agent";
    {
        let mut tools = tool.tools.write().unwrap();
        tools.insert(
            "claude".to_string(),
            CliToolEntry {
                command: "claude".to_string(),
                args: vec!["-p".to_string()],
                description: "Synthetic Claude".to_string(),
                timeout: Duration::from_secs(10),
                max_output_chars: 10_000,
                is_dynamic: false,
            },
        );
    }
    for (agent, task) in [("claude", "working1"), ("bash-agent", "working2")] {
        let id = tool
            .state
            .log_cli_agent_start(Some(task), chat, agent, "first message", None)
            .await
            .unwrap();
        tool.state
            .note_cli_agent_run(id, &cli_run_id(task), None)
            .await
            .unwrap();
        runs.begin(&cli_run_id(task), chat, "first message", None);
    }
    assert_eq!(
        tool.conversation_working_run(chat, "claude")
            .await
            .as_deref(),
        Some(cli_run_id("working1").as_str())
    );
    // An agent with no session to go on in starts beside its run.
    assert_eq!(
        tool.conversation_working_run(chat, "bash-agent").await,
        None
    );
    // Ended: the message goes on from the agent's session as usual.
    runs.finish(
        &cli_run_id("working1"),
        crate::run_state::RunEnd::Succeeded,
        crate::run_state::RunMeasure {
            ended_at: chrono::Utc::now(),
            work_began: None,
            waited: Duration::ZERO,
        },
        Default::default(),
        crate::run_state::RunReport {
            text: "done".to_string(),
            untrusted: true,
        },
    );
    assert_eq!(tool.conversation_working_run(chat, "claude").await, None);
}

/// After the owner clears the conversation (`/clear`), its agent's session
/// from before holds what was cleared: the next message neither goes on
/// from it nor waits to go on in it. A session started after the clear does.
#[tokio::test]
async fn a_session_from_before_a_clear_does_not_go_on() {
    let (tool, runs, _watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-cleared";
    {
        let mut tools = tool.tools.write().unwrap();
        tools.insert(
            "claude".to_string(),
            CliToolEntry {
                command: "claude".to_string(),
                args: vec!["-p".to_string()],
                description: "Synthetic Claude".to_string(),
                timeout: Duration::from_secs(10),
                max_output_chars: 10_000,
                is_dynamic: false,
            },
        );
    }
    let kept = |task: &'static str| {
        let tool = &tool;
        async move {
            let id = tool
                .state
                .log_cli_agent_start(Some(task), chat, "claude", "a message", None)
                .await
                .unwrap();
            tool.state
                .note_cli_agent_run(id, &cli_run_id(task), None)
                .await
                .unwrap();
            tool.state
                .set_cli_agent_session(id, &format!("session-{task}"))
                .await
                .unwrap();
            tool.state
                .set_cli_agent_keeps_session(id, true)
                .await
                .unwrap();
            id
        }
    };
    let id = kept("before1").await;
    tool.state
        .log_cli_agent_complete(id, Some(0), "done", true, 1.0)
        .await
        .unwrap();
    let set = |cleared_at: Option<&str>| crate::session_model::SessionModelSetting {
        agent: Some("claude".to_string()),
        cleared_at: cleared_at.map(str::to_owned),
        ..Default::default()
    };
    crate::session_model::set(tool.state.as_ref(), chat, &set(None))
        .await
        .unwrap();
    assert_eq!(
        tool.conversation_session_run(chat, "claude").await.unwrap(),
        Some(cli_run_id("before1"))
    );
    // Cleared after it started (a clear in the far future stands for
    // "after every run so far").
    crate::session_model::set(tool.state.as_ref(), chat, &set(Some("2999-01-01 00:00:00")))
        .await
        .unwrap();
    assert_eq!(
        tool.conversation_session_run(chat, "claude").await.unwrap(),
        None
    );
    // Nor does a run of it still working take the next message.
    kept("working2").await;
    runs.begin(&cli_run_id("working2"), chat, "a message", None);
    assert_eq!(tool.conversation_working_run(chat, "claude").await, None);
    // Cleared before: it goes on.
    crate::session_model::set(tool.state.as_ref(), chat, &set(Some("2000-01-01 00:00:00")))
        .await
        .unwrap();
    assert_eq!(
        tool.conversation_working_run(chat, "claude").await,
        Some(cli_run_id("working2"))
    );
}

/// What a run's end settles about sessions: a run asked to go on in an
/// earlier session that failed with no session reported (its agent could
/// not load it) sets that session aside, so the next message starts a new
/// one instead of failing the same way; not when it failed to sign in. A
/// run that started its session takes the switch handover off the record.
#[tokio::test]
async fn a_session_its_agent_cannot_load_is_set_aside() {
    let (tool, _runs, _watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-unloadable";
    let state = tool.state.clone();
    let run = |task: &'static str, thread: Option<&'static str>, session: Option<&'static str>| {
        let state = state.clone();
        async move {
            let id = state
                .log_cli_agent_start(Some(task), chat, "claude", "a message", None)
                .await
                .unwrap();
            state
                .note_cli_agent_run(id, &cli_run_id(task), None)
                .await
                .unwrap();
            if let Some(thread) = thread {
                state.set_cli_agent_thread(id, thread).await.unwrap();
            }
            if let Some(session) = session {
                state.set_cli_agent_session(id, session).await.unwrap();
                state.set_cli_agent_keeps_session(id, true).await.unwrap();
            }
            state
                .log_cli_agent_complete(id, Some(1), "done", session.is_some(), 1.0)
                .await
                .unwrap();
        }
    };
    let earlier = cli_run_id("earlier1");
    run("earlier1", None, Some("session-earlier")).await;
    let kept = |run: String| {
        let state = state.clone();
        async move {
            state
                .cli_agent_run(&run)
                .await
                .unwrap()
                .unwrap()
                .kept_session()
                .is_some()
        }
    };
    // It failed to sign in: the session may still load next time.
    run("signin2", Some("cli-agent-earlier1"), None).await;
    super::super::continuity::settle_run_session(
        state.as_ref(),
        &direct_claude_call(chat, "signin2", "a message"),
        true,
    )
    .await;
    assert!(kept(earlier.clone()).await);
    // It could not load the session.
    run("resume3", Some("cli-agent-earlier1"), None).await;
    super::super::continuity::settle_run_session(
        state.as_ref(),
        &direct_claude_call(chat, "resume3", "a message"),
        false,
    )
    .await;
    assert!(!kept(earlier).await, "set aside");

    // A run that started its session takes the handover off.
    crate::session_model::set(
        state.as_ref(),
        chat,
        &crate::session_model::SessionModelSetting {
            agent: Some("claude".to_string()),
            took_over_from: Some("codex".to_string()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    run("fresh4", None, Some("session-fresh")).await;
    super::super::continuity::settle_run_session(
        state.as_ref(),
        &direct_claude_call(chat, "fresh4", "a message"),
        false,
    )
    .await;
    assert_eq!(
        crate::session_model::get(state.as_ref(), chat)
            .await
            .took_over_from,
        None
    );
}

/// A session goes on only in the folder it ran in, for every agent: a
/// model's follow-up to a run (an ordinary chat, not the conversation's own
/// agent) that names another folder is refused with why, not resumed there.
#[tokio::test]
async fn a_follow_up_in_another_folder_is_refused_with_why() {
    let (tool, _runs, _watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-other-folder";
    let ran_in = tempfile::TempDir::new().unwrap();
    let elsewhere = tempfile::TempDir::new().unwrap();
    let ran_in_path = ran_in.path().to_string_lossy().to_string();
    let id = tool
        .state
        .log_cli_agent_start(
            Some("first1"),
            chat,
            "bash-agent",
            "a task",
            Some(&ran_in_path),
        )
        .await
        .unwrap();
    tool.state
        .note_cli_agent_run(id, &cli_run_id("first1"), None)
        .await
        .unwrap();
    tool.state
        .set_cli_agent_session(id, "session-first")
        .await
        .unwrap();
    tool.state
        .set_cli_agent_keeps_session(id, true)
        .await
        .unwrap();
    tool.state
        .log_cli_agent_complete(id, Some(0), "done", true, 1.0)
        .await
        .unwrap();
    let result = launch(
        &tool,
        chat,
        &json!({
            "action": "run",
            "continue_run": cli_run_id("first1"),
            "prompt": "echo more",
            "working_dir": elsewhere.path().to_string_lossy(),
        })
        .to_string(),
    )
    .await;
    assert!(result.starts_with("Blocked:"), "{result}");
    assert!(
        result.contains("goes on only in the folder it ran in"),
        "{result}"
    );
}

/// A launch of the synthetic `claude` prepared for `text` in `dir`, as a
/// queued run holds it.
fn prepared_claude_run(tool: &CliAgentTool, dir: &str, text: &str) -> PreparedRun {
    let coding_agent = tool.agent_named("claude").unwrap();
    PreparedRun {
        delegation_note: None,
        command: "claude".to_string(),
        args: vec!["-p".to_string()],
        base_launch: aidaemon_coding_agents::Launch {
            args: vec!["-p".to_string()],
            start: 0,
        },
        enforce_native_access: false,
        read_paths: vec![dir.to_string()],
        model: None,
        effort: None,
        can_host: false,
        mode: aidaemon_coding_agents::PermissionMode::FullAccess,
        held_from_full_access: false,
        coding_agent,
        nested: None,
        detached_judge: None,
        spawn_family: None,
        timeout: Duration::from_secs(10),
        max_output: 10_000,
        workspace_mode: CliWorkspaceMode::ReadWrite,
        working_dir: Some(dir.to_string()),
        claim_dir: Some(dir.to_string()),
        write_scope: WriteScope::Paths(vec![dir.to_string()]),
        write_paths: vec![dir.to_string()],
        prompt_placement: aidaemon_coding_agents::PromptPlacement::LastArgument,
        env: Vec::new(),
        env_remove: Vec::new(),
        signed: aidaemon_coding_agents::SignedIn::default(),
        host: None,
        keep_alive: None,
        mcp_guard: None,
        keeps_session: true,
        continues: None,
        mcp_servers: Vec::new(),
        prompt: text.to_string(),
        task: text.to_string(),
        final_prompt: text.to_string(),
        prior_context: None,
        claim: None,
        folder_wait: None,
        thread_wait: None,
    }
}

/// The owner's message `text` to conversation `chat`'s own agent, the
/// synthetic `claude`, as run `task_id`.
fn direct_claude_call(chat: &str, task_id: &str, text: &str) -> RunCall {
    RunCall {
        task_id: task_id.to_string(),
        tool_name: "claude".to_string(),
        session_id: chat.to_string(),
        goal_id: None,
        delegated_task_id: None,
        label: text.to_string(),
        short_summary: text.to_string(),
        async_mode: true,
        status_tx: None,
        grant_session: chat.to_string(),
        new_folders: Vec::new(),
        began: chrono::Utc::now(),
        owner_follow_up: false,
        direct_agent: true,
        own_agent: true,
        fresh_session: false,
        is_peer_run: false,
        continues_session: false,
        peer_binding: None,
        device_cap: None,
        origin: None,
    }
}

/// The owner switched agents while the earlier one still worked: the new
/// agent's run waits for the folder, and as it starts it is told again how
/// the earlier agent's run ended and what it reported, not that it "was
/// still working"; the record of the switch goes only once the run starts.
#[tokio::test]
async fn a_run_that_waited_behind_the_agent_it_takes_over_from_is_told_how_it_ended() {
    let (tool, runs, _watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-switch-mid-run";
    let dir = tempfile::TempDir::new().unwrap();
    let dir_path = dir.path().to_string_lossy().to_string();
    {
        let mut tools = tool.tools.write().unwrap();
        tools.insert(
            "claude".to_string(),
            CliToolEntry {
                command: "claude".to_string(),
                args: vec!["-p".to_string()],
                description: "Synthetic Claude".to_string(),
                timeout: Duration::from_secs(10),
                max_output_chars: 10_000,
                is_dynamic: false,
            },
        );
    }
    // The earlier agent's run, still working when the owner switched.
    let earlier_run = cli_run_id("before789");
    let inv_id = tool
        .state
        .log_cli_agent_start(
            Some("before789"),
            chat,
            "bash-agent",
            "PLOVER-6 fix it",
            None,
        )
        .await
        .unwrap();
    tool.state
        .note_cli_agent_run(inv_id, &earlier_run, None)
        .await
        .unwrap();
    runs.begin(&earlier_run, chat, "PLOVER-6 fix it", None);
    crate::session_model::set(
        tool.state.as_ref(),
        chat,
        &crate::session_model::SessionModelSetting {
            agent: Some("claude".to_string()),
            took_over_from: Some("bash-agent".to_string()),
            ..Default::default()
        },
    )
    .await
    .unwrap();

    // Prepared while the earlier run worked.
    let stale = tool
        .prepend_direct_conversation_context(chat, "claude", "carry on")
        .await;
    assert!(
        stale.contains("was still working when the owner switched"),
        "{stale}"
    );
    let mut prep = prepared_claude_run(&tool, &dir_path, "carry on");
    prep.prior_context = stale.strip_suffix("carry on").map(str::to_string);
    prep.final_prompt = format!("{stale}\n\nsynthetic rules");
    prep.prompt = stale.clone();
    let call = direct_claude_call(chat, "after012", "carry on");
    // Building the note did not use the record up.
    let record = || async {
        crate::session_model::get(tool.state.as_ref(), chat)
            .await
            .took_over_from
    };
    assert_eq!(record().await.as_deref(), Some("bash-agent"));

    // The earlier run ends while this one waits.
    tool.state
        .log_cli_agent_complete(inv_id, Some(0), "REPORT-PLOVER all fixed", true, 1.0)
        .await
        .unwrap();
    runs.finish(
        &earlier_run,
        crate::run_state::RunEnd::Succeeded,
        crate::run_state::RunMeasure {
            ended_at: chrono::Utc::now(),
            work_began: None,
            waited: Duration::ZERO,
        },
        Default::default(),
        crate::run_state::RunReport {
            text: "REPORT-PLOVER all fixed".to_string(),
            untrusted: true,
        },
    );
    tool.refresh_conversation_brief(&call, &mut prep).await;
    for prompt in [&prep.final_prompt, &prep.prompt] {
        assert!(!prompt.contains("was still working"), "{prompt}");
        assert!(
            prompt.contains(&format!("(run {earlier_run}) finished.")),
            "{prompt}"
        );
        assert!(
            prompt.contains("- It ended with this report:\nREPORT-PLOVER all fixed"),
            "{prompt}"
        );
        assert_eq!(
            prompt.matches("[New lead; before you:").count(),
            1,
            "{prompt}"
        );
    }
    assert!(prep.final_prompt.ends_with("carry on\n\nsynthetic rules"));
    assert!(prep.prompt.ends_with("## Current request\ncarry on"));

    // A team member's run starting leaves the record; the conversation's
    // own agent's run starting clears it.
    super::super::prompt::clear_handover(tool.state.as_ref(), chat, "bash-agent").await;
    assert_eq!(record().await.as_deref(), Some("bash-agent"));
    super::super::prompt::clear_handover(tool.state.as_ref(), chat, "claude").await;
    assert_eq!(record().await, None);
}

/// Addressing a live running session whose host accepts mid-run notes delivers
/// the note directly to that host and records `last_note_at` on the run state.
#[tokio::test]
async fn continue_run_steers_live_host_that_accepts_mid_run_notes() {
    use std::sync::Mutex as StdMutex;

    struct SteerableHost {
        notes: Arc<StdMutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl aidaemon_coding_agents::AgentHost for SteerableHost {
        async fn on_line(&self, line: &str) -> Vec<String> {
            vec![line.to_string()]
        }
        fn answers(&self) -> aidaemon_coding_agents::HostAnswers {
            Default::default()
        }
        fn accepts_mid_run(&self) -> bool {
            true
        }
        async fn send_note(&self, note: &str) -> Result<(), String> {
            self.notes.lock().unwrap().push(note.to_string());
            Ok(())
        }
        async fn close(&self) {}
    }

    let (tool, _runs, _watcher, _db) = one_slot_tool().await;
    let chat = "app:synthetic-steer";
    let task_id = "steer123";
    let run_id = cli_run_id(task_id);
    let notes = Arc::new(StdMutex::new(Vec::new()));
    let host: Arc<dyn aidaemon_coding_agents::AgentHost> = Arc::new(SteerableHost {
        notes: notes.clone(),
    });

    let handles = tool.run_handles();
    handles.runs.begin(&run_id, chat, "Synthetic Codex", None);
    handles.runs.set_agent(&run_id, "Codex", None);
    handles.runs.set_accepts_mid_run(&run_id, true);

    let shared = RunShared::default();
    shared.process.start(
        aidaemon_tools::backend::ProcessHandle::new(1, None, None),
        Some(host),
    );
    let call = RunCall {
        task_id: task_id.to_string(),
        tool_name: "bash-agent".to_string(),
        session_id: chat.to_string(),
        goal_id: None,
        delegated_task_id: None,
        label: "Synthetic Codex".to_string(),
        short_summary: "Synthetic Codex".to_string(),
        async_mode: true,
        status_tx: None,
        grant_session: chat.to_string(),
        new_folders: Vec::new(),
        began: chrono::Utc::now(),
        owner_follow_up: false,
        direct_agent: false,
        own_agent: false,
        fresh_session: false,
        is_peer_run: false,
        continues_session: false,
        peer_binding: None,
        device_cap: None,
        origin: None,
    };
    tool.running.lock().await.insert(
        task_id.to_string(),
        tracked(
            &call,
            &shared,
            Instant::now(),
            None,
            WriteScope::ReadOnly,
            10_000,
        ),
    );

    let before = chrono::Utc::now();
    let call_id = "follow-up-synthetic-steer";
    crate::helper_run::mark_owner_follow_up(call_id);
    let facts = ToolCallContext {
        session_id: chat.to_string(),
        tool_call_id: Some(call_id.to_string()),
        ..Default::default()
    };
    let output = tool
        .call_with_status_under_contract(
            &json!({
                "action": "run",
                "continue_run": run_id,
                "prompt": "also check the synthetic edge case",
                "async_mode": true,
            })
            .to_string(),
            None,
            false,
            false,
            &facts,
        )
        .await
        .expect("mid-run note should succeed");

    assert!(output.contains("Added your note"), "{output}");
    assert_eq!(
        *notes.lock().unwrap(),
        vec!["also check the synthetic edge case".to_string()]
    );
    let state_after = handles.runs.get(&run_id).expect("run still tracked");
    assert!(
        state_after.last_note_at.is_some_and(|at| at >= before),
        "last_note_at should be stamped on the steered run"
    );
}

/// A coding-agent conversation whose folder another conversation's run is
/// changing gets its own git worktree instead of waiting; its next run goes
/// on in that worktree even once the folder is free; once its branch is
/// merged into the checkout, it works in the checkout again.
#[tokio::test]
async fn a_conversation_works_in_its_own_worktree_while_another_holds_the_folder() {
    let (tool, _runs, _watcher, _db) = one_slot_tool().await;
    let repo = tempfile::tempdir().unwrap();
    let root = dunce::canonicalize(repo.path())
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let git = |dir: &str, args: &[&str]| {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Alice Rivera")
            .env("GIT_AUTHOR_EMAIL", "alice@example.com")
            .env("GIT_COMMITTER_NAME", "Alice Rivera")
            .env("GIT_COMMITTER_EMAIL", "alice@example.com")
            .output()
            .unwrap();
        assert!(output.status.success(), "git {args:?}: {output:?}");
        String::from_utf8_lossy(&output.stdout).trim().to_string()
    };
    git(&root, &["init"]);
    std::fs::write(repo.path().join("README.md"), "synthetic repo\n").unwrap();
    git(&root, &["add", "README.md"]);
    git(&root, &["commit", "-m", "initial"]);
    let unique = &uuid::Uuid::new_v4().simple().to_string()[..12];
    let second = format!("app:synthetic{unique}");

    // Nobody holds the folder and the conversation has no worktree: its run
    // works in the folder itself.
    let place = tool.conversation_place(&second, &root, true).await.unwrap();
    assert_eq!(
        (place.dir.as_str(), place.worktree.as_ref()),
        (root.as_str(), None)
    );

    // Another conversation's run holds it.
    let holder_call = RunCall {
        task_id: "holder".to_string(),
        tool_name: "bash-agent".to_string(),
        session_id: "app:synthetic-holder".to_string(),
        goal_id: None,
        delegated_task_id: None,
        label: "holder".to_string(),
        short_summary: "holder".to_string(),
        async_mode: true,
        status_tx: None,
        grant_session: "app:synthetic-holder".to_string(),
        new_folders: Vec::new(),
        began: chrono::Utc::now(),
        owner_follow_up: false,
        direct_agent: true,
        own_agent: true,
        fresh_session: false,
        is_peer_run: false,
        continues_session: false,
        peer_binding: None,
        device_cap: None,
        origin: None,
    };
    let holder_shared = RunShared::default();
    tool.running.lock().await.insert(
        "holder".to_string(),
        tracked(
            &holder_call,
            &holder_shared,
            Instant::now(),
            Some(root.clone()),
            WriteScope::Whole,
            4096,
        ),
    );
    lock_claims(&tool.working_dir_claims)
        .entry(root.clone())
        .or_default()
        .push(WorkingDirClaim {
            task_id: "holder".to_string(),
            tool_name: "bash-agent".to_string(),
            prompt_summary: "holder".to_string(),
            writes: WriteScope::Whole,
            state: ClaimState::Active,
        });
    // Its own run in the folder is not "another conversation".
    let own = tool
        .conversation_place("app:synthetic-holder", &root, true)
        .await
        .unwrap();
    assert_eq!(own.worktree, None);
    // AIDaemon's own turn is not moved off a folder another conversation
    // holds: it did not choose a worktree.
    use crate::host::ConversationWorkspaces;
    assert_eq!(tool.place(&second, &root).await, None);
    let place = tool.conversation_place(&second, &root, true).await.unwrap();
    let worktree = place
        .worktree
        .clone()
        .expect("a worktree while another conversation holds the folder");
    // It did not choose one: its agent is told why it is there.
    assert!(worktree.moved_off_busy_folder);
    assert!(worktree.note().contains("`list_conversations`"));
    // Later runs reopen it as the conversation's own.
    let worktree = super::super::conversation_worktree::ConversationWorktree {
        moved_off_busy_folder: false,
        ..worktree
    };
    assert_eq!(place.dir, worktree.path);
    assert_eq!(
        place.rebase(&format!("{root}/src")),
        format!("{}/src", worktree.path)
    );
    assert!(
        std::path::Path::new(&worktree.path)
            .join("README.md")
            .is_file()
    );
    assert_eq!(worktree.git_root, root);
    assert!(
        worktree.branch.starts_with("aidaemon/peer-conv-"),
        "{}",
        worktree.branch
    );

    // The folder frees; the conversation's next run stays on its branch,
    // whether it would start in the checkout or in the worktree.
    tool.running.lock().await.remove("holder");
    lock_claims(&tool.working_dir_claims).clear();
    std::fs::write(
        std::path::Path::new(&worktree.path).join("NOTES.md"),
        "made in the worktree\n",
    )
    .unwrap();
    git(&worktree.path, &["add", "NOTES.md"]);
    git(&worktree.path, &["commit", "-m", "notes"]);
    for from in [&root, &worktree.path] {
        let again = tool.conversation_place(&second, from, true).await.unwrap();
        assert_eq!(again.worktree.as_ref(), Some(&worktree), "from {from}");
        assert_eq!(again.dir, worktree.path);
    }

    // Merged into the checkout: a follow-up that would go on in the
    // worktree works in the checkout again, and the branch is gone.
    git(&root, &["merge", "--ff-only", &worktree.branch]);
    let back = tool
        .conversation_place(&second, &worktree.path, true)
        .await
        .unwrap();
    assert_eq!(
        (back.dir.as_str(), back.worktree.as_ref()),
        (root.as_str(), None)
    );
    assert_eq!(back.rebase(&worktree.path), root);
    assert!(!std::path::Path::new(&worktree.path).exists());
    assert_eq!(git(&root, &["branch", "--list", &worktree.branch]), "");
}

/// A conversation's branch squash-merged into the checkout counts as merged
/// (its worktree and branch go); a branch it never committed to does not
/// (the conversation keeps its worktree, and its agent's session there).
#[tokio::test]
async fn a_squash_merged_branch_is_merged_and_an_unused_one_is_kept() {
    let (tool, _runs, _watcher, _db) = one_slot_tool().await;
    let repo = tempfile::tempdir().unwrap();
    let root = dunce::canonicalize(repo.path())
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let git = |dir: &str, args: &[&str]| {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Alice Rivera")
            .env("GIT_AUTHOR_EMAIL", "alice@example.com")
            .env("GIT_COMMITTER_NAME", "Alice Rivera")
            .env("GIT_COMMITTER_EMAIL", "alice@example.com")
            .output()
            .unwrap();
        assert!(output.status.success(), "git {args:?}: {output:?}");
        String::from_utf8_lossy(&output.stdout).trim().to_string()
    };
    git(&root, &["init"]);
    std::fs::write(repo.path().join("README.md"), "synthetic repo\n").unwrap();
    git(&root, &["add", "README.md"]);
    git(&root, &["commit", "-m", "initial"]);
    let make = |name: &str| {
        let unique = &uuid::Uuid::new_v4().simple().to_string()[..12];
        format!("app:synthetic{name}{unique}")
    };
    // Each conversation is made to work in its own worktree while another
    // conversation's run holds the folder.
    let holder_call = RunCall {
        task_id: "holder".to_string(),
        tool_name: "bash-agent".to_string(),
        session_id: "app:synthetic-holder".to_string(),
        goal_id: None,
        delegated_task_id: None,
        label: "holder".to_string(),
        short_summary: "holder".to_string(),
        async_mode: true,
        status_tx: None,
        grant_session: "app:synthetic-holder".to_string(),
        new_folders: Vec::new(),
        began: chrono::Utc::now(),
        owner_follow_up: false,
        direct_agent: true,
        own_agent: true,
        fresh_session: false,
        is_peer_run: false,
        continues_session: false,
        peer_binding: None,
        device_cap: None,
        origin: None,
    };
    let holder_shared = RunShared::default();
    tool.running.lock().await.insert(
        "holder".to_string(),
        tracked(
            &holder_call,
            &holder_shared,
            Instant::now(),
            Some(root.clone()),
            WriteScope::Whole,
            4096,
        ),
    );
    lock_claims(&tool.working_dir_claims)
        .entry(root.clone())
        .or_default()
        .push(WorkingDirClaim {
            task_id: "holder".to_string(),
            tool_name: "bash-agent".to_string(),
            prompt_summary: "holder".to_string(),
            writes: WriteScope::Whole,
            state: ClaimState::Active,
        });
    let squashed = make("squash");
    let unused = make("unused");
    let squashed_tree = tool
        .conversation_place(&squashed, &root, true)
        .await
        .unwrap()
        .worktree
        .unwrap();
    let unused_tree = tool
        .conversation_place(&unused, &root, true)
        .await
        .unwrap()
        .worktree
        .unwrap();
    tool.running.lock().await.remove("holder");
    lock_claims(&tool.working_dir_claims).clear();

    // Two commits on the branch, squashed into one on the checkout.
    for (file, text) in [("a.md", "a\n"), ("b.md", "b\n")] {
        std::fs::write(std::path::Path::new(&squashed_tree.path).join(file), text).unwrap();
        git(&squashed_tree.path, &["add", file]);
        git(&squashed_tree.path, &["commit", "-m", file]);
    }
    git(&root, &["merge", "--squash", &squashed_tree.branch]);
    git(&root, &["commit", "-m", "squashed"]);

    let back = tool
        .conversation_place(&squashed, &root, true)
        .await
        .unwrap();
    assert_eq!(
        (back.dir.as_str(), back.worktree.as_ref()),
        (root.as_str(), None)
    );
    assert!(!std::path::Path::new(&squashed_tree.path).exists());

    // The unused branch is an ancestor of the moved checkout, but it was
    // never worked on: the conversation keeps its worktree.
    // Reopened as its own, not moved off a busy folder this time.
    let kept = tool.conversation_place(&unused, &root, true).await.unwrap();
    assert_eq!(
        kept.worktree
            .as_ref()
            .map(|w| (w.path.as_str(), w.branch.as_str())),
        Some((unused_tree.path.as_str(), unused_tree.branch.as_str()))
    );
    git(&root, &["worktree", "remove", "--force", &unused_tree.path]);
}

/// With `conversation_worktrees` on, a conversation works in its own
/// worktree even when nobody else holds the folder, and the ignored files
/// `.worktreeinclude` names (an `.env`) are copied in; others are not.
#[tokio::test]
async fn every_conversation_gets_a_worktree_with_its_included_files() {
    let (mut tool, _runs, _watcher, _db) = one_slot_tool().await;
    tool.conversation_worktrees = true;
    let repo = tempfile::tempdir().unwrap();
    let root = dunce::canonicalize(repo.path())
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let git = |dir: &str, args: &[&str]| {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Alice Rivera")
            .env("GIT_AUTHOR_EMAIL", "alice@example.com")
            .env("GIT_COMMITTER_NAME", "Alice Rivera")
            .env("GIT_COMMITTER_EMAIL", "alice@example.com")
            .output()
            .unwrap();
        assert!(output.status.success(), "git {args:?}: {output:?}");
    };
    git(&root, &["init"]);
    std::fs::write(repo.path().join(".gitignore"), ".env\nbuild/\n").unwrap();
    std::fs::write(repo.path().join(".worktreeinclude"), ".env\n").unwrap();
    git(&root, &["add", ".gitignore", ".worktreeinclude"]);
    git(&root, &["commit", "-m", "initial"]);
    std::fs::write(repo.path().join(".env"), "API_URL=http://localhost\n").unwrap();
    std::fs::create_dir_all(repo.path().join("build")).unwrap();
    std::fs::write(repo.path().join("build/out.bin"), "x").unwrap();

    let unique = &uuid::Uuid::new_v4().simple().to_string()[..12];
    let session = format!("app:synthetic{unique}");
    let place = tool
        .conversation_place(&session, &root, true)
        .await
        .unwrap();
    let worktree = place
        .worktree
        .expect("its own worktree with the setting on");
    let path = std::path::Path::new(&worktree.path);
    assert_eq!(
        std::fs::read_to_string(path.join(".env")).unwrap(),
        "API_URL=http://localhost\n"
    );
    assert!(
        !path.join("build/out.bin").exists(),
        "only what .worktreeinclude names"
    );
    git(&root, &["worktree", "remove", "--force", &worktree.path]);
}

/// A conversation whose branch was checked out into the checkout (Check
/// out locally) works there on its branch: no new worktree, and the
/// checkout is never taken for a worktree to remove.
#[tokio::test]
async fn a_branch_checked_out_into_the_checkout_keeps_the_conversation_there() {
    let (mut tool, _runs, _watcher, _db) = one_slot_tool().await;
    tool.conversation_worktrees = true;
    let repo = tempfile::tempdir().unwrap();
    let root = dunce::canonicalize(repo.path())
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let git = |dir: &str, args: &[&str]| {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Alice Rivera")
            .env("GIT_AUTHOR_EMAIL", "alice@example.com")
            .env("GIT_COMMITTER_NAME", "Alice Rivera")
            .env("GIT_COMMITTER_EMAIL", "alice@example.com")
            .output()
            .unwrap();
        assert!(output.status.success(), "git {args:?}: {output:?}");
        String::from_utf8_lossy(&output.stdout).trim().to_string()
    };
    git(&root, &["init", "-b", "main"]);
    std::fs::write(repo.path().join("README.md"), "synthetic repo\n").unwrap();
    git(&root, &["add", "README.md"]);
    git(&root, &["commit", "-m", "initial"]);
    let unique = &uuid::Uuid::new_v4().simple().to_string()[..12];
    let session = format!("app:synthetic{unique}");
    let worktree = tool
        .conversation_place(&session, &root, true)
        .await
        .unwrap()
        .worktree
        .unwrap();
    std::fs::write(std::path::Path::new(&worktree.path).join("b.md"), "b\n").unwrap();
    git(&worktree.path, &["add", "b.md"]);
    git(&worktree.path, &["commit", "-m", "b"]);
    // Check out locally: the worktree goes, the checkout takes the branch.
    git(&root, &["worktree", "remove", &worktree.path]);
    git(&root, &["switch", &worktree.branch]);

    let place = tool
        .conversation_place(&session, &root, true)
        .await
        .unwrap();
    assert_eq!(
        (place.dir.as_str(), place.worktree.as_ref()),
        (root.as_str(), None)
    );
    assert!(std::path::Path::new(&root).join("b.md").is_file());
    assert_eq!(git(&root, &["branch", "--show-current"]), worktree.branch);
}

/// With the daemon's default off, a conversation works in its own worktree
/// when it chose to at its start, and in the folder when it did not.
#[tokio::test]
async fn a_conversation_works_where_it_chose_at_its_start() {
    let (tool, _runs, _watcher, _db) = one_slot_tool().await;
    assert!(!tool.conversation_worktrees);
    let repo = tempfile::tempdir().unwrap();
    let root = dunce::canonicalize(repo.path())
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let git = |args: &[&str]| {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Alice Rivera")
            .env("GIT_AUTHOR_EMAIL", "alice@example.com")
            .env("GIT_COMMITTER_NAME", "Alice Rivera")
            .env("GIT_COMMITTER_EMAIL", "alice@example.com")
            .output()
            .unwrap();
        assert!(output.status.success(), "git {args:?}: {output:?}");
    };
    git(&["init"]);
    std::fs::write(repo.path().join("README.md"), "synthetic repo\n").unwrap();
    git(&["add", "README.md"]);
    git(&["commit", "-m", "initial"]);
    let unique = &uuid::Uuid::new_v4().simple().to_string()[..12];
    let (chose, folder) = (
        format!("app:synthetic{unique}a"),
        format!("app:synthetic{unique}b"),
    );
    let mut setting = crate::session_model::get(tool.state.as_ref(), &chose).await;
    setting.worktree = Some(true);
    crate::session_model::set(tool.state.as_ref(), &chose, &setting)
        .await
        .unwrap();

    let own = tool.conversation_place(&chose, &root, true).await.unwrap();
    let worktree = own.worktree.expect("it chose its own worktree");
    let here = tool.conversation_place(&folder, &root, true).await.unwrap();
    assert_eq!(
        (here.dir.as_str(), here.worktree.as_ref()),
        (root.as_str(), None)
    );
    // AIDaemon's own turns work in the same worktree, and are told its
    // branch; the conversation that kept the folder works in the folder.
    use crate::host::ConversationWorkspaces;
    let aidaemon = tool.place(&chose, &root).await.expect("its worktree");
    assert_eq!(aidaemon.dir, worktree.path);
    assert!(aidaemon.note.contains(&format!("`{}`", worktree.branch)));
    assert!(!aidaemon.note.contains("list_conversations"));
    assert_eq!(tool.place(&folder, &root).await, None);
    git(&["worktree", "remove", "--force", &worktree.path]);
}

/// A conversation's worktree beyond the kept number is released (its work
/// committed to its branch, the folder removed, the branch kept), and the
/// conversation's next run checks it out again at the same path.
#[tokio::test]
async fn a_worktree_beyond_the_kept_number_is_released_and_comes_back() {
    let (mut tool, _runs, _watcher, _db) = one_slot_tool().await;
    tool.conversation_worktrees = true;
    let repo = tempfile::tempdir().unwrap();
    let root = dunce::canonicalize(repo.path())
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let git = |dir: &str, args: &[&str]| {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Alice Rivera")
            .env("GIT_AUTHOR_EMAIL", "alice@example.com")
            .env("GIT_COMMITTER_NAME", "Alice Rivera")
            .env("GIT_COMMITTER_EMAIL", "alice@example.com")
            .output()
            .unwrap();
        assert!(output.status.success(), "git {args:?}: {output:?}");
        String::from_utf8_lossy(&output.stdout).trim().to_string()
    };
    git(&root, &["init", "-b", "main"]);
    std::fs::write(repo.path().join("README.md"), "synthetic repo\n").unwrap();
    git(&root, &["add", "README.md"]);
    git(&root, &["commit", "-m", "initial"]);
    let unique = &uuid::Uuid::new_v4().simple().to_string()[..12];
    let session = format!("app:synthetic{unique}");
    let worktree = tool
        .conversation_place(&session, &root, true)
        .await
        .unwrap()
        .worktree
        .unwrap();
    std::fs::write(
        std::path::Path::new(&worktree.path).join("left.md"),
        "left\n",
    )
    .unwrap();

    // Within the kept number: kept.
    // Only this test's worktree: never the owner's own.
    let mine = std::path::Path::new(&worktree.path).to_path_buf();
    tool.release_conversation_worktrees_beyond(usize::MAX, Some(&mine))
        .await;
    assert!(std::path::Path::new(&worktree.path).exists());
    // Beyond it: released, its left-over work on the kept branch.
    tool.release_conversation_worktrees_beyond(0, Some(&mine))
        .await;
    assert!(!std::path::Path::new(&worktree.path).exists());
    assert!(git(&root, &["ls-tree", "--name-only", &worktree.branch]).contains("left.md"));

    let back = tool
        .conversation_place(&session, &root, true)
        .await
        .unwrap();
    let back = back.worktree.expect("checked out again");
    assert_eq!(
        (back.path.as_str(), back.branch.as_str()),
        (worktree.path.as_str(), worktree.branch.as_str())
    );
    git(&root, &["worktree", "remove", "--force", &back.path]);
}

/// The owner's setup command for a project runs in each new conversation
/// worktree, given its paths and port; a failing one is told to the agent.
/// An untracked AGENTS.override.md comes along. (Commands run in the
/// platform shell: POSIX sh, or PowerShell on Windows.)
#[tokio::test]
async fn a_projects_setup_command_runs_in_its_new_worktrees() {
    let (mut tool, _runs, _watcher, _db) = one_slot_tool().await;
    tool.conversation_worktrees = true;
    let repo = tempfile::tempdir().unwrap();
    let root = dunce::canonicalize(repo.path())
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let git = |dir: &str, args: &[&str]| {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Alice Rivera")
            .env("GIT_AUTHOR_EMAIL", "alice@example.com")
            .env("GIT_COMMITTER_NAME", "Alice Rivera")
            .env("GIT_COMMITTER_EMAIL", "alice@example.com")
            .output()
            .unwrap();
        assert!(output.status.success(), "git {args:?}: {output:?}");
    };
    git(&root, &["init", "-b", "main"]);
    std::fs::write(repo.path().join("README.md"), "synthetic repo\n").unwrap();
    std::fs::write(repo.path().join(".gitignore"), "AGENTS.override.md\n").unwrap();
    git(&root, &["add", "README.md", ".gitignore"]);
    git(&root, &["commit", "-m", "initial"]);
    std::fs::write(repo.path().join("AGENTS.override.md"), "local rules\n").unwrap();
    tool.worktree_setup.insert(
        root.clone(),
        if cfg!(windows) {
            "\"$env:AIDAEMON_ROOT_PATH $env:AIDAEMON_PORT\" | Out-File -Encoding ascii setup-ran.txt"
        } else {
            "echo \"$AIDAEMON_ROOT_PATH $AIDAEMON_PORT\" > setup-ran.txt"
        }
        .to_string(),
    );
    let unique = &uuid::Uuid::new_v4().simple().to_string()[..12];
    let worktree = tool
        .conversation_place(&format!("app:synthetic{unique}a"), &root, true)
        .await
        .unwrap()
        .worktree
        .unwrap();
    let ran = std::fs::read_to_string(std::path::Path::new(&worktree.path).join("setup-ran.txt"))
        .unwrap();
    assert_eq!(ran.trim(), format!("{root} {}", worktree.port));
    assert_eq!(worktree.setup_failed, None);
    assert!(
        std::path::Path::new(&worktree.path)
            .join("AGENTS.override.md")
            .is_file()
    );

    // A failing one: the agent is told what failed.
    let failing = if cfg!(windows) {
        "[Console]::Error.WriteLine('missing-tool'); exit 3"
    } else {
        "echo missing-tool >&2; exit 3"
    };
    tool.worktree_setup
        .insert(root.clone(), failing.to_string());
    let failed = tool
        .conversation_place(&format!("app:synthetic{unique}b"), &root, true)
        .await
        .unwrap()
        .worktree
        .unwrap();
    let why = failed.setup_failed.clone().expect("the failure is kept");
    assert!(
        why.contains("exited with 3") && why.contains("missing-tool"),
        "{why}"
    );
    assert!(failed.note().contains("missing-tool"));
    for path in [&worktree.path, &failed.path] {
        git(&root, &["worktree", "remove", "--force", path]);
    }
}

/// A lead waiting for another conversation's answer lends its folder claim
/// to that conversation: a run of it waiting for the folder starts, while a
/// third conversation's run still waits, and the loan ends with the wait.
#[tokio::test]
async fn a_lead_waiting_for_another_conversations_answer_lends_it_the_folder() {
    use super::super::claims::{FolderTurn, FolderWait, try_take_folder};
    let (tool, _db) = setup_bash_tool().await;
    let call = |task: &str, session: &str| RunCall {
        task_id: task.to_string(),
        tool_name: "bash-agent".to_string(),
        session_id: session.to_string(),
        goal_id: None,
        delegated_task_id: None,
        label: task.to_string(),
        short_summary: task.to_string(),
        async_mode: true,
        status_tx: None,
        grant_session: session.to_string(),
        new_folders: Vec::new(),
        began: chrono::Utc::now(),
        owner_follow_up: false,
        direct_agent: true,
        own_agent: true,
        fresh_session: false,
        is_peer_run: false,
        continues_session: false,
        peer_binding: None,
        device_cap: None,
        origin: None,
    };
    let dir = "/w/synthetic-shared".to_string();
    for (task, session) in [
        ("asker", "app:synthetic-asker"),
        ("asked", "app:synthetic-asked"),
        ("third", "app:synthetic-third"),
    ] {
        tool.running.lock().await.insert(
            task.to_string(),
            tracked(
                &call(task, session),
                &RunShared::default(),
                Instant::now(),
                Some(dir.clone()),
                WriteScope::Whole,
                4096,
            ),
        );
    }
    lock_claims(&tool.working_dir_claims)
        .entry(dir.clone())
        .or_default()
        .push(WorkingDirClaim {
            task_id: "asker".to_string(),
            tool_name: "bash-agent".to_string(),
            prompt_summary: "asker".to_string(),
            writes: WriteScope::Whole,
            state: ClaimState::Active,
        });
    let wait = FolderWait {
        dir: dir.clone(),
        writes: WriteScope::Whole,
        prompt_summary: "wants the folder".to_string(),
        behind: super::super::claims::FolderHolder::here("bash-agent"),
    };
    let take = |task: &'static str| {
        let (running, claims, changed) = (
            tool.running.clone(),
            tool.working_dir_claims.clone(),
            tool.claims_changed.clone(),
        );
        let wait = &wait;
        async move { try_take_folder(&running, &claims, &changed, task, "bash-agent", wait).await }
    };
    assert!(matches!(take("asked").await, FolderTurn::Waits(Some(_))));

    let lent_to = tool
        .running
        .lock()
        .await
        .get("asker")
        .unwrap()
        .lent_to
        .clone();
    *lent_to.lock().unwrap() = Some("app:synthetic-asked".to_string());
    assert!(
        matches!(take("third").await, FolderTurn::Waits(Some(_))),
        "lent only to the conversation it asked"
    );
    let FolderTurn::Taken(guard) = take("asked").await else {
        panic!("the asked conversation's run takes the lent folder");
    };
    // Nor is it moved to a worktree of its own for it (its agent's session
    // is kept for its folder), while a third conversation still would be.
    assert!(
        !tool
            .held_by_another_conversation("app:synthetic-asked", &dir)
            .await
    );
    assert!(
        tool.held_by_another_conversation("app:synthetic-third", &dir)
            .await
    );
    drop(guard);
    *lent_to.lock().unwrap() = None;
    assert!(matches!(take("asked").await, FolderTurn::Waits(Some(_))));
}
