use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aidaemon_core::testing::{ScriptedProvider, call, spec, text, tool_calls};
use aidaemon_core::{
    Agent, CancellationToken, Event, Hook, HookContext, InterruptKind, Interruption, Pending,
    ReceiptStatus, Resolution, RunId, RunState, RunStatus, RunStore, Tool, ToolAnnotations,
    ToolCall, ToolContext, ToolDecision, ToolInfo, ToolOutput, ToolResult, ToolSpec,
};
use aidaemon_store_sqlite::{Error, SqliteStore, latest_version};
use async_trait::async_trait;
use serde_json::{Value, json};

fn db_path(dir: &tempfile::TempDir) -> std::path::PathBuf {
    dir.path().join("runs.db")
}

struct Echo;
#[async_trait]
impl Tool for Echo {
    fn spec(&self) -> ToolSpec {
        spec("echo", "echo text", &["text"])
    }
    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::READ_ONLY
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> ToolResult {
        Ok(ToolOutput::text(args["text"].as_str().unwrap_or_default())
            .with_details(json!({"n": 1})))
    }
}

/// Interrupts every call to `deploy`.
struct AskBeforeDeploy;
#[async_trait]
impl Hook for AskBeforeDeploy {
    async fn before_tool(
        &self,
        _: &HookContext<'_>,
        call: &ToolCall,
        _: &ToolInfo,
    ) -> ToolDecision {
        if call.name == "deploy" {
            ToolDecision::Interrupt {
                reason: "needs approval".into(),
                kind: aidaemon_core::InterruptKind::default(),
            }
        } else {
            ToolDecision::Allow
        }
    }
}

fn deploy_tool() -> impl Tool {
    aidaemon_core::FnTool::new(
        spec("deploy", "deploy the app", &[]),
        ToolAnnotations::DESTRUCTIVE,
        |_args: Value| async { Ok(ToolOutput::text("deployed")) },
    )
}

// ---------- migrations ----------

#[tokio::test]
async fn migrations_apply_once_and_reopen_is_idempotent() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    assert_eq!(store.schema_version().await.unwrap(), latest_version());
    let rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM schema_migrations")
        .fetch_one(store.pool())
        .await
        .unwrap();
    assert_eq!(rows, latest_version());
    let mode: String = sqlx::query_scalar("PRAGMA journal_mode")
        .fetch_one(store.pool())
        .await
        .unwrap();
    assert_eq!(mode.to_lowercase(), "wal");
    store.close().await;

    for _ in 0..3 {
        let again = SqliteStore::open(db_path(&dir)).await.unwrap();
        let rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM schema_migrations")
            .fetch_one(again.pool())
            .await
            .unwrap();
        assert_eq!(rows, latest_version(), "no migration re-applied");
        again.close().await;
    }
}

#[tokio::test]
async fn concurrent_opens_migrate_exactly_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = db_path(&dir);
    let opens = (0..6).map(|_| {
        let path = path.clone();
        tokio::spawn(async move { SqliteStore::open(path).await })
    });
    for handle in opens {
        handle.await.unwrap().unwrap();
    }
    let store = SqliteStore::open(&path).await.unwrap();
    assert_eq!(store.schema_version().await.unwrap(), latest_version());
}

#[tokio::test]
async fn newer_schema_version_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    sqlx::query("INSERT INTO schema_migrations (version, applied_at) VALUES (?, 'later')")
        .bind(latest_version() + 1)
        .execute(store.pool())
        .await
        .unwrap();
    store.close().await;

    let err = SqliteStore::open(db_path(&dir)).await.unwrap_err();
    match &err {
        Error::SchemaTooNew { found, supported } => {
            assert_eq!(*found, latest_version() + 1);
            assert_eq!(*supported, latest_version());
        }
        other => panic!("expected SchemaTooNew, got {other:?}"),
    }
    assert!(err.to_string().contains("newer than this build"), "{err}");
}

// ---------- events ----------

#[tokio::test]
async fn events_append_in_order_with_per_run_sequence() {
    let store = SqliteStore::open_in_memory().await.unwrap();
    let (a, b) = (RunId::new(), RunId::new());
    let first = Event::RunStarted {
        session_id: "s1".into(),
    };
    let second = Event::TurnStarted { turn: 1 };
    assert_eq!(store.append(a, &first).await.unwrap(), 1);
    assert_eq!(store.append(b, &first).await.unwrap(), 1);
    assert_eq!(store.append(a, &second).await.unwrap(), 2);

    assert_eq!(store.events(a).await.unwrap(), vec![first.clone(), second]);
    assert_eq!(store.events(b).await.unwrap(), vec![first]);
    let raw = store.raw_events(a).await.unwrap();
    assert_eq!(raw[0].event_type, "run_started");
    assert_eq!(raw[1].event_type, "turn_started");
    assert!(raw[0].created_at.ends_with('Z'));

    let edit = sqlx::query("UPDATE run_events SET event_type = 'x'")
        .execute(store.pool())
        .await;
    assert!(edit.is_err(), "journal is append-only");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_appends_get_unique_gap_free_sequence_numbers() {
    let dir = tempfile::tempdir().unwrap();
    // Two stores (two pools) on one file, as two processes would be.
    let one = SqliteStore::open(db_path(&dir)).await.unwrap();
    let two = SqliteStore::open(db_path(&dir)).await.unwrap();
    let run = RunId::new();
    let mut handles = Vec::new();
    for i in 0..60u32 {
        let store = if i % 2 == 0 { one.clone() } else { two.clone() };
        handles.push(tokio::spawn(async move {
            store
                .append(run, &Event::TurnStarted { turn: i })
                .await
                .unwrap()
        }));
    }
    let mut seqs = Vec::new();
    for h in handles {
        seqs.push(h.await.unwrap());
    }
    seqs.sort_unstable();
    assert_eq!(seqs, (1..=60).collect::<Vec<i64>>());

    let raw = one.raw_events(run).await.unwrap();
    assert_eq!(raw.len(), 60);
    assert!(raw.windows(2).all(|w| w[0].seq + 1 == w[1].seq));
}

// ---------- states ----------

#[tokio::test]
async fn state_round_trips_exactly_and_upserts() {
    let store = Arc::new(SqliteStore::open_in_memory().await.unwrap());
    let agent = Agent::builder("worker")
        .allow_unguarded()
        .model("m")
        .provider(ScriptedProvider::new([
            tool_calls([call("c1", "echo", json!({"text": "hi"}))]),
            text("done"),
        ]))
        .tool(Echo)
        .store(store.clone())
        .build()
        .unwrap();
    let out = agent.run("session-1", "say hi").await.unwrap();
    assert!(out.is_completed());

    let loaded = store.load_state(out.state.run_id).await.unwrap().unwrap();
    assert_eq!(loaded, out.state, "stored state equals the outcome state");
    assert_eq!(loaded.receipts[0].details, json!({"n": 1}));

    // Saving again replaces, never duplicates.
    let mut changed = loaded.clone();
    changed.nudges = 7;
    store.save_state(&changed).await.unwrap();
    assert_eq!(
        store.load_state(changed.run_id).await.unwrap(),
        Some(changed)
    );
    assert_eq!(store.runs_for_session("session-1").await.unwrap().len(), 1);
    assert!(store.load_state(RunId::new()).await.unwrap().is_none());

    // The loop journaled the run through the trait.
    let events = store.events(out.state.run_id).await.unwrap();
    assert!(matches!(events.first(), Some(Event::RunStarted { .. })));
    assert!(matches!(events.last(), Some(Event::Finished { .. })));
}

#[tokio::test]
async fn session_queries_and_interrupted_runs() {
    let store = Arc::new(SqliteStore::open_in_memory().await.unwrap());
    let build = |provider: ScriptedProvider| {
        Agent::builder("ops")
            .allow_unguarded()
            .model("m")
            .provider(provider)
            .tool(deploy_tool())
            .hook(AskBeforeDeploy)
            .store(store.clone())
            .build()
            .unwrap()
    };

    let first = build(ScriptedProvider::new([text("hello")]))
        .run("session-a", "hi")
        .await
        .unwrap();
    let paused = build(ScriptedProvider::new([tool_calls([call(
        "d1",
        "deploy",
        json!({}),
    )])]))
    .run("session-a", "deploy it")
    .await
    .unwrap();
    assert!(matches!(paused.status, RunStatus::Interrupted { .. }));
    build(ScriptedProvider::new([text("other")]))
        .run("session-b", "unrelated")
        .await
        .unwrap();

    let runs = store.runs_for_session("session-a").await.unwrap();
    let ids: Vec<RunId> = runs.iter().map(|s| s.run_id).collect();
    assert_eq!(ids, vec![first.state.run_id, paused.state.run_id]);
    let latest = store
        .latest_state_for_session("session-a")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(latest.run_id, paused.state.run_id);
    assert!(
        store
            .latest_state_for_session("nobody")
            .await
            .unwrap()
            .is_none()
    );

    let interrupted = store.interrupted_runs().await.unwrap();
    assert_eq!(interrupted.len(), 1);
    assert_eq!(interrupted[0], paused.state);
    assert!(store.in_flight_runs().await.unwrap().is_empty());

    // Settle it from the stored copy; it leaves the interrupted set.
    let done = build(ScriptedProvider::new([text("shipped")]))
        .resume(interrupted[0].clone(), Resolution::Approve)
        .await
        .unwrap();
    assert!(done.is_completed());
    assert!(store.interrupted_runs().await.unwrap().is_empty());
}

// ---------- crash recovery ----------

/// Blocks forever on its first call (the "crash"), succeeds afterwards.
struct HangsOnce {
    calls: Arc<AtomicUsize>,
}
#[async_trait]
impl Tool for HangsOnce {
    fn spec(&self) -> ToolSpec {
        spec("write_report", "hangs once", &[])
    }
    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations {
            read_only: false,
            destructive: false,
            idempotent: true,
            egress: false,
        }
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> ToolResult {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            std::future::pending::<()>().await;
        }
        Ok(ToolOutput::text("report written"))
    }
}

#[tokio::test]
async fn crashed_run_is_found_after_reopen_and_finished() {
    let dir = tempfile::tempdir().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let seen: Arc<Mutex<Option<RunId>>> = Arc::default();

    // Process one: dies while the tool runs.
    {
        let store = Arc::new(SqliteStore::open(db_path(&dir)).await.unwrap());
        let sink = seen.clone();
        let agent = Agent::builder("worker")
            .allow_unguarded()
            .model("m")
            .provider(ScriptedProvider::new([tool_calls([call(
                "c1",
                "write_report",
                json!({}),
            )])]))
            .tool(HangsOnce {
                calls: calls.clone(),
            })
            .store(store.clone())
            .event_sink(move |id, _e: &Event| {
                sink.lock().unwrap().get_or_insert(id);
            })
            .build()
            .unwrap();
        let crashed =
            tokio::time::timeout(Duration::from_millis(300), agent.run("s-crash", "report")).await;
        assert!(crashed.is_err(), "first run must not finish");
        store.close().await;
    }

    // Process two: reopen the same file and recover.
    let store = Arc::new(SqliteStore::open(db_path(&dir)).await.unwrap());
    let stranded = store.in_flight_runs().await.unwrap();
    assert_eq!(stranded.len(), 1);
    let state = stranded.into_iter().next().unwrap();
    assert_eq!(Some(state.run_id), *seen.lock().unwrap());
    assert_eq!(state.session_id, "s-crash");

    let agent = Agent::builder("worker")
        .allow_unguarded()
        .model("m")
        .provider(ScriptedProvider::new([text("report handled")]))
        .tool(HangsOnce {
            calls: calls.clone(),
        })
        .store(store.clone())
        .build()
        .unwrap();
    let out = agent
        .run_from(state.clone(), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(out.status, RunStatus::Completed);
    assert_eq!(out.final_text.as_deref(), Some("report handled"));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "idempotent call re-run once"
    );
    assert_eq!(out.receipts()[0].status, ReceiptStatus::Succeeded);

    assert!(store.in_flight_runs().await.unwrap().is_empty());
    let saved = store.load_state(state.run_id).await.unwrap().unwrap();
    assert_eq!(saved, out.state);
    let events = store.events(state.run_id).await.unwrap();
    assert!(events.iter().any(|e| matches!(e, Event::Recovered { .. })));
    assert!(matches!(events.last(), Some(Event::Finished { .. })));
}

#[tokio::test]
async fn erase_session_removes_only_that_sessions_runs_and_keeps_the_guard() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    let erased = aidaemon_core::RunState::new("aidaemon", "s-erased", "private text");
    let kept = aidaemon_core::RunState::new("aidaemon", "s-kept", "other text");
    for state in [&erased, &kept] {
        store
            .append(state.run_id, &Event::TurnStarted { turn: 1 })
            .await
            .unwrap();
        store.upsert_state(state).await.unwrap();
    }

    let mut tx = store.pool().begin().await.unwrap();
    aidaemon_store_sqlite::erase_session_in_tx(&mut tx, "s-erased")
        .await
        .unwrap();
    tx.commit().await.unwrap();

    assert!(store.state(erased.run_id).await.unwrap().is_none());
    assert!(store.events(erased.run_id).await.unwrap().is_empty());
    assert!(store.state(kept.run_id).await.unwrap().is_some());
    assert_eq!(store.events(kept.run_id).await.unwrap().len(), 1);

    // The append-only guard is back in force for every other delete.
    let blocked = sqlx::query("DELETE FROM run_events WHERE run_id = ?")
        .bind(kept.run_id.to_string())
        .execute(store.pool())
        .await;
    let message = blocked
        .expect_err("run_events must stay append-only")
        .to_string();
    assert!(message.contains("append-only"), "wrong failure: {message}");
}

/// `/wipe` on a pool the run store was never opened on has nothing to erase
/// and must not fail.
#[tokio::test]
async fn erase_session_without_a_journal_is_a_no_op() {
    let dir = tempfile::tempdir().unwrap();
    let url = format!("sqlite://{}?mode=rwc", db_path(&dir).display());
    let pool = sqlx::SqlitePool::connect(&url).await.unwrap();
    let mut tx = pool.begin().await.unwrap();
    aidaemon_store_sqlite::erase_session_in_tx(&mut tx, "s-never-journaled")
        .await
        .unwrap();
    tx.commit().await.unwrap();
}

async fn journal_run(store: &SqliteStore, state: &RunState, ended: bool) {
    store.upsert_state(state).await.unwrap();
    store
        .append(state.run_id, &Event::TurnStarted { turn: 1 })
        .await
        .unwrap();
    if ended {
        let finished = Event::Finished {
            status: RunStatus::Cancelled,
            usage: Default::default(),
            turns: 1,
            elapsed_ms: 0,
        };
        store.append(state.run_id, &finished).await.unwrap();
    }
}

async fn age_run(store: &SqliteStore, state: &RunState) {
    sqlx::query("UPDATE run_states SET updated_at = '2020-01-01T00:00:00.000Z' WHERE run_id = ?")
        .bind(state.run_id.to_string())
        .execute(store.pool())
        .await
        .unwrap();
}

/// Retention deletes old ended runs and keeps every run recovery or resume
/// can still read: unended ones, each session's latest, and the parent of an
/// unended child.
#[tokio::test]
async fn prune_deletes_only_old_ended_runs_that_nothing_reads() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    let session = "telegram:synthetic-user-1";
    let old_ended = RunState::new("aidaemon", session, "old request");
    let old_unended = RunState::new("aidaemon", session, "cut off request");
    let held_parent = RunState::new("aidaemon", session, "delegating request");
    let child = RunState::new("child", "telegram:synthetic-user-1/sub/c1", "task")
        .with_parent(held_parent.run_id);
    let lone = RunState::new("aidaemon", "telegram:synthetic-user-2", "only request");
    for (state, ended) in [
        (&old_ended, true),
        (&old_unended, false),
        (&held_parent, true),
        (&child, false),
        (&lone, true),
    ] {
        journal_run(&store, state, ended).await;
        age_run(&store, state).await;
    }
    let latest = RunState::new("aidaemon", session, "newest request");
    journal_run(&store, &latest, true).await;

    assert_eq!(
        aidaemon_store_sqlite::prune_ended_runs(store.pool(), 0)
            .await
            .unwrap(),
        0,
        "0 keeps every run"
    );
    let deleted = aidaemon_store_sqlite::prune_ended_runs(store.pool(), 30)
        .await
        .unwrap();
    assert_eq!(deleted, 1);
    assert!(store.state(old_ended.run_id).await.unwrap().is_none());
    assert!(store.events(old_ended.run_id).await.unwrap().is_empty());
    for kept in [&old_unended, &held_parent, &child, &lone, &latest] {
        assert!(store.state(kept.run_id).await.unwrap().is_some());
        assert!(!store.events(kept.run_id).await.unwrap().is_empty());
    }

    // Once the child ends its parent can go too.
    let finished = Event::Finished {
        status: RunStatus::Cancelled,
        usage: Default::default(),
        turns: 1,
        elapsed_ms: 0,
    };
    store.append(child.run_id, &finished).await.unwrap();
    let deleted = aidaemon_store_sqlite::prune_ended_runs(store.pool(), 30)
        .await
        .unwrap();
    assert_eq!(deleted, 1);
    assert!(store.state(held_parent.run_id).await.unwrap().is_none());

    // The append-only guard is back in force.
    let blocked = sqlx::query("DELETE FROM run_events WHERE run_id = ?")
        .bind(latest.run_id.to_string())
        .execute(store.pool())
        .await;
    assert!(blocked.is_err(), "run_events must stay append-only");
}

#[tokio::test]
async fn a_paused_parent_keeps_its_child_and_only_the_parent_is_listed() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();

    let pending = |call: &str, child: Option<RunState>| Pending {
        calls: vec![ToolCall::new(call, "send", json!({}))],
        next: 0,
        interruption: Interruption {
            call: ToolCall::new("k1", "send", json!({})),
            reason: "the owner must confirm".to_string(),
            kind: InterruptKind::default(),
            digest: None,
        },
        hook_index: None,
        hook_chain: Vec::new(),
        child: child.map(Box::new),
        waived: Vec::new(),
    };
    let mut parent = RunState::new("parent", "telegram:synthetic-user-1", "go");
    let mut child = RunState::new("child", "telegram:synthetic-user-1/sub/c1", "task")
        .with_parent(parent.run_id);
    child.pending = Some(pending("k1", None));
    parent.pending = Some(pending("c1", Some(child.clone())));
    store.upsert_state(&child).await.unwrap();
    store.upsert_state(&parent).await.unwrap();

    let mut listed = store.interrupted_runs().await.unwrap();
    assert_eq!(listed.len(), 1);
    let listed = listed.pop().unwrap();
    assert_eq!(listed, parent);
    assert_eq!(listed.waiting_run().unwrap().run_id, child.run_id);
}

#[tokio::test]
async fn a_run_is_ended_only_while_its_last_event_is_the_end() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    let run = RunId::new();
    assert!(!store.run_ended(run).await.unwrap());

    let finished = Event::Finished {
        status: RunStatus::Cancelled,
        usage: Default::default(),
        turns: 1,
        elapsed_ms: 0,
    };
    store.append(run, &finished).await.unwrap();
    assert!(store.run_ended(run).await.unwrap());

    store.append(run, &Event::RunResumed).await.unwrap();
    assert!(!store.run_ended(run).await.unwrap());
}

#[tokio::test]
async fn a_run_paused_for_an_answer_has_not_ended() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    let run = RunId::new();
    let paused = Event::Finished {
        status: RunStatus::Interrupted {
            interruption: Interruption {
                call: ToolCall::new("c1", "terminal", serde_json::json!({})),
                reason: "needs the owner".to_string(),
                kind: InterruptKind::Untrusted,
                digest: None,
            },
        },
        usage: Default::default(),
        turns: 1,
        elapsed_ms: 0,
    };
    store.append(run, &paused).await.unwrap();
    assert!(
        !store.run_ended(run).await.unwrap(),
        "a pause is not an end: a restart must still find the run"
    );
}

#[tokio::test]
async fn unfinished_runs_since_lists_only_cut_off_latest_top_level_runs() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    let before = aidaemon_core::RunState::new("aidaemon", "s-before", "older request");
    store.upsert_state(&before).await.unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;
    let mark = store.clock().await.unwrap();

    let cut_off = aidaemon_core::RunState::new("aidaemon", "s-cut", "draw a logo");
    store.upsert_state(&cut_off).await.unwrap();
    let ended = aidaemon_core::RunState::new("aidaemon", "s-ended", "done request");
    store.upsert_state(&ended).await.unwrap();
    store
        .append(
            ended.run_id,
            &Event::Finished {
                status: RunStatus::Completed,
                usage: Default::default(),
                turns: 1,
                elapsed_ms: 0,
            },
        )
        .await
        .unwrap();
    let mut child = aidaemon_core::RunState::new("aidaemon", "s-child", "helper work");
    child.parent_run = Some(cut_off.run_id);
    store.upsert_state(&child).await.unwrap();
    let superseded = aidaemon_core::RunState::new("aidaemon", "s-later", "first");
    store.upsert_state(&superseded).await.unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;
    let later = aidaemon_core::RunState::new("aidaemon", "s-later", "second");
    store.upsert_state(&later).await.unwrap();

    let listed: Vec<_> = store
        .unfinished_runs_since(&mark)
        .await
        .unwrap()
        .into_iter()
        .map(|state| state.run_id)
        .collect();
    assert_eq!(listed, vec![cut_off.run_id, later.run_id]);
}

/// A checkpoint header: the state with its transcript taken out.
fn header(session: &str) -> RunState {
    let mut state = RunState::new("aidaemon", session, "go");
    state.messages.clear();
    state
}

fn transcript(n: usize) -> Vec<aidaemon_core::Message> {
    (0..n)
        .map(|i| aidaemon_core::Message::user(format!("message {i}")))
        .collect()
}

/// A checkpoint writes only the messages after the unchanged prefix: a row
/// already stored is not written again, and the reload is the whole state.
#[tokio::test]
async fn a_checkpoint_writes_only_the_new_messages_and_reloads_whole() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    let mut header = header("s");
    header.turn = 1;
    store.save_parts(&header, &transcript(3), 0).await.unwrap();
    // Mark row 0: a save that rewrote it would put the original back.
    sqlx::query("UPDATE run_messages SET message = ? WHERE run_id = ? AND idx = 0")
        .bind(serde_json::to_string(&aidaemon_core::Message::user("kept as stored")).unwrap())
        .bind(header.run_id.to_string())
        .execute(store.pool())
        .await
        .unwrap();
    header.turn = 2;
    store.save_parts(&header, &transcript(4), 3).await.unwrap();

    let loaded = store.state(header.run_id).await.unwrap().unwrap();
    assert_eq!(loaded.turn, 2);
    let mut expected = transcript(4);
    expected[0] = aidaemon_core::Message::user("kept as stored");
    assert_eq!(loaded.messages, expected);
}

/// After an edit the kernel names a shorter unchanged prefix: the rest is
/// replaced, and rows past the new end go.
#[tokio::test]
async fn an_edited_transcript_replaces_the_rows_after_its_kept_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    let header = header("s");
    store.save_parts(&header, &transcript(5), 0).await.unwrap();
    let mut edited = transcript(1);
    edited.push(aidaemon_core::Message::user("summary of 1-4"));
    store.save_parts(&header, &edited, 1).await.unwrap();

    let loaded = store.state(header.run_id).await.unwrap().unwrap();
    assert_eq!(loaded.messages, edited);
    let rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM run_messages WHERE run_id = ?")
        .bind(header.run_id.to_string())
        .fetch_one(store.pool())
        .await
        .unwrap();
    assert_eq!(rows, 2);
}

/// A checkpoint saved before the transcript was kept apart (the messages
/// inline, no count) still loads, through every query.
#[tokio::test]
async fn a_checkpoint_from_before_the_split_still_loads() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    let mut old = RunState::new("aidaemon", "s-old", "go");
    old.messages = transcript(3);
    sqlx::query(
        "INSERT INTO run_states (run_id, agent_id, session_id, state, updated_at)
         VALUES (?, 'aidaemon', 's-old', ?, '2026-01-01T00:00:00.000Z')",
    )
    .bind(old.run_id.to_string())
    .bind(serde_json::to_string(&old).unwrap())
    .execute(store.pool())
    .await
    .unwrap();

    assert_eq!(store.state(old.run_id).await.unwrap().unwrap(), old);
    assert_eq!(
        store
            .latest_state_for_session("s-old")
            .await
            .unwrap()
            .unwrap(),
        old
    );
}

/// A checkpoint whose rows are missing is an error, never a shorter
/// transcript resumed as if whole.
#[tokio::test]
async fn missing_transcript_rows_are_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    let header = header("s");
    store.save_parts(&header, &transcript(3), 0).await.unwrap();
    sqlx::query("DELETE FROM run_messages WHERE run_id = ? AND idx = 2")
        .bind(header.run_id.to_string())
        .execute(store.pool())
        .await
        .unwrap();
    assert!(matches!(
        store.state(header.run_id).await,
        Err(Error::MissingMessages {
            expected: 3,
            found: 2,
            ..
        })
    ));
}

/// `/wipe` and retention take the transcript rows with the checkpoint.
#[tokio::test]
async fn erase_and_prune_remove_transcript_rows() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(db_path(&dir)).await.unwrap();
    let mut wiped = RunState::new("aidaemon", "s-wiped", "private text");
    wiped.messages = transcript(2);
    journal_run(&store, &wiped, true).await;
    let mut old = RunState::new("aidaemon", "s-old", "old text");
    old.messages = transcript(2);
    journal_run(&store, &old, true).await;
    age_run(&store, &old).await;
    journal_run(&store, &RunState::new("aidaemon", "s-old", "newer"), true).await;

    let mut tx = store.pool().begin().await.unwrap();
    aidaemon_store_sqlite::erase_session_in_tx(&mut tx, "s-wiped")
        .await
        .unwrap();
    tx.commit().await.unwrap();
    aidaemon_store_sqlite::prune_ended_runs(store.pool(), 30)
        .await
        .unwrap();

    for gone in [&wiped, &old] {
        let rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM run_messages WHERE run_id = ?")
            .bind(gone.run_id.to_string())
            .fetch_one(store.pool())
            .await
            .unwrap();
        assert_eq!(rows, 0);
    }
}

struct EditAtTurnTwo(Vec<aidaemon_core::Message>);
#[async_trait]
impl Hook for EditAtTurnTwo {
    async fn edit_transcript(&self, ctx: &HookContext<'_>) -> Option<Vec<aidaemon_core::Message>> {
        (ctx.turn == 2).then(|| {
            let mut replacement = ctx.messages[..1].to_vec();
            replacement.extend(self.0.iter().cloned());
            replacement
        })
    }
}

/// The kernel saves only what each step adds, and lowers what it counts as
/// stored when a hook edits the transcript: after a run with an edit, the
/// reloaded checkpoint is exactly the run's final state.
#[tokio::test]
async fn kernel_checkpoints_reload_exactly_across_a_transcript_edit() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(SqliteStore::open(db_path(&dir)).await.unwrap());
    let agent = Agent::builder("worker")
        .allow_unguarded()
        .model("m")
        .provider(ScriptedProvider::new([
            tool_calls([call("c1", "echo", json!({"text": "one"}))]),
            tool_calls([call("c2", "echo", json!({"text": "two"}))]),
            text("done"),
        ]))
        .tool(Echo)
        .hook(EditAtTurnTwo(vec![aidaemon_core::Message::user(
            "summary of step one",
        )]))
        .store(store.clone())
        .build()
        .unwrap();

    let out = agent.run("s", "go").await.unwrap();

    assert_eq!(out.state.messages[1].content, "summary of step one");
    let saved = store.load_state(out.state.run_id).await.unwrap().unwrap();
    assert_eq!(saved, out.state);
}
