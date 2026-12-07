//! Log labels, line counts and receipt protocol basics.

use super::*;

/// A log label names the program, never a fragment or the command's
/// text (live 2026-11-21: `>/…/count3.txt; for …` was labelled
/// `count3.txt;`).
#[test]
fn a_log_label_names_the_program_and_never_the_command() {
    for (command, program) in [
        ("mkdir -p /tmp/site && cd /tmp/site", "mkdir"),
        ("/usr/bin/git status", "git"),
        ("FOO=1 BAR=two npm run dev", "npm"),
        (
            ">/Users/alice/count3.txt; for i in 1 2; do echo $i; done",
            "for",
        ),
        ("> out.txt echo hi", "echo"),
        ("2>/dev/null ls", "ls"),
        ("ls;", "ls"),
        ("$(secret) arg", "shell"),
        ("'quoted thing' x", "shell"),
        ("", "shell"),
    ] {
        assert_eq!(logged_program(command), program, "{command}");
    }
    let label = LoggedCommand("curl -H 'Authorization: Bearer synthetic' x").to_string();
    assert!(label.starts_with("curl ["), "{label}");
    assert!(!label.contains("Bearer"), "{label}");
}

/// A command's progress is how much it printed, counted on both
/// streams, a last line without its newline included.
#[test]
fn a_commands_progress_counts_its_lines() {
    assert_eq!(printed_lines(b"", b""), 0);
    assert_eq!(printed_lines(b"one\ntwo\n", b"partial"), 3);
}

#[test]
fn background_completion_semantics_prove_what_the_launch_declared() {
    // The launch receipt is `Backgrounded` and provisional; only the
    // terminal receipt of the same invocation can credit the
    // process-state mutation, so both must derive the same effect set.
    let observed_only = ToolCallSemantics::observation();
    let completion = background_process_semantics(&observed_only);
    assert!(completion.mutates_state());
    assert!(completion.observes_state());
    assert!(
        completion
            .mutation_effects
            .satisfies(ToolMutationEffects::PROCESS_STATE)
    );

    let writes = ToolCallSemantics::mutation_with(ToolMutationEffects::LOCAL_SOURCE_WRITE);
    let completion = background_process_semantics(&writes);
    assert!(
        completion
            .mutation_effects
            .satisfies(ToolMutationEffects::LOCAL_SOURCE_WRITE)
    );
    assert!(
        completion
            .mutation_effects
            .satisfies(ToolMutationEffects::PROCESS_STATE)
    );
    assert_eq!(completion, background_process_semantics(&writes));
}

#[test]
fn terminal_receipt_protocol_is_selected_per_action() {
    assert_eq!(
        terminal_receipt_kind(r#"{"action":"run","command":"/usr/bin/false"}"#),
        crate::tools::traits::ToolReceiptKind::Process
    );
    assert_eq!(
        terminal_receipt_kind(r#"{"action":"trust_all"}"#),
        crate::tools::traits::ToolReceiptKind::Generic
    );
}

async fn terminal_with_default_wait_secs(secs: u64) -> TerminalTool {
    let db_file = tempfile::NamedTempFile::new().unwrap();
    let db_url = format!("sqlite:{}", db_file.path().display());
    let pool = SqlitePool::connect(&db_url).await.unwrap();
    TerminalTool::new(
        aidaemon_tools::testing::active_execution_backend(),
        vec!["*".to_string()],
        secs,
        4000,
        PermissionMode::Yolo,
        pool,
    )
    .await
}

/// A call's `timeout_s` is how long that call waits, up to the configured
/// maximum; a background or detached launch, or another action, asks for
/// no wait.
#[tokio::test]
async fn a_calls_timeout_s_sets_its_wait_up_to_the_maximum() {
    let tool = terminal_with_default_wait_secs(30)
        .await
        .with_max_call_wait(Duration::from_secs(600));
    let wait = |arguments: &str| tool.requested_call_wait(arguments);
    assert_eq!(
        wait(r#"{"action":"run","command":"cargo build","timeout_s":900}"#),
        Some(Duration::from_secs(600))
    );
    assert_eq!(
        wait(r#"{"action":"run","command":"cargo build","timeout_s":120}"#),
        Some(Duration::from_secs(120))
    );
    assert_eq!(wait(r#"{"action":"run","command":"cargo build"}"#), None);
    assert_eq!(
        wait(r#"{"action":"run","command":"cargo build","timeout_s":900,"background":true}"#),
        None
    );
    assert_eq!(
        wait(r#"{"action":"check","pid":1,"timeout_s":900}"#),
        Some(Duration::from_secs(600))
    );
    assert_eq!(wait(r#"{"action":"check","pid":1}"#), None);
    assert_eq!(wait(r#"{"action":"kill","pid":1,"timeout_s":900}"#), None);
    // The configured maximum never exceeds the kernel-bounded ceiling.
    let capped = terminal_with_default_wait_secs(30)
        .await
        .with_max_call_wait(Duration::from_secs(24 * 3600));
    assert_eq!(
        capped.requested_call_wait(r#"{"action":"run","command":"x","timeout_s":86400}"#),
        Some(MAX_CALL_WAIT)
    );
}

/// A command that outlives the default wait but not the call's `timeout_s`
/// returns its result in the call instead of moving to the background.
#[tokio::test]
async fn a_command_within_its_timeout_s_finishes_in_the_call() {
    let tool = terminal_with_default_wait_secs(1).await;
    let response = tool
        .call_with(
            r#"{"action":"run","command":"sleep 2; echo long-build-done","timeout_s":30}"#,
            aidaemon_tools::testing::call_facts("s1"),
        )
        .await
        .unwrap();
    assert!(response.contains("long-build-done"), "{response}");
    assert!(!response.contains("Moved to background"), "{response}");
}

/// A check with `timeout_s` waits for a background process to finish and
/// returns its result in that call, instead of "still running".
#[tokio::test]
async fn a_check_with_timeout_s_waits_for_the_end() {
    let tool = terminal_with_default_wait_secs(1).await;
    let facts = aidaemon_tools::testing::call_facts("s1");
    let launched = tool
        .call_with(
            r#"{"action":"run","command":"sleep 3; echo waited-check-done"}"#,
            facts.clone(),
        )
        .await
        .unwrap();
    let pid: u32 = launched
        .split("pid=")
        .nth(1)
        .and_then(|rest| {
            rest.split(|c: char| !c.is_ascii_digit())
                .next()
                .and_then(|digits| digits.parse().ok())
        })
        .unwrap_or_else(|| panic!("no pid in: {launched}"));
    let checked = tool
        .call_with(
            &format!(r#"{{"action":"check","pid":{pid},"timeout_s":30}}"#),
            facts,
        )
        .await
        .unwrap();
    assert!(checked.contains("waited-check-done"), "{checked}");
    assert!(!checked.contains("still running"), "{checked}");
}
