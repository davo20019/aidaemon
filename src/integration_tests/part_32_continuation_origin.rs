// ==========================================================================
// Continuation origin preservation + cross-channel owner automation control
//
// Proves the full integrated path across all three fixes:
// 1. An owner's private `app:` chat continues with Owner + Private after a
//    background step and can list/control mandates created in Telegram DM.
// 2. An uncapped continuation of an older turn never clears a newer capped
//    device's session ceiling.
// 3. A shared group chat continuation stays Guest + PrivateGroup (never
//    escalating to Owner + Internal) and never attributes runtime-written
//    continuation prose to the human sender.
// ==========================================================================

/// End-to-end reproduction of the web-app automation refusal:
/// a watching mandate created in Telegram DM (`telegram:90001`), followed by a
/// private owner turn in a fresh web app chat (`app:synthetic-web-1`), followed
/// by a background continuation entering on `ChannelContext::internal()`.
/// Inside the continuation, both `manage_automations(list)` and
/// `manage_mandates(list)` succeed and show the Telegram-created mandate.
#[tokio::test]
async fn app_continuation_preserves_private_owner_and_manages_telegram_mandate() {
    use crate::traits::store_prelude::*;
    use aidaemon_runtime::spawn::ConversationRequest;
    use aidaemon_work::mandates::{Mandate, MandateAuthority};

    let app_session = "app:synthetic-web-1";
    let telegram_session = "telegram:90001";
    assert_eq!(
        aidaemon_events::session::derive_channel_id_from_session(app_session).as_deref(),
        Some(app_session)
    );

    let provider = MockProvider::with_responses(vec![
        // Turn 1 (web app ingress): finishes after starting background work.
        MockProvider::text_response("Checking the workspace in the background."),
        // Turn 2 (continuation): lists automations and mandates.
        MockProvider::tool_call_response("manage_automations", r#"{"action":"list"}"#),
        MockProvider::tool_call_response("manage_mandates", r#"{"action":"list"}"#),
        MockProvider::text_response("Found the Synthetic social presence automation."),
    ]);
    let harness = crate::testing::setup_test_agent_with_automations(provider)
        .await
        .unwrap();

    // Seed an active watching mandate originally created in Telegram DM.
    let goal = crate::traits::Goal::new_continuous(
        "Maintain Synthetic social presence",
        telegram_session,
        Some(10_000),
        Some(50_000),
    );
    let mut mandate = Mandate::new(
        &goal.id,
        None,
        "Post updates in first person for Acme Corp",
        telegram_session,
        MandateAuthority {
            allowed_tools: vec!["http_request".to_string()],
            allowed_mutation_effects: vec!["external_delivery".to_string()],
            allowed_target_prefixes: vec!["https://api.example.com/v1/".to_string()],
            max_mutating_actions_per_cycle: 1,
            max_mutating_actions_per_rolling_24h: 12,
            min_seconds_between_mutations: 900,
            ..MandateAuthority::default()
        },
        60,
        3_600,
        300,
    );
    mandate.name = Some("Synthetic social presence".to_string());
    assert_eq!(mandate.owner_principal_id, "principal:telegram:90001");
    harness
        .state
        .create_mandate_controller(&goal, &mandate)
        .await
        .unwrap();

    // Turn 1: verified owner message from the web app.
    let mut app_ctx = ChannelContext::private("app");
    app_ctx.channel_id = Some(app_session.to_string());
    harness
        .agent
        .handle_message(
            app_session,
            "Update my Synthetic social presence automation to speak in first person.",
            None,
            UserRole::Owner,
            app_ctx,
            None,
        )
        .await
        .unwrap();

    // Turn 2: background continuation arriving on the internal channel (as
    // terminal/cli_agent/resume_turns fallback paths do).
    harness
        .agent
        .handle_internal_continuation(&ConversationRequest {
            session_id: app_session.to_string(),
            user_text: "[Background command completed] exit_code=0\nOutput:\nREADME.md".to_string(),
            status_tx: None,
            user_role: UserRole::Owner,
            channel_ctx: ChannelContext::internal(),
            heartbeat: None,
            parent_task_id: None,
            parent_tool_call_id: None,
            parent_result_id: None,
            clock: None,
        })
        .await
        .unwrap();

    let results = tool_results_of(&harness).await;
    assert!(
        results
            .iter()
            .filter(|output| output.contains("Synthetic social presence"))
            .count()
            >= 2,
        "both manage_automations and manage_mandates should succeed and show the Telegram-created mandate: {results:?}"
    );
    assert!(
        !results
            .iter()
            .any(|output| output.contains("can only be")
                || output.contains("cannot be seen or changed")),
        "neither tool should refuse in an owner's private continuation: {results:?}"
    );
}

/// An uncapped continuation of an older turn must never clear the session's
/// persisted device ceiling set by a newer message from a capped device.
#[tokio::test]
async fn uncapped_continuation_does_not_clear_newer_capped_device_session() {
    use aidaemon_runtime::spawn::ConversationRequest;

    let session = "app:synthetic-cap-order-1";
    let provider = MockProvider::with_responses(vec![
        MockProvider::text_response("Turn 1 started."),
        MockProvider::text_response("Turn 2 capped."),
        MockProvider::text_response("Continuation of turn 1 finished."),
    ]);
    let harness = setup_test_agent(provider).await.unwrap();

    // Turn 1: uncapped owner app message.
    harness
        .agent
        .handle_message(
            session,
            "Check the repository status for Alice Rivera.",
            None,
            UserRole::Owner,
            ChannelContext::private("app"),
            None,
        )
        .await
        .unwrap();
    assert!(
        !aidaemon_runtime::device_cap::capped_session(harness.state.as_ref(), session).await,
        "uncapped turn leaves session uncapped"
    );

    // Grab Turn 1's task_id from persisted turn origins (via settings) or
    // record a distinct newer capped turn: Turn 2 marks the session capped.
    harness
        .agent
        .handle_message(
            session,
            "From capped reader: hold risky actions.",
            None,
            UserRole::Owner,
            capped(ChannelContext::private("app")),
            None,
        )
        .await
        .unwrap();
    assert!(
        aidaemon_runtime::device_cap::capped_session(harness.state.as_ref(), session).await,
        "capped device turn marks session capped"
    );

    // Turn 3: an uncapped continuation (explicit Owner + Private, no ceiling)
    // runs on the same session and must NOT clear the session's device cap.
    harness
        .agent
        .handle_internal_continuation(&ConversationRequest {
            session_id: session.to_string(),
            user_text: "[Background command completed] exit_code=0\nOutput:\nclean".to_string(),
            status_tx: None,
            user_role: UserRole::Owner,
            channel_ctx: ChannelContext::private("app"),
            heartbeat: None,
            parent_task_id: None,
            parent_tool_call_id: None,
            parent_result_id: None,
            clock: None,
        })
        .await
        .unwrap();

    assert!(
        aidaemon_runtime::device_cap::capped_session(harness.state.as_ref(), session).await,
        "an uncapped continuation must not clear a newer capped device's ceiling"
    );
}

/// In a shared group chat, a continuation must never escalate to Owner +
/// Internal (staying Public/non-owner when no task is named, and Guest when
/// continuing a Guest's own task) and must not attribute the runtime-written
/// continuation prose to the human sender.
#[tokio::test]
async fn shared_group_continuation_never_escalates_and_skips_sender_attribution() {
    use crate::traits::store_prelude::*;
    use aidaemon_runtime::spawn::ConversationRequest;

    let group_session = "slack:C_SYNTH_TEAM";
    let guest_sender = "slack:U_SYNTH_GUEST";
    let provider = MockProvider::with_responses(vec![
        MockProvider::text_response("Looking into it."),
        MockProvider::tool_call_response("manage_automations", r#"{"action":"list"}"#),
        MockProvider::tool_call_response("manage_mandates", r#"{"action":"list"}"#),
        MockProvider::text_response("Unable to list automations in this group."),
    ]);
    let harness = crate::testing::setup_test_agent_with_automations(provider)
        .await
        .unwrap();

    let mut group_ctx = ChannelContext::private("slack");
    group_ctx.visibility = crate::types::ChannelVisibility::PrivateGroup;
    group_ctx.channel_id = Some(group_session.to_string());
    group_ctx.sender_id = Some(guest_sender.to_string());
    group_ctx.sender_name = Some("Jordan Lee".to_string());

    harness
        .agent
        .handle_message(
            group_session,
            "Please check the build status for Acme Corp.",
            None,
            UserRole::Guest,
            group_ctx,
            None,
        )
        .await
        .unwrap();

    // Verify the persisted origin for the group chat fails closed to Public
    // with no sender when no task id is given, and preserves Guest for the
    // recorded task id.
    let unnamed = aidaemon_runtime::device_cap::lookup_turn_origin(
        harness.state.as_ref(),
        group_session,
        None,
    )
    .await
    .expect("group turn origin recorded");
    assert_eq!(unnamed.user_role, UserRole::Public);
    assert_eq!(
        unnamed.channel_ctx.visibility,
        crate::types::ChannelVisibility::PrivateGroup
    );
    assert!(unnamed.channel_ctx.sender_id.is_none());

    let senders_key = format!("turn_senders:{group_session}");
    let senders_before = harness
        .state
        .get_setting(&senders_key)
        .await
        .unwrap()
        .unwrap_or_default();
    let recorded_sender_count_before = senders_before.matches(guest_sender).count();
    assert_eq!(
        recorded_sender_count_before, 1,
        "Turn 1 should record the guest sender once: {senders_before}"
    );

    let runtime_prose = "[Background command completed] exit_code=0\nOutput:\nbuild ok";
    harness
        .agent
        .handle_internal_continuation(&ConversationRequest {
            session_id: group_session.to_string(),
            user_text: runtime_prose.to_string(),
            status_tx: None,
            // Even if a caller forgot to preserve role/context and passed the
            // legacy Owner + Internal pair, handle_internal_continuation must
            // restore the group's verified non-owner origin.
            user_role: UserRole::Owner,
            channel_ctx: ChannelContext::internal(),
            heartbeat: None,
            parent_task_id: None,
            parent_tool_call_id: None,
            parent_result_id: None,
            clock: None,
        })
        .await
        .unwrap();

    // Turn 2 ran as Public + PrivateGroup, so neither owner tool is offered
    // or allowed to return automation data.
    let results = tool_results_of(&harness).await;
    assert!(
        results
            .iter()
            .all(|output| !output.contains("Your automations")),
        "a group continuation must never gain private owner automation access: {results:?}"
    );
    // Continuation must NOT record a second sender entry in turn_senders.
    let senders_after = harness
        .state
        .get_setting(&senders_key)
        .await
        .unwrap()
        .unwrap_or_default();
    assert_eq!(
        senders_after.matches(guest_sender).count(),
        recorded_sender_count_before,
        "continuation must not record human sender in turn_senders: {senders_after}"
    );
}

/// Live 2026-12-22: a script rendered a picture its command never names, and
/// the owner was asked before it was sent to them. The file is the
/// request's own from what appeared on disk, and stays so for the turn that
/// continues the request after a restart; a new request starts with none.
#[cfg(unix)]
#[tokio::test]
async fn a_script_s_own_file_is_remembered_by_the_turn_that_continues_the_request() {
    use crate::traits::store_prelude::*;
    use aidaemon_runtime::spawn::ConversationRequest;

    let work = tempfile::tempdir().unwrap();
    let folder = std::fs::canonicalize(work.path()).unwrap();
    if std::fs::metadata(&folder).unwrap().created().is_err() {
        return;
    }
    std::fs::write(folder.join("render.sh"), "echo png > \"$(echo pic).png\"\n").unwrap();
    let session = "app:synthetic-render";
    let run = |command: &str| {
        MockProvider::tool_call_response(
            "terminal",
            &serde_json::json!({
                "action": "run",
                "command": command,
                "working_dir": folder,
                "write_roots": [folder],
            })
            .to_string(),
        )
    };
    let provider = MockProvider::with_responses(vec![
        run("sh render.sh"),
        MockProvider::text_response("Rendered."),
        MockProvider::text_response("Here it is."),
        MockProvider::text_response("Hello."),
    ]);
    let pool = sqlx::sqlite::SqlitePoolOptions::new()
        .max_connections(1)
        .connect("sqlite::memory:")
        .await
        .unwrap();
    let terminal = crate::tools::TerminalTool::new(
        crate::execution::active_execution_backend(),
        vec!["*".to_string()],
        30,
        8000,
        crate::tools::command_risk::PermissionMode::Yolo,
        pool,
    )
    .await;
    // The owner's own chat: the root agent, which keeps the record.
    let harness = crate::testing::setup_test_agent_root_with_extra_tools_and_llm_timeout(
        provider,
        vec![Arc::new(terminal)],
        None,
    )
    .await
    .unwrap();
    let ctx = || {
        let mut ctx = ChannelContext::private("app");
        ctx.channel_id = Some(session.to_string());
        ctx
    };
    let owner_says = |text: &'static str| {
        harness
            .agent
            .handle_message(session, text, None, UserRole::Owner, ctx(), None)
    };
    let record = || async {
        let raw = harness
            .state
            .get_setting(&format!("runtime.request_files:{session}"))
            .await
            .unwrap()
            .unwrap_or_default();
        serde_json::from_str::<Vec<serde_json::Value>>(&raw).unwrap_or_default()
    };
    owner_says("Run render.sh to render the picture").await.unwrap();
    let made = record().await;
    let picture = folder.join("pic.png").display().to_string();
    assert_eq!(made.len(), 1, "{made:?}");
    assert_eq!(made[0]["files"][0][0], picture.as_str());
    assert!(!made[0].to_string().contains("render.sh"), "{made:?}");

    let task = made[0]["task"].as_str().unwrap().to_string();
    harness
        .agent
        .handle_internal_continuation(&ConversationRequest {
            session_id: session.to_string(),
            user_text: "The daemon restarted".to_string(),
            status_tx: None,
            user_role: UserRole::Owner,
            channel_ctx: ChannelContext::internal(),
            heartbeat: None,
            parent_task_id: Some(task),
            parent_tool_call_id: None,
            parent_result_id: None,
            clock: None,
        })
        .await
        .unwrap();
    let continued = record().await;
    assert_eq!(continued.len(), 2, "{continued:?}");
    assert_eq!(continued[1]["files"][0][0], picture.as_str());

    owner_says("Hello").await.unwrap();
    assert_eq!(record().await.len(), 2, "a new request made nothing");
}
