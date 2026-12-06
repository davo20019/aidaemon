// ==========================================================================
// One turn at a time per conversation, whoever starts it
//
// A follow-up (a finished background step, a woken conversation, a resumed
// turn) is a turn of its conversation: it waits for the turn running there,
// for as long as that turn runs, and never for another conversation's.
// Live 2026-12-06: after a restart two chats' cut-off turns were continued;
// both waited on one daemon-wide lock and the second was dropped after ten
// minutes while the first was still working.
// ==========================================================================

fn synthetic_follow_up(session: &str) -> aidaemon_runtime::spawn::ConversationRequest {
    aidaemon_runtime::spawn::ConversationRequest {
        session_id: session.to_string(),
        user_text: "[Background command completed] exit_code=0\nOutput:\ndone".to_string(),
        status_tx: None,
        user_role: UserRole::Owner,
        channel_ctx: ChannelContext::private("app"),
        heartbeat: None,
        parent_task_id: None,
        parent_tool_call_id: None,
        parent_result_id: None,
        clock: None,
    }
}

#[tokio::test]
async fn a_follow_up_waits_for_its_conversation_and_never_for_another() {
    let provider = MockProvider::with_responses(vec![
        MockProvider::text_response("The other chat's follow-up is done."),
        MockProvider::text_response("This chat's follow-up is done."),
    ]);
    let harness = setup_test_agent(provider).await.unwrap();
    let registry = Arc::new(crate::tasks::TaskRegistry::new(10));
    harness.agent.set_task_registry(registry.clone());

    // The owner's turn is running in the busy chat.
    let busy = "app:synthetic-busy";
    let (owner_turn, _) = registry.register(busy, "owner turn").await;
    let busy_request = synthetic_follow_up(busy);
    let waiting = harness.agent.handle_internal_continuation(&busy_request);
    tokio::pin!(waiting);

    // Another chat's follow-up runs at once, while the busy chat's waits.
    let free_request = synthetic_follow_up("app:synthetic-free");
    let other = tokio::select! {
        other = harness.agent.handle_internal_continuation(&free_request) => other.unwrap(),
        result = &mut waiting => panic!("the busy chat's follow-up ran beside its owner turn: {result:?}"),
    };
    assert!(other.contains("other chat"), "{other}");
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(200), waiting.as_mut())
            .await
            .is_err(),
        "a follow-up waits while its conversation's turn runs"
    );
    assert!(registry.has_running_task(busy).await);

    // The owner's turn ends: the follow-up takes the conversation's turn.
    assert!(
        registry
            .finalize_and_hand_off(owner_turn, busy, None)
            .await
            .is_none()
    );
    let reply = tokio::time::timeout(std::time::Duration::from_secs(60), waiting)
        .await
        .expect("the follow-up runs once the turn before it ends")
        .unwrap();
    assert!(reply.contains("This chat's follow-up"), "{reply}");
    assert!(!registry.has_running_task(busy).await);
}

/// While a follow-up runs, it is the conversation's turn: `/cancel` stops
/// it, and the session is free again afterwards.
#[tokio::test]
async fn the_owner_can_stop_a_follow_up() {
    let provider = MockProvider::with_responses(vec![MockProvider::tool_call_response(
        "slow_step",
        "{}",
    )]);
    struct Stall;
    #[async_trait::async_trait]
    impl crate::traits::Tool for Stall {
        fn name(&self) -> &str {
            "slow_step"
        }
        fn description(&self) -> &str {
            "A step that takes a while"
        }
        fn schema(&self) -> serde_json::Value {
            serde_json::json!({
                "name": "slow_step",
                "description": "A step that takes a while",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": false}
            })
        }
        async fn execute(
            &self,
            _args: &str,
            _facts: &crate::traits::ToolCallContext,
        ) -> anyhow::Result<crate::traits::ToolCallOutcome> {
            std::future::pending::<()>().await;
            unreachable!()
        }
    }
    impl crate::traits::ToolSemantics for Stall {}
    let tool: Arc<dyn crate::traits::Tool> = Arc::new(Stall);
    let harness = setup_test_agent_with_extra_tools_and_llm_timeout(provider, vec![tool], None)
        .await
        .unwrap();
    let registry = Arc::new(crate::tasks::TaskRegistry::new(10));
    harness.agent.set_task_registry(registry.clone());
    let session = "app:synthetic-stop";
    let request = synthetic_follow_up(session);
    let running = harness.agent.handle_internal_continuation(&request);
    tokio::pin!(running);
    let started = async {
        while !registry.has_running_task(session).await {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    };
    tokio::select! {
        () = started => {}
        result = &mut running => panic!("the follow-up ended before it was stopped: {result:?}"),
    }
    assert_eq!(registry.cancel_running_for_session(session).await.len(), 1);
    let stopped = tokio::time::timeout(std::time::Duration::from_secs(30), running)
        .await
        .expect("a stopped follow-up ends");
    assert!(stopped.is_err());
    assert!(!registry.has_running_task(session).await);
}
