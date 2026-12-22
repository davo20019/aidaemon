use aidaemon_tools::testing::ToolCalls as _;
use serde_json::json;
use tempfile::TempDir;

use super::test_tool;
use crate::settings::ComputerUseConfig;
use crate::tools::traits::Tool;

#[test]
fn lock_banner_stamps_observations_when_locked() {
    // Live 2026-07-12: observations succeed while the screen is locked, so the
    // model only discovered the lock when input bounced — then flailed via
    // AppleScript instead of telling the user.
    let stamped =
        super::ComputerUseTool::apply_lock_banner("Running apps:\n- Calculator".to_string(), true);
    assert!(stamped.contains("SCREEN IS LOCKED"), "got: {stamped}");
    assert!(stamped.contains("Running apps:"));
    let clean =
        super::ComputerUseTool::apply_lock_banner("Running apps:\n- Calculator".to_string(), false);
    assert_eq!(clean, "Running apps:\n- Calculator");
}

#[test]
fn bounds_match_reidentifies_control_across_index_renumber() {
    use crate::tools::computer_use::types::ElementBounds;
    let b = |x: f64, y: f64| ElementBounds {
        x,
        y,
        width: 40.0,
        height: 40.0,
    };
    // Same on-screen spot (within tolerance) → same control, even though its
    // index renumbered after the re-render. This is what makes the post-click
    // "did it change?" check fire when a Like button is still "no reaction".
    assert!(super::bounds_match(
        Some(b(100.0, 200.0)),
        Some(b(108.0, 205.0))
    ));
    // A different post's like button (far away) is NOT the same control.
    assert!(!super::bounds_match(
        Some(b(100.0, 200.0)),
        Some(b(100.0, 600.0))
    ));
    // Missing bounds conservatively match (prefer flagging a possible no-op).
    assert!(super::bounds_match(None, Some(b(100.0, 200.0))));
}

#[tokio::test]
async fn schema_includes_action_enum() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let schema = tool.schema();
    let actions = schema["parameters"]["properties"]["action"]["enum"]
        .as_array()
        .unwrap();
    assert!(actions.iter().any(|v| v == "get_app_state"));
}

/// The dispatcher's facts for a computer_use call on `task`: the session
/// and the live vision-capable model.
pub(super) fn cu_facts(task: &str) -> crate::tools::traits::ToolCallContext {
    crate::tools::traits::ToolCallContext {
        task_id: Some(task.to_string()),
        model: Some("gpt-4o".to_string()),
        model_chain: Some(vec!["gpt-4o".to_string()]),
        provider_kind: Some("OpenaiCompatible".to_string()),
        ..aidaemon_tools::testing::call_facts("telegram:1")
    }
}

#[tokio::test]
async fn mock_get_app_state_returns_generation_and_attachment() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let args = json!({
        "action": "get_app_state",
        "app": "Calculator"
    });
    let outcome = tool
        .call_with_execution_context(&args.to_string(), None, cu_facts("task-1"))
        .await
        .unwrap();
    assert!(outcome.output.contains("snapshot_generation="));
    assert_eq!(outcome.metadata.attachments.len(), 1);
    assert_eq!(
        outcome.metadata.attachments[0].source_tool.as_deref(),
        Some("computer_use")
    );
}

#[tokio::test]
async fn stale_generation_is_rejected() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let inspect = json!({
        "action": "get_app_state",
        "app": "Calculator"
    });
    tool.call_with_execution_context(&inspect.to_string(), None, cu_facts("task-1"))
        .await
        .unwrap();
    tool.call_with_execution_context(&inspect.to_string(), None, cu_facts("task-1"))
        .await
        .unwrap();
    let click = json!({
        "action": "click",
        "app": "Calculator",
        "snapshot_generation": 1,
        "element_index": 1
    });
    let outcome = tool
        .call_with_execution_context(&click.to_string(), None, cu_facts("task-1"))
        .await
        .unwrap();
    assert!(outcome.output.contains("Stale snapshot_generation"));
}

#[tokio::test]
async fn coordinate_click_flags_unverified_and_observation_clears_it() {
    use super::pin_registry::ComputerUsePinRegistry;
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    // Unique task id: the pin registry is process-wide (shared OnceLock).
    let task = "task-coord-verify-1";
    let reg = ComputerUsePinRegistry::shared();

    // Pin the task + get a generation.
    let inspect = json!({
        "action": "get_app_state", "app": "Calculator"
    });
    tool.call_with_execution_context(&inspect.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(!reg.has_unverified_coordinate_click(task).await);

    // A coordinate click where the app under the point cannot be identified
    // (the scripted window's top-left corner) runs only with the owner's
    // approval of this exact click.
    let click = json!({
        "action": "click", "app": "Calculator",
        "snapshot_generation": 1, "x": 50.0, "y": 50.0
    });
    let refused = tool
        .call_with_execution_context(&click.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(
        refused.output.contains("through the agent kernel"),
        "an unapproved coordinate click must be refused: {}",
        refused.output
    );
    let run = aidaemon_tools::testing::call_through_kernel(
        &tool,
        &click.to_string(),
        cu_facts(task),
        Some(aidaemon_tools::semantics::ApprovalResponse::AllowOnce),
    )
    .await
    .unwrap();
    let asked = run
        .asked
        .expect("a click where the app cannot be identified must ask the owner");
    assert_eq!(
        run.offer,
        Some(aidaemon_tools::semantics::GrantOffer::exact_call_once()),
        "{asked:?}"
    );
    // The approved click flags the result unverified and marks the task.
    assert!(
        run.output.contains("[UNVERIFIED]"),
        "coordinate click must carry the unverified notice: {}",
        run.output
    );
    assert!(
        reg.has_unverified_coordinate_click(task).await,
        "coordinate click must mark the task unverified"
    );

    // A deliberate follow-up observation clears the flag.
    tool.call_with_execution_context(&inspect.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(
        !reg.has_unverified_coordinate_click(task).await,
        "a verifying observation must clear the flag"
    );

    reg.clear_task(task).await;
}

#[tokio::test]
async fn list_apps_works_without_session() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let args = json!({ "action": "list_apps" });
    let out = tool.call(&args.to_string()).await.unwrap();
    assert!(
        out.contains("Calculator"),
        "unexpected list_apps output: {out:?}"
    );
}

#[tokio::test]
async fn model_pin_is_set_on_first_gui_action() {
    use super::pin_registry::ComputerUsePinRegistry;

    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let args = json!({
        "action": "get_app_state",
        "app": "Calculator"
    });
    tool.call_with_execution_context(&args.to_string(), None, cu_facts("task-pin"))
        .await
        .unwrap();
    let pinned = ComputerUsePinRegistry::shared()
        .get("task-pin")
        .await
        .expect("expected model pin");
    assert_eq!(pinned, "gpt-4o");
}

#[test]
fn another_file_of_the_same_name_is_not_the_one_opened() {
    use std::path::Path;
    let ours = Path::new("/work/pond/test.png");
    let shows = |document| super::shows_file("test.png", document, ours);
    assert!(shows(Some(ours)));
    assert!(shows(None));
    assert!(!shows(Some(Path::new("/work/cars/test.png"))));
}

#[test]
fn consequential_subject_binds_the_exact_action() {
    let one = super::consequential_subject(
        "com.example.App",
        "Type text into Example",
        &json!({"action": "type_text", "text": "one"}),
    );
    let two = super::consequential_subject(
        "com.example.App",
        "Type text into Example",
        &json!({"action": "type_text", "text": "two"}),
    );
    assert_ne!(one, two);
    assert!(!one.contains("one"), "{one}");
    // Key order in the arguments does not matter.
    assert_eq!(
        one,
        super::consequential_subject(
            "com.example.App",
            "Type text into Example",
            &json!({"text": "one", "action": "type_text"}),
        )
    );
}

/// A click the run holds for the owner's answer is asked about beforehand,
/// with only the facts the approval step has (the task, but no model). It
/// was judged without them: "Create" in a template chooser was never asked
/// about, and then refused because nobody had answered.
#[tokio::test]
async fn a_confirming_click_is_asked_with_the_approval_steps_facts() {
    use crate::tools::traits::{ApprovalCall, OwnerApprovalNeed, ToolSemantics};
    use aidaemon_tools::semantics::ApprovalResponse;

    let dir = TempDir::new().unwrap();
    let config = ComputerUseConfig {
        enabled: true,
        ..Default::default()
    };
    let tool = test_tool(config, dir.path().to_path_buf()).await;
    let run_facts = cu_facts("task-create");
    let judge_facts = crate::tools::traits::ToolCallContext {
        session_id: run_facts.session_id.clone(),
        task_id: run_facts.task_id.clone(),
        ..Default::default()
    };
    let generation = tool
        .seats
        .of(&run_facts.session_id)
        .cache
        .lock()
        .await
        .store(
            super::cache::SnapshotKey {
                task_id: "task-create".into(),
                session_id: run_facts.session_id.clone(),
                bundle_id: "com.apple.calculator".into(),
            },
            super::types::AppSnapshot {
                generation: 0,
                bundle_id: "com.apple.calculator".into(),
                app_name: "Calculator".into(),
                pid: 4242,
                window_id: 99,
                window_title: String::new(),
                document: None,
                page: None,
                elements: vec![super::types::IndexedElement {
                    index: 17,
                    role: "AXButton".into(),
                    title: "Create".into(),
                    enabled: true,
                    interactive: true,
                    default_button: true,
                    ..Default::default()
                }],
                truncated: false,
                png: Vec::new(),
            },
        )
        .generation;
    for args in [
        json!({"action":"click","app":"Calculator","element_index":17,"snapshot_generation":generation}),
        json!({"action":"click","app":"Calculator","x":500,"y":950,"snapshot_generation":generation}),
    ] {
        let call = ApprovalCall::as_sent(&args);
        let need = tool.owner_approval_request(&call, &judge_facts).await;
        assert!(
            matches!(need, OwnerApprovalNeed::Ask(_)),
            "{args}: {need:?}"
        );
        let raw = args.to_string();
        let run = || aidaemon_tools::testing::call_with_facts(&tool, &raw, run_facts.clone());
        let refused = run().await.unwrap();
        assert!(refused.contains("none was given"), "{refused}");
        tool.record_owner_answer(&call, &judge_facts, Some(ApprovalResponse::AllowOnce))
            .await;
        let out = run().await.unwrap();
        assert!(!out.contains("none was given"), "{out}");
    }
}

#[tokio::test]
async fn a_file_opens_in_the_app_once_the_app_is_allowed() {
    use crate::tools::traits::ToolSemantics;
    let dir = TempDir::new().unwrap();
    let config = ComputerUseConfig {
        enabled: true,
        ..Default::default()
    };
    let harness = super::mock::MockHarness::new(config.clone());
    let opened = harness.opened.clone();
    let mut tool = test_tool(config, dir.path().to_path_buf()).await;
    tool.harness = std::sync::Arc::new(harness);
    let file = dir.path().join("model.blend");
    std::fs::write(&file, "synthetic").unwrap();
    let call = |file: &std::path::Path| {
        json!({"action":"launch_app","app":"Calculator","observe":"tree","file":file}).to_string()
    };
    let run = |args: String, session: &str| {
        let facts = crate::tools::traits::ToolCallContext {
            session_id: session.into(),
            ..cu_facts("task-file")
        };
        let tool = &tool;
        async move { aidaemon_tools::testing::call_with_facts(tool, &args, facts).await }
    };
    // Not allowed there: the app is refused before it gets the file.
    let out = run(call(&file), "telegram:2").await.unwrap();
    assert!(out.contains("owner's approval"), "{out}");
    assert!(opened.lock().unwrap().is_empty());

    let out = run(call(&file), "telegram:1").await.unwrap();
    assert!(out.contains("snapshot_generation="), "{out}");
    // This window never shows it, and the result says so.
    assert!(out.contains("[NOT CONFIRMED]"), "{out}");
    let mascot = std::path::Path::new("/tmp/synthetic/Mascot.blend");
    for (title, named) in [
        ("Mascot.blend - Modeler 5", true),
        ("Mascot", true),
        ("* Mascot.blend", true),
        ("Mascot-Polished.blend - Modeler 5", false),
        ("Untitled", false),
        ("", false),
    ] {
        assert_eq!(super::title_names(title, mascot), named, "{title}");
    }
    assert_eq!(
        *opened.lock().unwrap(),
        [(
            "com.apple.calculator".to_string(),
            file.canonicalize().unwrap()
        )]
    );

    // What cannot run is known before anyone is asked about it.
    let gone = tool
        .cannot_run(&call(&dir.path().join("gone")), &cu_facts("task-file"))
        .await;
    assert!(gone.unwrap().contains("no file"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o755)).unwrap();
        let program = tool.cannot_run(&call(&file), &cu_facts("task-file")).await;
        assert!(program.unwrap().contains("a program"));
    }
    let stale =
        json!({"action":"click","app":"Calculator","snapshot_generation":1,"element_index":99});
    assert!(
        tool.cannot_run(&stale.to_string(), &cu_facts("task-file"))
            .await
            .is_some()
    );
}

#[tokio::test]
async fn app_control_is_asked_through_the_kernel() {
    use crate::tools::traits::{ApprovalCall, OwnerApprovalNeed, ToolSemantics};
    use aidaemon_tools::semantics::{ApprovalResponse, GrantOffer, GrantScope};

    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    assert!(tool.dispatch_facts().keeps_own_grants);
    // `test_tool` approves Calculator for telegram:1 only.
    let facts = crate::tools::traits::ToolCallContext {
        session_id: "telegram:2".into(),
        ..cu_facts("task-kernel")
    };
    let args = json!({"action": "get_app_state", "app": "Calculator"});
    let raw = args.to_string();

    // Never approved: refused, not asked about inside the tool.
    let out = aidaemon_tools::testing::call_with_facts(&tool, &raw, facts.clone())
        .await
        .unwrap();
    assert!(out.contains("through the agent kernel"), "{out}");

    let OwnerApprovalNeed::Ask(request) = tool
        .owner_approval_request(&ApprovalCall::as_sent(&args), &facts)
        .await
    else {
        panic!("an app not approved in the session must ask");
    };
    assert!(
        request.summary.contains("com.apple.calculator"),
        "{}",
        request.summary
    );
    assert_eq!(
        tool.approval_grant(&ApprovalCall::as_sent(&args), &facts)
            .await,
        Some(GrantOffer::session(GrantScope::AppTarget {
            app: "com.apple.calculator".to_string()
        }))
    );

    // Allow Once covers one call.
    let run = aidaemon_tools::testing::call_through_kernel(
        &tool,
        &raw,
        facts.clone(),
        Some(ApprovalResponse::AllowOnce),
    )
    .await
    .unwrap();
    assert!(run.asked.is_some());
    assert!(
        !run.output.contains("through the agent kernel"),
        "{}",
        run.output
    );
    let out = aidaemon_tools::testing::call_with_facts(&tool, &raw, facts.clone())
        .await
        .unwrap();
    assert!(out.contains("through the agent kernel"), "{out}");

    // A decline keeps nothing.
    let run = aidaemon_tools::testing::call_through_kernel(
        &tool,
        &raw,
        facts.clone(),
        Some(ApprovalResponse::Deny),
    )
    .await
    .unwrap();
    assert!(run.asked.is_some());
    assert!(run.output.contains("Denied"), "{}", run.output);

    // Allow Session covers the session's later calls without a card.
    let run = aidaemon_tools::testing::call_through_kernel(
        &tool,
        &raw,
        facts.clone(),
        Some(ApprovalResponse::AllowSession),
    )
    .await
    .unwrap();
    assert!(run.asked.is_some());
    let run = aidaemon_tools::testing::call_through_kernel(
        &tool,
        &raw,
        facts.clone(),
        Some(ApprovalResponse::Deny),
    )
    .await
    .unwrap();
    assert!(run.asked.is_none(), "an approved session needs no card");
    assert!(
        !run.output.contains("through the agent kernel"),
        "{}",
        run.output
    );
}

/// A click in an app is covered by the app's approval: the first asks, the
/// session approval covers the next one, while a dialog's default button
/// and a point whose app cannot be identified ask every time.
#[tokio::test]
async fn clicks_in_an_approved_app_run_without_a_card() {
    use aidaemon_tools::semantics::{ApprovalResponse, GrantOffer, GrantScope};

    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    // `test_tool` approves Calculator for telegram:1 only.
    let facts = crate::tools::traits::ToolCallContext {
        session_id: "telegram:synthetic-app-scope".into(),
        ..cu_facts("task-app-scope")
    };
    let click = |x: f64, y: f64| {
        json!({
            "action": "click", "app": "Calculator",
            "snapshot_generation": 1, "x": x, "y": y
        })
        .to_string()
    };
    let through_kernel = |raw: String, response| {
        let tool = &tool;
        let facts = facts.clone();
        async move {
            aidaemon_tools::testing::call_through_kernel(tool, &raw, facts, Some(response))
                .await
                .unwrap()
        }
    };

    // The first click in the app asks for the app, with a session choice.
    let run = through_kernel(click(500.0, 500.0), ApprovalResponse::AllowSession).await;
    run.asked.expect("the first click in an app must ask");
    assert_eq!(
        run.offer,
        Some(GrantOffer::session(GrantScope::AppTarget {
            app: "com.apple.calculator".to_string()
        }))
    );
    assert!(
        !run.output.contains("through the agent kernel"),
        "{}",
        run.output
    );

    // The session approval covers the next click in the app.
    let run = through_kernel(click(400.0, 300.0), ApprovalResponse::Deny).await;
    assert!(run.asked.is_none(), "an approved app needs no card");
    assert!(
        !run.output.contains("through the agent kernel") && !run.output.contains("Denied"),
        "{}",
        run.output
    );

    // A sheet's default button in the same app still asks, once.
    let run = through_kernel(click(500.0, 950.0), ApprovalResponse::AllowOnce).await;
    run.asked.expect("a dialog's default button must ask");
    assert_eq!(run.offer, Some(GrantOffer::exact_call_once()));
    let run = through_kernel(click(500.0, 950.0), ApprovalResponse::Deny).await;
    assert!(run.asked.is_some(), "a default button asks every time");

    // A point whose app cannot be identified asks every time.
    let run = through_kernel(click(50.0, 50.0), ApprovalResponse::Deny).await;
    run.asked.expect("an unidentified app must ask");
    assert_eq!(run.offer, Some(GrantOffer::exact_call_once()));
}

#[tokio::test]
async fn activate_app_without_generation_succeeds() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let args = json!({
        "action": "activate_app",
        "app": "Calculator"
    });
    let outcome = tool
        .call_with_execution_context(&args.to_string(), None, cu_facts("task-activate"))
        .await
        .unwrap();
    assert!(
        !outcome.output.starts_with("Error:"),
        "activate_app should not require snapshot_generation: {}",
        outcome.output
    );
    assert!(outcome.output.contains("Calculator"));
}

#[tokio::test]
async fn activate_app_treats_zero_generation_as_omitted() {
    // Repro from live telemetry (2026-07-30): the model adapter serialized an
    // optional snapshot_generation as 0. Activation then tried to validate a
    // nonexistent generation and failed before it could recover a windowless
    // Calculator process.
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let args = json!({
        "action": "activate_app",
        "app": "Calculator",
        "snapshot_generation": 0
    });
    let outcome = tool
        .call_with_execution_context(&args.to_string(), None, cu_facts("task-activate-zero"))
        .await
        .unwrap();
    assert!(
        !outcome.output.starts_with("Error:"),
        "zero should mean no optional generation for activate_app: {}",
        outcome.output
    );
    assert!(outcome.output.contains("Calculator"));
}

#[tokio::test]
async fn missing_app_error_is_instructional() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let args = json!({
        "action": "click",
        "snapshot_generation": 1,
        "element_index": 2
    });
    let outcome = tool
        .call_with_execution_context(&args.to_string(), None, cu_facts("task-noapp"))
        .await
        .unwrap();
    assert!(
        outcome.output.contains("repeat the same call with app set"),
        "missing-app error should tell the model the literal next step: {}",
        outcome.output
    );
}

#[tokio::test]
async fn missing_generation_error_is_instructional() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let args = json!({
        "action": "click",
        "app": "Calculator",
        "element_index": 2
    });
    let outcome = tool
        .call_with_execution_context(&args.to_string(), None, cu_facts("task-nogen"))
        .await
        .unwrap();
    assert!(
        outcome
            .output
            .contains("copy the snapshot_generation value"),
        "missing-generation error should tell the model the literal next step: {}",
        outcome.output
    );
}

#[tokio::test]
async fn schema_documents_requirements_and_verification() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let schema = tool.schema();
    let description = schema["description"].as_str().unwrap();
    assert!(
        description.contains("before reporting success"),
        "tool description should require verifying state before claiming success: {description}"
    );
    let props = &schema["parameters"]["properties"];
    let app_desc = props["app"]["description"].as_str().unwrap();
    assert!(
        app_desc.contains("Required for every action except list_apps"),
        "app param should document when it is required: {app_desc}"
    );
    let gen_desc = props["snapshot_generation"]["description"]
        .as_str()
        .unwrap();
    assert!(
        gen_desc.contains("optional for activate_app"),
        "snapshot_generation should document the activate_app exemption: {gen_desc}"
    );
}

#[tokio::test]
async fn schema_includes_launch_app_action() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let schema = tool.schema();
    let actions = schema["parameters"]["properties"]["action"]["enum"]
        .as_array()
        .unwrap();
    assert!(
        actions.iter().any(|v| v == "launch_app"),
        "launch_app should be a documented action: {actions:?}"
    );
}

#[tokio::test]
async fn not_running_app_error_points_to_launch_app() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    // The mock only knows Calculator, so any other app resolves as "not running".
    let args = json!({
        "action": "get_app_state",
        "app": "Slack"
    });
    let outcome = tool
        .call_with_execution_context(&args.to_string(), None, cu_facts("task-notrunning"))
        .await
        .unwrap();
    assert!(
        outcome.output.contains("launch_app"),
        "a not-running app should tell the model to launch it instead of dead-ending: {}",
        outcome.output
    );
}

#[tokio::test]
async fn launch_app_returns_tree_for_running_app() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let args = json!({
        "action": "launch_app",
        "app": "Calculator"
    });
    let outcome = tool
        .call_with_execution_context(&args.to_string(), None, cu_facts("task-launch"))
        .await
        .unwrap();
    assert!(
        !outcome.output.starts_with("Error:"),
        "launch_app should succeed for a known app: {}",
        outcome.output
    );
    assert!(
        outcome.output.contains("snapshot_generation="),
        "launch_app should return an inspectable tree with a generation: {}",
        outcome.output
    );
    assert_eq!(outcome.metadata.attachments.len(), 1);
}

#[tokio::test]
async fn screenshot_does_not_invalidate_generation() {
    // Repro of the real failure: get_app_state -> screenshot -> type_text reusing
    // the generation get_app_state reported. A screenshot must NOT advance the
    // generation, so the mutation must not be rejected as stale.
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;

    // Fresh cache: the first get_app_state stores generation 1.
    let gs = json!({
        "action": "get_app_state",
        "app": "Calculator"
    });
    let gs_out = tool
        .call_with_execution_context(&gs.to_string(), None, cu_facts("task-shot"))
        .await
        .unwrap();
    assert!(gs_out.output.contains("snapshot_generation=1"));

    // A screenshot in between must report the current generation and not bump it.
    let shot = json!({
        "action": "screenshot",
        "app": "Calculator"
    });
    let shot_out = tool
        .call_with_execution_context(&shot.to_string(), None, cu_facts("task-shot"))
        .await
        .unwrap();
    assert!(
        !shot_out.output.starts_with("Error:"),
        "screenshot should succeed: {}",
        shot_out.output
    );
    assert!(
        shot_out.output.contains("snapshot_generation=1"),
        "screenshot should report the still-current generation: {}",
        shot_out.output
    );

    // Reusing generation 1 (what get_app_state reported) must still be valid.
    let tt = json!({
        "action": "type_text",
        "app": "Calculator",
        "snapshot_generation": 1,
        "text": "hello"
    });
    let tt_out = tool
        .call_with_execution_context(&tt.to_string(), None, cu_facts("task-shot"))
        .await
        .unwrap();
    assert!(
        !tt_out.output.contains("Stale"),
        "a screenshot must not invalidate the working generation: {}",
        tt_out.output
    );
}

#[tokio::test]
async fn type_text_by_descriptor_resolves_and_focuses() {
    // get_app_state then type_text targeting a field by element_title (not index).
    // The mock validates the resolved index exists, so success means the
    // descriptor resolved to a real element.
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let gs = json!({
        "action": "get_app_state",
        "app": "Calculator"
    });
    tool.call_with_execution_context(&gs.to_string(), None, cu_facts("task-desc"))
        .await
        .unwrap();

    // Mock snapshot has buttons titled "7" (index 1) and "+" (index 2).
    let tt = json!({
        "action": "type_text",
        "app": "Calculator",
        "snapshot_generation": 1,
        "element_title": "+",
        "text": "hi"
    });
    let out = tool
        .call_with_execution_context(&tt.to_string(), None, cu_facts("task-desc"))
        .await
        .unwrap();
    assert!(
        !out.output.starts_with("Error:"),
        "type_text by descriptor should resolve to a real element: {}",
        out.output
    );
}

#[tokio::test]
async fn descriptor_with_no_match_is_actionable() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let gs = json!({
        "action": "get_app_state",
        "app": "Calculator"
    });
    tool.call_with_execution_context(&gs.to_string(), None, cu_facts("task-nomatch"))
        .await
        .unwrap();

    let click = json!({
        "action": "click",
        "app": "Calculator",
        "snapshot_generation": 1,
        "element_title": "Nonexistent Button"
    });
    let out = tool
        .call_with_execution_context(&click.to_string(), None, cu_facts("task-nomatch"))
        .await
        .unwrap();
    assert!(
        out.output.contains("No interactive element matching"),
        "an unmatched descriptor should give an actionable error: {}",
        out.output
    );
}

#[tokio::test]
async fn schema_documents_descriptor_targeting() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let schema = tool.schema();
    let props = &schema["parameters"]["properties"];
    assert!(props.get("element_title").is_some(), "element_title param");
    assert!(props.get("element_role").is_some(), "element_role param");
    assert!(props.get("occurrence").is_some(), "occurrence param");
    let text_desc = props["text"]["description"].as_str().unwrap();
    assert!(
        text_desc.contains("element_title") || text_desc.contains("focus"),
        "text description should explain focusing the target field: {text_desc}"
    );
}

#[tokio::test]
async fn scroll_without_a_target_element_succeeds() {
    // "scroll the page" — no element_index/descriptor — must work now.
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let gs = json!({
        "action": "get_app_state",
        "app": "Calculator"
    });
    tool.call_with_execution_context(&gs.to_string(), None, cu_facts("task-scroll"))
        .await
        .unwrap();

    let scroll = json!({
        "action": "scroll",
        "app": "Calculator",
        "snapshot_generation": 1,
        "direction": "down"
    });
    let out = tool
        .call_with_execution_context(&scroll.to_string(), None, cu_facts("task-scroll"))
        .await
        .unwrap();
    assert!(
        !out.output.contains("requires element_index"),
        "scroll should no longer require an element target: {}",
        out.output
    );
    assert!(!out.output.starts_with("Error:"), "{}", out.output);
}

#[tokio::test]
async fn click_with_no_target_change_is_flagged_for_verification() {
    // The mock click never changes the clicked element's role/title, so the
    // element-specific verifier should warn that the target did not change —
    // exactly the signal that catches a web Like that silently did nothing.
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let gs = json!({
        "action": "get_app_state",
        "app": "Calculator"
    });
    tool.call_with_execution_context(&gs.to_string(), None, cu_facts("task-verify"))
        .await
        .unwrap();

    let click = json!({
        "action": "click",
        "app": "Calculator",
        "snapshot_generation": 1,
        "element_index": 1
    });
    let out = tool
        .call_with_execution_context(&click.to_string(), None, cu_facts("task-verify"))
        .await
        .unwrap();
    assert!(
        out.output.contains("[VERIFY]"),
        "a click whose target element is unchanged should be flagged: {}",
        out.output
    );
}

#[tokio::test]
async fn repeated_identical_click_is_cautioned() {
    // Clicking the same element twice with no get_app_state in between (the
    // pattern that can toggle a Like back off) appends a caution.
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let mk = |generation: u64| {
        json!({
            "action": "click",
            "app": "Calculator",
            "snapshot_generation": generation,
            "element_index": 1
        })
    };
    let gs = json!({
        "action": "get_app_state",
        "app": "Calculator"
    });
    tool.call_with_execution_context(&gs.to_string(), None, cu_facts("task-dup"))
        .await
        .unwrap();

    let first = tool
        .call_with_execution_context(&mk(1).to_string(), None, cu_facts("task-dup"))
        .await
        .unwrap();
    assert!(
        !first.output.contains("[NOTE]"),
        "first click should not be cautioned: {}",
        first.output
    );
    let second = tool
        .call_with_execution_context(&mk(2).to_string(), None, cu_facts("task-dup"))
        .await
        .unwrap();
    assert!(
        second.output.contains("[NOTE]") && second.output.contains("UNDO"),
        "repeating the same click should be cautioned: {}",
        second.output
    );
}

#[tokio::test]
async fn results_carry_the_gui_task_anchor() {
    // Every computer_use result reminds the model to emit a computer_use call
    // (not narrate it in a file) — the fix for the observed derailment.
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let args = json!({
        "action": "get_app_state",
        "app": "Calculator"
    });
    let out = tool
        .call_with_execution_context(&args.to_string(), None, cu_facts("task-anchor"))
        .await
        .unwrap();
    assert!(
        out.output.contains("[NEXT]") && out.output.contains("computer_use call"),
        "result should carry the GUI task anchor: {}",
        out.output
    );
}

#[tokio::test]
async fn mutation_budget_blocks_after_limit() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            max_mutating_actions: 1,
            ..Default::default()
        },
        dir.path().to_path_buf(),
    )
    .await;
    let inspect = json!({
        "action": "get_app_state",
        "app": "Calculator"
    });
    tool.call_with_execution_context(&inspect.to_string(), None, cu_facts("task-budget"))
        .await
        .unwrap();

    let click = |generation: u64, index: u32| {
        json!({
            "action": "click",
            "app": "Calculator",
            "snapshot_generation": generation,
            "element_index": index
        })
    };

    let first = tool
        .call_with_execution_context(&click(1, 1).to_string(), None, cu_facts("task-budget"))
        .await
        .unwrap();
    assert!(!first.output.contains("budget exceeded"));

    let second = tool
        .call_with_execution_context(&click(2, 2).to_string(), None, cu_facts("task-budget"))
        .await
        .unwrap();
    assert!(second.output.contains("budget exceeded"));
}

#[tokio::test]
async fn accessibility_only_works_without_a_vision_provider() {
    let dir = TempDir::new().unwrap();
    let mut tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().into(),
    )
    .await;
    let mut facts = cu_facts("text-only-computer");
    facts.provider_kind = Some("Anthropic".into());
    facts.model = Some("example-text-model".into());
    facts.model_chain = None;
    for args in [
        json!({"action":"get_app_state","app":"Calculator"}),
        json!({"action":"click","app":"Calculator","element_title":"7","snapshot_generation":1}),
    ] {
        let out = tool
            .call_with_execution_context(&args.to_string(), None, facts.clone())
            .await
            .unwrap();
        assert!(
            out.output.contains("snapshot_generation="),
            "{}",
            out.output
        );
        assert!(out.metadata.attachments.is_empty());
    }
    assert!(tool.pins.get("text-only-computer").await.is_none());
    tool.vision.enabled = false;
    for args in [
        json!({"action":"screenshot","app":"Calculator","observe":"image"}),
        json!({"action":"click","app":"Calculator","x":400,"y":400}),
        json!({"action":"get_app_state","app":"Calculator","observe":"image"}),
    ] {
        let out = tool
            .call_with_execution_context(&args.to_string(), None, facts.clone())
            .await
            .unwrap();
        assert!(out.output.contains("needs image support"), "{}", out.output);
    }
    assert_eq!(
        tool.approval_state
            .mutations_used("text-only-computer")
            .await,
        1
    );
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    // The owner can have a picture this model cannot see, and it is told so.
    let out = tool
        .call_with_execution_context(
            &json!({"action":"screenshot","app":"Calculator"}).to_string(),
            None,
            facts,
        )
        .await
        .unwrap();
    assert!(out.output.contains("sent to the chat"), "{}", out.output);
    assert!(out.output.contains("cannot see images"), "{}", out.output);
    assert_eq!(out.metadata.attachments.len(), 1);
    assert!(tool.pins.get("text-only-computer").await.is_none());
}

#[tokio::test]
async fn tree_observation_cannot_verify_coordinates() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().into(),
    )
    .await;
    let task = "tree-after-coordinate";
    tool.pins.pin(task, "gpt-4o").await;
    tool.pins.mark_unverified_coordinate_click(task).await;
    for mode in ["tree", "image"] {
        let args = json!({"action":"get_app_state","app":"Calculator","observe":mode});
        let out = tool
            .call_with_execution_context(&args.to_string(), None, cu_facts(task))
            .await
            .unwrap();
        assert_eq!(out.metadata.attachments.is_empty(), mode == "tree");
        assert_eq!(
            tool.pins.has_unverified_coordinate_click(task).await,
            mode == "tree"
        );
    }
    tool.pins.clear_task(task).await;
}

#[tokio::test]
async fn batch_checks_approval_generation_budget_and_refreshes_once() {
    let dir = TempDir::new().unwrap();
    let mut tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            max_mutating_actions: 2,
            ..Default::default()
        },
        dir.path().into(),
    )
    .await;
    let task = "batch-limits";
    let inspect = json!({"action":"get_app_state","app":"Calculator","observe":"tree"});
    let mut batch = json!({"action":"batch","app":"Calculator","snapshot_generation":2,"actions":[
        {"action":"press_key","key":"Command+f"},
        {"action":"wait_for","element_role":"AXSearchField"},
        {"action":"type_text","text":"example"}
    ]});
    tool.call_with_execution_context(&inspect.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    let future = tool
        .call_with_execution_context(&batch.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(future.output.contains("exact current app snapshot"));
    batch["snapshot_generation"] = json!(1);
    tool.approval_state = super::ApprovalState::new();
    let refused = tool
        .call_with_execution_context(&batch.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(refused.output.starts_with("Error:"), "{}", refused.output);
    assert_eq!(tool.approval_state.mutations_used(task).await, 0);
    tool.approval_state
        .approve_all_for_test("telegram:1", "com.apple.calculator")
        .await;
    let ok = tool
        .call_with_execution_context(&batch.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(ok.output.contains("snapshot_generation=2"), "{}", ok.output);
    assert_eq!(ok.metadata.attachments.len(), 1);
    assert_eq!(tool.approval_state.mutations_used(task).await, 2);
    batch["snapshot_generation"] = json!(2);
    let over = tool
        .call_with_execution_context(&batch.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(over.output.contains("budget exceeded"), "{}", over.output);
    assert_eq!(tool.approval_state.mutations_used(task).await, 2);
    tool.pins.clear_task(task).await;
}

/// A submission in a window this task never looked at sends nothing and comes
/// back with that window's state, to be sent again against it.
#[tokio::test]
async fn an_unseen_window_is_shown_before_anything_is_sent_to_it() {
    use crate::tools::traits::ToolSemantics;
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().into(),
    )
    .await;
    let send = json!({"action":"batch","app":"com.apple.calculator","actions":[
        {"action":"type_text","text":"hello"},
        {"action":"press_key","key":"Return"}
    ]})
    .to_string();
    let refused = tool
        .call_with_execution_context(&send, None, cu_facts("unseen"))
        .await
        .unwrap();
    assert!(refused.output.starts_with("Error:"), "{}", refused.output);
    assert!(refused.output.contains("Nothing was typed or sent"));
    assert!(refused.output.contains("snapshot_generation=1"));
    assert!(refused.output.contains("AXButton"), "{}", refused.output);
    assert_eq!(tool.approval_state.mutations_used("unseen").await, 0);
    // The safety check is told which app the identifier is, and what the
    // call does there.
    assert_eq!(
        tool.call_target(&send).await.as_deref(),
        Some(
            "the app Calculator (com.apple.calculator). In words, names as the app shows \
             them: type “hello” and press Return in Calculator"
        )
    );
}

#[tokio::test]
async fn intermediate_image_is_one_shot_scoped_and_never_a_file() {
    use crate::tools::traits::ToolSemantics;
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().into(),
    )
    .await;
    let task = "transient-image";
    let facts = cu_facts(task);
    let session = &facts.session_id;
    let inspect = json!({"action":"get_app_state","app":"Calculator"}).to_string();
    let out = tool
        .call_with_execution_context(&inspect, None, facts.clone())
        .await
        .unwrap();
    let attachment = &out.metadata.attachments[0];
    assert!(attachment.local_path.is_empty());
    let id = attachment.resource_id.as_deref().unwrap();
    assert!(tool.pins.take_frame(task, "other", id).await.is_none());
    assert!(tool.pins.take_frame("other", session, id).await.is_none());
    assert!(tool.pins.take_frame(task, session, "stale").await.is_none());
    let bytes = tool.pins.take_frame(task, session, id).await.unwrap();
    assert_eq!(bytes.len() as u64, attachment.size_bytes);
    assert!(tool.pins.take_frame(task, session, id).await.is_none());
    let next = tool
        .call_with_execution_context(&inspect, None, facts.clone())
        .await
        .unwrap();
    let pending = next.metadata.attachments[0].resource_id.as_deref().unwrap();
    tool.on_task_end(task, session).await.unwrap();
    assert!(tool.pins.take_frame(task, session, pending).await.is_none());
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    let capture = json!({"action":"screenshot","app":"Calculator"}).to_string();
    let out = tool
        .call_with_execution_context(&capture, None, facts.clone())
        .await
        .unwrap();
    assert!(std::path::Path::new(&out.metadata.attachments[0].local_path).is_file());
    tool.on_task_end(task, session).await.unwrap();
}

#[tokio::test]
async fn changes_are_bound_to_the_latest_generation_and_skip_pixels() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().into(),
    )
    .await;
    let task = "desktop-changes";
    let mut args = json!({"action":"get_app_state","app":"Calculator","observe":"tree"});
    tool.call_with_execution_context(&args.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    args["observe"] = json!("changes");
    args["snapshot_generation"] = json!(1);
    let diff = tool
        .call_with_execution_context(&args.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(
        diff.output
            .contains("changes_since=1 snapshot_generation=2")
    );
    assert!(diff.output.contains("No accessibility changes observed"));
    assert!(diff.metadata.attachments.is_empty());
    let stale = tool
        .call_with_execution_context(&args.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(stale.output.contains("exact latest snapshot_generation"));
}

#[tokio::test(start_paused = true)]
async fn interrupted_batch_invalidates_old_indices() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            action_timeout_secs: 1,
            ..Default::default()
        },
        dir.path().into(),
    )
    .await;
    let task = "interrupted-batch";
    let inspect = json!({"action":"get_app_state","app":"Calculator","observe":"tree"});
    tool.call_with_execution_context(&inspect.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    let batch = json!({"action":"batch","app":"Calculator","snapshot_generation":1,"observe":"tree","actions":[
        {"action":"press_key","key":"Down"},
        {"action":"wait_for","element_role":"AXSearchField"}
    ]});
    let stopped = tool
        .call_with_execution_context(&batch.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(
        stopped.output.contains("step 2 of 2 after 1 completed"),
        "{}",
        stopped.output
    );
    let replay = tool
        .call_with_execution_context(&batch.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(replay.output.contains("No snapshot"), "{}", replay.output);
    assert_eq!(tool.approval_state.mutations_used(task).await, 1);
}

/// A request that names its own keys needs no look first: the batch brings
/// the app forward, reads it, acts, and confirms what the app shows.
#[tokio::test]
async fn a_batch_without_a_generation_looks_for_itself() {
    let dir = TempDir::new().unwrap();
    let mut tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().into(),
    )
    .await;
    let task = "look-first-batch";
    let batch = json!({"action":"batch","app":"Calculator","observe":"tree","expect":"78","actions":[
        {"action":"press_key","key":"7"},
        {"action":"press_key","key":"8"}
    ]});
    // The app is read and driven only once it is approved.
    tool.approval_state = super::ApprovalState::new();
    let call = batch.to_string();
    let refused = tool
        .call_with_execution_context(&call, None, cu_facts(task))
        .await
        .unwrap();
    assert!(refused.output.starts_with("Error:"), "{}", refused.output);
    assert_eq!(tool.approval_state.mutations_used(task).await, 0);
    tool.approval_state
        .approve_all_for_test("telegram:1", "com.apple.calculator")
        .await;

    let first = tool
        .call_with_execution_context(&call, None, cu_facts(task))
        .await
        .unwrap()
        .output;
    assert!(first.contains("[CONFIRMED]"), "{first}");
    // Generation 1 was activation. The matching tree read is generation 2,
    // and must be reused for the receipt instead of taking a third snapshot.
    assert!(first.contains("snapshot_generation=2"), "{first}");
    assert!(first.contains("get_app_state after input"), "{first}");
    assert!(first.contains("Verification complete"), "{first}");
    assert!(!first.contains(super::GUI_TASK_ANCHOR));
    assert!(first.contains("[before this input]"), "{first}");
    assert!(first.contains("AXStaticText \"78\""), "{first}");
    // Two keys, and bringing the app forward.
    assert_eq!(tool.approval_state.mutations_used(task).await, 3);

    // Keys added to what was there do not make the expected text.
    let second = tool
        .call_with_execution_context(&call, None, cu_facts(task))
        .await
        .unwrap()
        .output;
    assert!(second.contains("[NOT CONFIRMED]"), "{second}");
    assert!(second.contains(super::GUI_TASK_ANCHOR));
    assert!(!second.contains("Verification complete"));
    assert!(second.contains("AXStaticText \"7878\""), "{second}");
    tool.pins.clear_task(task).await;
}

/// Clear, type and Return is one call, and its confirmed result is the answer.
#[tokio::test]
async fn a_button_a_calculation_and_return_answer_in_one_call() {
    let dir = TempDir::new().unwrap();
    let config = ComputerUseConfig {
        enabled: true,
        ..Default::default()
    };
    let tool = test_tool(config, dir.path().into()).await;
    let task = "clear-and-calculate";
    let look = json!({"action":"get_app_state","app":"Calculator","observe":"tree"});
    tool.call_with_execution_context(&look.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    let batch = json!({"action":"batch","app":"Calculator","observe":"tree",
    "snapshot_generation":1,"expect":"78","reply":"78","actions":[
        {"action":"click","element_title":"+"},
        {"action":"press_key","key":"78"},
        {"action":"press_key","key":"Return"}
    ]});
    let out = tool
        .call_with_execution_context(&batch.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(out.output.contains("[CONFIRMED]"), "{}", out.output);
    assert_eq!(out.metadata.ready_reply.as_deref(), Some("78"));
    assert_eq!(tool.approval_state.mutations_used(task).await, 4);
    // The same again: the click took the old result away, so it is new.
    let look = tool
        .call_with_execution_context(&look.to_string(), None, cu_facts(task))
        .await
        .unwrap()
        .output;
    assert!(look.contains("AXStaticText \"78\""), "{look}");
    let mut again = batch;
    again["snapshot_generation"] = json!(4);
    let out = tool
        .call_with_execution_context(&again.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(out.output.contains("[CONFIRMED]"), "{}", out.output);
    assert_eq!(out.metadata.ready_reply.as_deref(), Some("78"));
    tool.pins.clear_task(task).await;
}

#[tokio::test]
async fn focused_replacement_is_an_approved_mutation_and_never_global_select_all() {
    let dir = TempDir::new().unwrap();
    let mut tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            max_mutating_actions: 2,
            ..Default::default()
        },
        dir.path().into(),
    )
    .await;
    let task = "focused-edit";
    let args = json!({
        "action":"batch","app":"Calculator","observe":"tree",
        "actions":[
            {"action":"press_key","key":"Command+a"},
            {"action":"type_text","text":"Orbit 789"}
        ]
    })
    .to_string();
    tool.approval_state = super::ApprovalState::new();
    let denied = tool
        .call_with_execution_context(&args, None, cu_facts(task))
        .await
        .unwrap();
    assert!(denied.output.starts_with("Error:"));
    assert_eq!(tool.approval_state.mutations_used(task).await, 0);
    tool.approval_state
        .approve_all_for_test("telegram:1", "com.apple.calculator")
        .await;
    // The test desktop has no focused editor. Refuse even with an app grant.
    let stopped = tool
        .call_with_execution_context(&args, None, cu_facts(task))
        .await
        .unwrap();
    assert!(
        stopped.output.contains("step 1 of 2 after 0 completed"),
        "{}",
        stopped.output
    );
    assert!(!stopped.output.contains("[CONFIRMED]"));
    assert_eq!(tool.approval_state.mutations_used(task).await, 2);
    let key = super::cache::SnapshotKey {
        task_id: task.into(),
        session_id: "telegram:1".into(),
        bundle_id: "com.apple.calculator".into(),
    };
    let seat = tool.seats.of("telegram:1");
    assert!(seat.cache.lock().await.current_generation(&key).is_none());
}

#[tokio::test]
async fn confirmed_display_preserves_requested_image_and_pending_click_check() {
    let dir = TempDir::new().unwrap();
    let tool = test_tool(
        ComputerUseConfig {
            enabled: true,
            ..Default::default()
        },
        dir.path().into(),
    )
    .await;
    let task = "batch-with-earlier-click";
    tool.pins.pin(task, "gpt-4o").await;
    tool.pins.mark_unverified_coordinate_click(task).await;
    let batch = json!({"action":"batch","app":"Calculator","observe":"image","expect":"78","reply":"78","actions":[
        {"action":"press_key","key":"7"},
        {"action":"press_key","key":"8"}
    ]});
    let out = tool
        .call_with_execution_context(&batch.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(out.output.contains("[CONFIRMED]"), "{}", out.output);
    assert_eq!(out.metadata.attachments.len(), 1);
    assert!(out.output.contains(super::GUI_TASK_ANCHOR));
    assert!(tool.pins.has_unverified_coordinate_click(task).await);
    assert!(out.finish.is_none());
    assert!(out.metadata.ready_reply.is_none());
    let next = json!({"action":"batch","app":"Calculator","observe":"tree","expect":"7878","reply":"7878",
        "actions":[{"action":"press_key","key":"78"}]});
    let out = tool
        .call_with_execution_context(&next.to_string(), None, cu_facts(task))
        .await
        .unwrap();
    assert!(out.output.contains("[CONFIRMED]"), "{}", out.output);
    assert!(out.metadata.ready_reply.is_none());
    assert!(tool.pins.has_unverified_coordinate_click(task).await);
    tool.pins.clear_task(task).await;
}

/// Reading a page in a browser proves a check of that page: the receipt names
/// it, on a look and on input alike.
#[tokio::test]
async fn a_look_at_a_web_page_names_the_page() {
    use crate::tools::traits::ToolTargetHintKind;
    let dir = TempDir::new().unwrap();
    let config = ComputerUseConfig {
        enabled: true,
        ..Default::default()
    };
    let harness = super::mock::MockHarness::new(config.clone());
    *harness.page.lock().unwrap() = Some("https://example.com/zinc".into());
    let mut tool = test_tool(config, dir.path().to_path_buf()).await;
    tool.harness = std::sync::Arc::new(harness);
    for call in [
        json!({"action":"get_app_state","app":"Calculator","observe":"tree"}),
        json!({"action":"batch","app":"Calculator","observe":"tree","actions":[
            {"action":"press_key","key":"7"},{"action":"press_key","key":"8"}]}),
    ] {
        let out = tool
            .call_with_execution_context(&call.to_string(), None, cu_facts("task-page"))
            .await
            .unwrap();
        let hints = &out.metadata.semantics.target_hints;
        assert!(
            matches!(hints.as_slice(), [hint] if hint.kind == ToolTargetHintKind::Url
                && hint.value == "https://example.com/zinc"),
            "{call}: {} {hints:?}",
            out.output
        );
    }
}
