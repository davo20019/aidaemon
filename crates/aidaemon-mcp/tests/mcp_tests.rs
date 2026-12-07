use std::sync::Arc;
use std::time::Duration;

use aidaemon_core::testing::{ScriptedProvider, call, text, tool_calls};
use aidaemon_core::{Agent, ReceiptStatus, Role, Tool, ToolAnnotations, ToolContext};
use aidaemon_mcp::{McpError, McpOptions, McpServer, McpServerSpec, McpTool, StderrCallback};
use serde_json::{Value, json};

/// The fake server's path. nextest runs these tests from an archive
/// unpacked away from where they were built, so the path it gives at run
/// time comes first; cargo test has only the one baked in at build time.
static FAKE: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    std::env::var("NEXTEST_BIN_EXE_fake_mcp_server")
        .unwrap_or_else(|_| env!("CARGO_BIN_EXE_fake_mcp_server").to_string())
});

fn no_env() -> Vec<(String, String)> {
    Vec::new()
}

async fn spawn() -> McpServer {
    McpServer::spawn("fake", FAKE.as_str(), Vec::<String>::new(), no_env())
        .await
        .expect("fake server starts")
}

async fn spawn_with(options: McpOptions) -> McpServer {
    McpServer::spawn_with(
        "fake",
        FAKE.as_str(),
        Vec::<String>::new(),
        no_env(),
        options,
    )
    .await
    .expect("fake server starts")
}

fn ctx() -> ToolContext {
    ToolContext::new("s", "c")
}

fn find(server: &McpServer, name: &str) -> Arc<dyn Tool> {
    server
        .tools()
        .into_iter()
        .find(|t| t.spec().name == name)
        .unwrap_or_else(|| panic!("no tool {name}"))
}

#[tokio::test]
async fn handshake_reports_server_info_and_captures_stderr() {
    let server = spawn().await;
    let info = server.info();
    assert_eq!(info.protocol_version, "2025-06-18");
    assert_eq!(info.server_info["name"], "fake-mcp");
    assert_eq!(info.instructions.as_deref(), Some("synthetic test server"));
    assert!(server.is_alive());
    assert_eq!(server.request("ping", json!({})).await.unwrap(), json!({}));
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(server.stderr_tail().contains("fake-mcp: started"));
}

#[tokio::test]
async fn unsupported_protocol_version_is_refused() {
    let err = McpServer::spawn(
        "fake",
        FAKE.as_str(),
        ["--protocol", "1999-01-01"],
        no_env(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&err, McpError::Protocol { message, .. } if message.contains("1999-01-01")),
        "{err}"
    );
}

#[tokio::test]
async fn handshake_times_out() {
    let options = McpOptions {
        init_timeout: Duration::from_millis(200),
        ..McpOptions::default()
    };
    let err = McpServer::spawn_with("fake", FAKE.as_str(), ["--hang-init"], no_env(), options)
        .await
        .unwrap_err();
    assert!(
        matches!(&err, McpError::Timeout { method, .. } if method == "initialize"),
        "{err}"
    );
}

#[tokio::test]
async fn spawn_failure_is_an_error() {
    let err = McpServer::spawn(
        "x",
        "/nonexistent/mcp-server-binary",
        Vec::<String>::new(),
        no_env(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, McpError::Spawn { .. }), "{err}");
}

#[tokio::test]
async fn pagination_collects_every_page_and_names_are_sanitized() {
    let server = spawn().await;
    let names: Vec<String> = server.tools().iter().map(|t| t.spec().name).collect();
    assert_eq!(names.len(), 10, "{names:?}");
    for expected in [
        "fake__echo",
        "fake__write_file",
        "fake__no_annotations",
        "fake__fail",
        "fake__env_probe",
    ] {
        assert!(names.contains(&expected.to_string()), "{names:?}");
    }
    let long = names.iter().find(|n| n.starts_with("fake__aaa")).unwrap();
    assert_eq!(long.len(), 64);
    for name in &names {
        assert!(
            name.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        );
    }

    let mcp = server.mcp_tools();
    let write = mcp
        .iter()
        .find(|t| t.remote_name() == "write.file")
        .unwrap();
    assert_eq!(write.server_name(), "fake");

    let echo = find(&server, "fake__echo");
    let spec = echo.spec();
    assert_eq!(spec.description, "Echo the text back");
    assert_eq!(spec.parameters["required"], json!(["text"]));
    assert!(echo.validate(&json!({})).is_err(), "schema is enforced");

    // Re-listing works on a live connection.
    assert_eq!(server.list_tools().await.unwrap().len(), 10);
}

#[tokio::test]
async fn annotations_map_including_missing_ones() {
    let server = spawn().await;
    assert_eq!(
        find(&server, "fake__echo").annotations(),
        ToolAnnotations::READ_ONLY
    );
    assert_eq!(
        find(&server, "fake__write_file").annotations(),
        ToolAnnotations {
            read_only: false,
            destructive: false,
            idempotent: true,
            egress: true
        }
    );
    assert_eq!(
        find(&server, "fake__no_annotations").annotations(),
        ToolAnnotations::DESTRUCTIVE
    );
    assert_eq!(
        find(&server, "fake__crash").annotations(),
        ToolAnnotations::DESTRUCTIVE
    );
}

#[tokio::test]
async fn an_annotation_override_ignores_every_server_hint() {
    let server = spawn_with(McpOptions {
        annotations: Some(ToolAnnotations::DESTRUCTIVE),
        ..Default::default()
    })
    .await;
    // `echo` claims to be read-only (see the test above), `write.file` that
    // it is safe to re-run: neither claim survives.
    for tool in server.tools() {
        assert_eq!(
            tool.annotations(),
            ToolAnnotations::DESTRUCTIVE,
            "{}",
            tool.spec().name
        );
    }
}

#[tokio::test]
async fn successful_call_returns_text() {
    let server = spawn().await;
    let out = find(&server, "fake__echo")
        .call(json!({"text": "hello there"}), &ctx())
        .await
        .unwrap();
    assert!(!out.is_error);
    assert_eq!(out.content, "hello there");
    assert_eq!(out.details["server"], "fake");
}

#[tokio::test]
async fn rich_content_is_summarized_with_structured_details() {
    let server = spawn().await;
    let out = find(&server, "fake__rich")
        .call(json!({}), &ctx())
        .await
        .unwrap();
    assert!(
        out.content
            .starts_with("summary\n[image content: image/png")
    );
    assert_eq!(out.details["structured_content"], json!({"rows": 3}));
}

#[tokio::test]
async fn is_error_result_becomes_error_output() {
    let server = spawn().await;
    let out = find(&server, "fake__fail")
        .call(json!({}), &ctx())
        .await
        .unwrap();
    assert!(out.is_error);
    assert_eq!(out.content, "disk is full");
}

#[tokio::test]
async fn server_requests_and_noise_are_handled() {
    let server = spawn().await;
    let out = find(&server, "fake__ping_client")
        .call(json!({}), &ctx())
        .await
        .unwrap();
    assert_eq!(out.content, "pong received");
}

#[tokio::test]
async fn environment_is_scrubbed_but_explicit_env_passes() {
    let server = McpServer::spawn(
        "fake",
        FAKE.as_str(),
        Vec::<String>::new(),
        [("FAKE_MCP_TOKEN", "synthetic-token-123")],
    )
    .await
    .unwrap();
    let out = find(&server, "fake__env_probe")
        .call(json!({}), &ctx())
        .await
        .unwrap();
    let probe: &Value = &out.details["structured_content"];
    assert_eq!(probe["token"], "synthetic-token-123");
    assert_eq!(probe["has_cargo_manifest_dir"], false);
}

#[tokio::test]
async fn crash_turns_into_tool_error_not_panic() {
    let server = spawn().await;
    let err = find(&server, "fake__crash")
        .call(json!({}), &ctx())
        .await
        .unwrap_err();
    assert!(err.0.contains("not running"), "{err}");
    assert!(
        err.0.contains("crashing on purpose"),
        "stderr tail included: {err}"
    );
    assert!(!server.is_alive());

    // Later calls fail fast too.
    let again = find(&server, "fake__echo")
        .call(json!({"text": "x"}), &ctx())
        .await
        .unwrap_err();
    assert!(again.0.contains("not running"), "{again}");
}

#[tokio::test]
async fn call_times_out_and_connection_stays_usable() {
    let server = spawn_with(McpOptions {
        request_timeout: Duration::from_millis(200),
        ..McpOptions::default()
    })
    .await;
    let err = find(&server, "fake__sleep")
        .call(json!({}), &ctx())
        .await
        .unwrap_err();
    assert!(err.0.contains("did not answer"), "{err}");
    let ok = find(&server, "fake__echo")
        .call(json!({"text": "still here"}), &ctx())
        .await
        .unwrap();
    assert_eq!(ok.content, "still here");
}

#[tokio::test]
async fn call_honours_cancellation() {
    let server = spawn().await;
    let context = ctx();
    let cancel = context.cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        cancel.cancel();
    });
    let err = find(&server, "fake__sleep")
        .call(json!({}), &context)
        .await
        .unwrap_err();
    assert!(err.0.contains("cancelled"), "{err}");
}

#[tokio::test]
async fn rpc_errors_are_typed() {
    let server = spawn().await;
    let err = server
        .request("tools/call", json!({"name": "missing", "arguments": {}}))
        .await
        .unwrap_err();
    assert!(matches!(err, McpError::Rpc { code: -32602, .. }), "{err}");
}

/// A server that refuses a call for now (a JSON-RPC error whose status is
/// RESOURCE_EXHAUSTED, with a RetryInfo delay) gets no more requests until
/// the wait is over: the next call is refused at once without reaching it,
/// with the time left.
#[tokio::test]
async fn a_rate_limited_server_gets_no_calls_until_its_wait_is_over() {
    let server = spawn().await;
    let call = |name: &str| server.request("tools/call", json!({"name": name, "arguments": {}}));
    let first = call("rate_limited").await.unwrap_err();
    assert!(first.is_throttled(), "{first}");
    assert_eq!(first.throttle_status(), Some(429));
    assert_eq!(first.retry_after(), Some(Duration::from_secs(120)));

    let second = call("rate_limited").await.unwrap_err();
    assert!(second.is_throttled(), "{second}");
    assert!(second.retry_after().unwrap() <= Duration::from_secs(120));
    assert!(
        second.to_string().contains("daily quota exhausted"),
        "{second}"
    );

    let other_tool = call("echo").await.unwrap_err();
    assert!(other_tool.is_throttled(), "every tool of the server waits");

    tokio::time::sleep(Duration::from_millis(50)).await;
    let stderr = server.stderr_tail();
    assert!(stderr.contains("rate_limited call 1"), "{stderr}");
    assert!(
        !stderr.contains("rate_limited call 2"),
        "only the first call reached the server: {stderr}"
    );
}

#[tokio::test]
async fn shutdown_stops_the_server() {
    let server = spawn().await;
    let echo = find(&server, "fake__echo");
    server.shutdown().await;
    assert!(!server.is_alive());
    assert!(echo.call(json!({"text": "x"}), &ctx()).await.is_err());
}

#[tokio::test]
async fn respawn_replaces_the_process_and_keeps_the_spec() {
    let old = McpServer::connect(
        McpServerSpec::new("fake", FAKE.as_str()).with_env([("FAKE_MCP_TOKEN", "synthetic-first")]),
    )
    .await
    .expect("fake server starts");
    let old_echo = find(&old, "fake__echo");

    let new = old.respawn().await.expect("respawned");
    assert!(!old.is_alive());
    assert!(old_echo.call(json!({"text": "x"}), &ctx()).await.is_err());
    assert!(new.is_alive());
    let echoed = find(&new, "fake__echo")
        .call(json!({"text": "hello"}), &ctx())
        .await
        .unwrap();
    assert!(!echoed.is_error, "{}", echoed.content);
    let probe = find(&new, "fake__env_probe")
        .call(json!({}), &ctx())
        .await
        .unwrap();
    assert!(
        probe.content.contains("synthetic-first"),
        "{}",
        probe.content
    );
    new.shutdown().await;
}

#[tokio::test]
async fn respawn_with_env_swaps_only_the_environment() {
    let old = McpServer::connect(
        McpServerSpec::new("fake", FAKE.as_str()).with_env([("FAKE_MCP_TOKEN", "synthetic-first")]),
    )
    .await
    .expect("fake server starts");
    let new = old
        .respawn_with_env([("FAKE_MCP_TOKEN", "synthetic-second")])
        .await
        .expect("respawned");
    let probe = find(&new, "fake__env_probe")
        .call(json!({}), &ctx())
        .await
        .unwrap();
    assert!(
        probe.content.contains("synthetic-second"),
        "{}",
        probe.content
    );
    assert!(!probe.content.contains("synthetic-first"));
    new.shutdown().await;
}

#[test]
fn a_spec_never_prints_environment_values() {
    let spec =
        McpServerSpec::new("fake", FAKE.as_str()).with_env([("API_KEY", "synthetic-secret")]);
    let printed = format!("{spec:?}");
    assert!(printed.contains("API_KEY"), "{printed}");
    assert!(!printed.contains("synthetic-secret"), "{printed}");
}

#[tokio::test]
async fn stderr_callback_gets_whole_lines_and_the_tail_still_works() {
    let lines = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let sink = lines.clone();
    let server = spawn_with(McpOptions {
        on_stderr: Some(StderrCallback::new(move |line| {
            sink.lock().unwrap().push(line.to_string());
        })),
        ..Default::default()
    })
    .await;
    assert!(
        find(&server, "fake__crash")
            .call(json!({}), &ctx())
            .await
            .is_err()
    );
    tokio::time::sleep(Duration::from_millis(50)).await;
    let lines = lines.lock().unwrap().clone();
    assert!(lines.iter().any(|l| l == "fake-mcp: started"), "{lines:?}");
    assert!(
        lines.iter().any(|l| l == "fake-mcp: crashing on purpose"),
        "{lines:?}"
    );
    assert!(server.stderr_tail().contains("fake-mcp: started"));
}

#[tokio::test]
async fn call_raw_returns_the_unrendered_result() {
    let server = spawn().await;
    let tools = server.mcp_tools();
    let fail = tools.iter().find(|t| t.remote_name() == "fail").unwrap();
    assert_eq!(fail.definition()["description"], "Always reports isError");
    let raw = fail.call_raw(json!({}), None).await.unwrap();
    assert_eq!(raw["isError"], true, "isError stays in the result: {raw}");
}

#[tokio::test]
async fn a_detached_tool_maps_its_definition_and_fails_when_called() {
    let def = json!({
        "name": "synthetic_tool",
        "description": "Synthetic",
        "inputSchema": {"$schema": "x", "type": "object"},
        "annotations": {"readOnlyHint": true},
    });
    let tool = McpTool::detached("acme", &def, &McpOptions::default());
    assert_eq!(tool.spec().name, "acme__synthetic_tool");
    assert_eq!(
        tool.spec().parameters,
        json!({"type": "object", "properties": {}})
    );
    assert_eq!(tool.annotations(), ToolAnnotations::READ_ONLY);
    assert_eq!(tool.server_name(), "acme");
    let err = tool.call_raw(json!({}), None).await.unwrap_err();
    assert!(matches!(err, McpError::Closed { .. }), "{err}");
    assert!(tool.call(json!({}), &ctx()).await.is_err());
}

#[tokio::test]
async fn agent_calls_mcp_tools_end_to_end() {
    let server = spawn().await;
    let mut builder = Agent::builder("assistant")
        .allow_unguarded()
        .model("m")
        .provider(ScriptedProvider::new([
            tool_calls([
                call("c1", "fake__echo", json!({"text": "from the model"})),
                call("c2", "fake__fail", json!({})),
            ]),
            tool_calls([call("c3", "fake__crash", json!({}))]),
            text("all done"),
        ]));
    for tool in server.tools() {
        builder = builder.tool_arc(tool);
    }
    let agent = builder.build().unwrap();

    let out = agent.run("session-1", "use the tools").await.unwrap();
    assert!(out.is_completed());
    assert_eq!(out.final_text.as_deref(), Some("all done"));
    let statuses: Vec<ReceiptStatus> = out.receipts().iter().map(|r| r.status).collect();
    assert_eq!(
        statuses,
        vec![
            ReceiptStatus::Succeeded,
            ReceiptStatus::Failed,
            ReceiptStatus::Failed
        ]
    );
    assert!(out.receipts()[0].read_only);
    let results: Vec<&str> = out
        .state
        .messages
        .iter()
        .filter(|m| m.role == Role::Tool)
        .map(|m| m.content.as_str())
        .collect();
    assert!(results[0].contains("from the model"), "{results:?}");
    assert!(results[1].contains("disk is full"), "{results:?}");
    assert!(results[2].contains("not running"), "{results:?}");
}
