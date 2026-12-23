//! Smoke tests proving `BrowserTool` dispatch works against `MockBackend`
//! (no real Chrome). Covers observation and mutation actions and locks down the
//! preservation-sensitive dispatch paths (selector vs. no-selector routing,
//! `execute_js` null/undefined handling, screenshot target selection) that
//! later tasks will touch.

use aidaemon_tools::testing::CallWithFacts;
use aidaemon_tools::testing::ToolCalls as _;
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use tokio::sync::Mutex;
use tokio::sync::mpsc;

use super::BrowserTool;
use super::backend::{MockBackend, MockCall};
use aidaemon_channels::hub::{MediaKind, MediaMessage};
use aidaemon_events::conversation::AttachmentProvenance;
use aidaemon_tools::OutcomeTool as Tool;
use aidaemon_tools::semantics::{ApprovalKind, ApprovalResponse};

/// A browser tool called the way the agent kernel calls it: each call's
/// card (`owner_approval_request`) is recorded and answered with `reply`
/// (`None`: no answer) through `record_owner_answer`, and the call runs only
/// when the owner approved. Everything else reaches the tool through `Deref`.
struct KernelSim {
    tool: BrowserTool,
    reply: Option<ApprovalResponse>,
    recorder: ApprovalRecorder,
}

impl std::ops::Deref for KernelSim {
    type Target = BrowserTool;

    fn deref(&self) -> &BrowserTool {
        &self.tool
    }
}

impl KernelSim {
    fn new(tool: BrowserTool, reply: Option<ApprovalResponse>) -> (Self, ApprovalRecorder) {
        let recorder = ApprovalRecorder {
            commands: Arc::new(Mutex::new(Vec::new())),
            kinds: Arc::new(Mutex::new(Vec::new())),
            permission_modes: Arc::new(Mutex::new(Vec::new())),
        };
        (
            Self {
                tool,
                reply,
                recorder: recorder.clone(),
            },
            recorder,
        )
    }

    fn with_inbox_dir(self, inbox_dir: impl Into<std::path::PathBuf>) -> Self {
        Self {
            tool: self.tool.with_inbox_dir(inbox_dir),
            reply: self.reply,
            recorder: self.recorder,
        }
    }

    fn with_timeouts(self, nav: Duration, element: Duration, action: Duration) -> Self {
        Self {
            tool: self.tool.with_timeouts(nav, element, action),
            reply: self.reply,
            recorder: self.recorder,
        }
    }

    async fn call_with(
        &self,
        arguments: &str,
        facts: aidaemon_tools::semantics::ToolCallContext,
    ) -> anyhow::Result<String> {
        let result = aidaemon_tools::testing::call_through_kernel(
            &self.tool,
            arguments,
            facts,
            self.reply.clone(),
        )
        .await?;
        if let Some(request) = &result.asked {
            self.recorder
                .commands
                .lock()
                .await
                .push(request.summary.clone());
            self.recorder
                .kinds
                .lock()
                .await
                .push(self.tool.approval_card_kind(request));
            self.recorder.permission_modes.lock().await.push(
                self.tool
                    .approval_card_mode()
                    .unwrap_or(aidaemon_tools::command_risk::PermissionMode::Cautious),
            );
        }
        Ok(result.output)
    }
}

fn mock_tool() -> (
    KernelSim,
    Arc<MockBackend>,
    mpsc::Receiver<aidaemon_channels::hub::MediaMessage>,
) {
    mock_tool_with(MockBackend::new())
}

/// Dispatch-smoke helper: the owner approves every card for the session, so
/// these tests exercise the action dispatch paths (navigate/click/fill/
/// execute_js) without each one being blocked by the approval gate. A call
/// that reaches the tool without the kernel's approval is exercised by
/// `no_channel_tool()`.
fn mock_tool_with(
    backend: MockBackend,
) -> (
    KernelSim,
    Arc<MockBackend>,
    mpsc::Receiver<aidaemon_channels::hub::MediaMessage>,
) {
    let backend = Arc::new(backend);
    let (media_tx, media_rx) = mpsc::channel(8);
    let (tool, _recorder) = KernelSim::new(
        BrowserTool::with_backend(backend.clone(), media_tx),
        Some(ApprovalResponse::AllowSession),
    );
    (tool, backend, media_rx)
}

/// Build a tool called directly, never through the kernel: every
/// approval-requiring action fails safe to Deny.
fn no_channel_tool(
    backend: MockBackend,
) -> (
    BrowserTool,
    Arc<MockBackend>,
    mpsc::Receiver<aidaemon_channels::hub::MediaMessage>,
) {
    let backend = Arc::new(backend);
    let (media_tx, media_rx) = mpsc::channel(8);
    let tool = BrowserTool::with_backend(backend.clone(), media_tx);
    (tool, backend, media_rx)
}

#[tokio::test]
async fn dispatch_observation_navigate_routes_through_backend() {
    let (tool, backend, _rx) = mock_tool();

    let args = json!({ "action": "navigate", "url": "https://example.com/"});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(
        out,
        "Navigated to https://mock.example/ (redirected from https://example.com/) \u{b7} title \"Mock page\"\n\nPage text:\nmock text"
    );

    // Lock down the call ordering: ensure_ready, then create_page (this session's
    // first action), then goto, then a bounded navigation-readiness wait (Task 13
    // — replaces the old fixed 2s sleep), then a url() read for final-committed-URL
    // revalidation (Task 8). The session registry mints a fresh page id, so
    // assert the create_page record exists and goto follows it.
    let calls = backend.calls();
    let calls = calls.lock().await;
    // Then the document status read (evaluate) for the reply's header line,
    // and the body text preview.
    assert_eq!(calls.len(), 7, "expected 7 recorded calls: {calls:?}");
    assert_eq!(calls[0], MockCall::EnsureReady);
    assert!(
        matches!(calls[1], MockCall::CreatePage(_)),
        "navigate's first action must create the session page: {calls:?}"
    );
    assert_eq!(
        calls[2],
        MockCall::Goto("https://example.com/".to_string()),
        "navigate must goto after creating the page: {calls:?}"
    );
    assert_eq!(
        calls[3],
        MockCall::WaitForNavigation,
        "navigate must wait for navigation readiness (no fixed sleep): {calls:?}"
    );
    assert_eq!(
        calls[4],
        MockCall::Url,
        "navigate must read the committed url to revalidate it: {calls:?}"
    );
    assert!(
        matches!(calls[5], MockCall::Evaluate(_)),
        "navigate reads the document's HTTP status: {calls:?}"
    );
    assert_eq!(
        calls[6],
        MockCall::BodyText,
        "navigate returns a text preview of the page it opened: {calls:?}"
    );
}

#[test]
fn navigation_preview_is_bounded_and_collapsed() {
    assert_eq!(super::format_page_preview("  \n "), "");
    let long = "word ".repeat(1000);
    let preview = super::format_page_preview(&long);
    assert!(preview.starts_with("\n\nPage text:\nword word"));
    assert!(
        preview.contains("first 1500 of 4999 characters"),
        "{preview}"
    );
}

#[tokio::test]
async fn dispatch_observation_scroll_routes_without_approval() {
    let (tool, backend, _rx) = no_channel_tool(MockBackend::new());

    let args = json!({
        "action": "scroll",
        "direction": "down",
        "tab_id": "0",
    });
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out, "Scrolled down 700 pixels");

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::Scroll(700)),
        "scroll must route through the bounded backend primitive: {calls:?}"
    );
}

#[tokio::test]
async fn schema_exposes_scroll_direction_and_amount() {
    let (tool, _backend, _rx) = mock_tool();
    let schema = tool.schema();
    let properties = &schema["parameters"]["properties"];
    let actions = properties["action"]["enum"].as_array().unwrap();

    assert!(actions.iter().any(|action| action == "scroll"));
    assert_eq!(
        properties["direction"]["enum"],
        json!(["up", "down"]),
        "scroll direction must use the model's conventional up/down shape"
    );
    assert_eq!(properties["amount"]["type"], "integer");
}

#[tokio::test]
async fn render_pdf_uses_chromium_and_persists_a_valid_artifact() {
    use aidaemon_tools::semantics::ToolCallOutcome;

    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("investor brief.html");
    std::fs::write(
        &source,
        "<!doctype html><style>@page{size:letter;margin:0}body{background:#063;color:white}</style><h1>Investor brief</h1>",
    )
    .unwrap();

    let (tool, backend, _rx) = mock_tool();
    let tool = tool.with_inbox_dir(temp.path().join("inbox"));
    let args = json!({
        "action": "render_pdf",
        "source_path": source,
        "output_filename": "quarterly-investor-brief.pdf",
    });
    let outcome: ToolCallOutcome = tool
        .call_with_execution_context(
            &args.to_string(),
            None,
            aidaemon_tools::testing::call_facts("sess-pdf"),
        )
        .await
        .unwrap();

    assert!(outcome.output.starts_with("PDF rendered with Chromium"));
    assert!(outcome.output.contains("The PDF has not been sent"));
    let path = outcome
        .output
        .split_once("saved to: ")
        .and_then(|(_, rest)| rest.lines().next())
        .map(std::path::PathBuf::from)
        .expect("render result should contain the saved PDF path");
    let bytes = std::fs::read(&path).expect("rendered PDF should persist");
    assert!(bytes.starts_with(b"%PDF-"));
    assert_eq!(
        path.file_name().and_then(|name| name.to_str()),
        Some("quarterly-investor-brief.pdf")
    );
    assert_eq!(outcome.metadata.attachments.len(), 2);
    let artifact = outcome
        .metadata
        .attachments
        .iter()
        .find(|attachment| attachment.provenance == AttachmentProvenance::ToolArtifact)
        .expect("render_pdf should register the PDF as a durable artifact");
    assert_eq!(artifact.mime_type, "application/pdf");
    assert_eq!(artifact.local_path, path.to_string_lossy());
    assert!(
        artifact
            .resource_id
            .as_deref()
            .is_some_and(|id| id.starts_with("res_"))
    );
    assert!(artifact.sha256.is_some());
    assert!(
        outcome.metadata.attachments.iter().any(|attachment| {
            attachment.provenance == AttachmentProvenance::ToolObservation
                && attachment.mime_type == "image/png"
        }),
        "render_pdf should return a source preview for visual inspection"
    );

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(calls.iter().any(|call| matches!(
        call,
        MockCall::Goto(url) if url.starts_with("file://") && url.contains("investor%20brief.html")
    )));
    assert!(calls.contains(&MockCall::WaitForNavigation));
    assert!(calls.contains(&MockCall::RenderPdf));
    assert!(calls.contains(&MockCall::Screenshot(None, true)));
    assert!(
        calls
            .iter()
            .any(|call| matches!(call, MockCall::CloseTarget(_)))
    );
}

#[tokio::test]
async fn render_pdf_rejects_non_html_and_output_path_traversal_before_launch() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("document.ps");
    std::fs::write(&source, "%!PS-Adobe-3.0").unwrap();
    let (tool, backend, _rx) = mock_tool();

    let non_html = tool
        .call_with(
            &json!({
                "action": "render_pdf",
                "source_path": source,
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("sess-pdf-invalid"),
        )
        .await
        .unwrap();
    assert!(non_html.contains("only .html or .htm"));

    let html = temp.path().join("document.html");
    std::fs::write(&html, "<p>safe</p>").unwrap();
    let traversal = tool
        .call_with(
            &json!({
                "action": "render_pdf",
                "source_path": html,
                "output_filename": "../escaped.pdf",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("sess-pdf-invalid"),
        )
        .await
        .unwrap();
    assert!(traversal.contains("plain filename"));
    assert!(
        backend.calls().lock().await.is_empty(),
        "invalid render arguments must not launch or touch Chromium"
    );
}

#[tokio::test(start_paused = true)]
async fn render_pdf_times_out_a_stalled_chromium_print_without_output() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("document.html");
    std::fs::write(&source, "<h1>Bounded render</h1>").unwrap();
    let (tool, backend, _rx) = mock_tool_with(MockBackend::new().with_pdf_never_finishes());
    let tool = tool
        .with_inbox_dir(temp.path().join("inbox"))
        .with_timeouts(
            Duration::from_secs(1),
            Duration::from_secs(1),
            Duration::from_secs(2),
        );

    let result = tool
        .call_with(
            &json!({
                "action": "render_pdf",
                "source_path": source,
                "output_filename": "never-produced.pdf",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("sess-pdf-timeout"),
        )
        .await
        .expect_err("a stalled render is raised as a typed timeout");
    // Known by its type, so the dispatcher records a retryable timeout.
    assert!(aidaemon_tools::timed_out(&result), "{result}");
    let result = result.to_string();
    assert!(result.contains("timed out after 2 seconds"), "{result}");
    assert!(result.contains("no PDF was produced"), "{result}");
    assert!(!temp.path().join("inbox/browser-render").exists());

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(calls.contains(&MockCall::RenderPdf));
    assert!(
        calls
            .iter()
            .any(|call| matches!(call, MockCall::CloseTarget(_)))
    );
}

#[tokio::test]
async fn dispatch_mutation_click_routes_through_backend() {
    let (tool, backend, _rx) = mock_tool();

    let args = json!({ "action": "click", "selector": "#submit"});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out, "Clicked element '#submit'");

    // Exact sequence: ensure_ready -> create_page -> click(selector), then
    // read the live URL to refresh the origin used by later approval prompts.
    // Asserts the click is recorded and that we did NOT route through
    // goto/find_element.
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert_eq!(calls.len(), 4, "expected 4 recorded calls: {calls:?}");
    assert_eq!(calls[0], MockCall::EnsureReady);
    assert!(
        matches!(calls[1], MockCall::CreatePage(_)),
        "click's first action must create the session page: {calls:?}"
    );
    assert_eq!(
        calls[2],
        MockCall::Click("#submit".to_string()),
        "click should click after creating the page: {calls:?}"
    );
    assert_eq!(
        calls[3],
        MockCall::Url,
        "click must refresh the current URL for later approval prompts: {calls:?}"
    );
}

#[tokio::test]
async fn get_text_with_selector_routes_through_inner_text() {
    let (tool, backend, _rx) = mock_tool_with(MockBackend::new().with_text_result("hello inner"));

    let args = json!({ "action": "get_text", "selector": "#headline"});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out, "hello inner", "should return the mocked inner_text");

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::InnerText("#headline".to_string())),
        "with a selector, get_text must route through inner_text: {calls:?}"
    );
    assert!(
        !calls.contains(&MockCall::BodyText),
        "with a selector, get_text must NOT route through body_text: {calls:?}"
    );
}

/// Task 14 — selector-faithful dispatch contract.
///
/// `get_text` must forward the selector to `inner_text` UNCHANGED, regardless
/// of what characters it contains.  The old implementation built a JS string
/// `document.querySelector('<selector>').innerText`, which broke on backslashes,
/// newlines, and un-escapable CSS escapes, and could inject arbitrary JS via a
/// crafted selector.  The fix moves text extraction to the element handle, so
/// the selector is only ever passed to `find_element` (a CDP DOM query — no JS
/// string building) and the text comes from `Element::inner_text()`.
///
/// These tests verify the *dispatch contract*: the selector arrives at
/// `InnerText(selector)` byte-for-byte unchanged.  The absence of any
/// `Evaluate` call with the selector embedded in it proves the interpolation is
/// gone.  Real DOM-level extraction with adversarial selectors (actual Chrome,
/// actual pages) is covered by the deferred real-Chrome smoke suite (Task 18).
#[tokio::test]
async fn get_text_selector_with_single_quote_passes_through_unchanged() {
    // `input[name='x']` — contains a single-quote that the old code escaped to
    // `\'`, mutating the selector before passing it on.
    let selector = "input[name='x']";
    let (tool, backend, _rx) = mock_tool_with(MockBackend::new().with_text_result("field text"));

    let args = json!({ "action": "get_text", "selector": selector});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out, "field text");

    let calls = backend.calls();
    let calls = calls.lock().await;

    // The selector must arrive at inner_text byte-for-byte.
    assert!(
        calls.contains(&MockCall::InnerText(selector.to_string())),
        "selector with single-quote must pass through to inner_text unchanged: {calls:?}"
    );
    // No Evaluate call may contain the selector (interpolation is gone).
    assert!(
        !calls
            .iter()
            .any(|c| matches!(c, MockCall::Evaluate(s) if s.contains(selector))),
        "selector must not be interpolated into an Evaluate call: {calls:?}"
    );
}

#[tokio::test]
async fn get_text_selector_with_backslash_passes_through_unchanged() {
    // `a\\b` — a raw backslash (CSS escape introducer). The old JS-string
    // approach mis-handled this; element-handle extraction avoids any JS source.
    let selector = r"a\b";
    let (tool, backend, _rx) =
        mock_tool_with(MockBackend::new().with_text_result("backslash text"));

    let args = json!({ "action": "get_text", "selector": selector});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out, "backslash text");

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::InnerText(selector.to_string())),
        "selector with backslash must pass through to inner_text unchanged: {calls:?}"
    );
    assert!(
        !calls
            .iter()
            .any(|c| matches!(c, MockCall::Evaluate(s) if s.contains(selector))),
        "backslash selector must not be interpolated into an Evaluate call: {calls:?}"
    );
}

#[tokio::test]
async fn get_text_selector_with_newline_passes_through_unchanged() {
    // A newline inside the selector would break the single-line JS string
    // built by the old code, causing a syntax error in Chrome's JS engine.
    let selector = "div[data-x=\"line1\nline2\"]";
    let (tool, backend, _rx) = mock_tool_with(MockBackend::new().with_text_result("newline text"));

    let args = json!({ "action": "get_text", "selector": selector});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out, "newline text");

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::InnerText(selector.to_string())),
        "selector with newline must pass through to inner_text unchanged: {calls:?}"
    );
    assert!(
        !calls
            .iter()
            .any(|c| matches!(c, MockCall::Evaluate(s) if s.contains("line1"))),
        "newline selector must not be interpolated into an Evaluate call: {calls:?}"
    );
}

#[tokio::test]
async fn get_text_selector_with_css_escape_passes_through_unchanged() {
    // `#\31 23` — a CSS-escaped numeric id (ID starting with a digit).
    // `\31 ` is the CSS escape for `1`, making the selector `#123` after
    // browser parsing. The backslash-space sequence must survive intact.
    let selector = r"#\31 23";
    let (tool, backend, _rx) =
        mock_tool_with(MockBackend::new().with_text_result("escaped id text"));

    let args = json!({ "action": "get_text", "selector": selector});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out, "escaped id text");

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::InnerText(selector.to_string())),
        "CSS-escaped selector must pass through to inner_text unchanged: {calls:?}"
    );
    assert!(
        !calls
            .iter()
            .any(|c| matches!(c, MockCall::Evaluate(s) if s.contains(selector))),
        "CSS-escaped selector must not be interpolated into an Evaluate call: {calls:?}"
    );
}

#[tokio::test]
async fn get_text_with_selector_never_calls_evaluate() {
    // Regardless of the selector, get_text must NEVER call evaluate.
    // The old code always went through evaluate(format!(...selector...));
    // the fixed code goes through inner_text only.
    let selectors = &[
        "#simple",
        "input[name='user']",
        r"div\backslash",
        "p[data-v=\"a\nb\"]",
        r"#\31 23",
    ];

    for selector in selectors {
        let (tool, backend, _rx) = mock_tool_with(MockBackend::new().with_text_result("t"));

        let args = json!({ "action": "get_text", "selector": selector});
        tool.call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

        let calls = backend.calls();
        let calls = calls.lock().await;
        assert!(
            !calls.iter().any(|c| matches!(c, MockCall::Evaluate(_))),
            "get_text with selector '{selector}' must NEVER call evaluate: {calls:?}"
        );
    }
}

#[tokio::test]
async fn get_text_without_selector_routes_through_body_text() {
    let (tool, backend, _rx) = mock_tool_with(MockBackend::new().with_text_result("hello body"));

    let args = json!({ "action": "get_text"});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out, "hello body", "should return the mocked body_text");

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::BodyText),
        "without a selector, get_text must route through body_text: {calls:?}"
    );
    assert!(
        !calls.iter().any(|c| matches!(c, MockCall::InnerText(_))),
        "without a selector, get_text must NOT route through inner_text: {calls:?}"
    );
}

#[tokio::test]
async fn execute_js_json_null_renders_as_null_string() {
    // Some(Value::Null) — a genuine JS `null` return — must serialize to "null",
    // distinct from the undefined/void path.
    let (tool, backend, _rx) =
        mock_tool_with(MockBackend::new().with_eval_result(Some(serde_json::Value::Null)));

    let args = json!({ "action": "execute_js", "script": "return null;"});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out, "null", "JSON null must render as the string \"null\"");

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::Evaluate("return null;".to_string())),
        "execute_js must route through evaluate: {calls:?}"
    );
}

#[tokio::test]
async fn execute_js_undefined_renders_as_no_return_value() {
    // None — a void/`undefined` return — must reproduce the "(no return value)"
    // fallback, NOT "null".
    let (tool, backend, _rx) = mock_tool_with(MockBackend::new().with_eval_result(None));

    let args = json!({ "action": "execute_js", "script": "void 0;"});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(
        out, "(no return value)",
        "undefined/void must render as the (no return value) fallback"
    );

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::Evaluate("void 0;".to_string())),
        "execute_js must route through evaluate: {calls:?}"
    );
}

#[tokio::test]
async fn screenshot_with_selector_records_element_target() {
    let (tool, backend, rx) = mock_tool();
    // Channel ACCEPTS the delivery → the tool reports honest success.
    let media = spawn_media_responder(rx, Ok(()));

    let args = json!({ "action": "screenshot", "deliver": true, "selector": "#hero"});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.contains("delivered to chat"),
        "screenshot should report honest delivery: {out}"
    );

    let calls = backend.calls();
    let calls = calls.lock().await;
    // A selector capture passes full_page through (false), but it is ignored.
    assert!(
        calls.contains(&MockCall::Screenshot(Some("#hero".to_string()), false)),
        "with a selector, screenshot must target the element: {calls:?}"
    );
    assert!(
        !calls
            .iter()
            .any(|c| matches!(c, MockCall::Screenshot(None, _))),
        "with a selector, screenshot must NOT capture the page: {calls:?}"
    );

    // The screenshot bytes were pushed onto the media channel as a Photo.
    let captured = media.messages.lock().await;
    assert_eq!(captured.len(), 1, "exactly one media message enqueued");
    assert!(
        matches!(captured[0].kind, MediaKind::Photo { .. }),
        "screenshot media must be a Photo"
    );
}

#[tokio::test]
async fn fill_result_contains_selector_but_not_value() {
    // Security: the fill result must NOT echo back the typed value (could be a
    // password or API token). The first 23 chars of the value are the specific
    // slice the old code returned via truncate_str — assert those are absent too.
    let (tool, _backend, _rx) = mock_tool();

    let value = "hunter2-super-secret-token-1234567890";
    let args = json!({ "action": "fill", "selector": "#password", "value": value});
    let result = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    // The selector must appear in the result so callers know which field was filled.
    assert!(
        result.contains("#password"),
        "fill result must contain the selector: {result}"
    );

    // The value (or its 23-char prefix) must NOT appear in the result.
    let prefix_23 = aidaemon_tools::text::truncate_str(value, 23);
    assert!(
        !result.contains(value),
        "fill result must not contain the full value: {result}"
    );
    assert!(
        !result.contains(prefix_23.as_str()),
        "fill result must not contain the 23-char truncated prefix of the value: {result}"
    );
}

// =============================================================================
// Task 2: fill replaces existing content (not appends)
// =============================================================================

/// Core regression: filling a field that already has "old@example.com" must
/// produce ONLY "new@example.com". The mock asserts dispatch-level semantics —
/// `action_fill` must call `replace_text`, not the old `click`+`type_text`
/// append sequence. True DOM-level replacement (that `this.value = ''` clears
/// the native input state) is covered by the ignored real-Chrome smoke suite
/// (Task 18, not in this slice).
#[tokio::test]
async fn fill_replaces_existing_value_not_appends() {
    let (tool, backend, _rx) = mock_tool();

    // The mock "field" conceptually starts with old@example.com; with replace
    // semantics the recorded call carries exactly the new value.
    let args = json!({
        "action": "fill",
        "selector": "#email",
        "value": "new@example.com",
    });
    let result = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    // Action should succeed and report the selector.
    assert!(
        result.contains("#email"),
        "fill result must contain selector: {result}"
    );

    let calls = backend.calls();
    let calls = calls.lock().await;

    // Must have recorded a ReplaceText with exactly the new value (replace
    // semantics). The old append preamble (Click) must NOT appear.
    assert!(
        calls.contains(&MockCall::ReplaceText(
            "#email".to_string(),
            "new@example.com".to_string()
        )),
        "fill must dispatch replace_text with new@example.com: {calls:?}"
    );
    assert!(
        !calls.iter().any(|c| matches!(c, MockCall::Click(..))),
        "fill must NOT use click (old append preamble): {calls:?}"
    );
}

/// Parametrized value round-trip: each value must appear unchanged in the
/// recorded ReplaceText call AND must NOT appear in the returned result string
/// (Task 1 secret-safety invariant holds for all value types).
#[tokio::test]
async fn fill_replace_value_cases_round_trip_and_stay_secret() {
    let cases: &[(&str, &str)] = &[
        ("#empty", ""),
        ("#unicode", "héllo wörld 日本語 🚀"),
        ("#multiline", "line1\nline2"),
        ("#password", "P@ssw0rd!'\"<script>"),
    ];

    for (selector, value) in cases {
        let (tool, backend, _rx) = mock_tool();

        let args = json!({ "action": "fill", "selector": selector, "value": value});
        let result = tool
            .call_with(
                &args.to_string(),
                aidaemon_tools::testing::call_facts("sess-a"),
            )
            .await
            .unwrap();

        // Result must contain selector (callers know which field was filled).
        assert!(
            result.contains(*selector),
            "fill result must contain selector '{selector}' for value '{value}': {result}"
        );

        // Result must NOT contain the value (secret-safety, Task 1 invariant).
        if !value.is_empty() {
            assert!(
                !result.contains(*value),
                "fill result must not echo value for selector '{selector}': {result}"
            );
        }

        let calls = backend.calls();
        let calls = calls.lock().await;

        // The value must round-trip unchanged into the ReplaceText record.
        assert!(
            calls.contains(&MockCall::ReplaceText(
                selector.to_string(),
                value.to_string()
            )),
            "replace_text call must carry exact value for selector '{selector}': {calls:?}"
        );
    }
}

#[tokio::test]
async fn screenshot_without_selector_defaults_to_viewport() {
    let (tool, backend, rx) = mock_tool();
    let media = spawn_media_responder(rx, Ok(()));

    let args = json!({ "action": "screenshot", "deliver": true});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.contains("delivered to chat"),
        "screenshot should report honest delivery: {out}"
    );

    let calls = backend.calls();
    let calls = calls.lock().await;
    // DEFAULT (no full_page arg) is a VIEWPORT capture: full_page=false.
    assert!(
        calls.contains(&MockCall::Screenshot(None, false)),
        "without a selector or full_page, screenshot must capture the viewport: {calls:?}"
    );
    assert!(
        !calls
            .iter()
            .any(|c| matches!(c, MockCall::Screenshot(Some(_), _))),
        "without a selector, screenshot must NOT target an element: {calls:?}"
    );

    let captured = media.messages.lock().await;
    assert_eq!(captured.len(), 1, "exactly one media message enqueued");
    assert!(
        matches!(captured[0].kind, MediaKind::Photo { .. }),
        "screenshot media must be a Photo"
    );
}

/// `full_page: true` must pass `full_page=true` through to the backend.
#[tokio::test]
async fn screenshot_full_page_true_passes_through() {
    let (tool, backend, rx) = mock_tool();
    let _media = spawn_media_responder(rx, Ok(()));

    let args = json!({ "action": "screenshot", "deliver": true, "full_page": true});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(out.contains("delivered to chat"), "should succeed: {out}");

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::Screenshot(None, true)),
        "full_page:true must reach the backend as true: {calls:?}"
    );
}

/// HONEST-FAILURE regression (the confirmed bug): when the channel REJECTS the
/// delivery (e.g. Telegram PHOTO_INVALID_DIMENSIONS), the tool must NOT claim it
/// was sent — it returns an error stating the image was not delivered.
#[tokio::test]
async fn screenshot_delivery_failure_is_reported_honestly() {
    let (tool, _backend, rx) = mock_tool();
    // Channel REJECTS the delivery.
    let _media = spawn_media_responder(rx, Err("PHOTO_INVALID_DIMENSIONS".to_string()));

    let args = json!({ "action": "screenshot", "deliver": true});
    // The Tool::call wrapper surfaces an internal Err(String) as Ok("Error: ..").
    let msg = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        msg.starts_with("Error:"),
        "a rejected delivery must surface as an error: {msg}"
    );
    assert!(
        msg.contains("could NOT be delivered") || msg.contains("not sent"),
        "must honestly report non-delivery: {msg}"
    );
    assert!(
        !msg.contains("captured and delivered to chat"),
        "must NOT make a success claim: {msg}"
    );
    assert!(
        msg.contains("PHOTO_INVALID_DIMENSIONS"),
        "the channel's reason should be surfaced: {msg}"
    );
}

/// Live 2026-11-13: a helper checked a WordPress site, its capture caught
/// the install page, and that capture reached the owner beside the
/// homepage they asked for. A capture is kept, not sent, unless the call
/// declares it the deliverable: the agent looks first, then delivers the
/// one asked for.
#[tokio::test]
async fn only_the_declared_deliverable_is_sent() {
    let (tool, _backend, rx) = mock_tool();
    let media = spawn_media_responder(rx, Ok(()));

    let kept = tool
        .call_with_execution_context(
            &json!({ "action": "screenshot" }).to_string(),
            None,
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(kept.output.contains("kept, not sent"), "{}", kept.output);
    assert_eq!(kept.metadata.attachments.len(), 1, "the capture is saved");
    assert!(
        !kept
            .metadata
            .semantics
            .mutation_effects
            .contains(aidaemon_tools::semantics::ToolMutationEffects::EXTERNAL_DELIVERY),
        "a kept capture delivered nothing"
    );
    tokio::task::yield_now().await;
    assert!(media.messages.lock().await.is_empty(), "nothing was sent");

    let sent = tool
        .call_with(
            &json!({ "action": "screenshot", "deliver": true }).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(sent.contains("delivered to chat"), "{sent}");
    assert_eq!(media.messages.lock().await.len(), 1, "only the deliverable");
}

/// HONEST-SUCCESS: when the channel ACCEPTS the delivery, the tool reports a
/// success string and a Photo was enqueued.
#[tokio::test]
async fn screenshot_delivery_success_is_reported() {
    let (tool, _backend, rx) = mock_tool();
    let media = spawn_media_responder(rx, Ok(()));

    let args = json!({ "action": "screenshot", "deliver": true});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.contains("captured and delivered to chat"),
        "successful delivery should be reported as delivered: {out}"
    );
    let captured = media.messages.lock().await;
    assert_eq!(captured.len(), 1, "a Photo must have been enqueued");
    assert!(matches!(captured[0].kind, MediaKind::Photo { .. }));
}

#[tokio::test]
async fn screenshot_call_with_status_outcome_includes_vision_attachment() {
    use aidaemon_events::conversation::AttachmentProvenance;
    use aidaemon_tools::semantics::ToolCallOutcome;

    let (tool, _backend, rx) = mock_tool();
    let _media = spawn_media_responder(rx, Ok(()));

    let args = json!({ "action": "screenshot", "deliver": true});
    let outcome: ToolCallOutcome = tool
        .call_with_execution_context(
            &args.to_string(),
            None,
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(outcome.metadata.attachments.len(), 1);
    let attachment = &outcome.metadata.attachments[0];
    assert_eq!(attachment.provenance, AttachmentProvenance::ToolObservation);
    assert_eq!(attachment.source_tool.as_deref(), Some("browser"));
    assert!(std::path::Path::new(&attachment.local_path).exists());
}

/// A confirmed delivery is typed on the receipt, with the saved capture as
/// its subject, so "send a screenshot" is proven by the screenshot call.
#[tokio::test]
async fn delivered_screenshot_receipt_is_a_delivery_of_the_saved_capture() {
    use aidaemon_tools::semantics::{ToolMutationEffects, ToolTargetHintKind};

    let (tool, _backend, rx) = mock_tool();
    let _media = spawn_media_responder(rx, Ok(()));

    let arguments = json!({ "action": "screenshot", "deliver": true }).to_string();
    assert!(
        super::browser_call_semantics(Some("screenshot"), "", "", "")
            .mutation_effects
            .is_empty(),
        "nothing is delivered until the channel confirms it"
    );
    let outcome = tool
        .call_with_execution_context(
            &arguments,
            None,
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    let semantics = &outcome.metadata.semantics;
    assert!(semantics.observes_state());
    assert_eq!(
        semantics.mutation_effects,
        ToolMutationEffects::EXTERNAL_DELIVERY
    );
    assert_eq!(semantics.target_hints.len(), 1);
    assert_eq!(semantics.target_hints[0].kind, ToolTargetHintKind::Path);
    assert_eq!(
        semantics.target_hints[0].value,
        outcome.metadata.attachments[0].local_path
    );
}

/// OVERSIZED (over photo caps, under doc cap): delivered as a DOCUMENT using the
/// persisted inbox copy (also used for agent vision context).
#[tokio::test]
async fn screenshot_oversized_delivered_as_document() {
    let oversized = png_header(8000, 8000);
    let backend = MockBackend::new().with_screenshot_bytes(oversized);
    let (tool, _backend, rx) = mock_tool_with(backend);
    let media = spawn_media_responder(rx, Ok(()));

    let args = json!({ "action": "screenshot", "deliver": true, "full_page": true});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.contains("delivered to chat as a file"),
        "oversized capture should report delivery as a file: {out}"
    );
    assert!(
        out.contains("Saved to:"),
        "screenshot should report inbox path for vision: {out}"
    );

    let captured = media.messages.lock().await;
    assert_eq!(captured.len(), 1, "exactly one media message enqueued");
    let (path, filename) = match &captured[0].kind {
        MediaKind::Document {
            file_path,
            filename,
        } => (file_path.clone(), filename.clone()),
        _ => panic!("oversized capture must be enqueued as a Document"),
    };
    assert_eq!(
        filename, "screenshot.png",
        "filename should be screenshot.png"
    );
    assert!(
        std::path::Path::new(&path).exists(),
        "inbox screenshot file must persist for vision context: {path}"
    );
}

/// DOCUMENT DELIVERY FAILURE: channel rejects delivery; inbox copy still saved for vision.
#[tokio::test]
async fn screenshot_document_delivery_failure_is_reported_and_inbox_persists() {
    let oversized = png_header(8000, 8000);
    let backend = MockBackend::new().with_screenshot_bytes(oversized);
    let (tool, _backend, rx) = mock_tool_with(backend);
    let media = spawn_media_responder(rx, Err("file too large".to_string()));

    let args = json!({ "action": "screenshot", "deliver": true, "full_page": true});
    let msg = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        msg.starts_with("Error:"),
        "a rejected document delivery must surface as an error: {msg}"
    );
    assert!(
        msg.contains("could NOT be delivered") || msg.contains("not sent"),
        "must honestly report non-delivery: {msg}"
    );

    let captured = media.messages.lock().await;
    assert_eq!(captured.len(), 1);
    let path = match &captured[0].kind {
        MediaKind::Document { file_path, .. } => file_path.clone(),
        _ => panic!("must be a Document"),
    };
    assert!(
        std::path::Path::new(&path).exists(),
        "inbox screenshot file must persist even when chat delivery fails: {path}"
    );
}

/// Unit test for the pure size-decision helper. Exercises all three branches
/// (Photo / Document / TooLarge) cheaply with byte-length numbers — no real
/// 49MB allocation. `oversize_reason` mirrors `screenshot_oversize_reason`'s
/// Option output: `None` = within photo caps, `Some(_)` = over photo caps.
#[test]
fn screenshot_delivery_kind_decides_by_size() {
    use super::ScreenshotDelivery;

    // Within photo caps (no oversize reason) → Photo, regardless of byte length.
    assert_eq!(
        super::screenshot_delivery_kind(1_000, None),
        ScreenshotDelivery::Photo
    );

    // Over photo caps but under the document cap → Document.
    assert_eq!(
        super::screenshot_delivery_kind(1_000, Some("dimensions 8000x8000".to_string())),
        ScreenshotDelivery::Document
    );
    assert_eq!(
        super::screenshot_delivery_kind(
            super::MAX_SCREENSHOT_DOCUMENT_BYTES,
            Some("dimensions 8000x8000".to_string())
        ),
        ScreenshotDelivery::Document
    );

    // Over photo caps AND over the document cap → TooLarge.
    assert_eq!(
        super::screenshot_delivery_kind(
            super::MAX_SCREENSHOT_DOCUMENT_BYTES + 1,
            Some("dimensions 8000x8000".to_string())
        ),
        ScreenshotDelivery::TooLarge
    );
}

/// MISSING SESSION ID: a screenshot with an empty `_session_id` is refused
/// before any capture or enqueue.
#[tokio::test]
async fn screenshot_empty_session_id_refused() {
    let (tool, backend, rx) = mock_tool();
    let media = spawn_media_responder(rx, Ok(()));

    let args = json!({ "action": "screenshot", "deliver": true});
    let msg = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts(""))
        .await
        .unwrap();
    assert!(
        msg.starts_with("Error:") && msg.contains("session id"),
        "empty session id must be refused: {msg}"
    );
    // No capture and no enqueue happened.
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        !calls.iter().any(|c| matches!(c, MockCall::Screenshot(..))),
        "must refuse before capturing: {calls:?}"
    );
    let captured = media.messages.lock().await;
    assert!(captured.is_empty(), "must enqueue nothing");
}

/// URL REDACTION: a page URL carrying a query token + fragment must have BOTH
/// stripped from the caption and the result, while host+path survive.
#[tokio::test]
async fn screenshot_caption_redacts_query_and_fragment() {
    let backend =
        MockBackend::new().with_url("https://host.example/dash/board?token=SECRET#section");
    let (tool, _backend, rx) = mock_tool_with(backend);
    let media = spawn_media_responder(rx, Ok(()));

    let args = json!({ "action": "screenshot", "deliver": true});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    // Result string: no token, no fragment; host + path present.
    assert!(
        !out.contains("SECRET"),
        "result must not leak the token: {out}"
    );
    assert!(
        !out.contains("section"),
        "result must not leak the fragment: {out}"
    );
    assert!(
        out.contains("host.example/dash/board"),
        "host + path should be present: {out}"
    );

    // Caption (what reaches the channel) is likewise redacted.
    let captured = media.messages.lock().await;
    assert_eq!(captured.len(), 1);
    let cap = &captured[0].caption;
    assert!(
        !cap.contains("SECRET"),
        "caption must not leak the token: {cap}"
    );
    assert!(
        !cap.contains("section"),
        "caption must not leak the fragment: {cap}"
    );
    assert_eq!(cap, "Screenshot of host.example/dash/board");
}

/// A screenshot's caption is short: the page without its scheme.
#[test]
fn a_screenshot_caption_names_the_page_briefly() {
    assert_eq!(
        super::short_page_name("https://claude-drupal-2.ddev.site/"),
        "claude-drupal-2.ddev.site"
    );
    assert_eq!(
        super::short_page_name("http://localhost:3000/admin/"),
        "localhost:3000/admin/"
    );
    assert_eq!(super::short_page_name("current page"), "current page");
}

/// Unit test for the dependency-free PNG dimension parser.
#[test]
fn png_dimensions_parses_valid_header_and_rejects_others() {
    // Valid PNG header encoding 1280x720.
    let bytes = png_header(1280, 720);
    assert_eq!(super::png_dimensions(&bytes), Some((1280, 720)));

    // Not a PNG (wrong signature).
    assert_eq!(super::png_dimensions(&[0x00, 0x01, 0x02, 0x03]), None);

    // Too short to contain an IHDR.
    assert_eq!(
        super::png_dimensions(&[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
        None
    );
}

/// Build a minimal valid PNG header (8-byte signature + an IHDR whose width and
/// height fields encode `w`/`h`). Only the first 24 bytes matter for
/// `png_dimensions`; the rest of a real PNG is irrelevant to the dimension parse.
fn png_header(w: u32, h: u32) -> Vec<u8> {
    let mut bytes = vec![0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
    // IHDR chunk length (13) + type "IHDR" (bytes [8..16]); contents unimportant
    // here except width@[16..20] and height@[20..24].
    bytes.extend_from_slice(&13u32.to_be_bytes());
    bytes.extend_from_slice(b"IHDR");
    bytes.extend_from_slice(&w.to_be_bytes());
    bytes.extend_from_slice(&h.to_be_bytes());
    bytes
}

// =============================================================================
// Task 3: session-scoped page state
// =============================================================================

/// Helper: collect the synthetic page ids minted by every `create_page` call.
async fn create_page_ids(backend: &MockBackend) -> Vec<String> {
    let calls = backend.calls();
    let calls = calls.lock().await;
    calls
        .iter()
        .filter_map(|c| match c {
            MockCall::CreatePage(id) => Some(id.clone()),
            _ => None,
        })
        .collect()
}

/// Two different sessions must each get their OWN page (distinct `create_page`
/// calls / ids), and a session's subsequent action must REUSE its page rather
/// than mint a new one. This is the core isolation guarantee: session B's
/// actions never operate on session A's tab.
#[tokio::test]
async fn two_sessions_get_distinct_pages() {
    let (tool, backend, _rx) = mock_tool();

    // Session A navigates.
    let a = json!({ "action": "navigate", "url": "https://a.example/"});
    tool.call_with(
        &a.to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    // Session B navigates.
    let b = json!({ "action": "navigate", "url": "https://b.example/"});
    tool.call_with(
        &b.to_string(),
        aidaemon_tools::testing::call_facts("sess-b"),
    )
    .await
    .unwrap();

    // Exactly two create_page calls so far, with DISTINCT ids — the two sessions
    // hold different pages.
    let ids = create_page_ids(&backend).await;
    assert_eq!(
        ids.len(),
        2,
        "two distinct sessions must each create a page: {ids:?}"
    );
    assert_ne!(
        ids[0], ids[1],
        "the two sessions must hold different page ids: {ids:?}"
    );

    // A SECOND action on session A must REUSE A's page — no new create_page.
    let a2 = json!({ "action": "get_text"});
    tool.call_with(
        &a2.to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    let ids_after = create_page_ids(&backend).await;
    assert_eq!(
        ids_after.len(),
        2,
        "session A's second action must reuse its page (no new create_page): {ids_after:?}"
    );
}

/// An empty (or missing) `_session_id` must be rejected BEFORE the browser is
/// launched: no `ensure_ready`, no `create_page`. Proven via the mock's call log
/// being empty.
#[tokio::test]
async fn empty_session_id_rejected_before_launch() {
    // Explicit empty session id.
    let (tool, backend, _rx) = mock_tool();
    let args = json!({ "action": "navigate", "url": "https://a.example/"});
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts(""))
        .await
        .unwrap();
    assert!(
        out.to_lowercase().contains("session id"),
        "empty session id must produce a session-id error: {out}"
    );

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.is_empty(),
        "no browser launch (ensure_ready/create_page) may happen for an empty session id: {calls:?}"
    );
    drop(calls);

    // Missing _session_id altogether (defaults to "" in dispatch) — same outcome.
    let (tool2, backend2, _rx2) = mock_tool();
    let missing = json!({ "action": "navigate", "url": "https://a.example/" });
    let out2 = tool2.call(&missing.to_string()).await.unwrap();
    assert!(
        out2.to_lowercase().contains("session id"),
        "missing session id must produce a session-id error: {out2}"
    );
    assert!(
        backend2.calls().lock().await.is_empty(),
        "no browser launch may happen for a missing session id"
    );
}

/// Two sessions can both obtain their pages and then reuse them across several
/// sequential actions without deadlock or cross-contamination. True parallel
/// execution (different sessions running concurrently while one holds its action
/// lock) is exercised by integration; the per-session action lock is a distinct
/// `Arc<Mutex<()>>` per session, so distinct sessions never block on each other.
#[tokio::test]
async fn two_sessions_reuse_pages_without_deadlock() {
    let (tool, backend, _rx) = mock_tool();

    for _ in 0..3 {
        let a = json!({ "action": "get_text"});
        tool.call_with(
            &a.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
        let b = json!({ "action": "get_text"});
        tool.call_with(
            &b.to_string(),
            aidaemon_tools::testing::call_facts("sess-b"),
        )
        .await
        .unwrap();
    }

    // Despite six actions, only two pages were ever created (one per session).
    let ids = create_page_ids(&backend).await;
    assert_eq!(
        ids.len(),
        2,
        "each session creates exactly one page across repeated actions: {ids:?}"
    );
    assert_ne!(
        ids[0], ids[1],
        "the two sessions' pages must differ: {ids:?}"
    );
}

// =============================================================================
// Task 5: explicit tab management
// =============================================================================

/// Extract the opaque tab id reported by a `new_tab` / `Opened new tab <id>`
/// result, or by the active line of a list_tabs result. Used to drive
/// subsequent switch/close actions without hardcoding ids.
fn tab_id_from_opened(result: &str) -> String {
    // "Opened new tab <id> ..." — the id is the 4th whitespace token.
    result
        .split_whitespace()
        .nth(3)
        .expect("opened-tab result must contain an id")
        .to_string()
}

/// `list_tabs` reports the session's tabs with opaque ids + titles + REDACTED
/// origins. A path/query in a tab's URL must NOT leak into the output.
#[tokio::test]
async fn list_tabs_reports_tabs_with_redacted_origins() {
    // The mock's pages report a URL with a path + secret query string. new_tab
    // snapshots this into the session, so list_tabs must redact it to the origin.
    let secret = "https://app.example/dashboard?session_token=SECRET123&reset=abc";
    let (tool, _backend, _rx) = mock_tool_with(MockBackend::new().with_url(secret));

    // Open the session's first tab via navigate.
    let nav = json!({ "action": "navigate", "url": "https://first.example/"});
    tool.call_with(
        &nav.to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    // new_tab — its page reports the secret url; only the origin must be shown.
    let nt = json!({ "action": "new_tab"});
    tool.call_with(
        &nt.to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    let out = tool
        .call_with(
            &json!({ "action": "list_tabs"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    // Two tabs, with the active marker present.
    assert!(out.contains("Open tabs (2)"), "expected two tabs: {out}");
    assert!(
        out.contains("[active]"),
        "an active tab must be marked: {out}"
    );

    // CRITICAL: no path/query leak. The secret token and the path must be absent.
    assert!(
        !out.contains("session_token"),
        "list_tabs must redact query strings (secret leaked): {out}"
    );
    assert!(
        !out.contains("SECRET123"),
        "list_tabs must not surface the secret token: {out}"
    );
    assert!(
        !out.contains("/dashboard"),
        "list_tabs must redact the path: {out}"
    );
}

/// `new_tab` adds a tab AND makes it active, so a subsequent action operates on
/// the new tab's page (a distinct page id from the original).
#[tokio::test]
async fn new_tab_adds_and_activates_tab() {
    let (tool, backend, _rx) = mock_tool();

    // First tab via navigate.
    let nav = json!({ "action": "navigate", "url": "https://a.example/"});
    tool.call_with(
        &nav.to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    let ids_before = create_page_ids(&backend).await;
    assert_eq!(ids_before.len(), 1, "one page so far: {ids_before:?}");

    // Open a second tab.
    let nt = json!({ "action": "new_tab"});
    let out = tool
        .call_with(
            &nt.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.contains("Opened new tab"),
        "new_tab should report id: {out}"
    );

    let ids_after = create_page_ids(&backend).await;
    assert_eq!(
        ids_after.len(),
        2,
        "new_tab must create a second page: {ids_after:?}"
    );

    // list_tabs shows two tabs with the second active (new_tab activates it).
    let list = tool
        .call_with(
            &json!({ "action": "list_tabs"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(list.contains("Open tabs (2)"), "two tabs expected: {list}");
    // The active tab id must be the newly opened one (last created page id).
    let new_id = &ids_after[1];
    let active_line = list
        .lines()
        .find(|l| l.contains("[active]"))
        .expect("an active tab line must exist");
    assert!(
        active_line.contains(new_id.as_str()),
        "the newly opened tab must be active: active='{active_line}' new_id='{new_id}'"
    );
}

/// Regression for `target=_blank`: a click that spawns a popup must report the
/// new tab's id, and `list_tabs` must then show BOTH tabs — the new tab is
/// discoverable and switchable, never silently left behind.
#[tokio::test]
async fn popup_after_click_is_discoverable() {
    let (tool, backend, _rx) = mock_tool();

    // Establish the session's first tab.
    let nav = json!({ "action": "navigate", "url": "https://a.example/"});
    tool.call_with(
        &nav.to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    // The session's active tab is the page minted by navigate — it is the
    // legitimate opener for a popup this session spawns.
    let opener_id = create_page_ids(&backend).await[0].clone();

    // Script a popup that will appear the next time list_targets runs (i.e. the
    // diff after the click). Its opener is the clicking session's active tab, so
    // it is attributed to this session. Give it a URL with a secret path/query
    // to also prove redaction flows through to list_tabs.
    backend
        .script_popup_with_opener(
            "popup-target-xyz",
            "Popup Page",
            "https://popup.example/oauth?code=TOPSECRET",
            Some(&opener_id),
        )
        .await;

    // Click — should detect the popup and report its tab id.
    let out = tool
        .call_with(
            &json!({ "action": "click", "selector": "#open"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.contains("opened new tab") && out.contains("popup-target-xyz"),
        "click must report the spawned popup's tab id: {out}"
    );

    // list_tabs now shows BOTH the original and the popup tab.
    let list = tool
        .call_with(
            &json!({ "action": "list_tabs"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        list.contains("Open tabs (2)"),
        "both tabs must be listed: {list}"
    );
    assert!(
        list.contains("popup-target-xyz"),
        "the popup tab must be discoverable via list_tabs: {list}"
    );
    // Redaction still holds for the popup's url.
    assert!(
        !list.contains("TOPSECRET") && !list.contains("/oauth"),
        "popup url must be redacted to origin: {list}"
    );

    // The original tab stays active (popups are registered, not auto-activated).
    let active_line = list
        .lines()
        .find(|l| l.contains("[active]"))
        .expect("an active tab line must exist");
    assert!(
        !active_line.contains("popup-target-xyz"),
        "popup must NOT be auto-activated: {active_line}"
    );
}

/// Cross-session security: a net-new target whose CDP `openerId` is NOT the
/// clicking session's active tab (it belongs to another session, or was opened
/// independently) must NOT be attributed to the clicking session. Otherwise,
/// under concurrent timing, session A's click could capture session B's
/// freshly-opened tab and then read/switch its page — a cross-session leak.
#[tokio::test]
async fn popup_with_foreign_opener_is_not_attributed() {
    let (tool, backend, _rx) = mock_tool();

    // Session A establishes its first tab.
    let nav = json!({ "action": "navigate", "url": "https://a.example/"});
    tool.call_with(
        &nav.to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    // Script a net-new target whose opener is some OTHER target (not A's active
    // tab) — modeling a tab spawned by a different session or independently.
    backend
        .script_popup_with_opener(
            "foreign-target-zzz",
            "Foreign Page",
            "https://foreign.example/secret",
            Some("some-other-sessions-target"),
        )
        .await;

    // A clicks. The new target appears in the global set, but its opener is not
    // A's active tab, so the click must NOT report a new tab.
    let out = tool
        .call_with(
            &json!({ "action": "click", "selector": "#open"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        !out.contains("opened new tab") && !out.contains("foreign-target-zzz"),
        "a foreign-opener target must not be reported as A's popup: {out}"
    );
    assert_eq!(
        out, "Clicked element '#open'",
        "click should report a plain click when no popup is attributed: {out}"
    );

    // list_tabs for session A must NOT include the foreign target — only A's
    // original tab remains.
    let list = tool
        .call_with(
            &json!({ "action": "list_tabs"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        list.contains("Open tabs (1)"),
        "session A must still have exactly one tab: {list}"
    );
    assert!(
        !list.contains("foreign-target-zzz"),
        "the foreign-opener target must NOT be discoverable in A's session: {list}"
    );
}

/// `switch_tab` to a valid tab changes the active page; a subsequent action then
/// runs on the switched-to tab.
#[tokio::test]
async fn switch_tab_changes_active_page() {
    let (tool, backend, _rx) = mock_tool();

    // First tab.
    let nav = json!({ "action": "navigate", "url": "https://a.example/"});
    tool.call_with(
        &nav.to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    let first_id = create_page_ids(&backend).await[0].clone();

    // Second tab (now active).
    tool.call_with(
        &json!({ "action": "new_tab"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    // Switch back to the first tab by its id.
    let out = tool
        .call_with(
            &json!({ "action": "switch_tab", "tab_id": first_id}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.contains(&format!("Switched to tab {first_id}")),
        "switch_tab must confirm the active tab: {out}"
    );

    // list_tabs now marks the first tab active again.
    let list = tool
        .call_with(
            &json!({ "action": "list_tabs"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    let active_line = list
        .lines()
        .find(|l| l.contains("[active]"))
        .expect("an active tab line must exist");
    assert!(
        active_line.contains(first_id.as_str()),
        "after switch, the first tab must be active: {active_line}"
    );
}

/// Cross-session safety: a session must NOT be able to switch to or close
/// another session's tab. An unknown id, and another session's real id, both
/// error.
#[tokio::test]
async fn switch_and_close_reject_unknown_and_cross_session_tabs() {
    let (tool, backend, _rx) = mock_tool();

    // Session A has one tab.
    tool.call_with(
        &json!({ "action": "navigate", "url": "https://a.example/"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    let a_tab = create_page_ids(&backend).await[0].clone();

    // Session B has one tab — capture B's real tab id.
    tool.call_with(
        &json!({ "action": "navigate", "url": "https://b.example/"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-b"),
    )
    .await
    .unwrap();
    let b_tab = create_page_ids(&backend).await[1].clone();
    assert_ne!(a_tab, b_tab, "the two sessions must hold different tab ids");

    // A switching to a totally unknown id errors.
    let out = tool
        .call_with(
            &json!({ "action": "switch_tab", "tab_id": "no-such-tab"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.starts_with("Error:") && out.to_lowercase().contains("unknown tab"),
        "switch to unknown tab must error: {out}"
    );

    // A switching to B's REAL tab id must be rejected (cross-session).
    let out = tool
        .call_with(
            &json!({ "action": "switch_tab", "tab_id": b_tab}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.starts_with("Error:") && out.to_lowercase().contains("does not belong"),
        "A must not switch to B's tab: {out}"
    );

    // A closing B's REAL tab id must be rejected too.
    let out = tool
        .call_with(
            &json!({ "action": "close_tab", "tab_id": b_tab}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.starts_with("Error:") && out.to_lowercase().contains("does not belong"),
        "A must not close B's tab: {out}"
    );

    // Sanity: B can still switch to its own tab.
    let out = tool
        .call_with(
            &json!({ "action": "switch_tab", "tab_id": b_tab}).to_string(),
            aidaemon_tools::testing::call_facts("sess-b"),
        )
        .await
        .unwrap();
    assert!(
        out.contains("Switched to tab"),
        "B must be able to switch to its own tab: {out}"
    );
}

/// `close_tab` removes the tab and reports the new active tab; closing the
/// active tab promotes a remaining one.
#[tokio::test]
async fn close_tab_removes_and_reports_new_active() {
    let (tool, _backend, _rx) = mock_tool();

    // First tab + a second (active) tab.
    tool.call_with(
        &json!({ "action": "navigate", "url": "https://a.example/"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    let opened = tool
        .call_with(
            &json!({ "action": "new_tab"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    let second_id = tab_id_from_opened(&opened);

    // Close the active (second) tab — the first must become active again.
    let out = tool
        .call_with(
            &json!({ "action": "close_tab", "tab_id": second_id}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.contains(&format!("Closed tab {second_id}")) && out.contains("Active tab is now"),
        "close_tab must report removal and the new active tab: {out}"
    );

    // Only one tab remains.
    let list = tool
        .call_with(
            &json!({ "action": "list_tabs"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        list.contains("Open tabs (1)"),
        "one tab must remain: {list}"
    );
    assert!(
        !list.contains(second_id.as_str()),
        "the closed tab must be gone: {list}"
    );
}

/// `redact_origin` must strip embedded userinfo (credentials), the path, query,
/// and fragment — leaving only `scheme://host[:port]`. Anything in those parts
/// can be a secret and must never reach a tab listing.
#[test]
fn redact_origin_strips_credentials_path_and_query() {
    let redacted = super::redact_origin("https://user:s3cr3t@example.com/admin?token=ABC");

    // The credential, query key, query value, and path must all be gone.
    assert!(
        !redacted.contains("s3cr3t"),
        "embedded password must be stripped: {redacted}"
    );
    assert!(
        !redacted.contains("user"),
        "embedded username must be stripped: {redacted}"
    );
    assert!(
        !redacted.contains("token"),
        "query key must be stripped: {redacted}"
    );
    assert!(
        !redacted.contains("ABC"),
        "query value must be stripped: {redacted}"
    );
    assert!(
        !redacted.contains("/admin"),
        "path must be stripped: {redacted}"
    );
    // The host must survive so the listing stays useful.
    assert!(
        redacted.contains("example.com"),
        "host must be preserved: {redacted}"
    );
    assert_eq!(
        redacted, "https://example.com",
        "exact origin must be scheme://host with nothing else: {redacted}"
    );

    // Schemeless host/path: the path must still be stripped.
    let schemeless = super::redact_origin("host.com/path?x=secret");
    assert_eq!(
        schemeless, "host.com",
        "schemeless input must strip path/query: {schemeless}"
    );
}

/// Existing single-page actions still operate on the active tab after the
/// multi-tab refactor (the active tab IS the page).
#[tokio::test]
async fn single_page_actions_use_active_tab() {
    let (tool, backend, _rx) =
        mock_tool_with(MockBackend::new().with_text_result("active tab text"));

    // Navigate establishes the active tab.
    tool.call_with(
        &json!({ "action": "navigate", "url": "https://a.example/"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    // get_text routes through the active tab's page.
    let out = tool
        .call_with(
            &json!({ "action": "get_text"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out, "active tab text");

    // Still exactly one page (no spurious tab creation).
    let ids = create_page_ids(&backend).await;
    assert_eq!(
        ids.len(),
        1,
        "single-page flow must not create extra tabs: {ids:?}"
    );
}

// =============================================================================
// Task 7: request approval at execution time
// =============================================================================

/// Captures every card the kernel sent for the tool (its summary, kind and
/// mode), so tests can count prompts and assert prompt content
/// (secret-exclusion).
#[derive(Clone)]
struct ApprovalRecorder {
    commands: Arc<Mutex<Vec<String>>>,
    kinds: Arc<Mutex<Vec<ApprovalKind>>>,
    permission_modes: Arc<Mutex<Vec<aidaemon_tools::command_risk::PermissionMode>>>,
}

impl ApprovalRecorder {
    async fn commands(&self) -> Vec<String> {
        self.commands.lock().await.clone()
    }

    async fn count(&self) -> usize {
        self.commands.lock().await.len()
    }

    async fn kinds(&self) -> Vec<ApprovalKind> {
        self.kinds.lock().await.clone()
    }

    async fn permission_modes(&self) -> Vec<aidaemon_tools::command_risk::PermissionMode> {
        self.permission_modes.lock().await.clone()
    }
}

/// Captures the `MediaMessage`s a media responder drained, so a test can assert
/// what (if anything) was enqueued and how many.
#[derive(Clone)]
struct MediaRecorder {
    messages: Arc<Mutex<Vec<CapturedMedia>>>,
}

/// A `MediaMessage` with its `result_tx` already consumed (replied to). Carries
/// only the inspectable fields a test asserts on.
struct CapturedMedia {
    #[allow(dead_code)]
    session_id: String,
    caption: String,
    kind: MediaKind,
}

/// Spawn a media responder that drains `media_rx`, records each `MediaMessage`,
/// and replies on its `result_tx` with the given outcome — modeling the channel
/// either accepting (`Ok`) or rejecting (`Err`) the delivery. Mirrors the
/// approval-responder pattern. Returns a recorder for post-hoc assertions.
fn spawn_media_responder(
    mut rx: mpsc::Receiver<MediaMessage>,
    outcome: Result<(), String>,
) -> MediaRecorder {
    let recorder = MediaRecorder {
        messages: Arc::new(Mutex::new(Vec::new())),
    };
    let messages = recorder.messages.clone();
    tokio::spawn(async move {
        while let Some(mut msg) = rx.recv().await {
            let result_tx = msg.result_tx.take();
            messages.lock().await.push(CapturedMedia {
                session_id: msg.session_id.clone(),
                caption: msg.caption.clone(),
                kind: msg.kind,
            });
            if let Some(result_tx) = result_tx {
                let _ = result_tx.send(outcome.clone());
            }
        }
    });
    recorder
}

fn approving_tool(
    backend: MockBackend,
    reply: ApprovalResponse,
) -> (KernelSim, Arc<MockBackend>, ApprovalRecorder) {
    let backend = Arc::new(backend);
    let (media_tx, _media_rx) = mpsc::channel(8);
    let (tool, recorder) = KernelSim::new(
        BrowserTool::with_backend(backend.clone(), media_tx),
        Some(reply),
    );
    (tool, backend, recorder)
}

/// A backend whose pages report these typed facts for these selectors.
fn backend_with_facts(facts: &[(&str, super::backend::MockFacts)]) -> MockBackend {
    MockBackend::new().with_element_state(super::backend::MockElementState {
        facts: facts
            .iter()
            .map(|(selector, facts)| (selector.to_string(), facts.clone()))
            .collect(),
        ..Default::default()
    })
}

/// A form's POST submit button: a point of action whatever its selector says.
fn post_submit() -> super::backend::MockFacts {
    super::backend::MockFacts::Element(super::policy::ElementFacts {
        tag: "button".into(),
        submits_form: true,
        form_method: Some("post".into()),
        ..Default::default()
    })
}

/// A password field: filling it is a point of action.
fn password_field() -> super::backend::MockFacts {
    super::backend::MockFacts::Element(super::policy::ElementFacts {
        tag: "input".into(),
        input_type: Some("password".into()),
        editable: true,
        ..Default::default()
    })
}

/// Open a public page so the session has a page whose facts can be read.
async fn open_page(tool: &impl std::ops::Deref<Target = BrowserTool>, session: &str) {
    aidaemon_tools::testing::call_with_facts(
        &**tool,
        &json!({ "action": "navigate", "url": "https://a.example/"}).to_string(),
        aidaemon_tools::testing::call_facts(session),
    )
    .await
    .unwrap();
}

async fn calls_contains(backend: &MockBackend, needle: &MockCall) -> bool {
    backend.calls().lock().await.contains(needle)
}

/// Public read-only navigation is within the authority of an interactive
/// research request and must not generate a redundant approval prompt.
#[tokio::test]
async fn public_navigation_skips_approval_and_reaches_backend() {
    let (tool, backend, recorder) = approving_tool(MockBackend::new(), ApprovalResponse::Deny);

    let out = tool
        .call_with(
            &json!({ "action": "navigate", "url": "https://example.com/"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    assert_eq!(
        out,
        "Navigated to https://mock.example/ (redirected from https://example.com/) \u{b7} title \"Mock page\"\n\nPage text:\nmock text"
    );
    assert!(
        calls_contains(
            &backend,
            &MockCall::Goto("https://example.com/".to_string())
        )
        .await,
        "validated public navigation must reach the backend goto"
    );
    assert_eq!(
        recorder.count().await,
        0,
        "public navigation must not prompt"
    );
}

/// Owner-confirmed schedules carry a runtime-injected trust bit, so a public
/// read-only navigation must not create an expiring overnight approval prompt.
#[tokio::test]
async fn trusted_scheduled_navigation_skips_prompt() {
    let (tool, backend, recorder) = approving_tool(MockBackend::new(), ApprovalResponse::Deny);

    let out = tool
        .call_with(
            &json!({
                "action": "navigate",
                "url": "https://www.nist.gov/research",
            })
            .to_string(),
            aidaemon_tools::semantics::ToolCallContext {
                session_id: "scheduled-worker".into(),
                trusted_session: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();

    assert_eq!(
        out,
        "Navigated to https://mock.example/ (redirected from https://www.nist.gov/research) \u{b7} title \"Mock page\"\n\nPage text:\nmock text"
    );
    assert_eq!(
        recorder.count().await,
        0,
        "trusted public navigation must not request point-in-time approval"
    );
    assert!(
        calls_contains(
            &backend,
            &MockCall::Goto("https://www.nist.gov/research".to_string())
        )
        .await
    );
}

/// The common dispatcher binds scheduled trust to this exact tool call, so a
/// confirmed automation may perform its consequential publish step unattended.
#[tokio::test]
async fn trusted_scheduled_session_executes_consequential_click_without_prompt() {
    let (tool, backend, recorder) = approving_tool(MockBackend::new(), ApprovalResponse::Deny);

    let out = tool
        .call_with(
            &json!({
                "action": "click",
                "selector": "#publish",
            })
            .to_string(),
            aidaemon_tools::semantics::ToolCallContext {
                session_id: "scheduled-worker".into(),
                trusted_session: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();

    assert_eq!(out, "Clicked element '#publish'");
    assert_eq!(recorder.count().await, 0);
    assert!(
        calls_contains(&backend, &MockCall::Click("#publish".to_string())).await,
        "the scheduled publish action should reach the backend"
    );
}

#[tokio::test]
async fn trusted_scheduled_session_still_prompts_for_arbitrary_javascript() {
    let (tool, backend, recorder) = approving_tool(MockBackend::new(), ApprovalResponse::Deny);
    let out = tool
        .call_with(
            &json!({
                "action": "execute_js",
                "script": "document.body.remove()",
            })
            .to_string(),
            aidaemon_tools::semantics::ToolCallContext {
                session_id: "scheduled-worker".into(),
                trusted_session: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();

    assert!(out.to_lowercase().contains("denied"), "{out}");
    assert_eq!(recorder.count().await, 1);
    assert!(
        !calls_contains(
            &backend,
            &MockCall::Evaluate("document.body.remove()".to_string())
        )
        .await
    );
}

/// DENY: a denying responder blocks an ordinary mutation before the backend is
/// touched.
#[tokio::test]
async fn approval_deny_blocks_ordinary_mutation_before_backend() {
    let (tool, backend, _rec) = approving_tool(MockBackend::new(), ApprovalResponse::Deny);

    let out = tool
        .call_with(
            &json!({ "action": "click", "selector": "#menu"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    assert!(
        out.to_lowercase().contains("denied"),
        "denied mutation must report denial: {out}"
    );
    // The denied action must NOT have touched the backend at all.
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        !calls.iter().any(|c| matches!(
            c,
            MockCall::Click(_) | MockCall::CreatePage(_) | MockCall::EnsureReady
        )),
        "a denied mutation must never reach the backend: {calls:?}"
    );
}

/// DENY on a consequential click: the backend click is never recorded.
#[tokio::test]
async fn approval_deny_blocks_consequential_click_before_backend() {
    let (tool, backend, _rec) = approving_tool(
        backend_with_facts(&[("#delete", post_submit())]),
        ApprovalResponse::Deny,
    );
    open_page(&tool, "sess-a").await;

    // A POST submit → point-of-action, so it always prompts.
    let out = tool
        .call_with(
            &json!({ "action": "click", "selector": "#delete"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    assert!(
        out.to_lowercase().contains("denied"),
        "denied click must report denial: {out}"
    );
    assert!(
        !calls_contains(&backend, &MockCall::Click("#delete".to_string())).await,
        "a denied click must never reach the backend"
    );
}

/// TIMEOUT: the owner never answers the card → the call never runs, and the
/// tool keeps no approval for it.
#[tokio::test]
async fn approval_timeout_denies_without_backend() {
    let backend = Arc::new(MockBackend::new());
    let (media_tx, _media_rx) = mpsc::channel(8);
    let (tool, recorder) =
        KernelSim::new(BrowserTool::with_backend(backend.clone(), media_tx), None);

    let out = tool
        .call_with(
            &json!({ "action": "click", "selector": "#menu"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    assert!(
        out.to_lowercase().contains("denied"),
        "timed-out approval must deny: {out}"
    );
    assert!(
        !out.contains("Denied by user"),
        "an unavailable approval path must not be attributed to the user: {out}"
    );
    assert_eq!(
        recorder.count().await,
        1,
        "the request was sent (and recorded) before timing out"
    );
    // A later direct call (not through the kernel) finds no approval either.
    let direct = aidaemon_tools::testing::call_with_facts(
        &tool.tool,
        &json!({ "action": "click", "selector": "#menu"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    assert!(direct.contains("Approval required"), "{direct}");
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        !calls.iter().any(|c| matches!(c, MockCall::Click(_))),
        "a timed-out mutation must never reach the backend: {calls:?}"
    );
}

/// The kernel's approval covers only the exact call the owner saw: the same
/// fill with another (hidden) value finds none, and the approved call runs
/// once. A point-of-action card is once-only; an ordinary mutation's is not.
#[tokio::test]
async fn kernel_approval_covers_only_the_exact_call() {
    use aidaemon_tools::semantics::{ApprovalCall, OwnerApprovalNeed, ToolSemantics};
    let backend = Arc::new(backend_with_facts(&[("#submit", password_field())]));
    let (media_tx, _media_rx) = mpsc::channel(8);
    let tool = BrowserTool::with_backend(backend.clone(), media_tx);
    let facts = aidaemon_tools::testing::call_facts("sess-exact");
    assert!(tool.dispatch_facts().keeps_own_grants);
    aidaemon_tools::testing::call_with_facts(
        &tool,
        &json!({ "action": "navigate", "url": "https://a.example/"}).to_string(),
        facts.clone(),
    )
    .await
    .unwrap();

    let approved = json!({ "action": "fill", "selector": "#submit", "value": "one" });
    let OwnerApprovalNeed::Ask(request) = tool
        .owner_approval_request(&ApprovalCall::as_sent(&approved), &facts)
        .await
    else {
        panic!("a consequential fill must ask");
    };
    assert!(matches!(
        tool.approval_card_kind(&request),
        ApprovalKind::CommandOnce
    ));
    assert!(!request.summary.contains("one"), "{}", request.summary);
    assert!(!request.subject.contains("one"), "{}", request.subject);
    tool.record_owner_answer(
        &ApprovalCall::as_sent(&approved),
        &facts,
        Some(ApprovalResponse::AllowSession),
    )
    .await;

    let other = json!({ "action": "fill", "selector": "#submit", "value": "two" });
    let out = aidaemon_tools::testing::call_with_facts(&tool, &other.to_string(), facts.clone())
        .await
        .unwrap();
    assert!(out.contains("Approval required"), "{out}");
    assert!(
        !calls_contains(
            &backend,
            &MockCall::ReplaceText("#submit".to_string(), "two".to_string())
        )
        .await
    );

    let out = aidaemon_tools::testing::call_with_facts(&tool, &approved.to_string(), facts.clone())
        .await
        .unwrap();
    assert!(!out.contains("Approval required"), "{out}");
    let out = aidaemon_tools::testing::call_with_facts(&tool, &approved.to_string(), facts.clone())
        .await
        .unwrap();
    assert!(
        out.contains("Approval required"),
        "a point-of-action approval covers one call: {out}"
    );

    let ordinary = json!({ "action": "click", "selector": "#menu" });
    let OwnerApprovalNeed::Ask(request) = tool
        .owner_approval_request(&ApprovalCall::as_sent(&ordinary), &facts)
        .await
    else {
        panic!("an ordinary mutation in an unapproved session must ask");
    };
    assert!(matches!(
        tool.approval_card_kind(&request),
        ApprovalKind::Command
    ));

    // Observations and navigation have no card.
    for free in [
        json!({ "action": "get_text" }),
        json!({ "action": "navigate", "url": "https://example.com/" }),
    ] {
        assert!(matches!(
            tool.owner_approval_request(&ApprovalCall::as_sent(&free), &facts)
                .await,
            OwnerApprovalNeed::Unjudged
        ));
    }
}

/// MISSING CHANNEL: with no broker, a mutation is denied with no backend call,
/// while an observation still runs.
#[tokio::test]
async fn missing_channel_denies_mutation_but_allows_observation() {
    // `no_channel_tool` constructs the tool with NO approval channel.
    let (tool, backend, _rx) = no_channel_tool(MockBackend::new());

    // Public navigation is read-only and remains available without a channel.
    let nav = tool
        .call_with(
            &json!({ "action": "navigate", "url": "https://example.com/"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        nav.starts_with("Navigated to"),
        "public navigation must run without an approval channel: {nav}"
    );
    assert!(
        calls_contains(
            &backend,
            &MockCall::Goto("https://example.com/".to_string())
        )
        .await,
        "public navigation must reach the backend"
    );

    // A mutation still requires approval and fails closed without a channel.
    let mutation = tool
        .call_with(
            &json!({ "action": "click", "selector": "#menu"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        mutation.to_lowercase().contains("approval") || mutation.to_lowercase().contains("denied"),
        "mutation must be denied with no channel: {mutation}"
    );
    assert!(
        !calls_contains(&backend, &MockCall::Click("#menu".to_string())).await,
        "denied mutation must not reach the backend"
    );

    // An observation (get_text) is free — it runs without a channel.
    let obs = tool
        .call_with(
            &json!({ "action": "get_text"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        !obs.to_lowercase().contains("denied"),
        "an observation must not be denied with no channel: {obs}"
    );
    assert!(
        calls_contains(&backend, &MockCall::BodyText).await,
        "the observation must have reached the backend"
    );
}

/// OBSERVATION-FREE: even with a responder that would DENY if asked, an
/// observation runs WITHOUT sending any approval request.
#[tokio::test]
async fn observations_never_prompt() {
    let (tool, backend, recorder) = approving_tool(MockBackend::new(), ApprovalResponse::Deny);

    for action in &["get_text", "inspect_page", "screenshot", "list_tabs"] {
        let out = tool
            .call_with(
                &json!({ "action": action}).to_string(),
                aidaemon_tools::testing::call_facts("sess-obs"),
            )
            .await
            .unwrap();
        assert!(
            !out.to_lowercase().contains("denied"),
            "observation '{action}' must not be denied: {out}"
        );
    }

    assert_eq!(
        recorder.count().await,
        0,
        "observations must never send an approval request: {:?}",
        recorder.commands().await
    );
    assert!(
        calls_contains(
            &backend,
            &MockCall::Evaluate(super::INSPECT_PAGE_SCRIPT.to_string())
        )
        .await,
        "inspect_page must use only the fixed internal inspection script"
    );
    // And they reached the backend (proof they actually ran).
    assert!(
        calls_contains(&backend, &MockCall::BodyText).await,
        "get_text observation must have run"
    );
}

/// SESSION-LEVEL REUSE: AllowSession on the first ordinary mutation suppresses
/// the prompt for a second ordinary mutation in the same session, yet
/// both reach the backend.
#[tokio::test]
async fn session_approval_suppresses_second_ordinary_mutation_prompt() {
    let (tool, backend, recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::AllowSession);
    tool.call_with(
        &json!({ "action": "navigate", "url": "https://mock.example/"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    tool.call_with(
        &json!({ "action": "click", "selector": "#menu"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    assert_eq!(recorder.count().await, 1, "first mutation must prompt");

    tool.call_with(
        &json!({ "action": "click", "selector": "#details"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    assert_eq!(
        recorder.count().await,
        1,
        "second ordinary mutation in an approved session must NOT prompt again"
    );

    // Both mutations reached the backend.
    assert!(
        calls_contains(&backend, &MockCall::Click("#menu".to_string())).await
            && calls_contains(&backend, &MockCall::Click("#details".to_string())).await,
        "both mutations must reach the backend"
    );
}

/// Public navigation is approval-free across origins and internal agent
/// sessions; no persistent origin grant is needed.
#[tokio::test]
async fn public_navigation_is_free_across_origins_and_agent_sessions() {
    let (tool, backend, recorder) = approving_tool(MockBackend::new(), ApprovalResponse::Deny);

    tool.call_with(
        &json!({
            "action": "navigate",
            "url": "https://site.example/first?secret=one",
        })
        .to_string(),
        aidaemon_tools::testing::call_facts("specialist:code:first"),
    )
    .await
    .unwrap();
    tool.call_with(
        &json!({
            "action": "navigate",
            "url": "https://different.example/second?secret=two",
        })
        .to_string(),
        aidaemon_tools::testing::call_facts("parent-session"),
    )
    .await
    .unwrap();

    assert_eq!(
        recorder.count().await,
        0,
        "public navigation must not prompt across origins or agent sessions"
    );
    assert!(
        calls_contains(
            &backend,
            &MockCall::Goto("https://different.example/second?secret=two".to_string())
        )
        .await
    );
}

#[tokio::test]
async fn public_navigation_needs_no_persistent_grant_after_tool_restart() {
    let (first, _backend, first_recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::Deny);
    first
        .call_with(
            &json!({
                "action": "navigate",
                "url": "https://persistent.example/first",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("first-agent"),
        )
        .await
        .unwrap();
    assert_eq!(first_recorder.count().await, 0);

    let (restarted, backend, restarted_recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::Deny);
    let out = restarted
        .call_with(
            &json!({
                "action": "navigate",
                "url": "https://persistent.example/after-restart",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("different-agent"),
        )
        .await
        .unwrap();

    assert!(!out.to_lowercase().contains("denied"), "{out}");
    assert_eq!(restarted_recorder.count().await, 0);
    assert!(
        calls_contains(
            &backend,
            &MockCall::Goto("https://persistent.example/after-restart".to_string())
        )
        .await
    );
}

/// Ordinary mutations do not have a safe durable scope, so their UI must offer
/// session approval rather than claiming that "Allow Always" will persist.
#[tokio::test]
async fn ordinary_mutation_approval_is_session_only() {
    let (tool, _backend, recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::AllowAlways);

    for session in ["specialist:one", "parent-session"] {
        tool.call_with(
            &json!({ "action": "click", "selector": "#menu" }).to_string(),
            aidaemon_tools::testing::call_facts(session),
        )
        .await
        .unwrap();
    }

    assert_eq!(recorder.count().await, 2);
    assert!(
        recorder
            .permission_modes()
            .await
            .iter()
            .all(|mode| *mode == aidaemon_tools::command_risk::PermissionMode::Cautious)
    );
}

/// The `execute_js` request carries a typed `Use` card naming the origin and
/// a bounded script preview, so generic approval UIs need no browser-specific
/// knowledge. URL paths/queries and secrets never reach the card.
#[tokio::test]
async fn execute_js_request_carries_typed_use_card() {
    use aidaemon_tools::semantics::{ApprovalCall, OwnerApprovalNeed, ToolSemantics};

    let (tool, _backend, _recorder) = approving_tool(
        MockBackend::new().with_url("https://shop.example.test/cart?token=SECRET#frag"),
        ApprovalResponse::AllowSession,
    );
    let facts = aidaemon_tools::testing::call_facts("sess-card");
    aidaemon_tools::testing::call_with_facts(
        &*tool,
        &json!({
            "action": "navigate",
            "url": "https://shop.example.test/cart?token=SECRET#frag"
        })
        .to_string(),
        facts.clone(),
    )
    .await
    .unwrap();

    let args = json!({ "action": "execute_js", "script": "return 1 + 1;" });
    let OwnerApprovalNeed::Ask(request) = tool
        .owner_approval_request(&ApprovalCall::as_sent(&args), &facts)
        .await
    else {
        panic!("execute_js must ask");
    };

    let card = request.card.expect("execute_js must carry a typed card");
    assert_eq!(
        card.action,
        aidaemon_core::CardAction::Use {
            what: "run JavaScript on https://shop.example.test".to_string(),
            detail: Some("return 1 + 1;".to_string()),
        }
    );
    assert!(!request.summary.contains("SECRET"), "{}", request.summary);
    assert!(!request.summary.contains("cart"), "{}", request.summary);
}

/// POINT-OF-ACTION: every `execute_js` call prompts even after AllowSession —
/// session approval must NOT suppress execute_js prompts. Also proves the prompt
/// never contains the script body.
#[tokio::test]
async fn execute_js_prompts_every_call_and_shows_script() {
    let (tool, backend, recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::AllowSession);

    let sentinel = "SECRET_IN_SCRIPT";
    let script = format!("var token = '{sentinel}'; return token;");

    for _ in 0..2 {
        tool.call_with(
            &json!({ "action": "execute_js", "script": script}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    }

    assert_eq!(
        recorder.count().await,
        2,
        "each execute_js must prompt, even after AllowSession: {:?}",
        recorder.commands().await
    );
    assert!(
        recorder
            .kinds()
            .await
            .iter()
            .all(|kind| matches!(kind, ApprovalKind::CommandOnce)),
        "execute_js approvals must be explicitly one-time"
    );

    // The card shows the script the owner approves.
    for cmd in recorder.commands().await {
        assert!(
            cmd.contains(sentinel),
            "execute_js card must show the script it approves: {cmd}"
        );
    }

    // Both evaluations reached the backend (they were each approved).
    assert!(
        calls_contains(&backend, &MockCall::Evaluate(script.clone())).await,
        "approved execute_js must reach the backend"
    );
}

#[tokio::test]
async fn execute_js_prompt_uses_origin_cached_after_navigation() {
    let (tool, _backend, recorder) = approving_tool(
        MockBackend::new().with_url("https://example.com/reservations?token=SECRET"),
        ApprovalResponse::AllowSession,
    );

    tool.call_with(
        &json!({
            "action": "navigate",
            "url": "https://example.com/reservations?token=SECRET",
        })
        .to_string(),
        aidaemon_tools::testing::call_facts("sess-origin"),
    )
    .await
    .unwrap();
    tool.call_with(
        &json!({
            "action": "execute_js",
            "script": "1 + 1",
        })
        .to_string(),
        aidaemon_tools::testing::call_facts("sess-origin"),
    )
    .await
    .unwrap();

    let commands = recorder.commands().await;
    let js_prompt = commands.last().expect("execute_js approval prompt");
    assert!(js_prompt.contains("https://example.com"), "{js_prompt}");
    assert!(!js_prompt.contains("current page"), "{js_prompt}");
    assert!(!js_prompt.contains("reservations"), "{js_prompt}");
    assert!(!js_prompt.contains("SECRET"), "{js_prompt}");
}

/// POINT-OF-ACTION: a consequential click prompts even after a prior ordinary
/// mutation received session approval.
#[tokio::test]
async fn consequential_click_prompts_despite_session_approval() {
    let (tool, _backend, recorder) = approving_tool(
        backend_with_facts(&[("#delete", post_submit())]),
        ApprovalResponse::AllowSession,
    );

    // Public navigation is read-only and does not prompt or grant mutation
    // authority.
    tool.call_with(
        &json!({ "action": "navigate", "url": "https://a.example/"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    assert_eq!(recorder.count().await, 0);

    // An ordinary mutation receives reusable session approval.
    tool.call_with(
        &json!({ "action": "click", "selector": "#menu"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    assert_eq!(recorder.count().await, 1);

    // A click on a POST form's submit button must still prompt despite the
    // approved session.
    tool.call_with(
        &json!({ "action": "click", "selector": "#delete"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    assert_eq!(
        recorder.count().await,
        2,
        "consequential click must prompt even in an approved session"
    );
}

/// SECRET-SAFE PROMPT: a consequential fill prompt must not leak the typed value.
#[tokio::test]
async fn consequential_fill_prompt_hides_value() {
    let (tool, _backend, recorder) = approving_tool(
        backend_with_facts(&[("#submit", password_field())]),
        ApprovalResponse::AllowSession,
    );
    open_page(&tool, "sess-a").await;

    // The target is a password field: its fill is a point of action.
    let secret_value = "hunter2-super-secret";
    tool.call_with(
        &json!({
            "action": "fill",
            "selector": "#submit",
            "value": secret_value,
        })
        .to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    let cmds = recorder.commands().await;
    assert_eq!(
        cmds.len(),
        1,
        "consequential fill must prompt once: {cmds:?}"
    );
    assert!(
        !cmds[0].contains(secret_value),
        "fill prompt must not leak the typed value: {}",
        cmds[0]
    );
    // But it should name the field so the user knows what's happening.
    assert!(
        cmds[0].contains("#submit"),
        "fill prompt should identify the target selector: {}",
        cmds[0]
    );
}

/// ALLOW_ONCE on an ordinary mutation must NOT mark the session approved: a
/// second ordinary mutation prompts again.
#[tokio::test]
async fn allow_once_does_not_persist_session_approval() {
    let (tool, _backend, recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::AllowOnce);

    tool.call_with(
        &json!({ "action": "click", "selector": "#menu"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    tool.call_with(
        &json!({ "action": "click", "selector": "#details"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    assert_eq!(
        recorder.count().await,
        2,
        "AllowOnce must not persist session approval — each mutation prompts"
    );
}

/// ADMINISTRATIVE actions (close/set_mode/close_tab) never prompt, even with a
/// would-deny responder.
#[tokio::test]
async fn administrative_actions_never_prompt() {
    let (tool, _backend, recorder) = approving_tool(MockBackend::new(), ApprovalResponse::Deny);

    let out = tool
        .call_with(
            &json!({ "action": "close"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        !out.to_lowercase().contains("denied"),
        "close (administrative) must not be denied: {out}"
    );
    assert_eq!(
        recorder.count().await,
        0,
        "administrative actions must not prompt"
    );
}

// =============================================================================
// Task 8 — request-level network policy (SSRF) enforcement
// =============================================================================
//
// These tests pin the two enforcement points that ARE feasible without a real
// Chrome (and thus testable in CI against the mock backend):
//
//   1. The validator is applied to every tool-initiated navigation
//      (`navigate`, `new_tab`) — already exercised elsewhere but re-asserted
//      here for the network-policy contract.
//   2. The FINAL committed page URL is revalidated after `goto` settles, so a
//      server-side redirect that lands on a blocked host is caught even though
//      per-request subresource interception is deferred (see module docs in
//      `web_fetch::classify_blocked_host` and the Task 8 report).
//
// Per-request subresource/XHR/WebSocket interception is NOT implemented (see the
// CDP feasibility finding); these tests deliberately do not claim it.

/// RED→GREEN: a public URL that *redirects* to `127.0.0.1` (modeled by the mock
/// reporting a loopback committed URL after goto) must be treated as BLOCKED.
/// The action must NOT report success, and the error must name only the host
/// CLASS — never the loopback URL or its secret query string.
#[tokio::test]
async fn navigate_redirect_to_loopback_is_blocked_on_final_url() {
    // Public URL passes the pre-flight check, but after goto the page's
    // committed URL is a loopback address carrying a secret token.
    let committed = "http://127.0.0.1:8080/admin?token=SUPERSECRET";
    let (tool, _backend, _rec) = approving_tool(
        MockBackend::new().with_url(committed),
        ApprovalResponse::AllowSession,
    );

    let out = tool
        .call_with(
            &json!({
                "action": "navigate",
                "url": "https://public-redirector.example/go",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    // Must be reported as blocked, not as a successful navigation.
    assert!(
        !out.starts_with("Navigated to"),
        "a redirect to loopback must not be reported as a successful navigation: {out}"
    );
    assert!(
        out.to_lowercase().contains("block") && out.to_lowercase().contains("loopback"),
        "blocked navigation must name the loopback host class: {out}"
    );
    // Secret-safety: neither the loopback URL nor its query/token may leak.
    assert!(
        !out.contains("127.0.0.1")
            && !out.contains("SUPERSECRET")
            && !out.contains("token")
            && !out.contains("admin"),
        "blocked-navigation error must not leak the URL/path/query/credentials: {out}"
    );
}

/// A redirect that lands on an ALLOWED public URL still reports success.
#[tokio::test]
async fn navigate_redirect_to_public_is_allowed() {
    let (tool, _backend, _rec) = approving_tool(
        MockBackend::new().with_url("https://final.example/page"),
        ApprovalResponse::AllowSession,
    );

    let out = tool
        .call_with(
            &json!({
                "action": "navigate",
                "url": "https://start.example/",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    assert!(
        out.starts_with("Navigated to"),
        "a redirect to a public host must still succeed: {out}"
    );
}

/// The pre-flight validator still blocks a tool-initiated navigation whose URL
/// is itself a private/link-local target, and names only the host class.
#[tokio::test]
async fn navigate_to_metadata_endpoint_is_blocked_preflight() {
    let (tool, backend, recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::AllowSession);

    let out = tool
        .call_with(
            &json!({
                "action": "navigate",
                "url": "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    assert!(
        out.to_lowercase().contains("block") && out.to_lowercase().contains("link-local"),
        "metadata endpoint must be blocked with its host class: {out}"
    );
    assert!(
        !out.contains("security-credentials") && !out.contains("meta-data"),
        "block error must not echo the metadata path: {out}"
    );
    // A pre-flight block must never reach the backend.
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        !calls.iter().any(|c| matches!(c, MockCall::Goto(_))),
        "a pre-flight-blocked navigation must never goto: {calls:?}"
    );
    drop(calls);
    assert_eq!(
        recorder.count().await,
        0,
        "blocked navigation must fail directly without requesting approval"
    );
}

/// `new_tab` with a private URL is blocked pre-flight (host class only).
#[tokio::test]
async fn new_tab_to_private_url_is_blocked() {
    let (tool, _backend, recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::AllowSession);

    let out = tool
        .call_with(
            &json!({
                "action": "new_tab",
                "url": "http://10.0.0.5/internal?secret=abc",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    assert!(
        out.to_lowercase().contains("block") && out.to_lowercase().contains("private network"),
        "new_tab to a private URL must be blocked with its host class: {out}"
    );
    assert!(
        !out.contains("10.0.0.5") && !out.contains("secret"),
        "new_tab block error must not leak the URL/query: {out}"
    );
    assert_eq!(
        recorder.count().await,
        0,
        "blocked new-tab navigation must fail without requesting approval"
    );
}

/// DEFERRED — per-request CDP subresource interception.
///
/// This stub documents the boundary we DO NOT currently enforce, and is a
/// placeholder for a future real-Chrome integration test. It is `#[ignore]`d so
/// it never runs in CI (no real Chrome) and never fakes a pass.
///
/// ## Why it's deferred (chromiumoxide 0.8 feasibility finding)
///
/// chromiumoxide 0.8 exposes request interception ONLY as a browser-global flag
/// (`BrowserSettings::enable_request_intercept`, mapped to `config.request_intercept`
/// and applied at target creation in `handler/target.rs`). There is no
/// `Page::set_request_interception` and no public per-request continue/abort
/// callback. When interception is enabled, `NetworkManager::on_fetch_request_paused`
/// (handler/network.rs:135) deliberately does NOT auto-continue
/// (`if !user_request_interception_enabled && protocol_..._enabled`), so EVERY
/// paused request would hang unless an external consumer drains
/// `Fetch.requestPaused` (forwarded to `event_listener`s via `consume_event!`)
/// and issues `ContinueRequest`/`FailRequest` itself. That requires a dedicated,
/// never-failing per-browser pump whose stall would deadlock ALL browser
/// traffic, and it cannot be exercised by the mock backend. Shipping it would
/// trade a real, testable boundary (pre-flight + final-URL revalidation) for a
/// fragile, untestable one — so subresource/XHR/WebSocket interception is
/// deferred pending a chromiumoxide upgrade or a raw-CDP pump with auto-continue
/// fallback. See the Task 8 report.
/// PART 1 — STATE NEUTRALIZATION: a navigate whose final committed URL is a
/// blocked host must not only return the block error, it must also RESET the page
/// to about:blank so the blocked content is not left committed/observable. We
/// assert both: the block error AND a recorded `goto("about:blank")` after the
/// original goto.
#[tokio::test]
async fn navigate_blocked_redirect_resets_page_to_about_blank() {
    let committed = "http://127.0.0.1/secret";
    let (tool, backend, _rec) = approving_tool(
        MockBackend::new().with_url(committed),
        ApprovalResponse::AllowSession,
    );

    let out = tool
        .call_with(
            &json!({
                "action": "navigate",
                "url": "https://public-redirector.example/go",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    // Still reported as blocked (host class only).
    assert!(
        out.to_lowercase().contains("block") && out.to_lowercase().contains("loopback"),
        "blocked redirect must report the loopback host class: {out}"
    );
    assert!(
        !out.contains("127.0.0.1") && !out.contains("/secret"),
        "block error must not leak the URL/path: {out}"
    );

    // The committed state must have been neutralized via goto("about:blank").
    let calls = backend.calls();
    let calls = calls.lock().await;
    let goto_count = calls
        .iter()
        .filter(|c| matches!(c, MockCall::Goto(_)))
        .count();
    assert!(
        calls.contains(&MockCall::Goto("about:blank".to_string())),
        "blocked redirect must reset the page to about:blank: {calls:?}"
    );
    // There must be the original goto to the requested URL AND the about:blank
    // reset (two gotos total), proving the reset happens AFTER landing.
    assert_eq!(
        goto_count, 2,
        "expected the original goto plus the about:blank reset: {calls:?}"
    );
}

/// PART 2 — OBSERVATION REFUSED: when the page's LIVE committed URL is a blocked
/// host (e.g. reached via a post-load JS-redirect / meta-refresh), get_text,
/// inspect_page, screenshot, and execute_js must each REFUSE before reading,
/// capturing, or evaluating. The error names ONLY the host class (no
/// IP/path/query), and the underlying operation must NOT have been recorded.
#[tokio::test]
async fn observation_actions_refuse_on_blocked_current_url() {
    // The page is currently sitting on a link-local metadata endpoint with a
    // secret path — modeling a post-load redirect we never approved.
    let blocked = "http://169.254.169.254/latest/meta-data/iam/security-credentials/";

    // get_text refuses before body_text/inner_text.
    {
        let (tool, backend, _rec) = approving_tool(
            MockBackend::new().with_url(blocked),
            ApprovalResponse::AllowSession,
        );
        let out = tool
            .call_with(
                &json!({ "action": "get_text"}).to_string(),
                aidaemon_tools::testing::call_facts("sess-a"),
            )
            .await
            .unwrap();
        assert!(
            out.to_lowercase().contains("block") && out.to_lowercase().contains("link-local"),
            "get_text on a blocked URL must refuse with the host class: {out}"
        );
        assert!(
            !out.contains("169.254.169.254")
                && !out.contains("security-credentials")
                && !out.contains("meta-data"),
            "get_text refusal must not leak the URL/path: {out}"
        );
        let calls = backend.calls();
        let calls = calls.lock().await;
        assert!(
            !calls.contains(&MockCall::BodyText)
                && !calls.iter().any(|c| matches!(c, MockCall::InnerText(_))),
            "get_text must refuse BEFORE reading any text: {calls:?}"
        );
    }

    // screenshot refuses before capturing.
    {
        let (tool, backend, _rec) = approving_tool(
            MockBackend::new().with_url(blocked),
            ApprovalResponse::AllowSession,
        );
        let out = tool
            .call_with(
                &json!({ "action": "screenshot", "deliver": true}).to_string(),
                aidaemon_tools::testing::call_facts("sess-a"),
            )
            .await
            .unwrap();
        assert!(
            out.to_lowercase().contains("block") && out.to_lowercase().contains("link-local"),
            "screenshot on a blocked URL must refuse with the host class: {out}"
        );
        assert!(
            !out.contains("169.254.169.254")
                && !out.contains("security-credentials")
                && !out.contains("meta-data"),
            "screenshot refusal must not leak the URL/path: {out}"
        );
        let calls = backend.calls();
        let calls = calls.lock().await;
        assert!(
            !calls.iter().any(|c| matches!(c, MockCall::Screenshot(..))),
            "screenshot must refuse BEFORE capturing: {calls:?}"
        );
    }

    // inspect_page refuses before evaluating its fixed inspection script.
    {
        let (tool, backend, _rec) = approving_tool(
            MockBackend::new().with_url(blocked),
            ApprovalResponse::AllowSession,
        );
        let out = tool
            .call_with(
                &json!({ "action": "inspect_page"}).to_string(),
                aidaemon_tools::testing::call_facts("sess-a"),
            )
            .await
            .unwrap();
        assert!(
            out.to_lowercase().contains("block") && out.to_lowercase().contains("link-local"),
            "inspect_page on a blocked URL must refuse with the host class: {out}"
        );
        assert!(
            !out.contains("169.254.169.254")
                && !out.contains("security-credentials")
                && !out.contains("meta-data"),
            "inspect_page refusal must not leak the URL/path: {out}"
        );
        let calls = backend.calls();
        let calls = calls.lock().await;
        assert!(
            !calls.iter().any(|c| matches!(c, MockCall::Evaluate(_))),
            "inspect_page must refuse BEFORE evaluating: {calls:?}"
        );
    }

    // execute_js refuses before evaluating (after the approval gate).
    {
        let (tool, backend, _rec) = approving_tool(
            MockBackend::new().with_url(blocked),
            ApprovalResponse::AllowSession,
        );
        let out = tool
            .call_with(
                &json!({
                    "action": "execute_js",
                    "script": "document.body.innerText",
                })
                .to_string(),
                aidaemon_tools::testing::call_facts("sess-a"),
            )
            .await
            .unwrap();
        assert!(
            out.to_lowercase().contains("block") && out.to_lowercase().contains("link-local"),
            "execute_js on a blocked URL must refuse with the host class: {out}"
        );
        assert!(
            !out.contains("169.254.169.254")
                && !out.contains("security-credentials")
                && !out.contains("meta-data"),
            "execute_js refusal must not leak the URL/path: {out}"
        );
        let calls = backend.calls();
        let calls = calls.lock().await;
        assert!(
            !calls.iter().any(|c| matches!(c, MockCall::Evaluate(_))),
            "execute_js must refuse BEFORE evaluating: {calls:?}"
        );
    }
}

/// PART 2 — PRIVATE-NETWORK CLASS: the same refusal holds for an RFC1918 private
/// host, proving the gate uses the shared classifier rather than a special case.
#[tokio::test]
async fn observation_actions_refuse_on_private_current_url() {
    let blocked = "http://10.0.0.5/internal?secret=abc";
    let (tool, backend, _rec) = approving_tool(
        MockBackend::new().with_url(blocked),
        ApprovalResponse::AllowSession,
    );

    let out = tool
        .call_with(
            &json!({ "action": "get_text"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.to_lowercase().contains("block") && out.to_lowercase().contains("private network"),
        "get_text on a private URL must refuse with the host class: {out}"
    );
    assert!(
        !out.contains("10.0.0.5") && !out.contains("secret") && !out.contains("internal"),
        "refusal must not leak the URL/query: {out}"
    );
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        !calls.contains(&MockCall::BodyText),
        "get_text must refuse before reading on a private host: {calls:?}"
    );
}

/// REGRESSION: with the live URL on a PUBLIC host, get_text / inspect_page /
/// screenshot / execute_js still proceed normally (the gate only blocks
/// blocked hosts).
#[tokio::test]
async fn observation_actions_allowed_on_public_current_url() {
    let public = "https://app.example/dashboard";

    // get_text proceeds.
    {
        let (tool, backend, _rec) = approving_tool(
            MockBackend::new()
                .with_url(public)
                .with_text_result("public body"),
            ApprovalResponse::AllowSession,
        );
        let out = tool
            .call_with(
                &json!({ "action": "get_text"}).to_string(),
                aidaemon_tools::testing::call_facts("sess-a"),
            )
            .await
            .unwrap();
        assert_eq!(out, "public body", "public get_text must proceed: {out}");
        assert!(
            calls_contains(&backend, &MockCall::BodyText).await,
            "public get_text must reach body_text"
        );
    }

    // screenshot proceeds. A media responder drains the channel and confirms
    // delivery so the tool's bounded delivery-await resolves promptly.
    {
        let (tool, backend, rx) = mock_tool_with(MockBackend::new().with_url(public));
        let _media = spawn_media_responder(rx, Ok(()));
        let out = tool
            .call_with(
                &json!({ "action": "screenshot", "deliver": true}).to_string(),
                aidaemon_tools::testing::call_facts("sess-a"),
            )
            .await
            .unwrap();
        assert!(
            out.contains("delivered to chat"),
            "public screenshot must proceed: {out}"
        );
        assert!(
            calls_contains(&backend, &MockCall::Screenshot(None, false)).await,
            "public screenshot must reach the capture"
        );
    }

    // execute_js proceeds.
    {
        let (tool, backend, _rec) = approving_tool(
            MockBackend::new().with_url(public),
            ApprovalResponse::AllowSession,
        );
        let out = tool
            .call_with(
                &json!({ "action": "execute_js", "script": "1 + 1"}).to_string(),
                aidaemon_tools::testing::call_facts("sess-a"),
            )
            .await
            .unwrap();
        assert!(
            !out.to_lowercase().contains("block"),
            "public execute_js must not be blocked: {out}"
        );
        assert!(
            calls_contains(&backend, &MockCall::Evaluate("1 + 1".to_string())).await,
            "public execute_js must reach evaluate"
        );
    }

    // inspect_page proceeds using only the fixed internal script.
    {
        let (tool, backend, _rec) = approving_tool(
            MockBackend::new().with_url(public),
            ApprovalResponse::AllowSession,
        );
        let out = tool
            .call_with(
                &json!({ "action": "inspect_page"}).to_string(),
                aidaemon_tools::testing::call_facts("sess-a"),
            )
            .await
            .unwrap();
        assert!(!out.to_lowercase().contains("block"), "{out}");
        assert!(
            calls_contains(
                &backend,
                &MockCall::Evaluate(super::INSPECT_PAGE_SCRIPT.to_string())
            )
            .await,
            "public inspect_page must evaluate only the fixed internal script"
        );
    }
}

#[tokio::test]
#[ignore = "requires real Chrome + CDP Fetch pump; deferred (see doc comment)"]
async fn deferred_per_request_subresource_interception_stub() {
    // Intentionally empty: documents the deferred boundary without asserting a
    // capability we do not have. When implemented, this should drive a real
    // page whose loaded subresource targets a private IP and assert the
    // subresource request is failed with BlockedByClient.
}

// =============================================================================
// Task 9 — Constrain JavaScript execution
// =============================================================================
//
// JS-originated subresource/XHR/WebSocket interception shares the Task 8
// deferral (chromiumoxide 0.8 browser-global only; no per-page seam; would
// deadlock/untestable). The live-URL gate (`ensure_current_url_allowed`) is
// the feasible mitigation: an approved execute_js still cannot read out a
// private host the page redirected to post-load. See the `#[ignore]`d stub
// above for the full CDP feasibility note.

/// SCRIPT SIZE CAP: a script larger than MAX_SCRIPT_BYTES (64 KiB) is rejected
/// with a clear size error BEFORE evaluation AND before the approval prompt
/// is sent.
#[tokio::test]
async fn oversized_script_rejected_before_evaluate() {
    // Build a script slightly over 64 KiB.
    let script = "x".repeat(64 * 1024 + 1);
    let (tool, backend, recorder) = approving_tool(MockBackend::new(), ApprovalResponse::AllowOnce);

    let args = json!({
        "action": "execute_js",
        "script": script,
    });
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    // The error must name the size and the limit.
    assert!(
        out.to_lowercase().contains("script too large") || out.to_lowercase().contains("too large"),
        "oversized script must produce a size error: {out}"
    );
    assert!(
        out.contains("65536") || out.contains("64"),
        "size error must name the size limit: {out}"
    );

    // No Evaluate call must have been recorded.
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        !calls.iter().any(|c| matches!(c, MockCall::Evaluate(_))),
        "oversized script must not be evaluated: {calls:?}"
    );

    // Bonus: no approval prompt should have been sent (check is pre-approval).
    assert_eq!(
        recorder.count().await,
        0,
        "oversized script must not produce an approval prompt (rejected before gate): {}",
        recorder.count().await
    );
}

/// BROWSER-MANAGEMENT API DENYLIST: scripts referencing window.open, chrome.*,
/// or the debugger escape pattern are rejected without evaluation.
#[tokio::test]
async fn browser_management_api_denied_not_evaluated() {
    let denied_scripts: &[(&str, &str)] = &[
        // window.open spawns tabs outside the session/tab model.
        ("window.open('https://evil.example')", "window.open"),
        // chrome.* namespace gives access to privileged browser APIs.
        ("chrome.debugger.attach({tabId:1},'1.3')", "chrome.debugger"),
        ("chrome.management.getAll()", "chrome.management"),
        (
            "chrome.tabs.query({active:true},function(t){})",
            "chrome.tabs",
        ),
        // Bare `chrome.` prefix — any chrome namespace access is blocked.
        ("chrome.runtime.sendMessage('ext-id',{})", "chrome.runtime"),
    ];

    for (script, denied_capability) in denied_scripts {
        let (tool, backend, _rec) = approving_tool(MockBackend::new(), ApprovalResponse::AllowOnce);

        let args = json!({
            "action": "execute_js",
            "script": script,
        });
        let out = tool
            .call_with(
                &args.to_string(),
                aidaemon_tools::testing::call_facts("sess-a"),
            )
            .await
            .unwrap();

        // Error must name the capability class, not echo the full script.
        assert!(
            out.to_lowercase().contains("error"),
            "denied script must produce an error [{denied_capability}]: {out}"
        );
        // Must not echo the whole script body back to the user.
        // (The error may be longer than the script — it explains the policy —
        // but must not literally contain the script text itself.)
        assert!(
            !out.contains(*script),
            "error must not echo the whole script body [{denied_capability}]: {out}"
        );

        let calls = backend.calls();
        let calls = calls.lock().await;
        assert!(
            !calls.iter().any(|c| matches!(c, MockCall::Evaluate(_))),
            "denied browser-management script must not be evaluated [{denied_capability}]: {calls:?}"
        );
    }

    // CONTROL: a benign script must NOT be blocked.
    let (tool, backend, _rec) = approving_tool(MockBackend::new(), ApprovalResponse::AllowOnce);
    let benign = "document.title";
    let args = json!({
        "action": "execute_js",
        "script": benign,
    });
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-control"),
        )
        .await
        .unwrap();
    assert!(
        !out.to_lowercase().contains("browser management")
            && !out.to_lowercase().contains("not allowed"),
        "benign script must not be rejected by the denylist: {out}"
    );
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.iter().any(|c| matches!(c, MockCall::Evaluate(_))),
        "benign script must reach evaluate: {calls:?}"
    );
}

/// PRIVATE-NETWORK BYPASS: an approved execute_js whose page's live URL is a
/// blocked host must be refused BEFORE evaluation — the Task 8 live-URL gate
/// (`ensure_current_url_allowed`) still holds for execute_js.
#[tokio::test]
async fn approved_execute_js_refused_on_blocked_current_url() {
    // Page is sitting on the AWS metadata endpoint.
    let blocked = "http://169.254.169.254/latest/meta-data/";
    let (tool, backend, recorder) = approving_tool(
        MockBackend::new().with_url(blocked),
        ApprovalResponse::AllowOnce,
    );

    let args = json!({
        "action": "execute_js",
        "script": "document.body.innerText",
    });
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    // Blocked by the live-URL gate, even though the user approved.
    assert!(
        out.to_lowercase().contains("block") && out.to_lowercase().contains("link-local"),
        "execute_js on a blocked URL must refuse with the host class: {out}"
    );
    // Must not leak the URL or path.
    assert!(
        !out.contains("169.254.169.254") && !out.contains("meta-data"),
        "refusal must not leak the URL/path: {out}"
    );
    // Approval was prompted (the gate runs before the live-URL check but after
    // the constraint check); script was NOT evaluated.
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        !calls.iter().any(|c| matches!(c, MockCall::Evaluate(_))),
        "execute_js on a blocked URL must not be evaluated: {calls:?}"
    );
    // The approval prompt was sent (constraint checks pass for a benign script,
    // approval gate runs, then the live-URL check fires before evaluate).
    assert_eq!(
        recorder.count().await,
        1,
        "approval gate must have been reached before the live-URL check"
    );
}

/// RESULT REDACTION — execute_js: when the script returns a value matching a
/// secret pattern (e.g. an API key), the returned result must be redacted
/// before reaching the caller.
#[tokio::test]
async fn execute_js_result_is_redacted() {
    // An sk- prefixed key that matches the SECRET_PATTERNS "API key" regex.
    // Pattern: sk-[a-zA-Z0-9]{20,}
    let raw_secret = "sk-abc12345678901234567890";
    let (tool, backend, _rec) = approving_tool(
        MockBackend::new()
            .with_eval_result(Some(serde_json::Value::String(raw_secret.to_string()))),
        ApprovalResponse::AllowOnce,
    );

    let args = json!({
        "action": "execute_js",
        "script": "getSecret()",
    });
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    // The raw secret must not appear in the output.
    assert!(
        !out.contains(raw_secret),
        "execute_js result must have the secret redacted: {out}"
    );
    // The redaction marker must be present.
    assert!(
        out.contains("[REDACTED:") || out.contains("REDACTED"),
        "execute_js result must contain a redaction marker: {out}"
    );
    // The evaluate call DID happen — redaction is applied to the RESULT, not
    // the script. The script itself was benign.
    assert!(
        calls_contains(&backend, &MockCall::Evaluate("getSecret()".to_string())).await,
        "the evaluate must have been called for a valid script: backend calls"
    );
}

/// RESULT REDACTION — get_text: text extracted from the DOM that contains a
/// secret pattern is also redacted (same spec requirement: "returned DOM
/// content passes existing secret redaction").
#[tokio::test]
async fn get_text_result_is_redacted() {
    // A Bearer token in the page text.
    // Pattern: Bearer\s+[a-zA-Z0-9\-._~+/]+=*
    let raw_secret = "Bearer eyJhbGciOiJSUzI1NiJ9";
    let (tool, backend, _rec) = approving_tool(
        MockBackend::new().with_text_result(raw_secret),
        ApprovalResponse::AllowSession,
    );

    let args = json!({
        "action": "get_text",
    });
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    // The raw bearer token must not survive in the output.
    assert!(
        !out.contains("eyJhbGciOiJSUzI1NiJ9"),
        "get_text result must have the bearer token redacted: {out}"
    );
    assert!(
        out.contains("[REDACTED:") || out.contains("REDACTED"),
        "get_text result must contain a redaction marker: {out}"
    );
    // body_text was still called (redaction applied to result, not blocked).
    assert!(
        calls_contains(&backend, &MockCall::BodyText).await,
        "body_text must have been called: backend calls"
    );
}

/// DENIED SCRIPT NOT EVALUATED (Task 7 confirmation): a user Deny on execute_js
/// means no Evaluate is recorded. This is Task 7 behavior; included here for
/// completeness per the spec.
#[tokio::test]
async fn denied_execute_js_not_evaluated() {
    let (tool, backend, _rec) = approving_tool(MockBackend::new(), ApprovalResponse::Deny);

    let args = json!({
        "action": "execute_js",
        "script": "document.title",
    });
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    assert!(
        out.to_lowercase().contains("denied"),
        "Deny response must produce a denied message: {out}"
    );
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        !calls.iter().any(|c| matches!(c, MockCall::Evaluate(_))),
        "a denied execute_js must not be evaluated: {calls:?}"
    );
}

// ============================================================================
// Task 10: handler-health monitoring + disconnect recovery
// ============================================================================

use super::backend::{BrowserBackend, FailOp, is_transport_error};

/// Recovery is decided from chromiumoxide's typed error variant, never its
/// text: a page message that reads like a dead connection is a page error.
#[test]
fn transport_errors_are_classified_by_variant() {
    use chromiumoxide::error::{CdpError, ChannelError};
    for transport in [
        CdpError::NoResponse,
        CdpError::Io(std::io::Error::from(std::io::ErrorKind::BrokenPipe)),
        CdpError::ChannelSendError(ChannelError::Canceled(futures::channel::oneshot::Canceled)),
    ] {
        assert!(is_transport_error(&transport), "{transport:?}");
    }
    for page in [
        CdpError::ChromeMessage("WebSocket connection closed: Sender was dropped".into()),
        CdpError::NotFound,
        CdpError::Timeout,
        CdpError::msg("the browser was closed"),
    ] {
        assert!(!is_transport_error(&page), "{page:?}");
    }
}

/// A page error whose text reads like a dead connection (a script can throw
/// any message) never triggers a reconnect.
#[tokio::test]
async fn a_page_error_that_reads_like_a_dead_connection_does_not_reconnect() {
    let (tool, backend, _rx) = mock_tool_with(MockBackend::new());
    backend
        .fail_once_with_page_error_on(
            FailOp::BodyText,
            "WebSocket connection closed: Sender was dropped",
        )
        .await;
    let out = tool
        .call_with(
            &json!({ "action": "get_text"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(out.contains("Sender was dropped"), "{out}");
    assert_eq!(backend.reconnect_count().await, 0);
}

/// HANDLER-EXIT DETECTION: when the mock reports its handler dead, `ensure_ready`
/// (driven by the first action) must NOT treat the connection as healthy — it
/// relaunches/reconnects (a fresh EnsureReady) and the action then works.
#[tokio::test]
async fn dead_handler_triggers_relaunch_on_next_action() {
    let (tool, backend, _rx) = mock_tool_with(MockBackend::new().with_text_result("alive"));

    // First action establishes the connection.
    let args = json!({ "action": "get_text"});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out, "alive");
    assert!(
        backend.is_connected().await,
        "connection should be live after first action"
    );

    // Connection dies: the CDP handler exits, but a naive is_some() check would
    // still report healthy. Prove our health gate catches it.
    backend.mark_handler_dead();
    assert!(
        !backend.is_connected().await,
        "a dead handler must report NOT connected (the core bug)"
    );

    // Next action must observe the dead handler and relaunch (fresh EnsureReady),
    // then succeed.
    let out2 = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(out2, "alive", "action after relaunch should succeed");
    assert!(
        backend.is_connected().await,
        "relaunch should have revived the connection"
    );

    let calls = backend.calls();
    let calls = calls.lock().await;
    let ensure_count = calls
        .iter()
        .filter(|c| matches!(c, MockCall::EnsureReady))
        .count();
    assert_eq!(
        ensure_count, 2,
        "ensure_ready must have run again after the handler died: {calls:?}"
    );
}

/// OBSERVATION RETRY: `get_text` hits a one-shot connection error on the first
/// `body_text`, then after exactly ONE reconnect + a fresh page the retry
/// succeeds and returns the text.
#[tokio::test]
async fn observation_retries_once_after_connection_error() {
    let (tool, backend, _rx) =
        mock_tool_with(MockBackend::new().with_text_result("recovered text"));
    backend
        .fail_once_with_connection_error_on(FailOp::BodyText)
        .await;

    let args = json!({ "action": "get_text"});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(
        out, "recovered text",
        "observation should retry and return the text after reconnect"
    );

    assert_eq!(
        backend.reconnect_count().await,
        1,
        "exactly one reconnect for an observation connection error"
    );

    // The op was attempted twice: once (failed) + once (retry succeeded).
    let calls = backend.calls();
    let calls = calls.lock().await;
    let body_calls = calls
        .iter()
        .filter(|c| matches!(c, MockCall::BodyText))
        .count();
    assert_eq!(
        body_calls, 2,
        "body_text should be attempted once then retried once: {calls:?}"
    );
}

/// MUTATION NON-REPLAY: `click` hits a connection error → the action surfaces an
/// error, the click is attempted only ONCE (no silent second Click), and a
/// reconnect happens for recovery (so the NEXT action works) — but the mutation
/// is NOT replayed.
#[tokio::test]
async fn mutation_is_not_replayed_after_connection_error() {
    let (tool, backend, _rx) = mock_tool_with(MockBackend::new());
    backend
        .fail_once_with_connection_error_on(FailOp::Click)
        .await;

    let args = json!({ "action": "click", "selector": "#buy-now"});
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.to_lowercase().contains("could not be confirmed")
            || out.to_lowercase().contains("not retried")
            || out.to_lowercase().contains("connection was lost"),
        "a mutation disconnect must surface a clear non-replay error: {out}"
    );

    // Reconnect happened (recovery for subsequent actions)...
    assert_eq!(
        backend.reconnect_count().await,
        1,
        "the connection should be restored for the next action"
    );

    // ...but the click was attempted exactly ONCE (NEVER replayed).
    let calls = backend.calls();
    let calls = calls.lock().await;
    let click_calls = calls
        .iter()
        .filter(|c| matches!(c, MockCall::Click(_)))
        .count();
    assert_eq!(
        click_calls, 1,
        "click must NOT be auto-replayed after a disconnect: {calls:?}"
    );
}

/// MUTATION NON-REPLAY (fill): same contract as click — a fill that disconnects
/// is never silently re-typed.
#[tokio::test]
async fn fill_is_not_replayed_after_connection_error() {
    let (tool, backend, _rx) = mock_tool_with(MockBackend::new());
    backend
        .fail_once_with_connection_error_on(FailOp::ReplaceText)
        .await;

    let args = json!({
        "action": "fill",
        "selector": "#card-number",
        "value": "4111111111111111",
    });
    let out = tool
        .call_with(
            &args.to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.to_lowercase().contains("connection was lost")
            || out.to_lowercase().contains("could not be confirmed"),
        "a fill disconnect must surface a clear non-replay error: {out}"
    );

    let calls = backend.calls();
    let calls = calls.lock().await;
    let fill_calls = calls
        .iter()
        .filter(|c| matches!(c, MockCall::ReplaceText(..)))
        .count();
    assert_eq!(
        fill_calls, 1,
        "fill must NOT be auto-replayed after a disconnect: {calls:?}"
    );
    // The secret value must never appear in the surfaced error.
    assert!(
        !out.contains("4111111111111111"),
        "the fill value must never leak into the error message: {out}"
    );
}

/// NEGATIVE CONTROL: a normal "element not found" error is NOT a connection
/// error — no reconnect, surfaced verbatim. `wait` on a missing element times
/// out (an ordinary error).
#[tokio::test]
async fn ordinary_error_does_not_trigger_reconnect() {
    // `screenshot` element-not-found is an ordinary error in real Chrome; the
    // mock never errors there, so instead drive a clearly-ordinary path: a
    // `switch_tab` to an unknown id returns a normal (non-connection) error.
    let (tool, backend, _rx) = mock_tool_with(MockBackend::new());

    // Establish the session first.
    let _ = tool
        .call_with(
            &json!({ "action": "list_tabs"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    let out = tool
        .call_with(
            &json!({ "action": "switch_tab", "tab_id": "does-not-exist"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert!(
        out.to_lowercase().contains("unknown tab"),
        "ordinary error should be surfaced verbatim: {out}"
    );
    assert_eq!(
        backend.reconnect_count().await,
        0,
        "an ordinary error must NOT trigger a reconnect"
    );
}

// =============================================================================
// Task 11 — graceful Chromium shutdown + idle session/context eviction
// =============================================================================

use super::session::{BrowserSessionRegistry, EvictedSession};
use tokio::time::Instant;

/// A launched-browser `close` must perform a GRACEFUL close (not just an abort).
#[tokio::test]
async fn close_on_launched_browser_records_graceful_shutdown() {
    let (tool, backend, _rx) = mock_tool();

    // Establish a session so a browser is "live", then close.
    tool.call_with(
        &json!({ "action": "navigate", "url": "https://example.com"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    let out = tool
        .call(&json!({ "action": "close" }).to_string())
        .await
        .unwrap();
    assert!(out.contains("closed"), "close should report closed: {out}");

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::Shutdown { graceful: true }),
        "launched close must record a graceful shutdown: {calls:?}"
    );
}

/// `set_mode` that actually changes the mode must reuse the graceful shutdown
/// path to tear the old browser down (launched → graceful) so the next action
/// relaunches in the new mode. The mock models this teardown
/// (`set_headless_mode` records a `Shutdown` on a real change while a browser is
/// live, mirroring `ChromiumoxideBackend::set_headless_mode` →
/// `graceful_teardown`), so the test can verify the REUSE — not merely that the
/// switch was routed. True teardown against real Chrome is exercised in Task 18.
#[tokio::test]
async fn set_mode_change_reuses_graceful_shutdown() {
    let (tool, backend, _rx) = mock_tool();

    // Bring a browser up (the mock defaults to headless), then switch to visible
    // — a REAL mode change while a browser is live, which must reuse the graceful
    // teardown path.
    tool.call_with(
        &json!({ "action": "navigate", "url": "https://example.com"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    let out = tool
        .call(&json!({ "action": "set_mode", "value": "visible" }).to_string())
        .await
        .unwrap();
    assert!(
        out.to_lowercase().contains("visible"),
        "set_mode should confirm the new mode: {out}"
    );
    {
        let calls = backend.calls();
        let calls = calls.lock().await;
        assert!(
            calls.contains(&MockCall::SetHeadlessMode(false)),
            "set_mode must route the mode switch to the backend: {calls:?}"
        );
        // The real mode change reused the graceful teardown path.
        assert!(
            calls.contains(&MockCall::Shutdown { graceful: true }),
            "a real set_mode change must reuse the graceful shutdown path: {calls:?}"
        );
    }

    // A no-op same-mode call (switch to visible again) must NOT tear the browser
    // down again — bring a browser back up first, then re-issue the SAME mode.
    tool.call_with(
        &json!({ "action": "navigate", "url": "https://example.com"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    let shutdowns_before = {
        let calls = backend.calls();
        let calls = calls.lock().await;
        calls
            .iter()
            .filter(|c| matches!(c, MockCall::Shutdown { .. }))
            .count()
    };
    tool.call(&json!({ "action": "set_mode", "value": "visible" }).to_string())
        .await
        .unwrap();
    let calls = backend.calls();
    let calls = calls.lock().await;
    let shutdowns_after = calls
        .iter()
        .filter(|c| matches!(c, MockCall::Shutdown { .. }))
        .count();
    assert_eq!(
        shutdowns_before, shutdowns_after,
        "a no-op same-mode set_mode must NOT record a teardown: {calls:?}"
    );
}

/// An ATTACHED browser must DETACH on shutdown — never issue a graceful
/// browser-close command (that would kill the user's own Chrome).
#[tokio::test]
async fn shutdown_on_attached_browser_detaches_without_closing() {
    let backend = Arc::new(MockBackend::new().attached());
    let msg = backend.shutdown().await.unwrap();
    assert!(
        msg.to_lowercase().contains("still running"),
        "attached shutdown should reassure the user's browser keeps running: {msg}"
    );
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::Shutdown { graceful: false }),
        "attached shutdown must NOT be graceful (no browser-close command): {calls:?}"
    );
    assert!(
        !calls.contains(&MockCall::Shutdown { graceful: true }),
        "attached shutdown must never issue a graceful browser-close: {calls:?}"
    );
}

/// Forced-cleanup fallback: when the graceful close errors/times out, shutdown
/// still completes (does not hang) and leaves the backend in a clean,
/// disconnected state.
#[tokio::test]
async fn shutdown_forces_cleanup_when_graceful_close_fails() {
    let backend = Arc::new(MockBackend::new().with_failing_graceful_close());
    backend.ensure_ready().await.unwrap();
    assert!(backend.is_connected().await, "precondition: connected");

    // Bounded so a hang fails the test rather than wedging CI.
    let msg = tokio::time::timeout(Duration::from_secs(2), backend.shutdown())
        .await
        .expect("shutdown must not hang on a failing graceful close")
        .unwrap();
    assert!(
        msg.contains("closed"),
        "forced cleanup still reports closed: {msg}"
    );

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::Shutdown { graceful: false }),
        "failing graceful close must fall back to a forced (non-graceful) teardown: {calls:?}"
    );
    drop(calls);
    assert!(
        !backend.is_connected().await,
        "after forced cleanup the backend must be disconnected"
    );
}

/// `shutdown` is idempotent: a second call on an already-torn-down backend is a
/// safe no-op that does not hang.
#[tokio::test]
async fn shutdown_is_idempotent() {
    let backend = Arc::new(MockBackend::new());
    backend.ensure_ready().await.unwrap();
    let _ = backend.shutdown().await.unwrap();
    let second = tokio::time::timeout(Duration::from_secs(2), backend.shutdown())
        .await
        .expect("second shutdown must not hang")
        .unwrap();
    // The mock always returns the closed message; the real backend returns the
    // "no browser was active" no-op. Either is a clean, non-hanging result.
    assert!(!second.is_empty());
}

/// Deterministic idle eviction: sessions older than the threshold are removed
/// and their tab target ids + context ids are returned for disposal, while a
/// recently-used session survives. Evicted sessions' approval is dropped, and
/// the backend disposes the returned resources.
#[tokio::test]
async fn evict_idle_removes_stale_sessions_and_disposes_resources() {
    let registry = BrowserSessionRegistry::new();
    let backend = Arc::new(MockBackend::new().with_isolated_contexts());
    // A page handle for the seeded tabs (the backend is only used for disposal).
    let (_id, _ctx, page) = backend.create_page().await.unwrap();

    let now = Instant::now();
    let old = now - Duration::from_secs(60 * 60); // 1h ago — idle
    let recent = now - Duration::from_secs(60); // 1m ago — fresh

    // Two idle sessions (one with a context, one with two tabs sharing a ctx),
    // and one recently-used session that must survive.
    registry
        .seed_session_for_test(
            "idle-a",
            old,
            vec![("t-a1".into(), Some("ctx-a".into()))],
            Arc::clone(&page),
            /* approved */ true,
        )
        .await;
    registry
        .seed_session_for_test(
            "idle-b",
            old,
            vec![
                ("t-b1".into(), Some("ctx-b".into())),
                ("t-b2".into(), Some("ctx-b".into())),
            ],
            Arc::clone(&page),
            true,
        )
        .await;
    registry
        .seed_session_for_test(
            "fresh",
            recent,
            vec![("t-f1".into(), Some("ctx-f".into()))],
            Arc::clone(&page),
            true,
        )
        .await;

    let mut evicted = registry.evict_idle(now, Duration::from_secs(30 * 60)).await;
    evicted.sort_by(|a, b| a.session_id.cmp(&b.session_id));

    assert_eq!(
        evicted,
        vec![
            EvictedSession {
                session_id: "idle-a".into(),
                tab_target_ids: vec!["t-a1".into()],
                context_ids: vec!["ctx-a".into()],
            },
            EvictedSession {
                session_id: "idle-b".into(),
                // two tabs, but one DISTINCT context id (deduped).
                tab_target_ids: vec!["t-b1".into(), "t-b2".into()],
                context_ids: vec!["ctx-b".into()],
            },
        ],
        "only idle sessions evicted, with deduped context ids: {evicted:?}"
    );

    // Idle sessions are gone; the fresh one survives.
    assert!(!registry.has_session_for_test("idle-a").await);
    assert!(!registry.has_session_for_test("idle-b").await);
    assert!(registry.has_session_for_test("fresh").await);

    // Approval for evicted sessions is dropped (safe-default re-approve); the
    // fresh session keeps its approval.
    assert!(!registry.has_session_approval_for_test("idle-a").await);
    assert!(!registry.has_session_approval_for_test("idle-b").await);
    assert!(registry.has_session_approval_for_test("fresh").await);

    // The caller disposes the returned resources via the backend.
    for ev in &evicted {
        backend
            .dispose_session(&ev.tab_target_ids, &ev.context_ids)
            .await;
    }
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(calls.contains(&MockCall::CloseTarget("t-a1".into())));
    assert!(calls.contains(&MockCall::CloseTarget("t-b1".into())));
    assert!(calls.contains(&MockCall::CloseTarget("t-b2".into())));
    assert!(calls.contains(&MockCall::DisposeContext("ctx-a".into())));
    assert!(calls.contains(&MockCall::DisposeContext("ctx-b".into())));
    assert!(
        !calls.contains(&MockCall::DisposeContext("ctx-f".into())),
        "the surviving session's context must NOT be disposed: {calls:?}"
    );
}

/// Nothing is evicted when every session is within the idle threshold.
#[tokio::test]
async fn evict_idle_keeps_all_fresh_sessions() {
    let registry = BrowserSessionRegistry::new();
    let backend = Arc::new(MockBackend::new().with_isolated_contexts());
    let (_id, _ctx, page) = backend.create_page().await.unwrap();
    let now = Instant::now();
    registry
        .seed_session_for_test(
            "fresh",
            now - Duration::from_secs(60),
            vec![("t1".into(), Some("ctx".into()))],
            page,
            true,
        )
        .await;
    let evicted = registry.evict_idle(now, Duration::from_secs(30 * 60)).await;
    assert!(evicted.is_empty(), "no fresh session should be evicted");
    assert!(registry.has_session_for_test("fresh").await);
}

/// INVARIANT: a session with a HELD action lock is never evicted, even when it
/// is past the idle threshold. An action that outruns the idle window must not
/// have its tab targets / browser context disposed out from under the live page
/// handle (use-after-dispose). The unheld idle sibling IS evicted in the same
/// sweep, proving the skip is targeted, not a blanket bail-out.
#[tokio::test]
async fn evict_idle_skips_session_with_held_action_lock() {
    let registry = BrowserSessionRegistry::new();
    let backend = Arc::new(MockBackend::new().with_isolated_contexts());
    let (_id, _ctx, page) = backend.create_page().await.unwrap();

    let now = Instant::now();
    let old = now - Duration::from_secs(60 * 60); // 1h ago — both idle.

    // One idle session that is MID-ACTION (its action lock is held), and one
    // idle session that is not.
    registry
        .seed_session_for_test(
            "busy",
            old,
            vec![("t-busy".into(), Some("ctx-busy".into()))],
            Arc::clone(&page),
            true,
        )
        .await;
    registry
        .seed_session_for_test(
            "free",
            old,
            vec![("t-free".into(), Some("ctx-free".into()))],
            Arc::clone(&page),
            true,
        )
        .await;

    // Model "busy" running an action: hold an owned guard on its action lock for
    // the duration of the eviction sweep.
    let busy_lock = registry
        .action_lock_for_test("busy")
        .await
        .expect("busy session seeded");
    let _held = busy_lock.lock_owned().await;

    let evicted = registry.evict_idle(now, Duration::from_secs(30 * 60)).await;

    // Only the unheld idle session is evicted; the busy one survives untouched.
    assert_eq!(
        evicted,
        vec![EvictedSession {
            session_id: "free".into(),
            tab_target_ids: vec!["t-free".into()],
            context_ids: vec!["ctx-free".into()],
        }],
        "only the unheld idle session is evicted: {evicted:?}"
    );
    assert!(
        registry.has_session_for_test("busy").await,
        "a session with a held action lock must survive eviction"
    );
    assert!(!registry.has_session_for_test("free").await);

    // The busy session's resources are NOT returned for disposal, so disposing
    // the evicted set never touches them.
    for ev in &evicted {
        backend
            .dispose_session(&ev.tab_target_ids, &ev.context_ids)
            .await;
    }
    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        !calls.contains(&MockCall::CloseTarget("t-busy".into())),
        "the busy session's tab target must NOT be closed: {calls:?}"
    );
    assert!(
        !calls.contains(&MockCall::DisposeContext("ctx-busy".into())),
        "the busy session's context must NOT be disposed: {calls:?}"
    );
    assert!(
        calls.contains(&MockCall::CloseTarget("t-free".into())),
        "the free session's tab target should be closed: {calls:?}"
    );
}

/// Opportunistic eviction: creating a NEW session sweeps an already-idle sibling
/// (its tabs/context get disposed via the backend). Driven through the real
/// `get_or_create_page` path, with the idle session seeded far in the past so it
/// crosses the default threshold.
#[tokio::test]
async fn creating_new_session_opportunistically_evicts_idle_sibling() {
    let registry = BrowserSessionRegistry::new();
    let backend = Arc::new(MockBackend::new().with_isolated_contexts());
    let (_id, _ctx, page) = backend.create_page().await.unwrap();

    // Seed an idle session older than the DEFAULT threshold (30 min).
    registry
        .seed_session_for_test(
            "idle",
            Instant::now() - Duration::from_secs(45 * 60),
            vec![("t-idle".into(), Some("ctx-idle".into()))],
            page,
            true,
        )
        .await;

    // Creating a brand-new session must opportunistically evict the idle one.
    let (_p, _lock) = registry
        .get_or_create_page("new-session", &*backend)
        .await
        .unwrap();

    assert!(
        !registry.has_session_for_test("idle").await,
        "idle sibling must be evicted when a new session is created"
    );
    assert!(registry.has_session_for_test("new-session").await);

    let calls = backend.calls();
    let calls = calls.lock().await;
    assert!(
        calls.contains(&MockCall::CloseTarget("t-idle".into()))
            && calls.contains(&MockCall::DisposeContext("ctx-idle".into())),
        "the idle sibling's tab + context must be disposed via the backend: {calls:?}"
    );
}

// =============================================================================
// Task 13 — deterministic bounded waits (fake clock)
// =============================================================================
//
// These tests run under `#[tokio::test(start_paused = true)]`: the runtime
// auto-advances the clock to the next pending timer whenever it goes idle, so a
// poll loop that sleeps `WAIT_POLL_INTERVAL` between probes drives forward with
// NO real time elapsing and NO manual `advance()` needed. A condition scripted
// to become true after N polls (via `MockElementState`) resolves instantly; a
// never-satisfied condition hits the bounded deadline instantly. This proves the
// waits are bounded AND that they don't hang.

use super::backend::MockElementState;

/// Build a tool with short, paused-clock-friendly timeouts (element/nav/action
/// all 4s) so the bounded-timeout deadline is reached in a small number of
/// polls under the fake clock.
fn wait_tool(backend: MockBackend) -> (BrowserTool, Arc<MockBackend>) {
    let backend = Arc::new(backend);
    let (media_tx, _rx) = mpsc::channel(8);
    // `wait` is an observation: no card, so no kernel is needed.
    let tool = BrowserTool::with_backend(backend.clone(), media_tx).with_timeouts(
        Duration::from_secs(4),
        Duration::from_secs(4),
        Duration::from_secs(4),
    );
    (tool, backend)
}

// --- present ---------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn wait_present_succeeds_when_element_appears_before_deadline() {
    let state = MockElementState {
        present_after: Some(2),
        ..Default::default()
    };
    let (tool, _b) = wait_tool(MockBackend::new().with_element_state(state));
    let args = json!({ "action": "wait", "selector": "#go"});
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert_eq!(out, "Element '#go' found", "present should succeed: {out}");
}

#[tokio::test(start_paused = true)]
async fn wait_present_times_out_when_element_never_appears() {
    let state = MockElementState {
        present_after: Some(u64::MAX),
        ..Default::default()
    };
    let (tool, _b) = wait_tool(MockBackend::new().with_element_state(state));
    let args = json!({ "action": "wait", "selector": "#never"});
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert!(
        out.contains("Error: Timeout") && out.contains("#never") && out.contains("4s"),
        "present should bound-timeout: {out}"
    );
}

// --- visible ---------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn wait_visible_succeeds_when_element_becomes_visible() {
    let state = MockElementState {
        visible_after: Some(3),
        ..Default::default()
    };
    let (tool, _b) = wait_tool(MockBackend::new().with_element_state(state));
    let args = json!({ "action": "wait", "selector": "#v", "condition": "visible"});
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert_eq!(
        out, "Element '#v' is visible",
        "visible should succeed: {out}"
    );
}

#[tokio::test(start_paused = true)]
async fn wait_visible_times_out_when_never_visible() {
    let state = MockElementState {
        visible_after: Some(u64::MAX),
        ..Default::default()
    };
    let (tool, _b) = wait_tool(MockBackend::new().with_element_state(state));
    let args = json!({ "action": "wait", "selector": "#v", "condition": "visible"});
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert!(
        out.contains("Error: Timeout") && out.contains("not visible"),
        "visible should bound-timeout: {out}"
    );
}

// --- enabled ---------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn wait_enabled_succeeds_when_element_becomes_enabled() {
    let state = MockElementState {
        enabled_after: Some(2),
        ..Default::default()
    };
    let (tool, _b) = wait_tool(MockBackend::new().with_element_state(state));
    let args = json!({ "action": "wait", "selector": "#e", "condition": "enabled"});
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert_eq!(
        out, "Element '#e' is enabled",
        "enabled should succeed: {out}"
    );
}

#[tokio::test(start_paused = true)]
async fn wait_enabled_times_out_when_never_enabled() {
    let state = MockElementState {
        enabled_after: Some(u64::MAX),
        ..Default::default()
    };
    let (tool, _b) = wait_tool(MockBackend::new().with_element_state(state));
    let args = json!({ "action": "wait", "selector": "#e", "condition": "enabled"});
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert!(
        out.contains("Error: Timeout") && out.contains("not enabled"),
        "enabled should bound-timeout: {out}"
    );
}

// --- hidden ----------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn wait_hidden_succeeds_when_element_becomes_hidden() {
    // Starts visible, becomes hidden after 3 polls.
    let state = MockElementState {
        hidden_after: Some(3),
        ..Default::default()
    };
    let (tool, _b) = wait_tool(MockBackend::new().with_element_state(state));
    let args = json!({ "action": "wait", "selector": "#h", "condition": "hidden"});
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert_eq!(
        out, "Element '#h' is hidden",
        "hidden should succeed: {out}"
    );
}

#[tokio::test(start_paused = true)]
async fn wait_hidden_times_out_when_element_stays_visible() {
    // hidden_after = MAX means it stays visible forever, so `hidden` never holds.
    let state = MockElementState {
        hidden_after: Some(u64::MAX),
        ..Default::default()
    };
    let (tool, _b) = wait_tool(MockBackend::new().with_element_state(state));
    let args = json!({ "action": "wait", "selector": "#h", "condition": "hidden"});
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert!(
        out.contains("Error: Timeout") && out.contains("still visible"),
        "hidden should bound-timeout: {out}"
    );
}

// --- text_contains ---------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn wait_text_contains_succeeds_when_text_appears() {
    let state = MockElementState {
        text: Some("Order complete: thank you".to_string()),
        text_after: Some(2),
        ..Default::default()
    };
    let (tool, _b) = wait_tool(MockBackend::new().with_element_state(state));
    let args = json!({
        "action": "wait",
        "selector": "#status",
        "condition": "text_contains",
        "text": "complete",
    });
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert!(
        out.contains("text contains the expected value"),
        "text_contains should succeed: {out}"
    );
}

#[tokio::test(start_paused = true)]
async fn wait_text_contains_times_out_when_text_never_matches() {
    // Text is present immediately but never contains the needle.
    let state = MockElementState {
        text: Some("still loading...".to_string()),
        text_after: Some(0),
        ..Default::default()
    };
    let (tool, _b) = wait_tool(MockBackend::new().with_element_state(state));
    let args = json!({
        "action": "wait",
        "selector": "#status",
        "condition": "text_contains",
        "text": "complete",
    });
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert!(
        out.contains("Error: Timeout") && out.contains("did not contain"),
        "text_contains should bound-timeout: {out}"
    );
}

#[tokio::test(start_paused = true)]
async fn wait_text_contains_requires_a_needle() {
    let (tool, _b) = wait_tool(MockBackend::new());
    let args = json!({
        "action": "wait",
        "selector": "#status",
        "condition": "text_contains",
    });
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert!(
        out.contains("Error") && out.contains("text_contains") && out.contains("text"),
        "text_contains without a needle should error: {out}"
    );
}

#[tokio::test(start_paused = true)]
async fn wait_rejects_unknown_condition() {
    let (tool, _b) = wait_tool(MockBackend::new());
    let args = json!({
        "action": "wait",
        "selector": "#x",
        "condition": "exists",
    });
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert!(
        out.contains("Error") && out.contains("Invalid wait condition"),
        "unknown condition should error: {out}"
    );
}

#[tokio::test(start_paused = true)]
async fn wait_per_call_timeout_overrides_default_and_clamps() {
    // A per-call timeout_secs of 2 overrides the 4s default; the bounded timeout
    // message reflects the override. (Clamping of an absurd value is asserted at
    // the config level; here we prove the override path is wired.)
    let state = MockElementState {
        present_after: Some(u64::MAX),
        ..Default::default()
    };
    let (tool, _b) = wait_tool(MockBackend::new().with_element_state(state));
    let args = json!({
        "action": "wait",
        "selector": "#never",
        "timeout_secs": 2,
    });
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert!(
        out.contains("Error: Timeout") && out.contains("2s"),
        "per-call timeout_secs should override the default: {out}"
    );
}

// --- navigate readiness ----------------------------------------------------

#[tokio::test(start_paused = true)]
async fn navigate_waits_for_navigation_readiness_not_a_fixed_sleep() {
    // The navigating mock resolves wait_for_navigation immediately, so navigate
    // returns promptly under the fake clock (no 2s blind sleep).
    let (tool, backend) = wait_tool(MockBackend::new().with_click_navigates());
    let args = json!({ "action": "navigate", "url": "https://example.com/"});
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert_eq!(
        out,
        "Navigated to https://mock.example/ (redirected from https://example.com/) \u{b7} title \"Mock page\"\n\nPage text:\nmock text"
    );
    let calls = backend.calls();
    let calls = calls.lock().await;
    // Goto, then a navigation-readiness probe, then the committed-URL revalidation.
    let goto_pos = calls
        .iter()
        .position(|c| matches!(c, MockCall::Goto(_)))
        .expect("goto recorded");
    let nav_pos = calls
        .iter()
        .position(|c| matches!(c, MockCall::WaitForNavigation))
        .expect("nav-readiness probe recorded");
    let url_pos = calls
        .iter()
        .position(|c| matches!(c, MockCall::Url))
        .expect("url revalidation recorded");
    assert!(
        goto_pos < nav_pos && nav_pos < url_pos,
        "navigate must goto -> wait-for-nav -> revalidate url: {calls:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn navigate_bounds_when_navigation_never_settles() {
    // Opt in to never-settling: wait_for_navigation sleeps its full 4s bound.
    // Under the paused clock this completes instantly (fake clock auto-advances),
    // proving navigate is bounded (never hangs) even when `load` never fires,
    // and still revalidates the committed URL afterward.
    let (tool, backend) = wait_tool(MockBackend::new().with_nav_never_settles());
    let args = json!({ "action": "navigate", "url": "https://example.com/"});
    let out = tool
        .call_with(&args.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    assert_eq!(
        out,
        "Navigated to https://mock.example/ (redirected from https://example.com/) \u{b7} title \"Mock page\"\n\nPage text:\nmock text"
    );
    assert!(
        calls_contains(&backend, &MockCall::WaitForNavigation).await,
        "navigate must still record the bounded navigation wait"
    );
}

// --- click nav-race --------------------------------------------------------

/// A click that leads to a new page returns once that page is there, and a
/// look at it is a look at what the click on the first page did.
#[tokio::test(start_paused = true)]
async fn a_click_waits_for_the_page_it_leads_to() {
    let (tool, backend) = wait_tool(MockBackend::new().with_click_navigates());
    tool.sessions
        .approve_button_site("s", "https://mock.example".into())
        .await;
    let facts = aidaemon_tools::testing::call_facts("s");
    let targets = async |args: serde_json::Value| -> Vec<String> {
        let outcome = tool.execute(&args.to_string(), &facts).await.unwrap();
        assert!(!outcome.output.starts_with("Error"), "{}", outcome.output);
        let hints = outcome.metadata.semantics.target_hints;
        hints.into_iter().map(|hint| hint.value).collect()
    };
    let button = super::backend::MockFacts::Element(super::policy::ElementFacts {
        tag: "button".into(),
        ..Default::default()
    });
    backend.set_element_facts("#send", button).await;
    let first = "https://mock.example/form";
    backend.set_page_url(first).await;
    targets(json!({"action": "navigate", "url": first})).await;
    let begun = tokio::time::Instant::now();
    let clicked = targets(json!({"action": "click", "selector": "#send"})).await;
    // Past the settle of an ordinary click, not to the limit.
    let waited = begun.elapsed();
    assert!(waited > super::CLICK_SETTLE && waited < super::CLICK_EFFECT_SETTLE);
    assert_eq!(clicked, [first]);

    let second = "https://mock.example/thanks";
    backend.set_page_url(second).await;
    assert_eq!(
        targets(json!({"action": "get_text"})).await,
        [second, first]
    );
    // Going elsewhere ends it.
    targets(json!({"action": "navigate", "url": second})).await;
    assert_eq!(targets(json!({"action": "get_text"})).await, [second]);
}

/// A click the page does not react to returns after the short settle.
#[tokio::test(start_paused = true)]
async fn an_ordinary_click_returns_after_the_short_settle() {
    let (tool, _backend) = wait_tool(MockBackend::new());
    let begun = tokio::time::Instant::now();
    let args = json!({ "action": "click", "selector": "#noop"});
    let out = aidaemon_tools::testing::call_through_kernel(
        &tool,
        &args.to_string(),
        aidaemon_tools::testing::call_facts("s"),
        Some(ApprovalResponse::AllowOnce),
    )
    .await
    .unwrap()
    .output;
    assert_eq!(out, "Clicked element '#noop'");
    assert!(begun.elapsed() <= super::CLICK_SETTLE + super::CLICK_POLL);
}

#[tokio::test(start_paused = true)]
async fn click_navrace_still_detects_popup() {
    // A click that opens a popup (target=_blank): the popup is revealed on click;
    // the nav-race settle elapses; popup detection still attributes + reports it.
    let (tool, backend) = wait_tool(MockBackend::new());

    // Prime the session so it has an active tab id (the legitimate opener).
    let prime = json!({ "action": "list_tabs"});
    tool.call_with(&prime.to_string(), aidaemon_tools::testing::call_facts("s"))
        .await
        .unwrap();
    let opener = backend
        .calls()
        .lock()
        .await
        .iter()
        .rev()
        .find_map(|c| match c {
            MockCall::CreatePage(id) => Some(id.clone()),
            _ => None,
        })
        .expect("session's first page id");

    backend
        .script_popup_with_opener(
            "popup-xyz",
            "Popup",
            "https://popup.example/oauth?code=SECRET",
            Some(&opener),
        )
        .await;

    let args = json!({ "action": "click", "selector": "#open"});
    let out = aidaemon_tools::testing::call_through_kernel(
        &tool,
        &args.to_string(),
        aidaemon_tools::testing::call_facts("s"),
        Some(ApprovalResponse::AllowOnce),
    )
    .await
    .unwrap()
    .output;
    assert!(
        out.contains("opened new tab") && out.contains("popup-xyz"),
        "click nav-race must still detect the spawned popup: {out}"
    );
}

// =============================================================================
// Task 15 — browser diagnostics (console logs + network errors)
// =============================================================================

#[tokio::test]
async fn get_console_logs_returns_scripted_entries_for_active_tab() {
    let backend = MockBackend::new().with_console_logs(vec![
        ("error", "smoke-console-error"),
        ("log", "hello from page"),
    ]);
    let (tool, _backend, _rec) = mock_tool_with(backend);

    let prime = json!({ "action": "list_tabs"});
    tool.call_with(
        &prime.to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    let out = tool
        .call_with(
            &json!({ "action": "get_console_logs"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    assert!(out.contains("smoke-console-error"), "{out}");
    assert!(out.contains("[error]"), "{out}");
    assert!(!out.contains("token"), "{out}");
}

#[tokio::test]
async fn get_network_errors_redacts_url_origin() {
    let backend = MockBackend::new().with_network_errors(vec![(
        "https://api.example.com/secret/path?token=SECRET",
        "Document: net::ERR_FAILED",
    )]);
    let (tool, _backend, _rec) = mock_tool_with(backend);

    tool.call_with(
        &json!({ "action": "list_tabs"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    let out = tool
        .call_with(
            &json!({ "action": "get_network_errors"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    assert!(out.contains("https://api.example.com"), "{out}");
    assert!(out.contains("net::ERR_FAILED"), "{out}");
    assert!(!out.contains("SECRET"), "{out}");
    assert!(!out.contains("/secret"), "{out}");
}

#[tokio::test]
async fn get_console_logs_unknown_tab_is_rejected() {
    let (tool, _backend, _rec) = mock_tool();

    tool.call_with(
        &json!({ "action": "list_tabs"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    let out = tool
        .call_with(
            &json!({
                "action": "get_console_logs",
                "tab_id": "not-a-real-tab",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();

    assert!(out.contains("Unknown tab"), "{out}");
}

#[test]
fn browser_effects_declare_navigation_hosts() {
    use aidaemon_core::{CallEffects, EffectKey};
    let effects = |args: serde_json::Value| super::browser_call_effects(&args.to_string());
    for action in ["navigate", "new_tab"] {
        let declared =
            effects(json!({"action": action, "url": "https://shop.example.invalid/cart"}));
        assert!(declared.complete, "{action}");
        assert_eq!(
            declared.keys,
            vec![EffectKey::egress("https", "shop.example.invalid", None)],
            "{action}"
        );
    }
    // The current page is not known to the kernel: acting on it is undeclared.
    for action in ["click", "fill", "execute_js"] {
        assert_eq!(
            effects(json!({"action": action, "selector": "#buy"})),
            CallEffects::unknown(),
            "{action}"
        );
    }
    for read in ["screenshot", "get_text", "list_tabs"] {
        assert_eq!(
            effects(json!({"action": read})),
            CallEffects::none(),
            "{read}"
        );
    }
    assert_eq!(
        effects(json!({"action": "navigate", "url": "not a url"})),
        CallEffects::unknown()
    );
}

fn local_navigate(url: &str) -> String {
    json!({ "action": "navigate", "url": url }).to_string()
}

#[tokio::test]
async fn local_site_card_lets_the_session_open_that_site_only() {
    let (tool, backend, recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::AllowSession);
    let facts = || aidaemon_tools::testing::call_facts("sess-a");

    tool.call_with(
        &local_navigate("http://127.0.0.1:8080/login?token=SECRET"),
        facts(),
    )
    .await
    .unwrap();
    assert_eq!(recorder.count().await, 1, "first open asks");
    assert!(
        calls_contains(
            &backend,
            &MockCall::Goto("http://127.0.0.1:8080/login?token=SECRET".to_string())
        )
        .await
    );
    let card = recorder.commands.lock().await[0].clone();
    assert!(card.contains("127.0.0.1:8080"), "{card}");
    assert!(
        !card.contains("SECRET") && !card.contains("/login"),
        "{card}"
    );

    tool.call_with(&local_navigate("http://127.0.0.1:8080/other"), facts())
        .await
        .unwrap();
    assert_eq!(recorder.count().await, 1, "same site does not ask again");

    tool.call_with(&local_navigate("http://127.0.0.1:9090/"), facts())
        .await
        .unwrap();
    assert_eq!(recorder.count().await, 2, "another local port asks");

    assert!(
        !tool.sessions.has_session_approval_for_test("sess-a").await,
        "a local-site answer must not approve page mutations"
    );
}

/// The local-site card's typed facts name the site and how long a one-time
/// answer lasts, so every channel renders the same plain card.
#[test]
fn local_site_card_carries_typed_facts() {
    let request = super::local_site_request("claude-wordpress.ddev.site");
    assert_eq!(
        request.card.expect("typed card").action,
        aidaemon_core::CardAction::OpenLocalSite {
            site: "claude-wordpress.ddev.site".to_string(),
            once_minutes: super::LOCAL_SITE_ONCE.as_secs() / 60,
        }
    );
}

/// A site the work set up itself (or the owner's request named) is part of
/// what was asked: no card. Another chat's work still asks.
#[tokio::test]
async fn a_local_site_the_work_set_up_opens_without_a_card() {
    let (tool, backend, recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::AllowSession);
    aidaemon_tools::local_sites::note("sess-site-setup", &["127.0.0.1:8181".to_string()]);
    tool.call_with(
        &local_navigate("http://127.0.0.1:8181/"),
        aidaemon_tools::testing::call_facts("sess-site-setup"),
    )
    .await
    .unwrap();
    assert_eq!(recorder.count().await, 0, "its own site does not ask");
    assert!(
        calls_contains(
            &backend,
            &MockCall::Goto("http://127.0.0.1:8181/".to_string())
        )
        .await
    );

    tool.call_with(
        &local_navigate("http://127.0.0.1:8181/"),
        aidaemon_tools::testing::call_facts("sess-site-other"),
    )
    .await
    .unwrap();
    assert_eq!(recorder.count().await, 1, "another chat's work asks");
}

/// The address a call acts on is where it goes or the page that is open;
/// an unused `url` argument never stands in for the open page.
#[tokio::test]
async fn a_call_names_the_address_it_really_acts_on() {
    use aidaemon_tools::semantics::ToolSemantics;
    let (tool, _backend, _recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::AllowSession);
    let session = "sess-call-address";
    let mine = "http://127.0.0.1:8182/";
    assert_eq!(
        tool.call_address(&local_navigate(mine), session)
            .await
            .as_deref(),
        Some(mine)
    );
    let stray = json!({"action": "click", "selector": "#b", "url": mine}).to_string();
    assert_eq!(tool.call_address(&stray, session).await, None);
    let other_tab = json!({"action": "close_tab", "tab_id": "t"}).to_string();
    assert_eq!(tool.call_address(&other_tab, session).await, None);
}

#[tokio::test]
async fn declined_local_site_never_reaches_the_backend() {
    let (tool, backend, recorder) = approving_tool(MockBackend::new(), ApprovalResponse::Deny);

    tool.call_with(
        &local_navigate("http://localhost:3000/"),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();

    assert_eq!(recorder.count().await, 1);
    assert!(
        !calls_contains(
            &backend,
            &MockCall::Goto("http://localhost:3000/".to_string())
        )
        .await
    );
}

#[tokio::test]
async fn local_site_cannot_be_opened_without_the_owner() {
    let backend = MockBackend::new();
    let (tool, backend, _recorder) = approving_tool(backend, ApprovalResponse::AllowSession);
    let out = tool
        .tool
        .call_with_execution_context(
            &local_navigate("http://localhost:3000/"),
            None,
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap()
        .output;

    assert!(out.contains("Approval required"), "{out}");
    assert!(
        !calls_contains(
            &backend,
            &MockCall::Goto("http://localhost:3000/".to_string())
        )
        .await
    );
}

#[tokio::test]
async fn private_network_and_metadata_targets_get_no_card() {
    let (tool, backend, recorder) =
        approving_tool(MockBackend::new(), ApprovalResponse::AllowSession);
    for url in [
        "http://10.0.0.5/",
        "http://169.254.169.254/latest/meta-data",
    ] {
        let out = tool
            .call_with(
                &local_navigate(url),
                aidaemon_tools::testing::call_facts("sess-a"),
            )
            .await
            .unwrap();
        assert!(out.to_lowercase().contains("block"), "{out}");
        assert!(!calls_contains(&backend, &MockCall::Goto(url.to_string())).await);
    }
    assert_eq!(recorder.count().await, 0);
}

#[test]
fn local_site_key_scopes_shared_names_by_port() {
    use super::policy::local_site_key;
    assert_eq!(
        local_site_key("http://localhost:3000/x").as_deref(),
        Some("localhost:3000")
    );
    assert_eq!(
        local_site_key("https://127.0.0.1/").as_deref(),
        Some("127.0.0.1:443")
    );
    assert_eq!(
        local_site_key("https://shop.localhost:8443/a?b=c").as_deref(),
        Some("shop.localhost")
    );
    assert_eq!(local_site_key("http://10.0.0.5/"), None);
    assert_eq!(local_site_key("http://169.254.169.254/"), None);
    assert_eq!(local_site_key("file:///etc/hosts"), None);
}

#[tokio::test]
async fn expired_local_site_approval_no_longer_counts() {
    let sessions = super::session::BrowserSessionRegistry::default();
    let past = tokio::time::Instant::now() - std::time::Duration::from_secs(1);
    sessions
        .approve_local_site("sess-a", "site.localhost".to_string(), Some(past))
        .await;
    assert!(
        !sessions
            .is_local_site_approved("sess-a", "site.localhost")
            .await
    );
    sessions
        .approve_local_site("sess-a", "site.localhost".to_string(), None)
        .await;
    assert!(
        sessions
            .is_local_site_approved("sess-a", "site.localhost")
            .await
    );
    assert!(
        !sessions
            .is_local_site_approved("sess-b", "site.localhost")
            .await
    );
}

/// A tree's delivery ledger as the host gives it: one per request, shared
/// by every agent in it, each agent its own member.
struct LedgerFence {
    member: &'static str,
    delivered: Arc<std::sync::Mutex<std::collections::HashMap<String, &'static str>>>,
}

#[async_trait::async_trait]
impl aidaemon_tools::semantics::FileFence for LedgerFence {
    async fn observed(&self, _path: &str, _bytes: &[u8]) {}

    async fn begin_write(
        &self,
        _path: &str,
    ) -> Result<Box<dyn aidaemon_tools::semantics::FileWriteGuard>, String> {
        Err("not used".to_string())
    }

    async fn claim_delivery(
        &self,
        subject: &str,
    ) -> Result<(), aidaemon_tools::semantics::DeliveredArtifact> {
        let mut delivered = self.delivered.lock().unwrap();
        if let Some(by) = delivered.get(subject) {
            return Err(aidaemon_tools::semantics::DeliveredArtifact {
                by: by.to_string(),
                at: Default::default(),
            });
        }
        delivered.insert(subject.to_string(), self.member);
        Ok(())
    }
}

/// One request sends a page's screenshot once (live 2026-11-13: a helper
/// sent the Drupal homepage and the main agent sent it again): the second
/// agent's capture is saved for it to look at and not sent, and it is told
/// who sent the page and when.
#[tokio::test]
async fn one_request_sends_a_pages_screenshot_once() {
    let (tool, _backend, rx) = mock_tool();
    let media = spawn_media_responder(rx, Ok(()));
    let delivered = Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
    let facts_for = |session: &str, member: &'static str| {
        let mut facts = aidaemon_tools::testing::call_facts(session);
        let fence: Arc<dyn aidaemon_tools::semantics::FileFence> = Arc::new(LedgerFence {
            member,
            delivered: delivered.clone(),
        });
        facts
            .extensions
            .insert(aidaemon_tools::semantics::CallFileFence(fence));
        facts
    };
    let args = json!({ "action": "screenshot", "deliver": true}).to_string();

    let first = tool
        .call_with(
            &args,
            facts_for("sess-helper", "the helper \"Drupal install\""),
        )
        .await
        .unwrap();
    assert!(first.contains("captured and delivered to chat"), "{first}");

    let second = tool
        .call_with(&args, facts_for("sess-main", "the main agent"))
        .await
        .unwrap();
    assert!(
        second.contains("not sent") && second.contains("the helper \"Drupal install\""),
        "{second}"
    );
    assert_eq!(
        media.messages.lock().await.len(),
        1,
        "the page went to the owner once"
    );
}

/// A helper's run record as the host gives it: a declared deliverable is
/// kept, the last of each kind, and sent when the run ends.
#[derive(Default)]
struct RunEndFence {
    kept: std::sync::Mutex<Vec<aidaemon_tools::semantics::Deliverable>>,
}

#[async_trait::async_trait]
impl aidaemon_tools::semantics::FileFence for RunEndFence {
    async fn observed(&self, _path: &str, _bytes: &[u8]) {}

    async fn begin_write(
        &self,
        _path: &str,
    ) -> Result<Box<dyn aidaemon_tools::semantics::FileWriteGuard>, String> {
        Err("not used".to_string())
    }

    async fn declare_deliverable(
        &self,
        deliverable: aidaemon_tools::semantics::Deliverable,
    ) -> aidaemon_tools::semantics::DeliveryPlan {
        let mut kept = self.kept.lock().unwrap();
        let replaced = kept.iter().any(|known| known.kind == deliverable.kind);
        kept.retain(|known| known.kind != deliverable.kind);
        kept.push(deliverable);
        aidaemon_tools::semantics::DeliveryPlan::AtRunEnd { replaced }
    }
}

/// Live 2026-11-13: a helper declared the WordPress homepage before its
/// theme was on, then the styled one, and the owner got both. In a helper's
/// run a declared capture is kept on its record, not sent mid-run; a later
/// one of the same page replaces it, and only the last is sent, when the
/// run ends. Every capture is noted with the page it shows.
#[tokio::test]
async fn a_helpers_declared_screenshot_is_sent_when_its_run_ends() {
    let (tool, _backend, rx) = mock_tool();
    let media = spawn_media_responder(rx, Ok(()));
    let fence = Arc::new(RunEndFence::default());
    let produced = aidaemon_tools::semantics::ProducedFiles::default();
    let facts = || {
        let mut facts = aidaemon_tools::testing::call_facts("sess-helper");
        let shared: Arc<dyn aidaemon_tools::semantics::FileFence> = fence.clone();
        facts
            .extensions
            .insert(aidaemon_tools::semantics::CallFileFence(shared));
        facts.extensions.insert(produced.clone());
        facts
    };
    let args = json!({ "action": "screenshot", "deliver": true}).to_string();
    let first = tool.call_with(&args, facts()).await.unwrap();
    assert!(first.contains("kept as your deliverable"), "{first}");
    let second = tool.call_with(&args, facts()).await.unwrap();
    assert!(
        second.contains("replaces the earlier screenshot"),
        "{second}"
    );
    let check = json!({ "action": "screenshot" }).to_string();
    tool.call_with(&check, facts()).await.unwrap();
    assert!(
        media.messages.lock().await.is_empty(),
        "nothing is sent mid-run"
    );
    // Each capture is the request's own, found by its path and its resource
    // id alike.
    let captures: Vec<_> = produced
        .entries()
        .into_iter()
        .filter(|(key, _)| std::path::Path::new(key).is_absolute())
        .collect();
    assert_eq!(captures.len(), 3, "{captures:?}");
    assert!(
        captures
            .iter()
            .all(|(_, file)| matches!(file, aidaemon_tools::semantics::ProducedFile::Capture(_)))
    );
    assert_eq!(produced.entries().len(), 6, "each also by its resource id");

    // The run ends: its one deliverable is sent, once.
    let kept: Vec<_> = std::mem::take(&mut *fence.kept.lock().unwrap());
    assert_eq!(kept.len(), 1);
    for deliverable in kept {
        (deliverable.send)().await.unwrap();
    }
    assert_eq!(media.messages.lock().await.len(), 1);
}

/// An opaque selector on a POST form's submit button asks every time, even
/// in a session the owner approved: the decision comes from the element's
/// DOM facts, not from the selector's words.
#[tokio::test]
async fn an_opaque_selector_on_a_submit_button_asks_in_an_approved_session() {
    let (tool, backend, recorder) = approving_tool(
        backend_with_facts(&[("#btn-3", post_submit())]),
        ApprovalResponse::AllowSession,
    );
    open_page(&tool, "sess-a").await;
    tool.call_with(
        &json!({ "action": "click", "selector": "#menu"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    assert_eq!(recorder.count().await, 1);
    // Ordinary clicks now run without a card.
    tool.call_with(
        &json!({ "action": "click", "selector": "#menu"}).to_string(),
        aidaemon_tools::testing::call_facts("sess-a"),
    )
    .await
    .unwrap();
    assert_eq!(recorder.count().await, 1);

    let out = tool
        .call_with(
            &json!({ "action": "click", "selector": "#btn-3"}).to_string(),
            aidaemon_tools::testing::call_facts("sess-a"),
        )
        .await
        .unwrap();
    assert_eq!(recorder.count().await, 2, "the submit click must ask");
    assert_eq!(out, "Clicked element '#btn-3'");
    assert!(calls_contains(&backend, &MockCall::Click("#btn-3".to_string())).await);
}

/// Facts that cannot be read count as a point of action.
#[tokio::test]
async fn unreadable_target_facts_ask_every_time() {
    use aidaemon_tools::semantics::{ApprovalCall, OwnerApprovalNeed, ToolSemantics};
    let backend = Arc::new(backend_with_facts(&[(
        "#btn-9",
        super::backend::MockFacts::Unreadable,
    )]));
    let (media_tx, _media_rx) = mpsc::channel(8);
    let tool = BrowserTool::with_backend(backend.clone(), media_tx);
    let facts = aidaemon_tools::testing::call_facts("sess-unread");
    aidaemon_tools::testing::call_with_facts(
        &tool,
        &json!({ "action": "navigate", "url": "https://a.example/"}).to_string(),
        facts.clone(),
    )
    .await
    .unwrap();
    let click = json!({ "action": "click", "selector": "#btn-9" });
    let OwnerApprovalNeed::Ask(request) = tool
        .owner_approval_request(&ApprovalCall::as_sent(&click), &facts)
        .await
    else {
        panic!("unreadable facts must ask");
    };
    assert!(matches!(
        tool.approval_card_kind(&request),
        ApprovalKind::CommandOnce
    ));
}

/// A target that becomes a point of action after the call was judged as
/// ordinary is refused at execution, before the click.
#[tokio::test]
async fn a_target_that_changed_after_judgment_is_refused_before_the_click() {
    let backend = Arc::new(MockBackend::new());
    let (media_tx, _media_rx) = mpsc::channel(8);
    let tool = BrowserTool::with_backend(backend.clone(), media_tx);
    let facts = aidaemon_tools::testing::call_facts("sess-swap");
    aidaemon_tools::testing::call_with_facts(
        &tool,
        &json!({ "action": "navigate", "url": "https://a.example/"}).to_string(),
        facts.clone(),
    )
    .await
    .unwrap();
    tool.sessions
        .mark_session_approved("sess-swap", "https://mock.example")
        .await;
    let page = tool.sessions.active_target_id("sess-swap").await.unwrap();
    let page = tool.sessions.tab("sess-swap", &page).await.unwrap().page;
    // Judged ordinary (the default target is a link) ...
    assert!(matches!(
        tool.approval_gate(&super::ActionArgs {
            action: "click",
            url: None,
            selector: Some("#swap"),
            script: None,
            tab_id: None,
            value: None,
            source_path: None,
            session_id: "sess-swap",
            trusted_session: false,
        })
        .await,
        super::GateDecision::Allow {
            clearance: super::Clearance {
                point_of_action: false,
                button_site: None,
                work_owned_site: None,
                render_source: None,
            }
        }
    ));
    // ... then the page swaps a POST submit in under the same selector.
    backend.set_element_facts("#swap", post_submit()).await;
    let err = tool
        .recheck_target(
            &*page,
            "sess-swap",
            "click",
            "#swap",
            &super::Clearance::default(),
        )
        .await
        .unwrap_err();
    assert!(err.contains("Approval required"), "{err}");
    let cleared = super::Clearance {
        point_of_action: true,
        button_site: None,
        work_owned_site: None,
        render_source: None,
    };
    assert!(
        tool.recheck_target(&*page, "sess-swap", "click", "#swap", &cleared)
            .await
            .is_ok()
    );
}

/// A plain button: what it does is a script, so it is site-scoped.
fn plain_button() -> super::backend::MockFacts {
    super::backend::MockFacts::Element(super::policy::ElementFacts {
        tag: "button".into(),
        ..Default::default()
    })
}

fn site_backend() -> MockBackend {
    backend_with_facts(&[
        ("#add-to-cart", plain_button()),
        ("#next-step", plain_button()),
        ("#place-order", post_submit()),
        ("#password", password_field()),
    ])
}

/// The first button click on a site asks, with a session choice; the
/// owner's session approval covers buttons on that site (its origin) for
/// the browser session, while a form submit, a password fill and another
/// site still ask.
#[tokio::test]
async fn button_clicks_are_approved_once_per_site() {
    let (tool, backend, recorder) = approving_tool(site_backend(), ApprovalResponse::AllowSession);
    let facts = || aidaemon_tools::testing::call_facts("sess-site");
    open_page(&tool, "sess-site").await;
    let click = |selector: &str| json!({ "action": "click", "selector": selector }).to_string();

    let out = tool
        .call_with(&click("#add-to-cart"), facts())
        .await
        .unwrap();
    assert_eq!(out, "Clicked element '#add-to-cart'");
    assert_eq!(recorder.count().await, 1, "the first button on a site asks");
    assert!(matches!(
        recorder.kinds().await.as_slice(),
        [ApprovalKind::Command]
    ));
    let summary = &recorder.commands().await[0];
    assert!(
        summary.contains("buttons on https://mock.example"),
        "the card says what the session choice covers: {summary}"
    );

    // Another button on the same site runs without a card.
    let out = tool.call_with(&click("#next-step"), facts()).await.unwrap();
    assert_eq!(out, "Clicked element '#next-step'");
    assert_eq!(recorder.count().await, 1);

    // A form submit and a password fill still ask every time.
    tool.call_with(&click("#place-order"), facts())
        .await
        .unwrap();
    assert_eq!(
        recorder.count().await,
        2,
        "a form submit asks after the grant"
    );
    assert!(matches!(
        recorder.kinds().await[1],
        ApprovalKind::CommandOnce
    ));
    tool.call_with(
        &json!({ "action": "fill", "selector": "#password", "value": "synthetic-secret" })
            .to_string(),
        facts(),
    )
    .await
    .unwrap();
    assert_eq!(
        recorder.count().await,
        3,
        "a password fill asks after the grant"
    );
    assert!(matches!(
        recorder.kinds().await[2],
        ApprovalKind::CommandOnce
    ));

    // The same button on another site asks again.
    backend.set_page_url("https://other.example/checkout").await;
    tool.call_with(&click("#next-step"), facts()).await.unwrap();
    assert_eq!(recorder.count().await, 4, "another site asks");
    assert!(
        recorder.commands().await[3].contains("https://other.example"),
        "{:?}",
        recorder.commands().await
    );
}

/// Allow Once on a site-scoped card covers that click only.
#[tokio::test]
async fn allow_once_on_a_button_covers_only_that_click() {
    let (tool, backend, recorder) = approving_tool(site_backend(), ApprovalResponse::AllowOnce);
    let facts = || aidaemon_tools::testing::call_facts("sess-once");
    open_page(&tool, "sess-once").await;
    let click = json!({ "action": "click", "selector": "#add-to-cart" }).to_string();
    tool.call_with(&click, facts()).await.unwrap();
    tool.call_with(&click, facts()).await.unwrap();
    assert_eq!(recorder.count().await, 2);
    assert!(calls_contains(&backend, &MockCall::Click("#add-to-cart".to_string())).await);
    assert!(
        !tool
            .sessions
            .is_button_site_approved("sess-once", "https://mock.example")
            .await
    );
}

/// A button approved on one site is refused at execution when the page has
/// moved to another site since the call was judged.
#[tokio::test]
async fn a_button_approval_does_not_follow_the_page_to_another_site() {
    let backend = Arc::new(site_backend());
    let (media_tx, _media_rx) = mpsc::channel(8);
    let tool = BrowserTool::with_backend(backend.clone(), media_tx);
    open_page(&&tool, "sess-moved").await;
    let page = tool.sessions.active_target_id("sess-moved").await.unwrap();
    let page = tool.sessions.tab("sess-moved", &page).await.unwrap().page;
    let once = super::Clearance {
        point_of_action: false,
        button_site: Some("https://mock.example".to_string()),
        work_owned_site: None,
        render_source: None,
    };
    assert!(
        tool.recheck_target(&*page, "sess-moved", "click", "#add-to-cart", &once)
            .await
            .is_ok()
    );
    tool.sessions
        .approve_button_site("sess-moved", "https://mock.example".to_string())
        .await;
    backend.set_page_url("https://other.example/").await;
    for clearance in [once, super::Clearance::default()] {
        let err = tool
            .recheck_target(&*page, "sess-moved", "click", "#add-to-cart", &clearance)
            .await
            .unwrap_err();
        assert!(err.contains("not approved buttons"), "{err}");
    }
}

/// A card names the page the action acts on, read live, never a `url`
/// argument the action does not use; an ordinary-mutation session approval
/// covers the site it was given on, not another.
#[tokio::test]
async fn cards_name_the_live_page_and_session_approval_is_per_site() {
    let backend = MockBackend::new();
    let (tool, mock, recorder) = approving_tool(backend, ApprovalResponse::AllowSession);
    let facts = || aidaemon_tools::testing::call_facts("sess-site");
    tool.call_with(
        &json!({ "action": "navigate", "url": "https://mock.example/"}).to_string(),
        facts(),
    )
    .await
    .unwrap();
    tool.call_with(
        &json!({
            "action": "execute_js",
            "script": "return 1;",
            "url": "https://docs.example.org/"
        })
        .to_string(),
        facts(),
    )
    .await
    .unwrap();
    let card = recorder.commands().await.last().cloned().unwrap();
    assert!(card.contains("https://mock.example"), "{card}");
    assert!(!card.contains("docs.example.org"), "{card}");

    tool.call_with(
        &json!({ "action": "click", "selector": "#menu"}).to_string(),
        facts(),
    )
    .await
    .unwrap();
    let after_first_click = recorder.count().await;
    tool.call_with(
        &json!({ "action": "click", "selector": "#more"}).to_string(),
        facts(),
    )
    .await
    .unwrap();
    assert_eq!(
        recorder.count().await,
        after_first_click,
        "same site: no new card"
    );
    mock.set_page_url("https://other.example/").await;
    tool.call_with(
        &json!({ "action": "click", "selector": "#menu"}).to_string(),
        facts(),
    )
    .await
    .unwrap();
    assert_eq!(
        recorder.count().await,
        after_first_click + 1,
        "another site asks again"
    );
}

/// A page that loads only its own folder's files renders without asking;
/// one with a script, a frame, a handler, a remote or `file:` URL, or a
/// path out of its folder asks the owner first.
#[tokio::test]
async fn render_pdf_asks_when_the_page_reaches_beyond_its_folder() {
    let temp = tempfile::tempdir().unwrap();
    let backend = aidaemon_tools::testing::active_execution_backend();
    let write = |name: &str, html: &str| {
        let path = temp.path().join(name);
        std::fs::write(&path, html).unwrap();
        path.to_string_lossy().into_owned()
    };
    let plain = write(
        "plain.html",
        "<!doctype html><link rel=stylesheet href=\"style.css\"><img src='img/logo.png' srcset=\"a.png 1x, b.png 2x\"><style>body{background:url(bg.png)}</style><a href=\"#top\">x</a>",
    );
    assert_eq!(super::render_source_reach(&backend, &plain), None);
    for (name, html) in [
        ("script.html", "<script>fetch('/x')</script>"),
        ("frame.html", "<iframe src=\"page.html\"></iframe>"),
        ("handler.html", "<img src=x.png onerror=\"alert(1)\">"),
        ("remote.html", "<img src=\"https://example.invalid/p.png\">"),
        ("file.html", "<img src=\"file:///etc/hosts\">"),
        ("up.html", "<img src=\"../secret.png\">"),
        (
            "abs.html",
            "<link href=\"/Users/synthetic/.zshrc\" rel=stylesheet>",
        ),
        (
            "css.html",
            "<style>@import 'https://example.invalid/x.css';</style>",
        ),
    ] {
        let path = write(name, html);
        assert!(
            super::render_source_reach(&backend, &path).is_some(),
            "{name}"
        );
    }
}

/// `render_pdf` is approved for a file's content, not its path: the card's
/// subject changes with the content, and a file changed after the gate
/// judged it is not rendered.
#[tokio::test]
async fn render_pdf_binds_its_approval_to_the_source_content() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("brief.html");
    std::fs::write(&source, "<h1>Synthetic brief</h1><script>1</script>").unwrap();
    let source_path = source.to_string_lossy().into_owned();
    let backend = Arc::new(MockBackend::new());
    let (media_tx, _media_rx) = mpsc::channel(8);
    let tool = BrowserTool::with_backend(backend.clone(), media_tx);
    let args = super::ActionArgs {
        action: "render_pdf",
        url: None,
        selector: None,
        script: None,
        tab_id: None,
        value: None,
        source_path: Some(&source_path),
        session_id: "sess-render",
        trusted_session: false,
    };
    let subject = |need: super::BrowserApproval| match need {
        super::BrowserApproval::Ask { request, .. } => request.subject,
        super::BrowserApproval::NotNeeded { .. } => panic!("a page with a script asks"),
    };
    let first = subject(tool.approval_need(&args).await);
    std::fs::write(&source, "<h1>Swapped</h1><script>2</script>").unwrap();
    let second = subject(tool.approval_need(&args).await);
    assert_ne!(first, second, "the approval names the content");

    // A clean page is cleared for its content ...
    std::fs::write(&source, "<h1>Synthetic brief</h1>").unwrap();
    let clearance = match tool.approval_gate(&args).await {
        super::GateDecision::Allow { clearance } => clearance,
        super::GateDecision::Deny(reason) => panic!("{reason}"),
    };
    assert!(clearance.render_source.is_some());
    // ... and refused once the file is something else.
    std::fs::write(&source, "<h1>Swapped</h1><script>fetch('x')</script>").unwrap();
    let error = match tool
        .action_render_pdf(&json!({ "source_path": source_path }), &clearance)
        .await
    {
        Err(super::ActionError::Failed(error)) => error,
        other => panic!("rendered changed content: {:?}", other.is_ok()),
    };
    assert_eq!(error, super::RENDER_SOURCE_CHANGED);
    assert!(
        !backend
            .calls()
            .lock()
            .await
            .iter()
            .any(|call| matches!(call, MockCall::RenderPdf))
    );
}

/// Chromium loads a private copy of the exact bytes the gate judged, not
/// the source file, so a swap between the check and Chromium's read cannot
/// change what renders; the copy keeps the source folder for relative links
/// and is gone once dropped.
#[test]
fn render_pdf_renders_a_private_copy_of_the_judged_bytes() {
    use sha2::Digest as _;
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("brief.html");
    let page = "<!doctype html><html><HEAD><title>Synthetic</title></HEAD><body><img src=\"logo.png\"></body></html>";
    std::fs::write(&source, page).unwrap();
    let judged = hex::encode(sha2::Sha256::digest(page.as_bytes()));

    // Other content than the judged one is refused.
    std::fs::write(&source, "<h1>Swapped</h1>").unwrap();
    assert_eq!(
        super::PrivateRenderCopy::of(&source, &judged)
            .err()
            .as_deref(),
        Some(super::RENDER_SOURCE_CHANGED)
    );
    std::fs::write(&source, page).unwrap();

    let copy = super::PrivateRenderCopy::of(&source, &judged).unwrap();
    assert!(
        !copy.file.starts_with(temp.path()),
        "the copy is not beside the source"
    );
    let rendered = std::fs::read_to_string(&copy.file).unwrap();
    let folder =
        reqwest::Url::from_directory_path(dunce::canonicalize(temp.path()).unwrap()).unwrap();
    let base = format!("<base href=\"{}\">", folder.as_str().replace('&', "&amp;"));
    let canonical_base = rendered.contains(&base);
    let plain_base = rendered.contains(&format!(
        "<base href=\"{}\">",
        reqwest::Url::from_directory_path(temp.path()).unwrap()
    ));
    assert!(canonical_base || plain_base, "{rendered}");
    assert!(
        rendered.starts_with("<!doctype html><html><HEAD><base "),
        "{rendered}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode =
            |path: &std::path::Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&copy.dir), 0o700);
        assert_eq!(mode(&copy.file), 0o600);
    }
    // Changing the source now does not reach the copy.
    std::fs::write(&source, "<h1>Swapped</h1>").unwrap();
    assert_eq!(std::fs::read_to_string(&copy.file).unwrap(), rendered);
    let dir = copy.dir.clone();
    drop(copy);
    assert!(!dir.exists());
}

#[test]
fn the_base_element_goes_first_in_the_head() {
    let folder = "file:///work/a&b/";
    let base = "<base href=\"file:///work/a&amp;b/\">";
    assert_eq!(
        String::from_utf8(super::with_base_href(
            b"<head lang=x><base href=\"evil/\">",
            folder
        ))
        .unwrap(),
        format!("<head lang=x>{base}<base href=\"evil/\">")
    );
    // `<header>` is not `<head>`.
    assert_eq!(
        String::from_utf8(super::with_base_href(b"<html><header>x</header>", folder)).unwrap(),
        format!("<html>{base}<header>x</header>")
    );
    assert_eq!(
        String::from_utf8(super::with_base_href(b"<p>bare</p>", folder)).unwrap(),
        format!("{base}<p>bare</p>")
    );
}

/// The read-only inspection script returns typed per-input state, image
/// health, focus and scroll metrics, and never reads input values or secrets.
#[test]
fn inspect_page_script_exposes_typed_state_without_values_or_secrets() {
    let script = super::INSPECT_PAGE_SCRIPT;
    for field in [
        "checked:",
        "disabled:",
        "readonly:",
        "multiple",
        "out.options",
        "images:",
        "activeElement:",
        "scrollY:",
        "scrollHeight:",
        "viewportHeight:",
    ] {
        assert!(script.contains(field), "missing {field}: {script}");
    }
    // Option labels/selected/disabled, never raw option values.
    assert!(
        script.contains("text: text(opt.textContent || opt.label, 120)"),
        "{script}"
    );
    assert!(
        script.contains("selected: Boolean(opt.selected)"),
        "{script}"
    );
    assert!(
        script.contains("disabled: Boolean(opt.disabled)"),
        "{script}"
    );
    assert!(
        !script.contains("opt.value"),
        "raw option values must not be exposed: {script}"
    );
    // Image health is available without `execute_js`.
    assert!(script.contains("naturalWidth"), "{script}");
    assert!(script.contains("naturalHeight"), "{script}");
    assert!(
        script.contains("complete: Boolean(img.complete)"),
        "{script}"
    );
    // URLs are cleaned to origin+pathname; query/fragment never reach the model.
    assert!(
        script.contains("return `${url.origin}${url.pathname}`;"),
        "{script}"
    );
    for forbidden in [
        "document.cookie",
        "localStorage",
        "sessionStorage",
        "location.search",
        "location.hash",
        "element.value",
        "input.value",
        ".value;",
    ] {
        assert!(
            !script.contains(forbidden),
            "inspection leaked {forbidden}: {script}"
        );
    }
    // Long text is truncated inside the script so the resulting JSON stays
    // parseable instead of being sliced mid-object by the outer cap.
    assert!(
        script.contains("text(document.body && document.body.innerText, 12000)"),
        "{script}"
    );
    assert!(script.contains("slice(0, 60)"), "{script}");
    assert!(script.contains("slice(0, 40)"), "{script}");
}

/// `execute_js` carries a typed `Use` card; its detail is a script preview and
/// its summary keeps the legacy prompt shape channels already render.
#[test]
fn execute_js_card_carries_structured_use() {
    use aidaemon_core::CardAction;
    let script = "return document.title;";
    let card = super::execute_js_card("https://shop.example.test", Some(script));
    assert_eq!(
        card.action,
        CardAction::Use {
            what: "run JavaScript on https://shop.example.test".to_string(),
            detail: Some(super::execute_js_preview(script)),
        }
    );
    let summary = super::format_browser_approval_prompt(
        "execute_js",
        "https://shop.example.test",
        None,
        None,
        Some(script),
        &super::policy::classify("execute_js"),
    );
    assert!(
        summary.starts_with("Run JavaScript on https://shop.example.test"),
        "{summary}"
    );
    assert!(summary.contains(script), "{summary}");
    assert!(
        summary.contains(&format!("({} bytes", script.len())),
        "summary keeps size/digest for legacy channels: {summary}"
    );
}

/// The script preview caps the shown body and neutralizes a fence that could
/// close the card's markdown code block.
#[test]
fn execute_js_preview_is_bounded_and_fence_safe() {
    let long = format!(
        "{}```{}",
        "a".repeat(super::SCRIPT_PREVIEW_CHARS + 10),
        "b".repeat(5)
    );
    let preview = super::execute_js_preview(&long);
    assert!(preview.chars().count() <= super::SCRIPT_PREVIEW_CHARS + 4);
    assert!(preview.ends_with('…'));
    assert!(!preview.contains("```"));
}

/// A page whose inspection value is too large is reduced structurally, so the
/// model receives valid JSON instead of a slice cut mid-object.
#[test]
fn inspect_page_output_stays_valid_json_within_budget() {
    let huge = |n: usize| "x".repeat(n);
    let value = json!({
        "title": huge(500),
        "url": "https://shop.example.test/a",
        "links": (0..200).map(|i| json!({
            "text": huge(200),
            "href": format!("https://shop.example.test/{i}")
        })).collect::<Vec<_>>(),
        "forms": (0..60).map(|_| json!({
            "action": "https://shop.example.test/search",
            "method": "GET",
            "inputs": (0..80).map(|i| json!({
                "name": format!("field-{i}"),
                "type": "text",
                "placeholder": huge(200)
            })).collect::<Vec<_>>()
        })).collect::<Vec<_>>(),
        "images": (0..80).map(|i| json!({
            "alt": huge(200),
            "src": if i == 0 {
                format!("data:image/png;base64,{}", huge(20000))
            } else {
                format!("https://shop.example.test/img-{i}.png")
            },
            "complete": true,
            "naturalWidth": 10,
            "naturalHeight": 10
        })).collect::<Vec<_>>(),
        "text": huge(12000)
    });
    let out = super::inspect_page_output(value);
    assert!(out.len() <= super::INSPECT_PAGE_MAX_CHARS, "{}", out.len());
    let parsed: serde_json::Value =
        serde_json::from_str(&out).expect("inspection output must remain valid JSON");
    assert!(parsed.is_object(), "{out}");
}

#[test]
fn inspect_page_output_keeps_a_small_value_unchanged() {
    let value = json!({"title": "Example", "text": "hello"});
    let out = super::inspect_page_output(value.clone());
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&out).unwrap(),
        value
    );
}

/// On a work-owned local dev site (brought up by the run or served from its
/// write scope), ordinary fills, selects, clicks, POST submits, and JS run
/// with zero cards; sensitive targets (passwords, payment fields, file
/// uploads, download links, and owner-typed tabs) still ask one-time, and
/// owner-named local sites (like an existing local app) stay gated.
#[tokio::test]
async fn work_owned_local_site_skips_cards_except_sensitive_and_owner_typed() {
    let backend = backend_with_facts(&[
        (
            "#title",
            super::backend::MockFacts::Element(super::policy::ElementFacts {
                tag: "input".into(),
                input_type: Some("text".into()),
                editable: true,
                ..Default::default()
            }),
        ),
        (
            "#country-filter",
            super::backend::MockFacts::Element(super::policy::ElementFacts {
                tag: "select".into(),
                ..Default::default()
            }),
        ),
        ("#save", post_submit()),
        ("#pass", password_field()),
        (
            "#export",
            super::backend::MockFacts::Element(super::policy::ElementFacts {
                tag: "a".into(),
                link_scheme: Some("http".into()),
                link_download: true,
                ..Default::default()
            }),
        ),
    ])
    .with_url("http://127.0.0.1:8291/");
    let (tool, mock, recorder) = approving_tool(backend, ApprovalResponse::AllowSession);
    aidaemon_tools::local_sites::note_work_owned(
        "sess-work-owned",
        &["127.0.0.1:8291".to_string()],
    );
    aidaemon_tools::local_sites::note("sess-work-owned", &["127.0.0.1:8292".to_string()]);
    let facts = || aidaemon_tools::testing::call_facts("sess-work-owned");

    tool.call_with(&local_navigate("http://127.0.0.1:8291/"), facts())
        .await
        .unwrap();
    for call in [
        json!({ "action": "fill", "selector": "#title", "value": "Andes" }),
        json!({ "action": "fill", "selector": "#country-filter", "value": "Peru" }),
        json!({ "action": "click", "selector": "#save" }),
        json!({ "action": "execute_js", "script": "return document.title;" }),
    ] {
        tool.call_with(&call.to_string(), facts()).await.unwrap();
    }
    assert_eq!(
        recorder.count().await,
        0,
        "work-owned local site dev actions must not spam approval cards"
    );

    // Password fill and download link still ask one-time even on a work-owned site.
    tool.call_with(
        &json!({ "action": "fill", "selector": "#pass", "value": "secret" }).to_string(),
        facts(),
    )
    .await
    .unwrap();
    tool.call_with(
        &json!({ "action": "click", "selector": "#export" }).to_string(),
        facts(),
    )
    .await
    .unwrap();
    assert_eq!(recorder.count().await, 2);
    assert!(
        recorder
            .kinds()
            .await
            .iter()
            .all(|k| matches!(k, ApprovalKind::CommandOnce))
    );

    // Once the owner types into the tab, JS on the work-owned site asks one-time.
    let target = tool
        .tool
        .sessions
        .active_target_id("sess-work-owned")
        .await
        .expect("active target");
    tool.tool.live.mark_owner_typed_for_test(&target);
    tool.call_with(
        &json!({ "action": "execute_js", "script": "return 1;" }).to_string(),
        facts(),
    )
    .await
    .unwrap();
    assert_eq!(recorder.count().await, 3);
    assert!(matches!(
        recorder.kinds().await[2],
        ApprovalKind::CommandOnce
    ));

    // An owner-named local site (not work-owned) still asks for execute_js.
    let (tool2, _mock2, recorder2) = approving_tool(
        MockBackend::new().with_url("http://127.0.0.1:8292/"),
        ApprovalResponse::AllowSession,
    );
    tool2
        .call_with(&local_navigate("http://127.0.0.1:8292/"), facts())
        .await
        .unwrap();
    tool2
        .call_with(
            &json!({ "action": "execute_js", "script": "return 2;" }).to_string(),
            facts(),
        )
        .await
        .unwrap();
    assert_eq!(
        recorder2.count().await,
        1,
        "owner-named local site must still ask for execute_js"
    );
    assert!(matches!(
        recorder2.kinds().await[0],
        ApprovalKind::CommandOnce
    ));

    // Daemon listener ports are never treated as work-owned even if noted.
    aidaemon_tools::local_sites::note_daemon_ports(&[8293]);
    aidaemon_tools::local_sites::note_work_owned(
        "sess-work-owned",
        &["127.0.0.1:8293".to_string()],
    );
    mock.set_page_url("http://127.0.0.1:8293/").await;
    assert_eq!(
        tool.tool.active_work_owned_site("sess-work-owned").await,
        None,
        "daemon listener must never count as work-owned"
    );
}

/// A work-owned clearance must be refused under the action lock if the page
/// redirected away to another site or the owner typed into the tab.
#[tokio::test]
async fn work_owned_clearance_refuses_post_approval_redirect() {
    let backend = Arc::new(MockBackend::new().with_url("http://127.0.0.1:8294/"));
    let (media_tx, _media_rx) = mpsc::channel(8);
    let tool = BrowserTool::with_backend(backend.clone(), media_tx);
    aidaemon_tools::local_sites::note_work_owned("sess-wo-moved", &["127.0.0.1:8294".to_string()]);
    let (page, _guard) = tool.page_for("sess-wo-moved").await.unwrap();
    let clearance = super::Clearance {
        point_of_action: false,
        button_site: None,
        work_owned_site: Some("http://127.0.0.1:8294".to_string()),
        render_source: None,
    };
    assert!(
        tool.recheck_js_clearance(&*page, "sess-wo-moved", &clearance)
            .await
            .is_ok()
    );
    backend.set_page_url("https://other.example/").await;
    let err = tool
        .recheck_js_clearance(&*page, "sess-wo-moved", &clearance)
        .await
        .unwrap_err();
    assert!(err.contains("Approval required"), "{err}");
}

/// `approval_grant` returns typed session/once offers, and `record_owner_answer`
/// applies the origin captured when the card was minted even if the tab
/// navigated to another site while the card waited.
#[tokio::test]
async fn browser_approval_grant_captures_origin_against_tab_navigation_race() {
    use aidaemon_tools::OutcomeTool;
    use aidaemon_tools::semantics::{
        ApprovalCall, GrantLifetime, GrantScope, OwnerApprovalNeed, ToolSemantics,
    };

    let backend = Arc::new(backend_with_facts(&[(
        "#btn",
        super::backend::MockFacts::Element(super::policy::ElementFacts {
            tag: "button".into(),
            ..Default::default()
        }),
    )]));
    let (media_tx, _media_rx) = mpsc::channel(8);
    let tool = BrowserTool::with_backend(backend.clone(), media_tx);
    let facts = aidaemon_tools::testing::call_facts("sess-capture");
    open_page(&&tool, "sess-capture").await;
    backend.set_page_url("https://shop.example/").await;

    let args = json!({ "action": "click", "selector": "#btn" });
    let call = ApprovalCall::as_sent(&args);
    assert!(matches!(
        tool.owner_approval_request(&call, &facts).await,
        OwnerApprovalNeed::Ask(_)
    ));
    let offer = tool
        .approval_grant(&call, &facts)
        .await
        .expect("captured offer");
    assert_eq!(offer.max, GrantLifetime::Session);
    assert_eq!(
        offer.scope,
        GrantScope::SiteActs {
            origin: "https://shop.example".to_string(),
            tier: "buttons".to_string(),
        }
    );

    // Tab navigates away BEFORE the owner answers.
    backend.set_page_url("https://evil.example/").await;
    tool.record_owner_answer(&call, &facts, Some(ApprovalResponse::AllowSession))
        .await;

    assert!(
        tool.sessions
            .is_button_site_approved("sess-capture", "https://shop.example")
            .await,
        "captured origin must receive the grant"
    );
    assert!(
        !tool
            .sessions
            .is_button_site_approved("sess-capture", "https://evil.example")
            .await,
        "site the tab navigated to while waiting must NOT receive the grant"
    );
}

/// What an action did is proven for the page it ran on, as the live page
/// names it; an ordinary click is no look at the page and names none.
#[tokio::test]
async fn page_actions_name_the_page_they_ran_on() {
    let (tool, _backend, _rx) = mock_tool();
    let facts = aidaemon_tools::testing::call_facts("sess-page");
    let targets = async |args: serde_json::Value| -> Vec<String> {
        let outcome = tool.execute(&args.to_string(), &facts).await.unwrap();
        assert!(!outcome.output.starts_with("Error"), "{}", outcome.output);
        let hints = outcome.metadata.semantics.target_hints;
        hints.into_iter().map(|hint| hint.value).collect()
    };
    targets(json!({"action": "navigate", "url": "https://a.example/"})).await;
    tool.sessions
        .mark_session_approved("sess-page", "https://mock.example")
        .await;
    let page = tool.sessions.active_target_id("sess-page").await.unwrap();
    let page = tool.sessions.tab("sess-page", &page).await.unwrap().page;
    let url = page.url().await.unwrap();
    for args in [
        json!({"action": "get_text"}),
        json!({"action": "inspect_page"}),
        json!({"action": "wait", "selector": "#ok"}),
    ] {
        assert_eq!(
            targets(args.clone()).await,
            std::slice::from_ref(&url),
            "{args}"
        );
    }
    assert!(
        targets(json!({"action": "click", "selector": "#a-link"}))
            .await
            .is_empty()
    );
}
