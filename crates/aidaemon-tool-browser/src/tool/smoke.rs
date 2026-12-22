//! Ignored real-Chrome smoke tests for the browser tool.
//!
//! Run locally (requires Chrome/Chromium installed):
//! ```bash
//! cargo test --features browser browser_smoke_real_chrome -- --ignored --nocapture
//! ```

use aidaemon_tools::testing::ToolCalls as _;
use std::time::Duration;

use serde_json::json;
use tempfile::TempDir;
use tokio::sync::mpsc;

use crate::settings::BrowserSettings;
use crate::tool::BrowserTool;
use aidaemon_tools::semantics::ApprovalResponse;
use aidaemon_tools::testing::CallWithFacts;

/// Run `arguments` as the kernel does, the owner approving any card for the
/// session.
async fn call_approved(tool: &BrowserTool, arguments: &str, session: &str) -> String {
    aidaemon_tools::testing::call_through_kernel(
        tool,
        arguments,
        aidaemon_tools::testing::call_facts(session),
        Some(ApprovalResponse::AllowSession),
    )
    .await
    .expect("browser call")
    .output
}

fn smoke_browser_config(user_data_dir: &str) -> BrowserSettings {
    BrowserSettings {
        headless: true,
        user_data_dir: Some(user_data_dir.to_string()),
        session_isolation: Some(crate::settings::SessionIsolation::Page),
        ..BrowserSettings::default()
    }
}

fn write_smoke_fixture(dir: &TempDir) -> String {
    let path = dir.path().join("page.html");
    std::fs::write(
        &path,
        r#"<!DOCTYPE html>
<html><body>
<input id="name" type="text" value="old">
<button id="go" type="button">Go</button>
<div id="out">hello smoke</div>
<script>
  document.getElementById('go').addEventListener('click', function() {
    document.getElementById('name').value = 'new';
    document.getElementById('out').textContent = 'clicked';
  });
  console.error('smoke-console-error');
</script>
</body></html>"#,
    )
    .expect("write fixture");
    format!("file://{}", path.display())
}

#[tokio::test]
#[ignore = "requires local Chrome; run with --ignored"]
async fn browser_smoke_real_chrome() {
    let profile = TempDir::new().expect("temp profile");
    let fixture = TempDir::new().expect("temp fixture");
    let fixture_url = write_smoke_fixture(&fixture);

    let (media_tx, _media_rx) = mpsc::channel(4);
    let tool = BrowserTool::new(
        smoke_browser_config(profile.path().to_str().unwrap()),
        media_tx,
        profile.path().join("inbox"),
        aidaemon_tools::testing::active_execution_backend(),
    )
    .expect("construct browser tool");

    let session = "smoke-session";

    let nav = tool
        .call_with(
            &json!({
                "action": "navigate",
                "url": fixture_url,
            })
            .to_string(),
            aidaemon_tools::testing::call_facts(session),
        )
        .await
        .expect("navigate");
    assert!(nav.starts_with("Navigated to"), "navigate failed: {nav}");

    let fill = call_approved(
        &tool,
        &json!({
            "action": "fill",
            "selector": "#name",
            "value": "replaced",
        })
        .to_string(),
        session,
    )
    .await;
    assert_eq!(fill, "Filled '#name'");

    let click = call_approved(
        &tool,
        &json!({
            "action": "click",
            "selector": "#go",
        })
        .to_string(),
        session,
    )
    .await;
    assert!(click.contains("Clicked element '#go'"), "{click}");

    tokio::time::sleep(Duration::from_millis(300)).await;

    let text = tool
        .call_with(
            &json!({
                "action": "get_text",
                "selector": "#out",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts(session),
        )
        .await
        .expect("get_text");
    assert!(
        text.contains("clicked"),
        "expected post-click text, got: {text}"
    );

    let logs = tool
        .call_with(
            &json!({
                "action": "get_console_logs",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts(session),
        )
        .await
        .expect("get_console_logs");
    assert!(
        logs.contains("smoke-console-error") || logs.contains("Console logs"),
        "expected console capture, got: {logs}"
    );

    let shot = tool
        .call_with(
            &json!({
                "action": "screenshot",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts(session),
        )
        .await
        .expect("screenshot");
    assert!(
        shot.contains("Screenshot captured"),
        "screenshot failed: {shot}"
    );

    let close = tool
        .call_with(
            &json!({ "action": "close" }).to_string(),
            aidaemon_tools::testing::call_facts(session),
        )
        .await
        .expect("close");
    assert!(
        close.contains("closed") || close.contains("Closed"),
        "close message unexpected: {close}"
    );
}

/// Live 2026-12-22: a page the work served itself opened without a card,
/// but filling its form and posting it asked twice, because what a field is
/// was never read from the real browser. A silent server started from a
/// folder the request made, in real Chrome: no card for the form, still one
/// for a password field, and one for the same form once the page is not the
/// request's own.
#[cfg(unix)]
#[tokio::test]
#[ignore = "requires local Chrome, python3 and lsof; run with --ignored"]
async fn own_page_form_needs_no_card_real_chrome() {
    let profile = TempDir::new().expect("temp profile");
    let site = TempDir::new().expect("temp site");
    std::fs::write(
        site.path().join("index.html"),
        r#"<!DOCTYPE html><html><body><form id="f">
<textarea id="comment" name="comment"></textarea>
<input id="pass" type="password">
<button id="post" type="submit">Post</button></form><div id="out"></div>
<script>document.getElementById('f').addEventListener('submit', function (e) {
  e.preventDefault();
  document.getElementById('out').textContent = document.getElementById('comment').value;
});</script></body></html>"#,
    )
    .unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let cwd = site.path().display().to_string();
    let mut server = tokio::process::Command::new("python3")
        .args([
            "-m",
            "http.server",
            &port.to_string(),
            "--bind",
            "127.0.0.1",
        ])
        .current_dir(&cwd)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    for _ in 0..100 {
        if tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let session = "smoke-own-form";
    let folders = [cwd.clone()];
    aidaemon_tools::local_sites::note_process(session, server.id().unwrap(), Some(&cwd), &[]);
    aidaemon_tools::local_sites::note_folders(session, &folders);

    let (media_tx, _media_rx) = mpsc::channel(4);
    let tool = BrowserTool::new(
        smoke_browser_config(profile.path().to_str().unwrap()),
        media_tx,
        profile.path().join("inbox"),
        aidaemon_tools::testing::active_execution_backend(),
    )
    .expect("construct browser tool");
    let url = format!("http://127.0.0.1:{port}/");
    let asks = async |session: &str, arguments: serde_json::Value| {
        use aidaemon_tools::semantics::{ApprovalCall, OwnerApprovalNeed, ToolSemantics};
        let facts = aidaemon_tools::testing::call_facts(session);
        let need = tool
            .owner_approval_request(&ApprovalCall::as_sent(&arguments), &facts)
            .await;
        matches!(need, OwnerApprovalNeed::Ask(_))
    };
    let run = async |arguments: serde_json::Value| {
        tool.call_with(
            &arguments.to_string(),
            aidaemon_tools::testing::call_facts(session),
        )
        .await
        .unwrap()
    };
    let open = json!({"action": "navigate", "url": url});
    let fill = json!({"action": "fill", "selector": "#comment", "value": "a clear note"});
    let post = json!({"action": "click", "selector": "#post"});
    let pass = json!({"action": "fill", "selector": "#pass", "value": "synthetic"});

    assert!(!asks(session, open.clone()).await, "opening its own page");
    run(open).await;
    assert!(!asks(session, fill.clone()).await, "filling its own form");
    run(fill.clone()).await;
    assert!(!asks(session, post.clone()).await, "posting its own form");
    run(post).await;
    let out = run(json!({"action": "get_text", "selector": "#out"})).await;
    assert!(out.contains("a clear note"), "{out}");
    assert!(asks(session, pass).await, "a password still asks");

    server.kill().await.unwrap();
    assert!(asks(session, fill).await, "no longer the request's server");
}

#[tokio::test]
#[ignore = "requires local Chrome; run with --ignored"]
async fn browser_render_pdf_real_chrome() {
    let fixture = TempDir::new().expect("temp fixture");
    let source = fixture.path().join("designed-document.html");
    std::fs::write(
        &source,
        r#"<!doctype html>
<style>
@page { size: letter; margin: 0 }
* { box-sizing: border-box }
html, body { margin: 0; background: #08352d; color: white }
.page { width: 8.5in; height: 11in; padding: 1in; page-break-after: always }
</style>
<section class="page"><h1>General PDF renderer</h1><p>Page one.</p></section>
<section class="page"><h2>Second page</h2><p>Backgrounds and CSS page size are preserved.</p></section>"#,
    )
    .expect("write PDF fixture");

    let config = BrowserSettings {
        headless: true,
        user_data_dir: None,
        session_isolation: Some(crate::settings::SessionIsolation::Page),
        ..BrowserSettings::default()
    };
    let (media_tx, _media_rx) = mpsc::channel(4);
    let tool = BrowserTool::new(
        config,
        media_tx,
        fixture.path().join("inbox"),
        aidaemon_tools::testing::active_execution_backend(),
    )
    .expect("construct browser tool");

    let rendered = tool
        .call_with(
            &json!({
                "action": "render_pdf",
                "source_path": source,
                "output_filename": "designed-document.pdf",
            })
            .to_string(),
            aidaemon_tools::testing::call_facts("pdf-smoke"),
        )
        .await
        .expect("render action");
    assert!(
        rendered.starts_with("PDF rendered with Chromium"),
        "render failed: {rendered}"
    );
    let output_path = rendered
        .split_once("saved to: ")
        .and_then(|(_, rest)| rest.lines().next())
        .map(std::path::PathBuf::from)
        .expect("render response should expose output path");
    let bytes = std::fs::read(&output_path).expect("read rendered PDF");
    assert!(bytes.starts_with(b"%PDF-"));
    assert!(bytes.len() > 1_000, "real PDF should be nontrivial");

    if let Ok(qa_dir) = std::env::var("AIDAEMON_DEPLOY_QA_DIR") {
        let qa_dir = std::path::PathBuf::from(qa_dir);
        std::fs::create_dir_all(&qa_dir).expect("create persistent PDF QA directory");
        let qa_pdf = qa_dir.join("deployed-render-regression.pdf");
        let qa_html = qa_dir.join("deployed-render-regression.html");
        std::fs::copy(&output_path, &qa_pdf).expect("preserve rendered PDF for visual QA");
        std::fs::copy(&source, &qa_html).expect("preserve source HTML for visual QA");
        println!("QA_PDF={}", qa_pdf.display());
    }

    let _ = tool.call(&json!({ "action": "close" }).to_string()).await;
}

/// Live surfaces on a real headless Chrome: the page streams frames, the
/// owner's tap focuses a field, their text and Enter reach it, and nothing
/// typed is readable from the page text the agent gets.
#[tokio::test]
#[ignore = "requires local Chrome; run with --ignored"]
async fn live_surface_smoke_real_chrome() {
    use aidaemon_surfaces::{
        InputEvent, KeyAction, LiveMode, PointerAction, PointerButton, StreamParams,
        SurfaceRegistry, SurfacesConfig,
    };
    let profile = TempDir::new().expect("temp profile");
    let fixture = TempDir::new().expect("temp fixture");
    let path = fixture.path().join("signin.html");
    std::fs::write(
        &path,
        r#"<!DOCTYPE html><html><body style="margin:0">
<input id="pw" type="password" style="position:absolute;left:0;top:0;width:100vw;height:50vh;font-size:40px">
<div id="out">waiting</div>
<div id="size"></div>
<input id="user" aria-label="Username" style="position:absolute;left:600px;top:500px;width:100px;height:30px">
<a id="go" href="/next" style="position:absolute;left:900px;top:300px;width:120px;height:40px;display:block;background:#0a0">go</a>
<div style="position:absolute;left:900px;top:360px;width:20px;height:20px;background:#00f;animation:spin 0.5s linear infinite"></div>
<style>@keyframes spin { to { transform: rotate(360deg); } }</style>
<div style="height:2000px"></div>
<script>
document.getElementById('size').textContent = 'width ' + innerWidth;
document.getElementById('pw').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') document.getElementById('out').textContent =
    'submitted ' + document.getElementById('pw').value.length;
});
</script></body></html>"#,
    )
    .expect("write fixture");
    let (media_tx, _media_rx) = mpsc::channel(4);
    let tool = BrowserTool::new(
        BrowserSettings {
            // AIDAEMON_SMOKE_HEADED=1: a visible window, as a desktop daemon runs.
            headless: std::env::var_os("AIDAEMON_SMOKE_HEADED").is_none(),
            user_data_dir: Some(profile.path().to_str().unwrap().to_string()),
            ..BrowserSettings::default()
        },
        media_tx,
        profile.path().join("inbox"),
        aidaemon_tools::testing::active_execution_backend(),
    )
    .expect("construct browser tool");
    let session = "live-smoke";
    // Served over local HTTP (the tool opens no file: URLs).
    let page = std::fs::read(&path).expect("fixture");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        while let Ok((mut stream, _)) = listener.accept().await {
            let page = page.clone();
            tokio::spawn(async move {
                let mut request = [0u8; 4096];
                let _ = stream.read(&mut request).await;
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    page.len()
                );
                let _ = stream.write_all(head.as_bytes()).await;
                let _ = stream.write_all(&page).await;
            });
        }
    });
    let nav = call_approved(
        &tool,
        &json!({"action": "navigate", "url": format!("http://127.0.0.1:{port}/signin")})
            .to_string(),
        session,
    )
    .await;
    assert!(nav.starts_with("Navigated to"), "navigate failed: {nav}");

    let registry = SurfaceRegistry::new(SurfacesConfig::default());
    let surfaces = tool.surface_backend();
    surfaces.set_notifier(registry.notifier());
    registry.add_backend(surfaces);
    let surface = registry
        .find_for_agent(session, None)
        .await
        .expect("the tab is a surface");
    let mut live = registry
        .open_live(
            &surface.id,
            "smoke-phone",
            LiveMode::Control,
            StreamParams::default(),
        )
        .await
        .expect("open live");
    let frame = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Some(frame) = live.frames.borrow_and_update().clone() {
                return frame;
            }
            live.frames.changed().await.expect("stream open");
        }
    })
    .await
    .expect("a frame within 10 s");
    assert_eq!(&frame.data[..2], &[0xff, 0xd8], "a JPEG");
    assert!(frame.w > 0 && frame.h > 0);

    // A small field at a known place, tapped where the picture shows it:
    // the page (with a scroll bar) is the picture, pixel for pixel.
    let (width, height) = (f64::from(frame.w), f64::from(frame.h));
    for action in [PointerAction::Down, PointerAction::Up] {
        registry
            .input(
                &live.live_id,
                &InputEvent::Pointer {
                    action,
                    x: 650.0 / width,
                    y: 515.0 / height,
                    button: PointerButton::Left,
                },
            )
            .await
            .expect("tap");
    }
    let small = registry
        .focused(&surface.id)
        .await
        .expect("focus")
        .expect("the small field has the keyboard");
    assert_eq!(small.selector.as_deref(), Some("#user"), "{small:?}");
    assert_eq!(small.typing, Some(aidaemon_surfaces::Typing::Text));

    for action in [PointerAction::Down, PointerAction::Up] {
        registry
            .input(
                &live.live_id,
                &InputEvent::Pointer {
                    action,
                    x: 0.5,
                    y: 0.2,
                    button: PointerButton::Left,
                },
            )
            .await
            .expect("tap");
    }
    let focused = registry
        .focused(&surface.id)
        .await
        .expect("focus")
        .expect("the tapped field has the keyboard");
    assert_eq!(focused.what, "a password field");
    assert_eq!(focused.typing, Some(aidaemon_surfaces::Typing::Secret));
    let [_, y, w, h] = focused.rect.expect("the field's place on the frame");
    assert!(w > 0.5 && h > 0.2 && y < 0.1, "{:?}", focused.rect);
    registry
        .input(
            &live.live_id,
            &InputEvent::Text {
                text: "synthetic-pw".into(),
            },
        )
        .await
        .expect("type");
    for action in [KeyAction::Down, KeyAction::Up] {
        registry
            .input(
                &live.live_id,
                &InputEvent::Key {
                    action,
                    code: "Enter".into(),
                    key: "Enter".into(),
                    mods: vec![],
                },
            )
            .await
            .expect("enter");
    }
    let pointed = registry
        .describe_point(&surface.id, 0.5, 0.2)
        .await
        .expect("describe the point");
    assert_eq!(pointed.what, "a password field");
    assert_eq!(pointed.selector.as_deref(), Some("#pw"));
    assert!(pointed.text.is_none(), "a field's value is never described");
    // The picture keeps up: a change after typing arrives as a new frame.
    let before = live
        .frames
        .borrow_and_update()
        .as_ref()
        .map(|f| f.seq)
        .unwrap_or(0);
    registry
        .input(&live.live_id, &InputEvent::Text { text: "x".into() })
        .await
        .expect("type more");
    let after = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            live.frames.changed().await.expect("stream open");
            let seq = live
                .frames
                .borrow_and_update()
                .as_ref()
                .map(|f| f.seq)
                .unwrap_or(0);
            if seq > before {
                return seq;
            }
        }
    })
    .await;
    assert!(
        after.is_ok(),
        "no new frame after typing: the picture stalled at {before}"
    );
    let observed = registry.observe(&surface.id).await.expect("observe");
    assert!(observed.password_field_present);
    registry.close_live(&live.live_id);
    registry
        .release_control(&surface.id, "smoke-phone")
        .unwrap();

    let text = tool
        .call_with(
            &json!({"action": "get_text", "selector": "body"}).to_string(),
            aidaemon_tools::testing::call_facts(session),
        )
        .await
        .expect("get_text");
    assert!(
        text.contains("submitted 12"),
        "the typed text and Enter reached the page: {text}"
    );
    // The page fills the window the live view shows, with no empty strip.
    assert!(
        text.contains(&format!(
            "width {}",
            BrowserSettings::default().screenshot_width
        )),
        "the page is as wide as the window: {text}"
    );
    assert!(
        !text.contains("synthetic-pw"),
        "the page text never carries the password"
    );
    // A click that loads another page: the picture goes on (the page
    // animates, so a live picture keeps changing).
    let mut live = registry
        .open_live(
            &surface.id,
            "smoke-phone",
            LiveMode::Control,
            StreamParams::default(),
        )
        .await
        .expect("open live again");
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let first = live
        .frames
        .borrow_and_update()
        .as_ref()
        .map(|f| f.seq)
        .unwrap_or(0);
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let second = live
        .frames
        .borrow_and_update()
        .as_ref()
        .map(|f| f.seq)
        .unwrap_or(0);
    assert!(
        second > first,
        "a view opened again keeps its picture (frame {first} then {second})"
    );
    for action in [PointerAction::Down, PointerAction::Up] {
        registry
            .input(
                &live.live_id,
                &InputEvent::Pointer {
                    action,
                    x: 960.0 / width,
                    y: 320.0 / height,
                    button: PointerButton::Left,
                },
            )
            .await
            .expect("tap the link");
    }
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let before = live
        .frames
        .borrow_and_update()
        .as_ref()
        .map(|f| f.seq)
        .unwrap_or(0);
    tokio::time::sleep(Duration::from_millis(2000)).await;
    let after = live
        .frames
        .borrow_and_update()
        .as_ref()
        .map(|f| f.seq)
        .unwrap_or(0);
    assert!(
        after > before,
        "the picture stopped after the page changed (frame {before} then {after})"
    );
    let page = live.frames.borrow().as_ref().map_or(0, |f| f.page);
    assert!(page > 0, "frames of the new page say so");
    registry.close_live(&live.live_id);
    let _ = tool
        .call_with(
            &json!({"action": "close"}).to_string(),
            aidaemon_tools::testing::call_facts(session),
        )
        .await;
}

/// A phone that takes control gets the page laid out for its screen (the
/// site's mobile layout, a picture as tall as the phone's room), taps land
/// where it shows them, and the agent finds the page at its own size again.
#[tokio::test]
#[ignore = "requires local Chrome; run with --ignored"]
async fn live_surface_fits_the_controlling_phone() {
    use aidaemon_surfaces::{
        InputEvent, LiveMode, PointerAction, PointerButton, Size, StreamParams, SurfaceRegistry,
        SurfacesConfig,
    };
    let profile = TempDir::new().expect("temp profile");
    let (media_tx, _media_rx) = mpsc::channel(4);
    let tool = BrowserTool::new(
        BrowserSettings {
            headless: std::env::var_os("AIDAEMON_SMOKE_HEADED").is_none(),
            user_data_dir: Some(profile.path().to_str().unwrap().to_string()),
            ..BrowserSettings::default()
        },
        media_tx,
        profile.path().join("inbox"),
        aidaemon_tools::testing::active_execution_backend(),
    )
    .expect("construct browser tool");
    let page: &'static [u8] = br#"<!DOCTYPE html><html><head>
<meta name="viewport" content="width=device-width,initial-scale=1"></head>
<body style="margin:0">
<button id="go" style="position:fixed;left:0;top:0;width:100vw;height:20vh">Go</button>
<div id="out" style="margin-top:25vh">waiting</div>
<script>
document.getElementById('go').addEventListener('click', () => {
  document.getElementById('out').textContent = 'tapped at ' + window.innerWidth;
});
</script></body></html>"#;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        while let Ok((mut stream, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut request = [0u8; 4096];
                let _ = stream.read(&mut request).await;
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    page.len()
                );
                let _ = stream.write_all(head.as_bytes()).await;
                let _ = stream.write_all(page).await;
            });
        }
    });
    let session = "live-fit";
    let call = |args: serde_json::Value| {
        let tool = &tool;
        async move { call_approved(tool, &args.to_string(), session).await }
    };
    let nav = call(json!({"action": "navigate", "url": format!("http://127.0.0.1:{port}/")})).await;
    assert!(nav.starts_with("Navigated to"), "navigate failed: {nav}");

    let registry = SurfaceRegistry::new(SurfacesConfig::default());
    let surfaces = tool.surface_backend();
    surfaces.set_notifier(registry.notifier());
    registry.add_backend(surfaces);
    let surface = registry
        .find_for_agent(session, None)
        .await
        .expect("the tab is a surface");
    let mut live = registry
        .open_live(
            &surface.id,
            "fit-phone",
            LiveMode::Control,
            StreamParams {
                fit: Some(Size { w: 390, h: 560 }),
                ..StreamParams::default()
            },
        )
        .await
        .expect("open live");
    let frame = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Some(frame) = live.frames.borrow_and_update().clone()
                && frame.w == 390
            {
                return frame;
            }
            live.frames.changed().await.expect("stream open");
        }
    })
    .await
    .expect("a phone-sized frame within 10 s");
    assert_eq!(frame.h, 560, "the picture is as tall as the phone's room");
    if let Some(out) = std::env::var_os("AIDAEMON_SMOKE_FRAME") {
        std::fs::write(out, &frame.data[..]).expect("save frame");
    }
    for action in [PointerAction::Down, PointerAction::Up] {
        registry
            .input(
                &live.live_id,
                &InputEvent::Pointer {
                    action,
                    x: 0.5,
                    y: 0.1,
                    button: PointerButton::Left,
                },
            )
            .await
            .expect("tap");
    }
    registry.close_live(&live.live_id);
    registry.release_control(&surface.id, "fit-phone").unwrap();

    let text = call(json!({"action": "get_text", "selector": "body"})).await;
    assert!(
        text.contains("tapped at 390"),
        "the tap landed on the phone layout: {text}"
    );
    let width = call(json!({"action": "execute_js", "script": "String(window.innerWidth)"})).await;
    assert!(
        width.contains(&BrowserSettings::default().screenshot_width.to_string()),
        "the agent finds the page at its own size: {width}"
    );
}

/// A real sign-in page on the internet (a form posted, a redirect, a new
/// page): the owner's picture follows the page to where the form leads.
#[tokio::test]
#[ignore = "requires local Chrome and the internet; run with --ignored"]
async fn live_surface_follows_a_real_sign_in() {
    use aidaemon_surfaces::{
        InputEvent, LiveMode, PointerAction, PointerButton, StreamParams, SurfaceRegistry,
        SurfacesConfig,
    };
    let profile = TempDir::new().expect("temp profile");
    let (media_tx, _media_rx) = mpsc::channel(4);
    let tool = BrowserTool::new(
        BrowserSettings {
            headless: std::env::var_os("AIDAEMON_SMOKE_HEADED").is_none(),
            user_data_dir: Some(profile.path().to_str().unwrap().to_string()),
            ..BrowserSettings::default()
        },
        media_tx,
        profile.path().join("inbox"),
        aidaemon_tools::testing::active_execution_backend(),
    )
    .expect("construct browser tool");
    let session = "live-real";
    let call = |args: serde_json::Value| {
        let tool = &tool;
        async move { call_approved(tool, &args.to_string(), session).await }
    };
    let nav =
        call(json!({"action": "navigate", "url": "https://the-internet.herokuapp.com/login"}))
            .await;
    assert!(nav.starts_with("Navigated to"), "navigate failed: {nav}");
    call(json!({"action": "fill", "selector": "#username", "value": "tomsmith"})).await;
    call(json!({"action": "fill", "selector": "#password", "value": "SuperSecretPassword!"})).await;
    let place = call(json!({"action": "execute_js", "script":
        "(() => { const r = document.querySelector('#login button').getBoundingClientRect(); return JSON.stringify([(r.left + r.width / 2) / innerWidth, (r.top + r.height / 2) / innerHeight]); })()"
    }))
    .await;
    let start = place.find('[').expect("the button's place");
    let end = place[start..].find(']').expect("the button's place") + start;
    let [x, y]: [f64; 2] = serde_json::from_str(&place[start..=end]).expect("two numbers");

    let registry = SurfaceRegistry::new(SurfacesConfig::default());
    let surfaces = tool.surface_backend();
    surfaces.set_notifier(registry.notifier());
    registry.add_backend(surfaces);
    let surface = registry
        .find_for_agent(session, None)
        .await
        .expect("the tab is a surface");
    let mut live = registry
        .open_live(
            &surface.id,
            "real-phone",
            LiveMode::Control,
            StreamParams::default(),
        )
        .await
        .expect("open live");
    tokio::time::sleep(Duration::from_millis(1500)).await;
    for action in [PointerAction::Down, PointerAction::Up] {
        registry
            .input(
                &live.live_id,
                &InputEvent::Pointer {
                    action,
                    x,
                    y,
                    button: PointerButton::Left,
                },
            )
            .await
            .expect("tap Login");
    }
    // The sign-in leads on to the secure area, whose banner is green: the
    // owner's picture shows it (a stalled one stays on the sign-in page).
    tokio::time::sleep(Duration::from_millis(4000)).await;
    let latest = live.frames.borrow_and_update().clone().expect("a frame");
    if let Some(path) = std::env::var_os("AIDAEMON_SMOKE_FRAME") {
        let _ = std::fs::write(path, &latest.data);
    }
    let picture = image::load_from_memory(&latest.data)
        .expect("a JPEG")
        .to_rgb8();
    // A spot in the banner: dark green there, light on the sign-in page.
    let spot = picture.get_pixel(picture.width() / 2, picture.height() * 105 / 577);
    let banner = spot[0] < 60 && spot[1] > spot[0] + 15 && spot[1] < 110;
    registry
        .release_control(&surface.id, "real-phone")
        .expect("give control back");
    let observed = registry.observe(&surface.id).await.expect("observe");
    registry.close_live(&live.live_id);
    assert!(observed.title.contains("Internet"), "{observed:?}");
    let text = call(json!({"action": "get_text", "selector": "body"})).await;
    assert!(text.contains("secure area"), "the tap signed in: {text}");
    assert!(
        banner,
        "the picture stopped at the sign-in: no secure-area banner (frame {}, colour {spot:?})",
        latest.seq
    );
}

/// Taps down the middle of the picture, below a page header's links, until
/// one focuses `#username`: what each focused.
async fn tap_down_the_middle(
    registry: &aidaemon_surfaces::SurfaceRegistry,
    live_id: &str,
    surface: &aidaemon_surfaces::SurfaceId,
) -> Vec<(u32, String)> {
    use aidaemon_surfaces::{InputEvent, PointerAction, PointerButton};
    let mut hits = Vec::new();
    for step in 40..98 {
        let y = f64::from(step) / 100.0;
        for action in [PointerAction::Down, PointerAction::Up] {
            registry
                .input(
                    live_id,
                    &InputEvent::Pointer {
                        action,
                        x: 0.5,
                        y,
                        button: PointerButton::Left,
                    },
                )
                .await
                .expect("tap");
        }
        let focused = registry.focused(surface).await.ok().flatten();
        if let Some(selector) = focused.and_then(|f| f.selector) {
            let found = selector == "#username";
            hits.push((step, selector));
            if found {
                break;
            }
        }
    }
    hits
}

/// A phone takes control of a real sign-in page, twice, and turns to
/// landscape the second time: the page is laid
/// out for the phone's room and its picture comes at that size (Chrome's
/// screencast stalled on the resize about half the time, so the phone kept
/// a stale picture and its taps focused nothing), and a tap where the
/// picture shows the field gives that field the keyboard.
#[tokio::test]
#[ignore = "requires local Chrome and the internet; run with --ignored"]
async fn live_surface_phone_tap_focuses_a_real_field() {
    use aidaemon_surfaces::{LiveMode, Size, StreamParams, SurfaceRegistry, SurfacesConfig};
    let profile = TempDir::new().expect("temp profile");
    let (media_tx, _media_rx) = mpsc::channel(4);
    let tool = BrowserTool::new(
        BrowserSettings {
            headless: std::env::var_os("AIDAEMON_SMOKE_HEADED").is_none(),
            user_data_dir: Some(profile.path().to_str().unwrap().to_string()),
            ..BrowserSettings::default()
        },
        media_tx,
        profile.path().join("inbox"),
        aidaemon_tools::testing::active_execution_backend(),
    )
    .expect("construct browser tool");
    let session = "live-phone-field";
    let call = |args: serde_json::Value| {
        let tool = &tool;
        async move { call_approved(tool, &args.to_string(), session).await }
    };
    let nav =
        call(json!({"action": "navigate", "url": "https://the-internet.herokuapp.com/login"}))
            .await;
    assert!(nav.starts_with("Navigated to"), "navigate failed: {nav}");

    let registry = SurfaceRegistry::new(SurfacesConfig::default());
    let surfaces = tool.surface_backend();
    surfaces.set_notifier(registry.notifier());
    registry.add_backend(surfaces);
    let surface = registry
        .find_for_agent(session, None)
        .await
        .expect("the tab is a surface");
    let room = Size { w: 391, h: 549 };
    for round in 0..2 {
        let mut live = registry
            .open_live(
                &surface.id,
                "field-phone",
                LiveMode::Control,
                StreamParams {
                    fit: Some(room),
                    ..StreamParams::default()
                },
            )
            .await
            .expect("open live");
        let mut sizes = vec![room];
        if round == 1 {
            // The phone turns to landscape while in control.
            sizes.push(Size { w: 549, h: 391 });
        }
        for size in sizes {
            if size != room {
                registry.refit(&live.live_id, size).await.expect("refit");
            }
            let frame = tokio::time::timeout(Duration::from_secs(10), async {
                loop {
                    if let Some(frame) = live.frames.borrow_and_update().clone()
                        && frame.w == size.w
                    {
                        return frame;
                    }
                    live.frames.changed().await.expect("stream open");
                }
            })
            .await
            .expect("a frame at the phone's size within 10 s");
            assert_eq!(frame.h, size.h, "the picture is as tall as the room");
            if let Some(out) = std::env::var_os("AIDAEMON_SMOKE_FRAME") {
                std::fs::write(
                    format!("{}-{round}-{}", out.to_string_lossy(), size.w),
                    &frame.data[..],
                )
                .expect("save frame");
            }
            let hits = tap_down_the_middle(&registry, &live.live_id, &surface.id).await;
            assert!(
                hits.iter().any(|(_, s)| s == "#username"),
                "round {round} at {}x{}: no tap focused the field: {hits:?}",
                size.w,
                size.h
            );
        }
        registry.close_live(&live.live_id);
        registry
            .release_control(&surface.id, "field-phone")
            .expect("give control back");
    }
}

/// A phone held sideways signs in on a real page: the next page (a form
/// sent) is laid out and pictured at the phone's room too, not drawn in a
/// corner of a picture the size of the browser's window.
#[tokio::test]
#[ignore = "needs Chrome and the network"]
async fn live_surface_phone_keeps_its_room_across_a_sign_in() {
    use aidaemon_surfaces::{
        InputEvent, KeyAction, LiveMode, PointerAction, PointerButton, Size, StreamParams,
        SurfaceRegistry, SurfacesConfig,
    };
    let profile = TempDir::new().expect("temp profile");
    let (media_tx, _media_rx) = mpsc::channel(4);
    let tool = BrowserTool::new(
        BrowserSettings {
            headless: std::env::var_os("AIDAEMON_SMOKE_HEADED").is_none(),
            user_data_dir: Some(profile.path().to_str().unwrap().to_string()),
            ..BrowserSettings::default()
        },
        media_tx,
        profile.path().join("inbox"),
        aidaemon_tools::testing::active_execution_backend(),
    )
    .expect("construct browser tool");
    let session = "live-phone-sign-in";
    let nav = call_approved(
        &tool,
        &json!({"action": "navigate", "url": "https://the-internet.herokuapp.com/login"})
            .to_string(),
        session,
    )
    .await;
    assert!(nav.starts_with("Navigated to"), "navigate failed: {nav}");

    let registry = SurfaceRegistry::new(SurfacesConfig::default());
    let surfaces = tool.surface_backend();
    surfaces.set_notifier(registry.notifier());
    registry.add_backend(surfaces);
    let surface = registry
        .find_for_agent(session, None)
        .await
        .expect("the tab is a surface");
    let room = Size { w: 528, h: 306 };
    let mut live = registry
        .open_live(
            &surface.id,
            "sign-in-phone",
            LiveMode::Control,
            StreamParams {
                fit: Some(room),
                ..StreamParams::default()
            },
        )
        .await
        .expect("open live");
    let first_page = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Some(frame) = live.frames.borrow_and_update().clone()
                && frame.w == room.w
            {
                return frame.page;
            }
            live.frames.changed().await.expect("stream open");
        }
    })
    .await
    .expect("a frame at the phone's size");
    let hits = tap_down_the_middle(&registry, &live.live_id, &surface.id).await;
    assert!(hits.iter().any(|(_, s)| s == "#username"), "{hits:?}");
    let send = |event: InputEvent| {
        let (registry, live_id) = (&registry, live.live_id.clone());
        async move { registry.input(&live_id, &event).await.expect("input") }
    };
    let key = |name: &str| InputEvent::Key {
        action: KeyAction::Down,
        code: name.into(),
        key: name.into(),
        mods: Vec::new(),
    };
    let key_up = |name: &str| InputEvent::Key {
        action: KeyAction::Up,
        code: name.into(),
        key: name.into(),
        mods: Vec::new(),
    };
    send(InputEvent::Text {
        text: "tomsmith".into(),
    })
    .await;
    send(key("Tab")).await;
    send(key_up("Tab")).await;
    send(InputEvent::Text {
        text: "SuperSecretPassword!".into(),
    })
    .await;
    send(key("Enter")).await;
    send(key_up("Enter")).await;

    // The signed-in page: its pictures stay the phone's size, and keep
    // coming at it.
    let mut seen = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(8), async {
        loop {
            live.frames.changed().await.expect("stream open");
            if let Some(frame) = live.frames.borrow_and_update().clone()
                && frame.page != first_page
            {
                if let Some(out) = std::env::var_os("AIDAEMON_SMOKE_FRAME") {
                    let _ = std::fs::write(
                        format!("{}-signed-in-{}", out.to_string_lossy(), seen.len()),
                        &frame.data[..],
                    );
                }
                seen.push((frame.w, frame.h));
            }
        }
    })
    .await;
    assert!(!seen.is_empty(), "no picture of the signed-in page");
    assert!(
        seen.iter().all(|&size| size == (room.w, room.h)),
        "the signed-in page's pictures: {seen:?}"
    );
    // Held upright again, a tap on Logout signs out: the tap lands where
    // the picture shows it and the next page's pictures keep coming.
    let upright = Size { w: 391, h: 549 };
    registry.refit(&live.live_id, upright).await.expect("refit");
    let upright_frame = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Some(frame) = live.frames.borrow_and_update().clone()
                && frame.w == upright.w
            {
                return frame;
            }
            live.frames.changed().await.expect("stream open");
        }
    })
    .await
    .expect("an upright picture of the signed-in page");
    if let Some(out) = std::env::var_os("AIDAEMON_SMOKE_FRAME") {
        let _ = std::fs::write(
            format!("{}-upright", out.to_string_lossy()),
            &upright_frame.data[..],
        );
    }
    let signed_in = Some(upright_frame.page);
    let mut left = false;
    'sweep: for step in 30..98 {
        let y = f64::from(step) / 100.0;
        for action in [PointerAction::Down, PointerAction::Up] {
            send(InputEvent::Pointer {
                action,
                x: 0.18,
                y,
                button: PointerButton::Left,
            })
            .await;
        }
        let deadline = tokio::time::Instant::now() + Duration::from_millis(600);
        while let Ok(Ok(())) = tokio::time::timeout_at(deadline, live.frames.changed()).await {
            if let Some(frame) = live.frames.borrow_and_update().clone()
                && Some(frame.page) != signed_in
                && frame.w == upright.w
                && frame.h == upright.h
            {
                left = true;
                break 'sweep;
            }
        }
    }
    assert!(
        left,
        "no tap on the signed-in page signed out at the phone's size"
    );
    registry.close_live(&live.live_id);
}
