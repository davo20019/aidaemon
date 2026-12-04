//! Literal details keep every byte through bounded expansion.
use nsh_core::prelude::*;
use nsh_engine::{EngineConfig, Root};
use nsh_testing::Headless;

fn detail() -> String {
    format!(
        "```json\n{}\n```\nTAIL",
        "{\"literal\": \"**not markdown**\"}\n".repeat(100)
    )
}

#[component]
fn LiteralDetails() -> impl IntoElement {
    view()
        .w_full()
        .child(nsh_app_aidaemon::ui::literal_detail(detail()))
}

#[test]
fn fences_are_literal_and_both_expansion_states_are_bounded() -> Result<(), String> {
    let mut app = Headless::start(EngineConfig::new(Root::of::<LiteralDetails>())).unwrap();
    app.wait_for("Show more")?;
    let height = |app: &Headless| {
        app.screen()
            .layout_nodes()
            .iter()
            .find(|node| node.test_id.as_deref() == Some("literal-detail-viewport"))
            .unwrap()
            .bounds
            .size
            .height
            .0
    };
    let collapsed = height(&app);
    assert!(collapsed > 0.0 && collapsed <= 120.0, "{collapsed}");
    assert!(app.screen().texts().iter().any(|text| text == &detail()));
    app.press("Show more")?;
    app.wait_for("Show less")?;
    let expanded = height(&app);
    assert!(expanded > collapsed && expanded <= 320.0, "{expanded}");
    assert!(app.screen().texts().iter().any(|text| text == &detail()));
    app.press("Show less")?;
    app.wait_for("Show more")?;
    assert_eq!(height(&app), collapsed);
    assert!(app.screen().texts().iter().any(|text| text == &detail()));
    Ok(())
}
