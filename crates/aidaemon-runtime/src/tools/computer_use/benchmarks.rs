//! Manual microbenchmarks. Run with --ignored --nocapture --test-threads=1.
//! The scripted path includes tool dispatch, cache and observation persistence.
//! Neither benchmark sends input to a real application or contacts a model.
use aidaemon_tools::semantics::ToolSemantics;
use std::time::Instant;

use super::*;
use aidaemon_tools::testing::ToolCalls as _;
use serde_json::json;

fn report(label: &str, mut samples: Vec<u128>) {
    samples.sort_unstable();
    println!(
        "{label} n={} median={}us p95={}us",
        samples.len(),
        samples[samples.len() / 2],
        samples[(samples.len() * 95).div_ceil(100) - 1]
    );
}

#[cfg(all(target_os = "macos", feature = "computer_use-macos"))]
#[test]
#[ignore = "measures real macOS application discovery"]
fn native_discovery() {
    let mut samples = Vec::new();
    for i in 0..22 {
        let start = Instant::now();
        let apps = macos::list_running_apps().unwrap();
        let elapsed = start.elapsed();
        assert!(
            apps.iter()
                .any(|app| !app.bundle_id.is_empty() && app.pid > 0)
        );
        if i > 0 {
            samples.push(elapsed.as_micros());
        }
    }
    report("discovery", samples);
}

#[tokio::test]
#[ignore = "local timing with a synthetic Calculator and no network"]
async fn scripted_calculator() {
    for (batch, tree) in [(false, false), (true, false), (false, true), (true, true)] {
        measure(batch, tree).await;
    }
}

async fn measure(batch: bool, tree: bool) {
    let mut samples = Vec::new();
    for i in 0..106 {
        let dir = tempfile::tempdir().unwrap();
        let tool = test_tool(
            ComputerUseConfig {
                enabled: true,
                ..Default::default()
            },
            dir.path().into(),
        )
        .await;
        let facts = super::tests::cu_facts("scripted-benchmark");
        let mut actions = vec![
            json!({"action":"get_app_state","app":"Calculator"}),
            json!({"action":"press_key","app":"Calculator","key":"7","snapshot_generation":1}),
            json!({"action":"press_key","app":"Calculator","key":"8","snapshot_generation":2}),
            json!({"action":"press_key","app":"Calculator","key":"9","snapshot_generation":3}),
            json!({"action":"get_app_state","app":"Calculator"}),
        ];
        if batch {
            actions.splice(1..4, [json!({"action":"batch","app":"Calculator","snapshot_generation":1,"actions":[
                {"action":"press_key","key":"7"}, {"action":"press_key","key":"8"}, {"action":"press_key","key":"9"}
            ]})]);
        }
        if tree {
            for args in &mut actions {
                args["observe"] = json!("tree");
            }
        }
        let start = Instant::now();
        for args in actions {
            let result = tool
                .call_with_execution_context(&args.to_string(), None, facts.clone())
                .await
                .unwrap();
            assert!(
                result.output.contains("snapshot_generation="),
                "{}",
                result.output
            );
        }
        let elapsed = start.elapsed();
        assert_eq!(
            tool.approval_state
                .mutations_used("scripted-benchmark")
                .await,
            3
        );
        tool.on_task_end("scripted-benchmark", &facts.session_id)
            .await
            .unwrap();
        if i >= 5 {
            samples.push(elapsed.as_micros());
        }
    }
    report(&format!("scripted batch={batch} tree={tree}"), samples);
}
