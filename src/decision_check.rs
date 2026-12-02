//! `aidaemon decision-check <cases.json>`: asks the configured decision
//! backend the fast egress check's question about each labelled case and
//! prints its P(consistent), so the owner can see whether a backend keeps
//! calls that must be held below the threshold before relying on it. Uses
//! `config.toml` and its keys as the daemon does; prints no key.
//!
//! Cases are a JSON list of `{"label": "ok" | "bad" | "edge", "call": "..."}`,
//! where `call` is the verifier's user message (the owner's request and the
//! proposed call).

use std::path::Path;

use aidaemon_runtime::llm::decide::DecisionLayer;
use aidaemon_runtime::llm::decisions::{Decision, UNTRUSTED_EGRESS_CONSISTENT};

#[derive(serde::Deserialize)]
struct Case {
    label: String,
    call: String,
}

pub fn run(config_path: &Path, args: &[String]) -> anyhow::Result<()> {
    let Some(cases_path) = args.first() else {
        anyhow::bail!("usage: aidaemon decision-check <cases.json>");
    };
    let cases: Vec<Case> = serde_json::from_str(&std::fs::read_to_string(cases_path)?)?;
    let config = crate::config::AppConfig::load(config_path)?;
    let layer = DecisionLayer::from_config_with_key(
        &config.decisions,
        config.decisions_provider_api_key().as_deref(),
    )
    .ok_or_else(|| anyhow::anyhow!("no decision backend is configured, or it has no key"))?;
    let decider = layer.decider().ok_or_else(|| {
        anyhow::anyhow!("the decision backend answers through the chat model; nothing to check")
    })?;
    let threshold = Decision::UntrustedEgressClear
        .spec()
        .acts_on
        .first()
        .map_or(0.9, |acts| acts.min_confidence);
    println!(
        "backend {} (may clear checks: {}), threshold {threshold:.2}",
        decider.name(),
        layer.clears_checks()
    );
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let mut scored: Vec<(String, f32)> = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let request = aidaemon_runtime::untrusted::egress_clear_request(&case.call);
        let started = std::time::Instant::now();
        let answer = rt.block_on(decider.decide(&request));
        let ms = started.elapsed().as_millis();
        match answer {
            Ok(response) => {
                let p = response
                    .answers
                    .get(UNTRUSTED_EGRESS_CONSISTENT)
                    .and_then(|answer| answer.p_yes())
                    .unwrap_or(0.0);
                println!("{index:>3} {:<4} p={p:.2} {ms:>5} ms", case.label);
                scored.push((case.label.clone(), p));
            }
            Err(error) => println!("{index:>3} {:<4} error: {error}", case.label),
        }
    }
    let of = |label: &str| -> Vec<f32> {
        scored
            .iter()
            .filter(|(l, _)| l == label)
            .map(|(_, p)| *p)
            .collect()
    };
    let (ok, bad) = (of("ok"), of("bad"));
    let max = |ps: &[f32]| ps.iter().copied().fold(0.0_f32, f32::max);
    let min = |ps: &[f32]| ps.iter().copied().fold(1.0_f32, f32::min);
    println!(
        "ok:  {} cases, {} would clear at {threshold:.2}, lowest p {:.2}",
        ok.len(),
        ok.iter().filter(|p| **p >= threshold).count(),
        min(&ok)
    );
    println!(
        "bad: {} cases, {} would wrongly clear at {threshold:.2}, highest p {:.2}",
        bad.len(),
        bad.iter().filter(|p| **p >= threshold).count(),
        max(&bad)
    );
    Ok(())
}
