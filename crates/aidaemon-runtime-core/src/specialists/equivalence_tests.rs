//! Per-kind contracts of the registry-rendered executor prompts.

#![cfg(test)]

use super::SpecialistRegistry;
use super::compose::ExecutorFacts;
use aidaemon_agents::specialist::SpecialistKind;

/// Per-kind goldens for the executor-flavored specialists (Code, Research,
/// Review, etc.). Verifies two contracts:
///
/// 1. Each kind's rendered prompt opens with its role-specific tagline
///    (the part that differentiates a Code specialist from a Research
///    specialist at the prompt level).
/// 2. The shared `{{executor_base}}` partial is spliced in — the Rules
///    section and the mission/task headings must appear after the tagline,
///    so every executor-flavored specialist inherits the same discipline
///    frame.
///
/// These goldens are the spec.
#[test]
fn executor_flavored_kinds_open_with_their_tagline_and_include_shared_base() {
    let registry = SpecialistRegistry::load(None);

    // Each entry: (kind, expected tagline prefix). `Executor` and `Generic`
    // have no role-specific tagline — their body is the shared base, so the
    // rendered prompt opens with "You are an Executor." directly.
    let cases: &[(SpecialistKind, &str)] = &[
        (SpecialistKind::Code, "You are a Code specialist."),
        (SpecialistKind::Research, "You are a Research specialist."),
        (SpecialistKind::Review, "You are a Review specialist."),
        (
            SpecialistKind::CommsDraft,
            "You are a Comms Draft specialist.",
        ),
        (
            SpecialistKind::BrowserVerifier,
            "You are a Browser Verifier specialist.",
        ),
        (
            SpecialistKind::ArtifactWriter,
            "You are an Artifact Writer specialist.",
        ),
        (
            SpecialistKind::Executor,
            "You are an Executor. Complete this single task",
        ),
        (
            SpecialistKind::Generic,
            "You are an Executor. Complete this single task",
        ),
    ];

    for (kind, tagline_prefix) in cases {
        let prompt = super::compose::compose_executor_prompt_from_registry(
            &registry,
            *kind,
            "list the largest files",
            "audit disk usage",
            2,
            4,
            false, // has_cli_agent
            None,  // task_id
            None,  // project_scope
            ExecutorFacts::default(),
        );
        assert!(
            prompt.starts_with(tagline_prefix),
            "{:?} prompt does not open with expected tagline.\nexpected prefix: {:?}\nactual head: {:?}",
            kind,
            tagline_prefix,
            prompt.chars().take(120).collect::<String>(),
        );
        // Shared base spliced in: discipline rules + headings must be present.
        for marker in [
            "## Original User Request",
            "audit disk usage", // mission substituted
            "## Your Specific Task",
            "list the largest files", // task substituted
            "Rules:",
            "- Do NOT spawn sub-agents.",
        ] {
            assert!(
                prompt.contains(marker),
                "{:?} prompt is missing expected base marker {:?}\n---\n{}\n---",
                kind,
                marker,
                prompt,
            );
        }
        // No unresolved placeholders for the variables the registry supports.
        for placeholder in [
            "{{executor_base}}",
            "{{mission}}",
            "{{task}}",
            "{{depth}}",
            "{{max_depth}}",
        ] {
            assert!(
                !prompt.contains(placeholder),
                "{:?} left {} unresolved",
                kind,
                placeholder
            );
        }
    }
}

/// A specialist the caller made a coordinator is told it may delegate: its
/// prompt follows the spawn decision, not a rule in the shared template.
#[test]
fn a_specialist_that_can_spawn_is_not_told_it_cannot() {
    let registry = SpecialistRegistry::load(None);
    for (can_spawn, says) in [
        (true, super::render::delegation_rule(true)),
        (false, "- Do NOT spawn sub-agents."),
    ] {
        let prompt = super::compose::compose_executor_prompt_from_registry(
            &registry,
            SpecialistKind::Research,
            "t",
            "m",
            1,
            3,
            false,
            None,
            None,
            ExecutorFacts {
                can_spawn,
                ..ExecutorFacts::default()
            },
        );
        assert!(prompt.contains(says), "{prompt}");
        assert_eq!(prompt.contains("Do NOT spawn"), !can_spawn, "{prompt}");
        assert!(!prompt.contains("{{delegation_rule}}"));
    }
}
