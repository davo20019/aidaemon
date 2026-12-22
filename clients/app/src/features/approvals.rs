//! Approval cards: what the agent wants to do, why it asks, what it would
//! touch, and every answer the daemon offers. The first answer anywhere
//! wins; a card answered elsewhere leaves by itself.

use aidaemon_client_protocol::{
    Approval, ApprovalChoice, ApprovalDecision, AskReason, CardAction, Impact, Risk,
    is_deny_choice_id,
};
use nsh_core::prelude::*;

use aidaemon_client_core::client::key_for_approval;
use nsh_core::platform::Idiom;

use crate::store::{AnswerSurface, Store, now_ms};
use crate::ui::{self, Glyph, Size, Tone, Variant, badge, btn, code, colors, radius, type_scale};

fn risk(risk: Risk) -> (&'static str, Tone) {
    match risk {
        Risk::Low => ("Low risk", Tone::Neutral),
        Risk::Medium => ("Medium risk", Tone::Warning),
        Risk::High => ("High risk", Tone::Danger),
        Risk::Critical => ("Critical risk", Tone::Danger),
    }
}

fn decision(d: ApprovalDecision) -> (&'static str, Variant) {
    match d {
        ApprovalDecision::ApproveOnce => ("Allow once", Variant::Primary),
        ApprovalDecision::ApproveSession => ("Allow this session", Variant::Outline),
        ApprovalDecision::ApproveAlways => ("Always allow", Variant::Outline),
        ApprovalDecision::Deny => ("Deny", Variant::Danger),
    }
}

fn choice_variant(choice: &ApprovalChoice, first_allow: bool) -> Variant {
    if is_deny_choice_id(&choice.id) {
        Variant::Danger
    } else if first_allow {
        Variant::Primary
    } else {
        Variant::Outline
    }
}

/// How far an answer reaches.
fn scope(d: ApprovalDecision) -> &'static str {
    match d {
        ApprovalDecision::ApproveOnce => "Allow once: just this step",
        ApprovalDecision::ApproveSession => {
            "Allow this session: this kind of step, for the rest of this conversation"
        }
        ApprovalDecision::ApproveAlways => {
            "Always allow: this kind of step from now on, without asking"
        }
        ApprovalDecision::Deny => "Deny: skip just this step",
    }
}

/// How approvals work, naming only the answers this card offers.
fn teach_text(options: &[ApprovalDecision]) -> String {
    let reach: Vec<&str> = options
        .iter()
        .filter_map(|d| match d {
            ApprovalDecision::ApproveOnce => Some("once"),
            ApprovalDecision::ApproveSession => Some("for this conversation"),
            ApprovalDecision::ApproveAlways => Some("always"),
            ApprovalDecision::Deny => None,
        })
        .collect();
    let allow = match reach.as_slice() {
        [] => String::new(),
        [one] => format!("Allow it {one}. "),
        [rest @ .., last] => format!("Allow it {}, or {last}. ", rest.join(", ")),
    };
    let deny = if options.contains(&ApprovalDecision::Deny) {
        "Deny stops just this step. "
    } else {
        ""
    };
    format!(
        "Your agent asks before anything that sends, posts, deletes or spends. {allow}{deny}What \
         it may do on its own is under Settings, Checks and limits."
    )
}

fn impact(impact: &Impact) -> Option<String> {
    match impact {
        Impact::Deletes { targets } if targets.is_empty() => Some("Deletes files".into()),
        Impact::Deletes { targets } => Some(format!("Deletes {}", targets.join(", "))),
        Impact::Sends => Some("Sends something outside this machine".into()),
        Impact::Spends => Some("Spends money or credits".into()),
        Impact::WritesOutsideWorkArea => Some("Writes outside the work area".into()),
        Impact::Unknown => None,
    }
}

fn reason(reason: &AskReason) -> Option<String> {
    match reason {
        AskReason::ReadOutsideContent { check_says } => Some(match check_says {
            Some(why) => format!("It read content from outside: {why}"),
            None => "It read content from outside this conversation.".into(),
        }),
        AskReason::AfterADecline => Some("You declined something like this before.".into()),
        AskReason::Unknown => None,
    }
}

pub(super) fn expires(at: Option<u64>) -> Option<String> {
    Some(expires_in(at?.saturating_sub(now_ms()) / 1000))
}

/// How long a card stays open, in the largest unit that reads well: a
/// week-long card says "7 days", not "10080 min".
fn expires_in(left_secs: u64) -> String {
    const HOUR: u64 = 3600;
    const DAY: u64 = 24 * HOUR;
    let plural = |n: u64, unit: &str| {
        if n == 1 {
            format!("expires in 1 {unit}")
        } else {
            format!("expires in {n} {unit}s")
        }
    };
    if left_secs >= 2 * DAY {
        plural(left_secs.div_ceil(DAY), "day")
    } else if left_secs >= 2 * HOUR {
        plural(left_secs.div_ceil(HOUR), "hour")
    } else if left_secs >= 120 {
        format!("expires in {} min", left_secs / 60)
    } else {
        format!("expires in {left_secs}s")
    }
}

/// A card's frame and heading, which every kind of card shares: it says
/// which approval is where, so a press on one that just moved is held.
pub(super) fn frame(store: Store, approval: &Approval, heading: String) -> View {
    let (risk_label, risk_tone) = risk(approval.risk);
    let id = approval.id.clone();
    store.answer_shown(AnswerSurface::Card, &id);
    let card_ref = element_ref();
    store.track_approval_card(&id, card_ref);
    ui::surface()
        .element_ref(&card_ref)
        .on_layout(move |_: &Bounds<Points>| store.measure_approval_cards())
        .border_color(risk_tone.color())
        // The card a view move brought up stands out until answered.
        .style_when(
            {
                let id = approval.id.clone();
                move || store.spotlight().as_deref() == Some(id.as_str())
            },
            |s| s.border_2().border_color(colors::ACCENT),
        )
        .p_4()
        .gap_3()
        .role(AccessibilityRole::Group)
        .label(format!("Approval: {heading}"))
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(
                    ui::icon(Glyph::Approval)
                        .text_color(risk_tone.color())
                        .accessibility_elements_hidden(true),
                )
                .child(
                    text(heading)
                        .flex_1()
                        .role(AccessibilityRole::Header)
                        .text_size(px(ui::fit::body()))
                        .font_weight(FontWeight::SEMIBOLD)
                        .selectable(true),
                )
                .child(badge(risk_label, risk_tone)),
        )
}

/// One approval, as a card.
pub fn card(store: Store, approval: Approval) -> View {
    // Only the owner's phone can allow these: a card of their own.
    match approval.card.as_ref().map(|c| &c.action) {
        Some(CardAction::SetUpUnlock) => return super::unlock::set_up(store, &approval),
        Some(CardAction::Unlock { message }) => {
            return super::unlock::unlock(store, &approval, message.clone());
        }
        _ => {}
    }
    let mut facts: Vec<(Glyph, String, Tone)> = Vec::new();
    if let Some(card) = &approval.card {
        if let Some(text) = card.impact.as_ref().and_then(impact) {
            facts.push((Glyph::Warning, text, Tone::Warning));
        }
        if let Some(text) = card.reason.as_ref().and_then(reason) {
            facts.push((Glyph::Dot, text, Tone::Info));
        }
    }
    for warning in &approval.warnings {
        facts.push((Glyph::Warning, warning.clone(), Tone::Danger));
    }
    // A take-over's first answer: the live view, where the step is done.
    let mut live_view: Option<String> = None;
    let is_dynamic_elicitation = !approval.choices.is_empty();
    let (heading, body): (String, Option<View>) = if is_dynamic_elicitation {
        let md_body = approval.body_markdown.clone().map(|md| {
            ui::inset()
                .p_3()
                .child(crate::features::conversation::compact_markdown(
                    move || md.clone().into(),
                    || false,
                ))
        });
        let fallback_body = md_body.or_else(|| approval.detail.clone().map(ui::literal_detail));
        (approval.summary.clone(), fallback_body)
    } else {
        match approval.card.as_ref().map(|c| &c.action) {
            Some(CardAction::Command {
                line,
                title,
                looks_inside,
            }) => (
                title.clone().unwrap_or_else(|| "Run a command".into()),
                Some(command_block(line, looks_inside)),
            ),
            Some(CardAction::OpenLocalSite { site, once_minutes }) => (
                format!("Open {site}"),
                Some(detail_text(format!("For {once_minutes} minutes."))),
            ),
            // `what` is the whole action ("use send file", "send a request
            // to …"), as chat cards show it: only its first letter changes.
            Some(CardAction::Use { what, detail }) => {
                (sentence_case(what), detail.clone().map(ui::literal_detail))
            }
            // A click whose effect the page decides: the longer answer covers
            // every button on that site for this browser session.
            Some(CardAction::ClickOnSite { site, target }) => (
                format!("Click buttons on {site}"),
                Some(click_on_site_body(site, target.as_deref())),
            ),
            Some(CardAction::TakeOver {
                surface_id,
                what,
                site,
                keeps_sign_in,
            }) => {
                let mut lines = vec![
                    "Do it in the live view or at the computer, then press Done. The agent waits and \
                     never sees what you type."
                        .to_string(),
                ];
                match keeps_sign_in {
                    Some(true) => lines.push("A sign-in here is kept for later tasks.".into()),
                    Some(false) => lines.push("A sign-in here lasts only for this task.".into()),
                    None => {}
                }
                live_view = Some(surface_id.clone());
                // The step is the heading as the agent wrote it; where, and
                // how, below it.
                let step = what.trim().trim_end_matches('.').to_string();
                let mut detail = Vec::new();
                if let Some(site) = site {
                    detail.push(format!("On {site}."));
                }
                detail.extend(lines);
                (step, Some(detail_text(detail.join(" "))))
            }
            _ => {
                let (heading, body) =
                    fallback_heading_and_body(&approval.summary, approval.detail.as_deref());
                (heading, body.map(ui::literal_detail))
            }
        }
    };
    let show_summary = approval.card.is_some()
        && live_view.is_none()
        && !matches!(approval.card.as_ref().map(|c| &c.action),
            Some(CardAction::Use { what, .. }) if redundant_use_summary(
                &approval.summary, what, approval.card.as_ref().and_then(|c| c.asked_by.as_deref())));
    let asked_by = approval.card.as_ref().and_then(|c| c.asked_by.clone());
    let teach = store.teach_approvals();
    if teach {
        store.approvals_taught();
    }
    let id = approval.id.clone();
    frame(store, &approval, heading)
        // A take-over says it all in its heading and details.
        .child(when(show_summary, {
            let summary = approval.summary.clone();
            move || detail_text(summary.clone())
        }))
        .child(body)
        // The first card this device shows says how approvals work.
        .child(when(teach && !is_dynamic_elicitation, {
            let lesson = teach_text(&approval.options);
            move || detail_text(lesson.clone())
        }))
        .children(facts.into_iter().map(|(glyph, text_, tone)| {
            view()
                .flex_row()
                .gap_2()
                .child(
                    ui::icon(glyph)
                        .text_color(tone.color())
                        .accessibility_elements_hidden(true),
                )
                .child(
                    text(text_)
                        .flex_1()
                        .text_size(px(ui::fit::small()))
                        .text_color(colors::MUTED),
                )
        }))
        .child({
            let meta = ui::meta(
                [
                    asked_by.map(|who| format!("asked by {who}")),
                    expires(approval.expires_at_ms),
                ]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join(" · "),
            );
            let terminal = idiom() == Idiom::Terminal;
            let handoff = approval.kind == aidaemon_client_protocol::ApprovalKind::Handoff;
            let open = live_view.clone().map(|surface| {
                ui::action("Open the live view", move || {
                    store.watch_surface(&surface, true)
                })
            });
            if is_dynamic_elicitation {
                let mut seen_allow = false;
                let choice_buttons: Vec<View> = approval
                    .choices
                    .iter()
                    .map(|choice| {
                        let first_allow = !is_deny_choice_id(&choice.id) && !seen_allow;
                        if first_allow {
                            seen_allow = true;
                        }
                        let variant = choice_variant(choice, first_allow);
                        let resolve_id = id.clone();
                        let choice_id = choice.id.clone();
                        let label = choice.label.clone();
                        let button = btn(label.clone(), variant, Size::Sm, move || {
                            store.resolve_elicitation_clicked(
                                AnswerSurface::Card,
                                &resolve_id,
                                &choice_id,
                            );
                        })
                        .accessibility_label(label);
                        view().child(button)
                    })
                    .collect();
                if ui::touch() {
                    view()
                        .gap_2()
                        .children(choice_buttons.into_iter().map(|b| b.w_full()))
                        .child(meta)
                } else {
                    view()
                        .flex_row()
                        .flex_wrap()
                        .items_center()
                        .gap_2()
                        .children(choice_buttons)
                        .child(view().flex_1())
                        .child(meta)
                }
            } else {
                let buttons = approval.options.iter().map(move |d| {
                    let (label, variant) = match (handoff, d) {
                        (true, ApprovalDecision::ApproveOnce) => ("Done", Variant::Outline),
                        (true, ApprovalDecision::Deny) => ("Not now", Variant::Outline),
                        _ => decision(*d),
                    };
                    let (id, d) = (id.clone(), *d);
                    // What an answer covers, in words and for screen readers.
                    let resolve_id = id.clone();
                    let button = btn(label, variant, Size::Sm, move || {
                        store.resolve_clicked(AnswerSurface::Card, &resolve_id, d);
                    })
                    .accessibility_label(scope(d));
                    // The terminal answers the card its keys reach with one key
                    // (the composer empty): the key shows beside its answer.
                    let button = match key_for_approval(d).filter(|_| terminal) {
                        Some(key) => view()
                            .flex_row()
                            .items_center()
                            .gap_1()
                            .child(button)
                            .child(when(
                                move || store.key_approval().as_deref() == Some(id.as_str()),
                                move || ui::kbd(key),
                            )),
                        None => view().child(button),
                    };
                    (d, button)
                });
                if ui::touch() {
                    // A phone stacks the answers full width, the main one
                    // first: three side by side would wrap at a thumb's size.
                    view()
                        .gap_2()
                        .children(open.map(|b| b.w_full()))
                        .children(buttons.map(|(_, b)| b.w_full()))
                        .child(meta)
                } else {
                    view()
                        .flex_row()
                        .flex_wrap()
                        .items_center()
                        .gap_2()
                        .children(open)
                        // Pointing at an answer says how far it reaches.
                        .children(buttons.map(|(d, b)| ui::with_hint(scope(d), b)))
                        .child(view().flex_1())
                        .child(meta)
                }
            }
        })
}

fn redundant_use_summary(summary: &str, what: &str, asked_by: Option<&str>) -> bool {
    let who = asked_by
        .map(str::trim)
        .filter(|who| !who.is_empty())
        .unwrap_or("Your assistant");
    // Exact daemon-generated card_headline format, not inference from prose.
    let generated = format!("{who} wants to {}.", what.trim().trim_end_matches('.'));
    summary == generated || sentence_case(summary) == sentence_case(what)
}

/// Legacy summaries are content, not safe-to-truncate titles. Keep the exact
/// original beside explicit detail when a short heading cannot carry it.
fn fallback_heading_and_body(summary: &str, detail: Option<&str>) -> (String, Option<String>) {
    let short = !summary.contains(['\n', '\r']) && summary.chars().count() <= 100;
    if short {
        return (summary.to_owned(), detail.map(str::to_owned));
    }
    let first = summary.split(['\n', '\r']).next().unwrap_or_default();
    let heading = if !first.is_empty() && first.chars().count() <= 100 {
        first.to_owned()
    } else {
        "Review this request".to_owned()
    };
    let body = match detail {
        Some(detail) if detail != summary => format!("{summary}\n\n{detail}"),
        _ => summary.to_owned(),
    };
    (heading, Some(body))
}

pub(super) fn detail_text(value: String) -> View {
    view().child(
        text(value)
            .selectable(true)
            .text_size(px(ui::fit::small()))
            .line_height(px(type_scale::LH_SM))
            .text_color(colors::MUTED),
    )
}

fn command_block(line: &str, looks_inside: &[String]) -> View {
    view()
        .gap_1()
        .child(
            view()
                .rounded(px(radius::CONTROL))
                .bg(colors::INSET)
                .px_3()
                .py_2()
                .child(code(line.to_owned()).selectable(true)),
        )
        .child(when(!looks_inside.is_empty(), {
            let inside = looks_inside.join(", ");
            move || detail_text(format!("Looks inside: {inside}"))
        }))
}

/// What a site-scoped click covers, then the button it targets.
fn click_on_site_body(site: &str, target: Option<&str>) -> View {
    view()
        .gap_1()
        .child(detail_text(format!(
            "Allow once covers only this click. Allowing it for this session covers buttons on \
             {site} until this browser session ends; forms, passwords, payment fields and other \
             sites still ask."
        )))
        .child(target.map(|target| command_block(target, &[])))
}

/// `text` with its first letter capitalised.
fn sentence_case(text: &str) -> String {
    let text = text.trim();
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

#[cfg(test)]
mod teach_tests {
    use super::teach_text;
    use aidaemon_client_protocol::ApprovalDecision as D;

    /// The lesson names the answers the card shows, never one it does not.
    #[test]
    fn the_lesson_names_only_the_offered_answers() {
        let three = teach_text(&[D::ApproveOnce, D::ApproveAlways, D::Deny]);
        assert!(
            three.contains("Allow it once, or always. Deny stops just this step."),
            "{three}"
        );
        assert!(!three.contains("conversation"), "{three}");
        let all = teach_text(&[D::ApproveOnce, D::ApproveSession, D::ApproveAlways, D::Deny]);
        assert!(
            all.contains("Allow it once, for this conversation, or always."),
            "{all}"
        );
    }
}

#[cfg(test)]
mod fallback_tests {
    use super::fallback_heading_and_body;

    #[test]
    fn only_redundant_use_summaries_are_suppressed() {
        use super::redundant_use_summary;
        assert!(redundant_use_summary(
            "Your assistant wants to use a tool.",
            "use a tool",
            None
        ));
        assert!(redundant_use_summary(
            "Codex wants to use a tool.",
            "use a tool.",
            Some("Codex")
        ));
        assert!(redundant_use_summary("Use a tool", "use a tool", None));
        assert!(!redundant_use_summary(
            "Use a tool with extra context",
            "use a tool",
            None
        ));
    }

    #[test]
    fn preserves_long_single_lines_and_explicit_detail() {
        let summary = "界".repeat(101);
        assert_eq!(
            fallback_heading_and_body(&summary, None),
            ("Review this request".into(), Some(summary.clone()))
        );
        assert_eq!(
            fallback_heading_and_body(&summary, Some("extra")).1,
            Some(format!("{summary}\n\nextra"))
        );
    }

    #[test]
    fn preserves_multiline_summary_even_with_explicit_detail() {
        let summary = "Review draft\n```json\n{\"body\":\"literal\"}\n```\nlast line";
        assert_eq!(
            fallback_heading_and_body(summary, Some("extra")),
            ("Review draft".into(), Some(format!("{summary}\n\nextra")))
        );
        assert_eq!(
            fallback_heading_and_body("Heading\rBody", None),
            ("Heading".into(), Some("Heading\rBody".into()))
        );
        assert_eq!(
            fallback_heading_and_body("Short", Some("detail")),
            ("Short".into(), Some("detail".into()))
        );
        assert_eq!(
            fallback_heading_and_body(summary, Some(summary)).1,
            Some(summary.into())
        );
    }

    #[test]
    fn dynamic_choice_variants_highlight_first_allow_and_mark_deny_danger() {
        use super::choice_variant;
        use crate::ui::Variant;
        use aidaemon_client_protocol::ApprovalChoice;

        let allow_once = ApprovalChoice {
            id: "ALLOW_ONCE".into(),
            label: "Allow once".into(),
        };
        let allow_always = ApprovalChoice {
            id: "ALLOW_RESOURCE_ALWAYS".into(),
            label: "Always allow resource".into(),
        };
        let deny = ApprovalChoice {
            id: "DENY_ONCE".into(),
            label: "Deny".into(),
        };
        assert!(matches!(
            choice_variant(&allow_once, true),
            Variant::Primary
        ));
        assert!(matches!(
            choice_variant(&allow_always, false),
            Variant::Outline
        ));
        assert!(matches!(choice_variant(&deny, false), Variant::Danger));
        assert!(matches!(choice_variant(&deny, true), Variant::Danger));
    }
}

#[cfg(test)]
mod expiry_tests {
    use super::expires_in;

    #[test]
    fn a_long_expiry_reads_in_days_or_hours() {
        assert_eq!(expires_in(7 * 24 * 3600), "expires in 7 days");
        assert_eq!(expires_in(7 * 24 * 3600 - 60), "expires in 7 days");
        assert_eq!(expires_in(5 * 3600), "expires in 5 hours");
        assert_eq!(expires_in(30 * 60), "expires in 30 min");
        assert_eq!(expires_in(45), "expires in 45s");
    }
}
