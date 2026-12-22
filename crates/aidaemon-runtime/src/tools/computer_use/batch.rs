//! Small, same-window sequences. Only a readiness probe may be repeated.
//! No nested tool calls, launches, arbitrary shortcuts, clicks or submissions.
use super::*;
use harness::{BatchInput, BatchStep};
use std::time::Duration;
use tokio::time::Instant;

const MAX_STEPS: usize = 8;
/// The longest plan once runs of digits are spelled out.
const MAX_EXPANDED_STEPS: usize = 16;

fn parse(args: &Value) -> Result<Vec<BatchStep>, String> {
    let steps = args["actions"]
        .as_array()
        .filter(|a| (1..=MAX_STEPS).contains(&a.len()))
        .ok_or("batch requires 1–8 actions")?;
    // Never silently edit the focused control when the caller supplied a
    // different target on the outer call. Step arguments belong in actions.
    if [
        "element_index",
        "element_title",
        "element_role",
        "occurrence",
        "x",
        "y",
        "text",
        "value",
        "key",
        "direction",
        "pages",
    ]
    .iter()
    .any(|&name| !args[name].is_null())
    {
        return Err("Batch targets and inputs must be specified inside actions".into());
    }
    // A malformed or zero generation must not turn into permission to refocus.
    if !args["snapshot_generation"].is_null() && optional_generation(args).is_none() {
        return Err("Invalid batch snapshot_generation".into());
    }
    let mut plan = Vec::with_capacity(steps.len());
    for item in steps {
        // Exact tool protocol tokens. Validate every field before any input.
        let fields = item.as_object().ok_or("Expected an action object")?;
        let action = required_str(item, "action")?;
        let arity = if action == "set_value" { 3 } else { 2 };
        if fields.len() != arity {
            return Err("Unexpected batch step arguments".into());
        }
        let step = match action.as_str() {
            "press_key" => {
                let key = required_str(item, "key")?;
                match key.as_str() {
                    "Command+f" if plan.is_empty() => BatchStep::Find,
                    "Command+a" => BatchStep::SelectAll,
                    "Up" | "Down" | "Left" | "Right" | "PageUp" | "PageDown" | "Home" | "End" => {
                        BatchStep::Key(key)
                    }
                    // Digits typed in order: one step for the model to
                    // write, one key press each to send.
                    _ if !key.is_empty() && key.bytes().all(|b| b.is_ascii_digit()) => {
                        if matches!(plan.last(), Some(BatchStep::Find)) {
                            return Err(
                                "Command+f must be followed by wait_for AXSearchField".into()
                            );
                        }
                        if plan.len() + key.len() > MAX_EXPANDED_STEPS {
                            return Err("Too many digits for one batch".into());
                        }
                        plan.extend(key.chars().map(|digit| BatchStep::Key(digit.to_string())));
                        continue;
                    }
                    _ => {
                        return Err(
                            "This key cannot be in a batch. Call press_key on its own, with \
                             the snapshot_generation of the latest get_app_state."
                                .into(),
                        );
                    }
                }
            }
            "scroll" => {
                let (horizontal, forward) = match item["direction"].as_str() {
                    Some("up") => (false, false),
                    Some("down") => (false, true),
                    Some("left") => (true, false),
                    Some("right") => (true, true),
                    _ => return Err("Expected a scroll direction".into()),
                };
                BatchStep::Scroll {
                    horizontal,
                    forward,
                }
            }
            "set_value" => {
                let index = optional_u32(item, "element_index")
                    .filter(|i| *i > 0)
                    .ok_or("Missing field index")?;
                if optional_generation(args).is_none()
                    || plan
                        .iter()
                        .any(|s| matches!(s, BatchStep::SetField { index: other, .. } if *other == index))
                {
                    return Err(
                        "Form edits need a current snapshot_generation and distinct fields".into(),
                    );
                }
                BatchStep::SetField {
                    index,
                    value: single_line(&item["value"])?,
                }
            }
            "wait_for" => match item["element_role"].as_str() {
                Some("AXSearchField") => BatchStep::WaitSearch,
                Some("AXTextField") => BatchStep::WaitText("AXTextField"),
                Some("AXTextArea") => BatchStep::WaitText("AXTextArea"),
                _ => return Err("Expected a text or search field role".into()),
            },
            "replace_text" => {
                if matches!(plan.last(), Some(BatchStep::Find)) {
                    return Err("Command+f must be followed by wait_for AXSearchField".into());
                }
                let text = single_line(&item["text"])?;
                plan.push(BatchStep::SelectAll);
                BatchStep::ReplaceText(text)
            }
            "type_text" => {
                let text = single_line(&item["text"])?;
                match plan.last() {
                    Some(BatchStep::SelectAll) => BatchStep::ReplaceText(text),
                    Some(BatchStep::WaitText(_)) => BatchStep::InsertText(text),
                    Some(BatchStep::WaitSearch) => BatchStep::TypeSearch(text),
                    _ => return Err("Batch typing needs a guarded field or Command+a".into()),
                }
            }
            _ => return Err("Unsupported batch step".into()),
        };
        if matches!(plan.last(), Some(BatchStep::Find)) && step != BatchStep::WaitSearch {
            return Err("Command+f must be followed by wait_for AXSearchField".into());
        }
        // A navigation key after a digit run must respect the same bound.
        if plan.len() >= MAX_EXPANDED_STEPS {
            return Err("Too many inputs for one batch".into());
        }
        plan.push(step);
    }
    if plan.len() < 2 {
        return Err("A batch needs at least two inputs. Use an individual call.".into());
    }
    use BatchStep::*;
    // Keep whole-field replacement, insertion and indexed edits distinct.
    // Mixed plans must not redirect a write with navigation or a shortcut.
    match plan.as_slice() {
        [SelectAll, ReplaceText(_)]
        | [WaitText(_) | WaitSearch, SelectAll, ReplaceText(_)]
        | [Find, WaitSearch, SelectAll, ReplaceText(_)]
        | [WaitText(_), InsertText(_)] => {}
        _ if plan.iter().all(|s| matches!(s, SetField { .. })) => {}
        [Scroll { horizontal, .. }, ..]
            if plan
                .iter()
                .all(|s| matches!(s, Scroll { horizontal: h, .. } if h == horizontal)) => {}
        _ if plan
            .iter()
            .all(|s| matches!(s, Key(_) | Find | WaitSearch | TypeSearch(_)))
            && !plan.iter().all(BatchStep::probe) => {}
        _ => {
            return Err(
                "Use a separate batch for focused editing, indexed form edits or scrolling".into(),
            );
        }
    }
    if plan.iter().any(BatchStep::writes_text)
        && let Some(expect) = expected(args)
        && !matches!(plan.last(), Some(ReplaceText(text)) if text == expect)
    {
        return Err(
            "Only a focused replacement may specify expect, equal to the replacement".into(),
        );
    }
    Ok(plan)
}

fn single_line(value: &Value) -> Result<String, String> {
    value
        .as_str()
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 1024
                && !s
                    .chars()
                    .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}'))
        })
        .map(str::to_owned)
        .ok_or_else(|| "Expected single-line text up to 1024 bytes".into())
}

fn needs_activation(plan: &[BatchStep], args: &Value) -> bool {
    optional_generation(args).is_none()
        && !plan
            .iter()
            .any(|s| s.writes_text() || matches!(s, BatchStep::Scroll { .. }))
}

pub(super) fn mutation_count(args: &Value) -> Result<u32, String> {
    let plan = parse(args)?;
    let inputs = plan.iter().filter(|s| !s.probe()).count() as u32;
    Ok(inputs + u32::from(needs_activation(&plan, args)))
}

fn form_targets<'a>(
    plan: &[BatchStep],
    before: &'a AppSnapshot,
) -> Result<Vec<&'a IndexedElement>, String> {
    plan.iter()
        .filter_map(|s| {
            if let BatchStep::SetField { index, .. } = s {
                Some(index)
            } else {
                None
            }
        })
        .map(|index| {
            before
                .elements
                .iter()
                .find(|e| {
                    e.index == *index
                        && e.interactive
                        && e.enabled
                        && !before.truncated
                        && !e.in_dialog
                        && e.bounds.is_some()
                        && matches!(
                            e.role.as_str(),
                            "AXTextField" | "AXTextArea" | "AXSearchField"
                        )
                        && !policy::is_secure_element(e)
                })
                .ok_or_else(|| format!("Cannot bind editable field {index} in this snapshot"))
        })
        .collect()
}

/// How long a batch waits for the text it was told to expect.
const EXPECT_WAIT: Duration = Duration::from_secs(2);
const EXPECT_POLL: Duration = Duration::from_millis(50);

/// The display text the call says its result must show, if it names one.
fn expected(args: &Value) -> Option<&str> {
    args["expect"]
        .as_str()
        .filter(|text| !text.trim().is_empty())
}

/// The answer the call prepared for the case that its result is confirmed. A
/// call that asked to see an image wants to look before it answers.
fn prepared_reply(args: &Value) -> Option<String> {
    args["reply"]
        .as_str()
        .filter(|reply| !reply.trim().is_empty() && args["observe"] != "image")
        .map(str::to_owned)
}

// Only the verifier can select the completed-read guidance. A label in an
// application window can contain arbitrary text, including our own markers.
const VERIFIED_NEXT: &str = "\n[NEXT] Verification complete for this result. If this settles the request, \
    answer now from the verified value. No additional get_app_state is needed for it.";

enum Readback<'a> {
    Display(&'a str),
    Replacement(&'a str),
    Fields(usize),
    Unchanged(&'a str),
    Missing(&'a str),
    Observation,
}

impl<'a> Readback<'a> {
    fn display(text: &'a str, before: &AppSnapshot, after: &AppSnapshot) -> Self {
        match (before.displays(text), after.displays(text)) {
            (false, true) => Self::Display(text),
            (true, true) => Self::Unchanged(text),
            (_, false) => Self::Missing(text),
        }
    }

    fn confirmed(&self) -> bool {
        matches!(
            self,
            Self::Display(_) | Self::Replacement(_) | Self::Fields(_)
        )
    }

    fn summary(&self) -> String {
        match self {
            Self::Display(text) => format!("[CONFIRMED] Newly displayed value = {text:?}"),
            Self::Replacement(text) => format!(
                "[CONFIRMED] Complete focused field value read back after replacement = {text:?}"
            ),
            Self::Fields(n) => {
                format!("[CONFIRMED] Full values of all {n} edited fields matched on readback.")
            }
            Self::Unchanged(text) => {
                format!("[NOT CONFIRMED] The app already displayed {text:?} before this input.")
            }
            Self::Missing(text) => format!(
                "[NOT CONFIRMED] No display text is exactly {text:?}. Judge by the state below."
            ),
            Self::Observation => {
                "The state below was read after the input: check the result there. Another \
                 get_app_state would read the same."
                    .into()
            }
        }
    }
}

async fn run(
    input: &mut dyn BatchInput,
    plan: &[BatchStep],
    timeout: Duration,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    for (i, step) in plan.iter().enumerate() {
        let result = loop {
            if Instant::now() >= deadline {
                break Err("Timed out waiting for the expected UI".to_string());
            }
            match input.perform(step) {
                Ok(false) if step.probe() => {
                    tokio::time::sleep_until(
                        deadline.min(Instant::now() + Duration::from_millis(30)),
                    )
                    .await;
                }
                Ok(false) => break Err("Input was not confirmed".to_string()),
                Ok(true) => break Ok(()),
                Err(e) => break Err(e),
            }
        };
        if let Err(error) = result {
            return Err(format!(
                "Batch stopped at step {} of {} after {i} completed. {error}. Check get_app_state before retrying. Do not replay earlier input.",
                i + 1,
                plan.len()
            ));
        }
        // Let cancellation and the owner interrupt even an all-input sequence.
        tokio::task::yield_now().await;
    }
    Ok(())
}

impl ComputerUseTool {
    pub(super) async fn dispatch_batch(
        &self,
        args: &Value,
        ctx: &HarnessRequestContext,
    ) -> Result<ToolCallOutcome, String> {
        let plan = parse(args)?;
        let generation = optional_generation(args);
        let app = required_str(args, "app")?;
        if app.trim().is_empty() {
            return Err("Batch requires an explicit app".into());
        }
        let resolved = self.resolve_app(&app).await?;
        let key = self.snapshot_key(&resolved.bundle_id, ctx);
        let mut cache = self.cache.lock().await;
        if let Some(generation) = generation {
            let snapshot = cache.validate_generation(&key, generation)?;
            if snapshot.generation != generation || snapshot.pid != resolved.pid {
                return Err(
                    "Batch requires the exact current app snapshot. Call get_app_state.".into(),
                );
            }
        }
        // This action can only perform local inputs covered by app approval.
        // Reserve the whole sequence before sending any input. A partial run
        // consumes its reservation, and invalidates the old element indices.
        self.ensure_action_approvals(
            ctx,
            args,
            &app,
            ComputerActionKind::Batch,
            Some(&resolved.bundle_id),
            Some(&resolved.name),
            ActionClass::LocalMutation,
            None,
        )
        .await?;
        let mut bound = ctx.clone();
        bound.target = Some(resolved.clone());
        // Editors and scroll panes must already own focus. Do not bring a
        // different document forward to make an edit possible.
        if generation.is_none() {
            let mut look = bound.clone();
            look.capture_image = false;
            if needs_activation(&plan, args) {
                self.harness
                    .activate_app(&resolved.bundle_id, None, &look, &mut cache)
                    .await?;
            } else {
                self.harness
                    .get_app_state(&resolved.bundle_id, &look, &mut cache)
                    .await?;
            }
        }
        let before = cache.invalidate(&key).ok_or("Missing batch snapshot")?;
        if before.pid != resolved.pid {
            return Err("App changed before batch input. Inspect before retrying.".into());
        }
        let mut input = self.harness.begin_batch(&resolved, &before)?;
        let fields = form_targets(&plan, &before)?;
        if !fields.is_empty() {
            input.bind_fields(&fields)?;
        }
        let edits = plan.iter().filter(|s| s.writes_text()).count();
        run(input.as_mut(), &plan, self.config.action_timeout()).await?;
        let refresh_failed = |e: String| {
            format!("All batch inputs were sent, refresh failed: {e}. Inspect before retrying.")
        };
        let expect = expected(args).filter(|_| edits == 0);
        // A display can redraw later. The last tree read *is* the fresh
        // observation. Only a requested image requires a separate capture.
        let mut read = bound.clone();
        if expect.is_some() {
            read.capture_image = false;
        }
        let deadline = Instant::now() + EXPECT_WAIT;
        let after = loop {
            let snapshot = self
                .harness
                .get_app_state(&resolved.bundle_id, &read, &mut cache)
                .await
                .map_err(refresh_failed)?;
            if snapshot.pid != resolved.pid || snapshot.bundle_id != resolved.bundle_id {
                cache.invalidate(&key);
                return Err("App changed after batch input. Inspect before retrying.".into());
            }
            if let Some(text) = expect
                && !read.capture_image
            {
                if !snapshot.displays(text) && Instant::now() < deadline {
                    tokio::time::sleep(EXPECT_POLL).await;
                    continue;
                }
                if bound.capture_image {
                    read.capture_image = true;
                    continue;
                }
            }
            break snapshot;
        };
        drop(cache);
        let checked = if edits > 0 {
            input.verify_edits(edits).map_err(|e| {
                format!(
                    "Input was attempted. {e}. Inspect before retrying. Do not replay the batch."
                )
            })?;
            // A full replacement has an exact, bounded result. Never present
            // inserted text as the entire field or echo surrounding private text.
            match plan.last() {
                Some(BatchStep::ReplaceText(text)) => Readback::Replacement(text),
                _ => Readback::Fields(edits),
            }
        } else if let Some(text) = expect {
            Readback::display(text, &before, &after)
        } else {
            Readback::Observation
        };
        let settled = checked.confirmed()
            && !self
                .pins
                .has_unverified_coordinate_click(&ctx.task_id)
                .await;
        let guidance = if settled {
            VERIFIED_NEXT
        } else {
            GUI_TASK_ANCHOR
        };
        // The caller never saw the state its input landed on.
        let found = match generation {
            Some(_) => String::new(),
            None => types::format_display_before(&before),
        };
        let body = format!(
            "Completed {} batch steps and get_app_state after input (fresh snapshot {}).\n{}\n{found}{}",
            plan.len(),
            after.generation,
            checked.summary(),
            if args["observe"] == "changes" {
                types::format_changes(&before, &after)
            } else {
                format_condensed_refresh(&after, None)
            }
        );
        let mut outcome = self
            .observation_outcome(body, after, ctx, false, guidance)
            .await?;
        if settled && !self.harness.screen_is_locked() {
            outcome.metadata.ready_reply = prepared_reply(args);
        }
        Ok(outcome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_the_entire_plan_before_input() {
        let key = json!({"action":"press_key","key":"Up"});
        for invalid in [
            json!({"action":"press_key","key":"Return"}),
            json!({"action":"press_key","key":"Command+w"}),
            json!({"action":"press_key","key":"Up","app":"Other"}),
            json!({"action":"type_text","text":"no focus guard"}),
            json!({"action":"click","element_index":1}),
            json!({"action":"batch","actions":[]}),
            json!({"action":"wait_for","element_role":"AXWindow"}),
        ] {
            assert!(parse(&json!({"actions":[key,invalid]})).is_err());
        }
        assert!(parse(&json!({"actions":vec![key.clone(); 9]})).is_err());
        assert!(parse(&json!({"actions":[key]})).is_err());
        let digits = |keys: &str| json!({"actions":[{"action":"press_key","key":keys}]});
        assert_eq!(
            parse(&digits("789")).unwrap(),
            ["7", "8", "9"].map(|digit| BatchStep::Key(digit.into()))
        );
        assert_eq!(mutation_count(&digits("789")), Ok(4));
        let mut mixed = digits("1234567890123456");
        mixed["actions"].as_array_mut().unwrap().push(key.clone());
        assert!(parse(&mixed).is_err());
        for invalid in ["7", "", "7a", "+7", "12345678901234567"] {
            assert!(parse(&digits(invalid)).is_err(), "{invalid}");
        }
        let find = json!({"action":"press_key","key":"Command+f"});
        assert!(parse(&json!({"actions":[find,{"action":"press_key","key":"78"}]})).is_err());
        assert!(parse(&json!({"actions":[find,{"action":"replace_text","text":"x"}]})).is_err());
        assert!(
            parse(&json!({"actions":[
                {"action":"wait_for","element_role":"AXSearchField"},
                {"action":"type_text","text":"example\n"}
            ]}))
            .is_err()
        );
    }

    #[test]
    fn prepared_answers_preserve_the_requested_text_and_require_no_visual_review() {
        let exact = "  value with spaces  ";
        assert_eq!(
            prepared_reply(&json!({"reply":exact,"observe":"tree"})).as_deref(),
            Some(exact)
        );
        assert!(prepared_reply(&json!({"reply":exact,"observe":"image"})).is_none());
        assert!(prepared_reply(&json!({"reply":"   "})).is_none());
        assert!(prepared_reply(&json!({"expect":"789"})).is_none());
    }

    #[test]
    fn text_edits_require_an_unambiguous_target_and_no_trailing_action() {
        let select = json!({"action":"press_key","key":"Command+a"});
        let text = json!({"action":"type_text","text":"Orbit 789"});
        let field = json!({"action":"wait_for","element_role":"AXTextArea"});
        let key = json!({"action":"press_key","key":"Down"});
        let replace = json!({"actions":[select,text],"expect":"Orbit 789"});
        assert_eq!(mutation_count(&replace), Ok(2));
        let short =
            json!({"actions":[{"action":"replace_text","text":"Orbit 789"}],"expect":"Orbit 789"});
        assert_eq!(parse(&short), parse(&replace));
        assert_eq!(
            parse(&replace).unwrap(),
            [
                BatchStep::SelectAll,
                BatchStep::ReplaceText("Orbit 789".into())
            ]
        );
        assert_eq!(mutation_count(&json!({"actions":[field,text]})), Ok(1));
        assert_eq!(
            mutation_count(&json!({"actions":[field,select,text]})),
            Ok(2)
        );
        for invalid in [
            json!({"actions":[select,text],"element_index":2}),
            json!({"actions":[select,text],"element_title":"Other field"}),
            json!({"actions":[select,text],"x":0,"y":0}),
            json!({"actions":[select,text],"key":"Return"}),
            json!({"actions":[key,select]}),
            json!({"actions":[select,key]}),
            json!({"actions":[select,text,key]}),
            json!({"actions":[key,select,text]}),
            json!({"actions":[select,text],"expect":"unrelated"}),
            json!({"actions":[select,text],"snapshot_generation":0}),
            json!({"actions":[select,text],"snapshot_generation":"bad"}),
            json!({"actions":[select,{"action":"type_text","text":"entry","key":"Return"}]}),
            json!({"actions":[{"action":"wait_for","element_role":"AXSecureTextField"},text]}),
        ] {
            assert!(parse(&invalid).is_err(), "{invalid}");
        }
        for invalid in [
            "",
            "a\nb",
            "a\rb",
            "a\tb",
            "a\u{2028}b",
            "\u{0}",
            "a\u{7f}b",
            &"🍏".repeat(257),
        ] {
            assert!(
                parse(&json!({"actions":[select,{"action":"type_text","text":invalid}]})).is_err()
            );
        }
    }

    #[test]
    fn forms_require_distinct_safe_fields_in_a_complete_snapshot() {
        let field = |i| json!({"action":"set_value","element_index":i,"value":"new"});
        let form = json!({"snapshot_generation":2,"actions":[field(1),field(2)]});
        let plan = parse(&form).unwrap();
        assert_eq!(mutation_count(&form), Ok(2));
        for invalid in [
            json!({"actions":[field(1),field(2)]}),
            json!({"snapshot_generation":2,"actions":[field(1),field(1)]}),
            json!({"snapshot_generation":2,"actions":[field(1),field(0)]}),
            json!({"snapshot_generation":2,"actions":[field(1),{"action":"press_key","key":"Down"}]}),
            json!({"snapshot_generation":2,"actions":[field(1),{"action":"set_value","element_index":2,"value":"a\nb"}]}),
        ] {
            assert!(parse(&invalid).is_err(), "{invalid}");
        }
        let edit = |index| IndexedElement {
            index,
            role: "AXTextField".into(),
            enabled: true,
            interactive: true,
            bounds: Some(ElementBounds {
                x: 0.,
                y: index as f64 * 20.,
                width: 100.,
                height: 16.,
            }),
            ..Default::default()
        };
        let mut snapshot = AppSnapshot {
            elements: vec![edit(1), edit(2)],
            ..Default::default()
        };
        assert_eq!(form_targets(&plan, &snapshot).unwrap().len(), 2);
        for bad in [
            IndexedElement {
                subrole: Some("AXSecureTextField".into()),
                ..edit(2)
            },
            IndexedElement {
                enabled: false,
                ..edit(2)
            },
            IndexedElement {
                in_dialog: true,
                ..edit(2)
            },
            IndexedElement {
                role: "AXButton".into(),
                ..edit(2)
            },
            IndexedElement {
                bounds: None,
                ..edit(2)
            },
            edit(3),
        ] {
            snapshot.elements[1] = bad;
            assert!(form_targets(&plan, &snapshot).is_err());
        }
        snapshot.elements[1] = edit(2);
        snapshot.truncated = true;
        assert!(form_targets(&plan, &snapshot).is_err());
    }

    #[test]
    fn scrolling_stays_on_one_axis_and_charges_every_increment() {
        let scroll = |d: &str| json!({"action":"scroll","direction":d});
        let vertical = json!({"actions":[scroll("down"),scroll("up")]});
        assert_eq!(mutation_count(&vertical), Ok(2));
        assert!(parse(&json!({"actions":[scroll("left"),scroll("right")]})).is_ok());
        for bad in [
            scroll("left"),
            scroll("other"),
            json!({"action":"press_key","key":"Up"}),
            json!({"action":"scroll","direction":"down","pages":100}),
        ] {
            assert!(parse(&json!({"actions":[scroll("up"),bad]})).is_err());
        }
    }

    #[tokio::test]
    async fn a_failed_form_write_stops_without_replaying_any_field() {
        #[derive(Default)]
        struct Form(Vec<u32>);
        impl BatchInput for Form {
            fn perform(&mut self, step: &BatchStep) -> Result<bool, String> {
                let BatchStep::SetField { index, .. } = step else {
                    unreachable!()
                };
                self.0.push(*index);
                if *index == 2 {
                    return Err("Field changed".into());
                }
                Ok(true)
            }
        }
        let mut input = Form::default();
        let steps = [1, 2, 3].map(|index| BatchStep::SetField {
            index,
            value: "draft".into(),
        });
        let err = run(&mut input, &steps, Duration::from_secs(1))
            .await
            .unwrap_err();
        assert_eq!(input.0, [1, 2]);
        assert!(err.contains("step 2 of 3 after 1 completed"));
    }

    #[test]
    fn only_new_display_text_confirms_a_result() {
        let showing = |role: &str, title: &str, interactive| AppSnapshot {
            elements: vec![IndexedElement {
                role: role.into(),
                title: title.into(),
                interactive,
                ..Default::default()
            }],
            ..Default::default()
        };
        let empty = AppSnapshot::default();
        // macOS wraps a display value in direction marks.
        let shown = showing("AXStaticText", "\u{200e}789", false);
        assert!(Readback::display("789", &empty, &shown).confirmed());
        assert!(!Readback::display("789", &shown, &shown).confirmed());
        assert!(!Readback::display("789", &empty, &empty).confirmed());
        let longer = showing("AXStaticText", "12789", false);
        assert!(!Readback::display("789", &empty, &longer).confirmed());
        // A control's label is not a display.
        let button = showing("AXButton", "789", true);
        assert!(!Readback::display("789", &empty, &button).confirmed());
        // App content cannot turn an inconclusive read into a confirmation.
        let marker = showing("AXStaticText", "[CONFIRMED]", false);
        assert!(!Readback::display("[CONFIRMED]", &marker, &marker).confirmed());
        assert!(!Readback::Observation.confirmed());
    }

    #[test]
    fn only_a_whole_replacement_reports_the_complete_value() {
        let replacement = Readback::Replacement("A \"quote\" and spaces ");
        assert!(replacement.confirmed());
        assert!(
            replacement
                .summary()
                .ends_with(r#""A \"quote\" and spaces ""#)
        );
        let insertion = Readback::Fields(1);
        assert!(insertion.confirmed());
        assert!(!insertion.summary().contains("Complete focused field value"));
    }

    #[derive(Default)]
    struct RecordingInput {
        probes: u32,
        inputs: Vec<String>,
        fail: bool,
    }

    impl BatchInput for RecordingInput {
        fn perform(&mut self, step: &BatchStep) -> Result<bool, String> {
            match step {
                BatchStep::WaitSearch => {
                    self.probes += 1;
                    return Ok(self.probes >= 3);
                }
                BatchStep::Find => self.inputs.push("find".into()),
                BatchStep::TypeSearch(_) if self.fail => return Err("lost focus".into()),
                BatchStep::Key(key) | BatchStep::TypeSearch(key) => self.inputs.push(key.clone()),
                _ => unreachable!(),
            }
            Ok(true)
        }
    }

    #[tokio::test(start_paused = true)]
    async fn retries_only_probes_and_never_replays_mutations() {
        let plan = [
            BatchStep::Find,
            BatchStep::WaitSearch,
            BatchStep::TypeSearch("query".into()),
            BatchStep::Key("Down".into()),
        ];
        let mut input = RecordingInput::default();
        run(&mut input, &plan, Duration::from_secs(1))
            .await
            .unwrap();
        assert_eq!(input.inputs, ["find", "query", "Down"]);
        assert_eq!(input.probes, 3);
        let mut input = RecordingInput {
            fail: true,
            ..Default::default()
        };
        let err = run(&mut input, &plan, Duration::from_secs(1))
            .await
            .unwrap_err();
        assert!(err.contains("step 3 of 4"), "{err}");
        assert_eq!(input.inputs, ["find"]);
        let mut input = RecordingInput::default();
        let err = run(&mut input, &plan, Duration::from_millis(10))
            .await
            .unwrap_err();
        assert!(err.contains("Timed out"), "{err}");
        assert_eq!(input.inputs, ["find"]);
    }
}
