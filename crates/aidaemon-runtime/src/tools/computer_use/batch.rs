//! Small, same-window sequences. Only a readiness probe may be repeated.
//! No nested tool calls, launches, arbitrary shortcuts, clicks or submissions.
use super::*;
use harness::{BatchInput, BatchStep};
use std::time::Duration;
use tokio::time::Instant;

const MAX_STEPS: usize = 8;

fn parse(args: &Value) -> Result<Vec<BatchStep>, String> {
    let steps = args["actions"]
        .as_array()
        .filter(|a| (2..=MAX_STEPS).contains(&a.len()))
        .ok_or("batch requires 2–8 actions")?;
    let mut plan = Vec::with_capacity(steps.len());
    for item in steps {
        // Tool protocol fields and exact keyboard command tokens only.
        let fields = item.as_object().ok_or("Expected an action object")?;
        if fields.len() != 2 {
            return Err("Each step needs action and exactly one argument".into());
        }
        let step = match required_str(item, "action")?.as_str() {
            "press_key" => {
                let key = required_str(item, "key")?;
                match key.as_str() {
                    "Command+f" if plan.is_empty() => BatchStep::Find,
                    "Up" | "Down" | "Left" | "Right" | "PageUp" | "PageDown" | "Home" | "End" => {
                        BatchStep::Key(key)
                    }
                    _ if key.len() == 1 && key.as_bytes()[0].is_ascii_digit() => {
                        BatchStep::Key(key)
                    }
                    _ => {
                        return Err(
                            "Unsupported batch key. Use an individual press_key call.".into()
                        );
                    }
                }
            }
            "wait_for" if item["element_role"] == "AXSearchField" => BatchStep::WaitSearch,
            "type_text" if matches!(plan.last(), Some(BatchStep::WaitSearch)) => {
                let text = item["text"]
                    .as_str()
                    .filter(|s| {
                        !s.is_empty() && s.len() <= 1024 && !s.chars().any(char::is_control)
                    })
                    .ok_or("Expected single-line search text up to 1024 bytes")?;
                BatchStep::TypeSearch(text.to_owned())
            }
            _ => {
                return Err(
                    "Unsupported batch step. Type only after wait_for AXSearchField.".into(),
                );
            }
        };
        if matches!(plan.last(), Some(BatchStep::Find)) && step != BatchStep::WaitSearch {
            return Err("Command+f must be followed by wait_for AXSearchField".into());
        }
        plan.push(step);
    }
    if plan.iter().all(|s| *s == BatchStep::WaitSearch) {
        return Err("Batch requires an input action".into());
    }
    Ok(plan)
}

pub(super) fn mutation_count(args: &Value) -> Result<u32, String> {
    Ok(parse(args)?
        .iter()
        .filter(|s| **s != BatchStep::WaitSearch)
        .count() as u32)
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
                Ok(false) if *step == BatchStep::WaitSearch => {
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
        let generation = required_generation(args)?;
        let app = required_str(args, "app")?;
        if app.trim().is_empty() {
            return Err("Batch requires an explicit app".into());
        }
        let resolved = self.resolve_app(&app).await?;
        let key = self.snapshot_key(&resolved.bundle_id, ctx);
        let mut cache = self.cache.lock().await;
        let snapshot = cache.validate_generation(&key, generation)?;
        if snapshot.generation != generation || snapshot.pid != resolved.pid {
            return Err(
                "Batch requires the exact current app snapshot. Call get_app_state.".into(),
            );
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
        let mut input = self.harness.begin_batch(&resolved, snapshot)?;
        let before = cache.invalidate(&key).ok_or("Missing batch snapshot")?;
        run(input.as_mut(), &plan, self.config.action_timeout()).await?;
        let mut bound = ctx.clone();
        bound.target = Some(resolved.clone());
        let after = self
            .harness
            .get_app_state(&resolved.bundle_id, &bound, &mut cache)
            .await
            .map_err(|e| {
                format!("All batch inputs were sent, refresh failed: {e}. Inspect before retrying.")
            })?;
        if after.pid != resolved.pid || after.bundle_id != resolved.bundle_id {
            cache.invalidate(&key);
            return Err("App changed after batch input. Inspect before retrying.".into());
        }
        drop(cache);
        let body = format!(
            "Completed {} batch steps. Check the fresh state below. Inspect again if inconclusive.\n{}",
            plan.len(),
            if args["observe"] == "changes" {
                types::format_changes(&before, &after)
            } else {
                format_condensed_refresh(&after, None)
            }
        );
        self.build_outcome(body, after, ctx, false).await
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
        assert!(
            parse(&json!({"actions":[
                {"action":"wait_for","element_role":"AXSearchField"},
                {"action":"type_text","text":"example\n"}
            ]}))
            .is_err()
        );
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
