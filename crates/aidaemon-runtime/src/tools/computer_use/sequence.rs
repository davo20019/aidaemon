//! A batch of several stretches: one call for what would be several.
//!
//! A step that names its own target (the app to open, a control, a new item, a
//! search) begins a stretch. Each stretch is the call the model would have made
//! by itself, through the same `dispatch` with the same approvals, target
//! classes and focus checks. The tool only looks at the app in between, which
//! is what the model would have done to learn the next `snapshot_generation`.
//! The first thing that is not as the steps need it ends the call, with the
//! state it was found in.
//!
//! What the model wrote ahead it wrote without seeing the screen. So in an app
//! this task has not looked at, a sequence opens, clicks and presses keys, and
//! stops before it writes: a message must not go to a place nobody saw.
use super::*;
use std::sync::Mutex as StdMutex;
use std::time::Duration;
use tokio::time::Instant;

/// How long a control named ahead has to appear after the step before it.
const APPEAR_WAIT: Duration = Duration::from_secs(2);
/// The same once the window shows a control of nearly that name: it is there,
/// under a name the model did not know.
const NEAR_WAIT: Duration = Duration::from_millis(300);
const APPEAR_POLL: Duration = Duration::from_millis(60);

tokio::task_local! {
    /// The app the owner's answer to the running call was used for. An answer
    /// for one call covers all of its stretches, and nothing after it.
    static ALLOWED: StdMutex<Option<String>>;
}

/// Whether the running sequence was already allowed to use `bundle_id`.
pub(super) fn allowed(bundle_id: &str) -> bool {
    ALLOWED
        .try_with(|app| {
            app.lock()
                .is_ok_and(|app| app.as_deref() == Some(bundle_id))
        })
        .unwrap_or(false)
}

pub(super) fn allow(bundle_id: &str) {
    let _ = ALLOWED.try_with(|app| {
        if let Ok(mut app) = app.lock() {
            *app = Some(bundle_id.to_string());
        }
    });
}

fn action(step: &Value) -> &str {
    step["action"].as_str().unwrap_or_default()
}

/// Whether the step says itself where it acts. Exact tool protocol tokens.
fn names_its_target(step: &Value) -> bool {
    match action(step) {
        "launch_app" | "click" => true,
        "press_key" => matches!(
            step["key"].as_str(),
            Some("Command+n" | "Command+t" | "Command+l" | "Command+f")
        ),
        _ => false,
    }
}

/// Whether the batch opens its app first.
pub(super) fn opens_app(args: &Value) -> bool {
    args["action"] == "batch" && action(&args["actions"][0]) == "launch_app"
}

/// Whether a stretch writes or sends in a place the model would have to have
/// seen. A new item or tab is a place of its own. Keys of a calculation go to
/// the app itself, so Return after them needs only a control that was found by
/// name in this window.
fn needs_a_look(steps: &[Value]) -> bool {
    let first = &steps[0];
    if matches!(first["key"].as_str(), Some("Command+n" | "Command+t")) {
        return false;
    }
    let writes = steps
        .iter()
        .any(|s| matches!(action(s), "type_text" | "replace_text" | "set_value"));
    let returns = steps.iter().any(|s| s["key"] == "Return");
    writes || (returns && action(first) != "click")
}

/// One stretch as the call it is.
fn call(args: &Value, steps: &[Value], last: bool, generation: Option<u64>) -> Value {
    let mut call = args.clone();
    let Some(fields) = call.as_object_mut() else {
        return call;
    };
    // The apps were planned, and the owner asked, for the whole call.
    fields.remove("other_apps");
    fields.remove("snapshot_generation");
    // The steps between are read, not looked at; and nothing the model saw is
    // there to compare the end with.
    if !last || args["observe"] == "changes" {
        fields.insert("observe".into(), "tree".into());
    }
    if !last {
        fields.remove("expect");
        fields.remove("reply");
    }
    if action(&steps[0]) == "launch_app" {
        for name in ["actions", "expect", "reply"] {
            fields.remove(name);
        }
        fields.insert("action".into(), "launch_app".into());
        return call;
    }
    fields.remove("file");
    fields.insert("actions".into(), steps.into());
    if let Some(generation) = generation {
        fields.insert("snapshot_generation".into(), generation.into());
    }
    batch::alone(&call).unwrap_or(call)
}

fn count(args: &Value, steps: &[Value]) -> Result<u32, String> {
    if action(&steps[0]) == "launch_app" {
        return match steps[0].as_object().is_some_and(|step| step.len() == 1) {
            true => Ok(1),
            false => Err("launch_app in a batch opens the call's own app: give no more".into()),
        };
    }
    // Any number stands for the look that comes before the stretch.
    let call = call(args, steps, true, Some(1));
    match call["action"].as_str() {
        Some("batch") => batch::mutation_count(&call),
        _ if names_its_target(&steps[0]) => Ok(1),
        _ => Err("A step on its own must name its target: a click, or Command+n, t, l or f".into()),
    }
}

/// The stretches of a batch that is more than one call, else `None`.
fn stretches(args: &Value) -> Option<Vec<&[Value]>> {
    let steps = args["actions"].as_array().filter(|s| !s.is_empty())?;
    if args["action"] != "batch" || batch::parses(args) {
        return None;
    }
    let mut parts: Vec<&[Value]> = Vec::new();
    let mut from = 0;
    for at in 1..=steps.len() {
        if at == steps.len()
            || names_its_target(&steps[at])
            || action(&steps[at - 1]) == "launch_app"
        {
            parts.push(&steps[from..at]);
            from = at;
        }
    }
    // One stretch is a sequence only if something has to come before it.
    let unseen = optional_generation(args).is_none();
    (parts.len() > 1
        || opens_app(args)
        || (unseen && action(&steps[0]) == "click" && steps[0]["element_title"].is_string()))
    .then_some(parts)
}

/// How many inputs a sequence makes, or why it cannot run; `None` for a batch
/// that is one call.
pub(super) fn mutation_count(args: &Value) -> Option<Result<u32, String>> {
    let parts = stretches(args)?;
    Some(checked(args, &parts))
}

fn checked(args: &Value, parts: &[&[Value]]) -> Result<u32, String> {
    if parts.iter().map(|p| p.len()).sum::<usize>() > batch::MAX_STEPS {
        return Err("batch requires 1–8 actions".into());
    }
    if !args["snapshot_generation"].is_null() && optional_generation(args).is_none() {
        return Err("Invalid batch snapshot_generation".into());
    }
    if parts[1..].iter().any(|p| action(&p[0]) == "launch_app") {
        return Err("launch_app must come first in a batch".into());
    }
    let mut inputs = 0;
    for (i, steps) in parts.iter().enumerate() {
        let seen = i == 0 && optional_generation(args).is_some();
        if !seen && steps.iter().any(|s| !s["element_index"].is_null()) {
            return Err(
                "An element_index is of the screen you saw, which earlier steps change: name \
                 the control by element_title"
                    .into(),
            );
        }
        // What the end is checked against belongs to the last stretch.
        let last = i + 1 == parts.len();
        let mut of = args.clone();
        if !last && let Some(of) = of.as_object_mut() {
            of.remove("expect");
        }
        inputs += count(&of, steps)?;
    }
    Ok(inputs)
}

impl ComputerUseTool {
    /// Run a batch of several stretches; `None` for one that is a single call.
    pub(super) async fn dispatch_sequence(
        &self,
        args: &Value,
        facts: &ToolCallContext,
    ) -> Option<Result<ToolCallOutcome, String>> {
        let parts = stretches(args)?;
        if let Err(why) = checked(args, &parts) {
            return Some(Err(why));
        }
        let run = self.run_stretches(args, &parts, facts);
        Some(ALLOWED.scope(StdMutex::default(), run).await)
    }

    async fn run_stretches(
        &self,
        args: &Value,
        parts: &[&[Value]],
        facts: &ToolCallContext,
    ) -> Result<ToolCallOutcome, String> {
        let app = required_str(args, "app")?;
        let mut generation = optional_generation(args);
        // Opening an app may bring another window than the one seen before.
        let seen =
            !opens_app(args) && (generation.is_some() || self.seen(&app, facts).await.is_some());
        let mut changes = 0;
        let mut done = 0;
        let mut result = None;
        for (i, steps) in parts.iter().enumerate() {
            let last = i + 1 == parts.len();
            let opens = action(&steps[0]) == "launch_app";
            if !opens && !seen && needs_a_look(steps) {
                let why = "The rest writes in a window you have not looked at yet. Its state is \
                           below: if it is the right place, go on from there";
                return Err(self.stopped(args, facts, done, why).await);
            }
            if !opens && (i > 0 || generation.is_none()) {
                generation = match self.look_for(args, &steps[0], facts).await {
                    Ok(generation) => Some(generation),
                    Err(why) => return Err(self.stopped(args, facts, done, &why).await),
                };
            }
            let call = call(args, steps, last, generation);
            let mut outcome = match Box::pin(self.dispatch(&call, facts)).await {
                Ok(outcome) => outcome,
                Err(why) => return Err(self.stopped(args, facts, done, &why).await),
            };
            done += steps.len();
            changes += outcome.metadata.changes_made.max(1);
            // The prepared answer speaks for the whole call, and the end shows
            // nothing of what clicks before it did.
            if i > usize::from(opens_app(args)) {
                outcome.metadata.ready_reply = None;
            }
            result = Some(outcome);
        }
        let mut outcome = result.ok_or("Nothing to do")?;
        outcome.metadata.changes_made = changes;
        if parts.len() > 1 {
            outcome.output = format!(
                "All {done} steps ran, each on a fresh look at the app.\n{}",
                outcome.output
            );
        }
        Ok(outcome)
    }

    /// The state of `app` this task read last, if nothing was done since.
    async fn seen(&self, app: &str, facts: &ToolCallContext) -> Option<u64> {
        let ctx = Self::parse_context(facts).ok()?;
        let found = self.resolve_app(app).await.ok()?;
        let key = self.snapshot_key(&found.bundle_id, &ctx);
        let seat = self.seats.of(&ctx.session_id);
        let cache = seat.cache.lock().await;
        cache.current_generation(&key)
    }

    async fn look(&self, args: &Value, facts: &ToolCallContext) -> Result<String, String> {
        let look = json!({"action": "get_app_state", "app": args["app"], "observe": "tree"});
        Ok(Box::pin(self.dispatch(&look, facts)).await?.output)
    }

    /// The state to run a stretch in: the last one, or for a control named
    /// ahead the first that has exactly that one.
    async fn look_for(
        &self,
        args: &Value,
        first: &Value,
        facts: &ToolCallContext,
    ) -> Result<u64, String> {
        let app = required_str(args, "app")?;
        let ctx = Self::parse_context(facts)?;
        let start = Instant::now();
        let mut current = self.seen(&app, facts).await;
        loop {
            let generation = match current {
                Some(generation) => generation,
                None => {
                    self.look(args, facts).await?;
                    self.seen(&app, facts).await.ok_or("The app has no state")?
                }
            };
            if action(first) != "click" {
                return Ok(generation);
            }
            let found = self.resolve_app(&app).await?;
            let key = self.snapshot_key(&found.bundle_id, &ctx);
            let seat = self.seats.of(&ctx.session_id);
            let (target, wait) = {
                let cache = seat.cache.lock().await;
                let near = first["element_title"]
                    .as_str()
                    .is_some_and(|title| cache.names_nearly(&key, title));
                (
                    resolve_target_index(first, &cache, &key, generation),
                    if near { NEAR_WAIT } else { APPEAR_WAIT },
                )
            };
            match target {
                Ok(_) => return Ok(generation),
                Err(why) if start.elapsed() >= wait => return Err(why),
                Err(_) => tokio::time::sleep(APPEAR_POLL).await,
            }
            current = None;
        }
    }

    /// Why a sequence ended early, what it had done by then, and what the app
    /// shows now, so that going on takes no look of its own.
    async fn stopped(
        &self,
        args: &Value,
        facts: &ToolCallContext,
        done: usize,
        why: &str,
    ) -> String {
        let so_far = match done {
            0 => "Nothing was done".to_string(),
            1 => "Step 1 was done, and is not to be repeated".to_string(),
            n => format!("Steps 1 to {n} were done, and are not to be repeated"),
        };
        let state = match self.look(args, facts).await {
            Ok(state) => state,
            Err(_) => "Call get_app_state before going on.".into(),
        };
        format!("{so_far}. Stopped at step {}: {why}\n{state}", done + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::computer_use::{test_tool, tests::cu_facts};
    use aidaemon_tools::testing::ToolCalls;
    use tempfile::TempDir;

    fn key(key: &str) -> Value {
        json!({"action": "press_key", "key": key})
    }
    fn click(title: &str) -> Value {
        json!({"action": "click", "element_title": title})
    }
    fn open() -> Value {
        json!({"action": "launch_app"})
    }
    fn text() -> Value {
        json!({"action": "type_text", "text": "hello"})
    }
    fn batch(steps: Value) -> Value {
        json!({"action": "batch", "app": "Calculator", "observe": "tree", "actions": steps})
    }

    async fn desk(dir: &TempDir) -> (ComputerUseTool, std::sync::Arc<mock::MockHarness>) {
        let config = ComputerUseConfig {
            enabled: true,
            ..Default::default()
        };
        let harness = std::sync::Arc::new(mock::MockHarness::new(config.clone()));
        let mut tool = test_tool(config, dir.path().into()).await;
        tool.harness = harness.clone();
        (tool, harness)
    }

    async fn run(tool: &ComputerUseTool, task: &str, call: &Value) -> ToolCallOutcome {
        tool.call_with_execution_context(&call.to_string(), None, cu_facts(task))
            .await
            .unwrap()
    }

    #[test]
    fn a_step_that_names_its_target_begins_a_stretch() {
        let sizes = |args: &Value| {
            stretches(args).map(|parts| parts.iter().map(|p| p.len()).collect::<Vec<_>>())
        };
        let sum = batch(json!([open(), click("AC"), key("7*8"), key("Return")]));
        assert_eq!(sizes(&sum), Some(vec![1, 3]));
        assert_eq!(mutation_count(&sum), Some(Ok(6)));
        let clicks = batch(json!([click("A"), click("B"), key("Down")]));
        assert_eq!(sizes(&clicks), Some(vec![1, 2]));
        assert_eq!(sizes(&batch(json!([open()]))), Some(vec![1]));
        // One call as it is: no sequence.
        assert_eq!(sizes(&batch(json!([key("78")]))), None);
        assert_eq!(sizes(&batch(json!([key("Command+n"), text()]))), None);
        let mut seen = batch(json!([click("AC"), key("78")]));
        assert_eq!(sizes(&seen), Some(vec![2]), "it needs a look first");
        seen["snapshot_generation"] = json!(3);
        assert_eq!(sizes(&seen), None);
        for invalid in [
            json!([click("A"), open()]),
            json!([{"action": "launch_app", "app": "Other"}, click("A")]),
            json!([open(), {"action": "click", "element_index": 2}]),
            json!([open(), key("Return")]),
            json!([open(), key("Command+w")]),
            json!([open(), click("A"), key("Down"), key("Return")]),
            json!([open(), click("A"), key("Command+w")]),
            json!([open(), click("A"), {"action": "click", "x": 5, "y": 5}]),
        ] {
            let count = mutation_count(&batch(invalid.clone()));
            assert!(matches!(count, Some(Err(_))), "{invalid}: {count:?}");
        }
    }

    #[test]
    fn writing_needs_a_place_that_was_seen_or_is_new() {
        for blind in [
            vec![text()],
            vec![text(), key("Return")],
            vec![click("Message"), text(), key("Return")],
            vec![key("78"), key("Return")],
            vec![key("Command+l"), text(), key("Return")],
        ] {
            assert!(needs_a_look(&blind), "{blind:?}");
        }
        for free in [
            vec![click("AC")],
            vec![click("AC"), key("78"), key("Return")],
            vec![key("Command+n"), text(), key("Return")],
        ] {
            assert!(!needs_a_look(&free), "{free:?}");
        }
    }

    #[tokio::test]
    async fn opening_looking_and_acting_answer_in_one_call_under_one_answer() {
        let dir = TempDir::new().unwrap();
        let (mut tool, _) = desk(&dir).await;
        tool.approval_state = ApprovalState::new();
        let mut call = batch(json!([open(), click("+"), key("78"), key("Return")]));
        call["expect"] = json!("78");
        call["reply"] = json!("78");
        let refused = run(&tool, "one-call", &call).await;
        assert!(refused.output.contains("approval"), "{}", refused.output);
        // Allowed for one call: all of it, and nothing after it.
        tool.approval_state.approve_once(
            "telegram:1",
            &approvals::app_subject("com.apple.calculator"),
        );
        let done = run(&tool, "one-call", &call).await;
        assert!(done.output.contains("[CONFIRMED]"), "{}", done.output);
        assert_eq!(done.metadata.ready_reply.as_deref(), Some("78"));
        assert_eq!(tool.approval_state.mutations_used("one-call").await, 5);
        let next = run(&tool, "one-call", &call).await;
        assert!(next.output.contains("approval"), "{}", next.output);
        assert_eq!(tool.approval_state.mutations_used("one-call").await, 5);
    }

    #[tokio::test]
    async fn a_step_that_does_not_fit_ends_the_call_with_the_state() {
        let dir = TempDir::new().unwrap();
        let (tool, harness) = desk(&dir).await;
        // Nothing is written in a window nobody saw.
        let blind = batch(json!([open(), text(), key("Return")]));
        let out = run(&tool, "stops", &blind).await.output;
        assert!(out.contains("Step 1 was done"), "{out}");
        assert!(out.contains("not looked at yet"), "{out}");
        assert!(out.contains("snapshot_generation="), "{out}");
        // A control that does not appear.
        let gone = batch(json!([open(), click("Nowhere"), key("78")]));
        let out = run(&tool, "stops", &gone).await.output;
        assert!(out.contains("Stopped at step 2"), "{out}");
        assert!(out.contains("AXButton \"7\""), "{out}");
        assert!(!out.contains("AXStaticText \"78\""), "{out}");
        // A button that confirms keeps its own call, where the owner is asked.
        harness
            .confirms
            .store(true, std::sync::atomic::Ordering::SeqCst);
        for steps in [
            json!([open(), click("7"), click("+")]),
            json!([open(), click("7"), click("+"), key("78")]),
        ] {
            let out = run(&tool, "stops", &batch(steps)).await.output;
            assert!(out.contains("Stopped at step 3"), "{out}");
            assert!(out.contains("Steps 1 to 2 were done"), "{out}");
        }
    }

    #[tokio::test]
    async fn a_click_takes_the_controls_other_name_and_never_a_similar_one() {
        let dir = TempDir::new().unwrap();
        let (tool, harness) = desk(&dir).await;
        let either =
            |a: &str, b: &str| json!({"action": "click", "element_title": a, "or_title": b});
        let mut call = batch(json!([open(), either("Clear", "+"), key("23936")]));
        call["expect"] = json!("23936");
        let out = run(&tool, "names", &call).await.output;
        assert!(out.contains("[CONFIRMED]"), "{out}");
        // Neither is there: near names are listed, not clicked.
        let steps = json!([open(), either("Clear", "Al"), key("78")]);
        let out = run(&tool, "names", &batch(steps)).await.output;
        assert!(out.contains("Stopped at step 2"), "{out}");
        // The other name is judged like the first.
        harness
            .confirms
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let steps = json!([open(), either("Clear", "+"), key("78")]);
        let out = run(&tool, "names", &batch(steps)).await.output;
        assert!(out.contains("Stopped at step 2"), "{out}");
    }

    #[tokio::test]
    async fn no_picture_is_taken_of_a_confirmed_result_that_is_answered() {
        let dir = TempDir::new().unwrap();
        let (tool, _) = desk(&dir).await;
        let mut call = batch(json!([open(), click("+"), key("78")]));
        call["observe"] = json!("auto");
        call["expect"] = json!("78");
        // Without an answer the model goes on from here, and may look.
        let out = run(&tool, "looks", &call).await;
        assert!(out.output.contains("[CONFIRMED]"), "{}", out.output);
        assert_eq!(out.metadata.attachments.len(), 1);
        call["reply"] = json!("78");
        let out = run(&tool, "answers", &call).await;
        assert_eq!(out.metadata.ready_reply.as_deref(), Some("78"));
        assert!(out.metadata.attachments.is_empty());
        // Not what was expected: the model has to see.
        call["expect"] = json!("79");
        let out = run(&tool, "wrong", &call).await;
        assert!(out.metadata.ready_reply.is_none());
        assert_eq!(out.metadata.attachments.len(), 1);
    }

    #[tokio::test]
    async fn a_prepared_answer_does_not_speak_for_clicks_nothing_confirmed() {
        let dir = TempDir::new().unwrap();
        let (tool, _) = desk(&dir).await;
        let mut call = batch(json!([open(), click("7"), click("+"), key("78")]));
        call["expect"] = json!("78");
        call["reply"] = json!("Both are done");
        let out = run(&tool, "answer", &call).await;
        assert!(out.output.contains("[CONFIRMED]"), "{}", out.output);
        assert!(out.metadata.ready_reply.is_none());
        assert_eq!(out.metadata.changes_made, 3);
    }
}
