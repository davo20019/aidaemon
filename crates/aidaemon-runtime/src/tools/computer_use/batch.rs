//! Small, same-window sequences. Only a readiness probe may be repeated.
//! No nested tool calls, launches or arbitrary shortcuts. One click may come
//! first, to open the item to write in, never on a confirming button. A batch may
//! press Return once, last, in the field it just wrote or after a calculation:
//! the same input, under the same app approval, as a `press_key` call of its own.
use super::*;
use harness::{BatchInput, BatchStep, Submission};
use std::time::Duration;
use tokio::time::Instant;

pub(super) const MAX_STEPS: usize = 8;
/// Keys of a calculation, which type themselves and no more.
fn calculates(key: u8) -> bool {
    key.is_ascii_digit() || b"+-*/=.".contains(&key)
}

/// Exact names of the keys that move a view or a selection.
fn navigates(key: &str) -> bool {
    matches!(
        key,
        "Up" | "Down" | "Left" | "Right" | "PageUp" | "PageDown" | "Home" | "End"
    )
}

fn calculation(step: &BatchStep) -> bool {
    matches!(step, BatchStep::Key(key) if key.bytes().all(calculates))
}

/// The longest plan once runs of keys are spelled out.
const MAX_EXPANDED_STEPS: usize = 16;

/// A batch of one click or key that a batch does not take is that call: it is
/// judged, asked about and run as if it had been made on its own.
pub(super) fn alone(args: &Value) -> Option<Value> {
    if args["action"] != "batch" || parses(args) || sequence::mutation_count(args).is_some() {
        return None;
    }
    let [step] = args["actions"].as_array()?.as_slice() else {
        return None;
    };
    let step = step.as_object()?;
    let own: &[&str] = match step.get("action")?.as_str()? {
        "click" => &[
            "element_index",
            "element_title",
            "element_role",
            "occurrence",
        ],
        "press_key" => &["key"],
        _ => return None,
    };
    let mut call = args.as_object()?.clone();
    // Named twice, or with something else besides: which one is not a guess.
    if step.len() < 2
        || step
            .keys()
            .any(|k| k != "action" && (!own.contains(&k.as_str()) || call.contains_key(k)))
    {
        return None;
    }
    for name in ["actions", "expect", "reply"] {
        call.remove(name);
    }
    if call
        .get("observe")
        .is_some_and(|observe| observe == "changes")
    {
        call.insert("observe".into(), "tree".into());
    }
    call.extend(step.clone());
    Some(Value::Object(call))
}

/// Whether this is a batch in one window as it stands.
pub(super) fn parses(args: &Value) -> bool {
    parse(args).is_ok()
}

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
    for (at, item) in steps.iter().enumerate() {
        // Exact tool protocol tokens. Validate every field before any input.
        let fields = item.as_object().ok_or("Expected an action object")?;
        let action = required_str(item, "action")?;
        if action == "click" {
            let target = [
                "action",
                "element_index",
                "element_title",
                "or_title",
                "element_role",
                "occurrence",
            ];
            if !plan.is_empty()
                || optional_generation(args).is_none()
                || fields.len() < 2
                || !fields.keys().all(|name| target.contains(&name.as_str()))
            {
                return Err(
                    "A click must come first, name an element and have the snapshot_generation \
                     of the latest get_app_state"
                        .into(),
                );
            }
            plan.extend([BatchStep::Open(item.clone()), BatchStep::WaitNew]);
            continue;
        }
        // Typing into a named field: the same guards as `set_value`.
        let named = action == "type_text" && fields.contains_key("element_index");
        let arity = if action == "set_value" || named { 3 } else { 2 };
        if fields.len() != arity {
            return Err("Unexpected batch step arguments".into());
        }
        let step = match action.as_str() {
            "press_key" => {
                let key = required_str(item, "key")?;
                // What follows a click says what it was for. Text waits for a
                // new item's empty field; keys go to the app itself, and the
                // desktop refuses them while a text field has the focus.
                if at == 1
                    && matches!(plan.as_slice(), [BatchStep::Open(_), _])
                    && (navigates(&key) || (!key.is_empty() && key.bytes().all(calculates)))
                {
                    plan.pop();
                }
                match key.as_str() {
                    "Command+f" if plan.is_empty() => BatchStep::Find,
                    "Command+n" if plan.is_empty() => {
                        plan.push(BatchStep::New);
                        BatchStep::WaitNew
                    }
                    "Command+l" if plan.is_empty() => {
                        plan.push(BatchStep::Address);
                        BatchStep::WaitAddress
                    }
                    "Command+t" if plan.is_empty() => {
                        plan.push(BatchStep::NewTab);
                        BatchStep::WaitNewTab
                    }
                    // A new tab has its address field in focus already.
                    "Command+l" if matches!(plan.last(), Some(BatchStep::WaitNewTab)) => continue,
                    "Command+a" => BatchStep::SelectAll,
                    "Return" if plan.last().is_some_and(calculation) => BatchStep::Enter,
                    "Return" => BatchStep::Submit,
                    "Tab"
                        if plan
                            .last()
                            .is_some_and(|s| s.writes_text() || *s == BatchStep::WaitMoved) =>
                    {
                        plan.push(BatchStep::Tab);
                        BatchStep::WaitMoved
                    }
                    "Tab" => {
                        return Err("Tab in a batch goes from a field this batch wrote in".into());
                    }
                    _ if navigates(&key) => BatchStep::Key(key),
                    // A calculation typed in order: one step for the model
                    // to write, one key press each to send.
                    _ if !key.is_empty() && key.bytes().all(calculates) => {
                        if matches!(plan.last(), Some(BatchStep::Find)) {
                            return Err(
                                "Command+f must be followed by wait_for AXSearchField".into()
                            );
                        }
                        if plan.len() + key.len() > MAX_EXPANDED_STEPS {
                            return Err("Too many keys for one batch".into());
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
            _ if named || action == "set_value" => {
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
                    value: single_line(&item[if named { "text" } else { "value" }])?,
                    empty: named,
                }
            }
            // These already wait for the text field, and a Return between two
            // texts is checked in it.
            "wait_for"
                if (matches!(
                    plan.last(),
                    Some(BatchStep::WaitNew | BatchStep::WaitAddress | BatchStep::WaitNewTab)
                ) || (plan.last() == Some(&BatchStep::Submit)
                    && steps
                        .get(at + 1)
                        .is_some_and(|next| next["action"] == "type_text")))
                    && matches!(
                        item["element_role"].as_str(),
                        Some("AXTextField" | "AXTextArea")
                    ) =>
            {
                continue;
            }
            "wait_for" => match item["element_role"].as_str() {
                Some("AXSearchField") => BatchStep::WaitSearch,
                Some("AXTextField") => BatchStep::WaitText(Some("AXTextField")),
                Some("AXTextArea") => BatchStep::WaitText(Some("AXTextArea")),
                _ => return Err("Expected a text or search field role".into()),
            },
            // All of the address is selected.
            "replace_text" | "type_text"
                if matches!(
                    plan.last(),
                    Some(BatchStep::WaitAddress | BatchStep::WaitNewTab)
                ) =>
            {
                BatchStep::InsertText(single_line(&item["text"])?)
            }
            "replace_text" => {
                if matches!(plan.last(), Some(BatchStep::Find)) {
                    return Err("Command+f must be followed by wait_for AXSearchField".into());
                }
                let text = written(&item["text"])?;
                plan.push(BatchStep::SelectAll);
                BatchStep::ReplaceText(text)
            }
            "type_text" => {
                let text = match plan.last() {
                    // The Return before it goes on in the same field.
                    Some(BatchStep::Submit) => {
                        plan.pop();
                        plan.push(BatchStep::AddLine(written(&item["text"])?));
                        continue;
                    }
                    Some(BatchStep::WaitSearch) => single_line(&item["text"])?,
                    _ => written(&item["text"])?,
                };
                match plan.last() {
                    Some(BatchStep::SelectAll) => BatchStep::ReplaceText(text),
                    // The new field is empty, so its whole value is this text.
                    Some(BatchStep::WaitNew) => {
                        plan.push(BatchStep::SelectAll);
                        BatchStep::ReplaceText(text)
                    }
                    Some(BatchStep::WaitText(_)) => BatchStep::InsertText(text),
                    Some(BatchStep::WaitMoved) => {
                        plan.push(BatchStep::WaitEmpty);
                        BatchStep::InsertText(text)
                    }
                    // The caller saw this window: its field in focus. Dispatch
                    // holds the batch to the state the caller saw last.
                    None => {
                        plan.push(BatchStep::WaitText(None));
                        BatchStep::InsertText(text)
                    }
                    Some(BatchStep::WaitSearch) => BatchStep::TypeSearch(text),
                    _ => {
                        return Err(
                            "Batch typing needs a target: start with Command+n, a click or \
                             wait_for, or type_text first"
                                .into(),
                        );
                    }
                }
            }
            _ => return Err("Unsupported batch step".into()),
        };
        // A search that Return sends goes in as an edit, which says what the
        // field holds before the key.
        if step == BatchStep::Submit
            && let Some(BatchStep::TypeSearch(text)) = plan.last()
        {
            let text = text.clone();
            plan.pop();
            plan.extend([BatchStep::SelectAll, BatchStep::ReplaceText(text)]);
        }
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
    if let [Address | NewTab, rest @ ..] = plan.as_slice()
        && !matches!(
            rest,
            [WaitAddress | WaitNewTab, InsertText(_)]
                | [WaitAddress | WaitNewTab, InsertText(_), Submit]
        )
    {
        return Err("After Command+l or Command+t, batch only the address and then Return".into());
    }
    // Keys for the app itself, after a click or not. Return follows only a
    // calculation: after a move it would open what nobody has looked at.
    let keys = match plan.as_slice() {
        [Open(_), keys @ ..] => keys,
        keys => keys,
    };
    let (allowed, typed): (fn(&BatchStep) -> bool, _) = match keys {
        [typed @ .., Enter] => (calculation, typed),
        typed => (|s| matches!(s, Key(_)), typed),
    };
    if !typed.is_empty() && typed.iter().all(allowed) {
        return Ok(plan);
    }
    if plan.contains(&Enter) {
        return Err("Return must come last, after nothing but the calculation".into());
    }
    let (new, rest) = match plan.as_slice() {
        [Address | NewTab, WaitAddress | WaitNewTab, rest @ ..] => (false, rest),
        [New | Open(_), WaitNew, rest @ ..] => (true, rest),
        rest => (false, rest),
    };
    let (submit, edit) = match rest {
        [edit @ .., Submit] => (true, edit),
        edit => (false, edit),
    };
    // Lines after the first belong to one text written where the focus is.
    let lines = edit
        .iter()
        .rev()
        .take_while(|s| matches!(s, AddLine(_)))
        .count();
    let edit = &edit[..edit.len() - lines];
    if lines > 0
        && !matches!(
            edit,
            [SelectAll, ReplaceText(_)]
                | [WaitText(_), SelectAll, ReplaceText(_)]
                | [WaitText(_), InsertText(_)]
        )
    {
        return Err(
            "Return and more text can follow only a text typed where the focus is or in a new \
             item"
                .into(),
        );
    }
    // Fields written one after another, with Tab between them.
    let edit = match edit.iter().position(|s| *s == Tab) {
        Some(at) => {
            let (first, rest) = edit.split_at(at);
            if submit {
                return Err(
                    "Return submits one text. After Tab, send with a call of its own".into(),
                );
            }
            if first.iter().filter(|s| s.writes_text()).count() != 1
                || !matches!(rest.last(), Some(InsertText(_)))
                || !rest
                    .iter()
                    .all(|s| matches!(s, Tab | WaitMoved | WaitEmpty | InsertText(_)))
            {
                return Err(
                    "With Tab, batch only type_text, Tab, type_text and so on, ending in text"
                        .into(),
                );
            }
            first
        }
        None => edit,
    };
    if new && !matches!(edit, [SelectAll, ReplaceText(_)]) {
        return Err("After Command+n or a click, batch only type_text, then Return or Tab to the next field. After a click, plain keys can follow instead".into());
    }
    if submit && edit.iter().filter(|s| s.writes_text()).count() != 1 {
        return Err("Return must come last, right after the one text it submits".into());
    }
    match edit {
        [SelectAll, ReplaceText(_)]
        | [WaitText(_) | WaitSearch, SelectAll, ReplaceText(_)]
        | [Find, WaitSearch, SelectAll, ReplaceText(_)]
        | [WaitText(_), InsertText(_)]
        | [InsertText(_)] => {}
        _ if edit.iter().all(|s| matches!(s, SetField { .. })) => {}
        [Scroll { horizontal, .. }, ..]
            if edit
                .iter()
                .all(|s| matches!(s, Scroll { horizontal: h, .. } if h == horizontal)) => {}
        _ if edit
            .iter()
            .all(|s| matches!(s, Key(_) | Find | WaitSearch | TypeSearch(_)))
            && !edit.iter().all(BatchStep::probe) => {}
        _ => {
            return Err(
                "Use a separate batch for focused editing, indexed form edits or scrolling".into(),
            );
        }
    }
    if plan.iter().any(BatchStep::writes_text)
        && !plan.contains(&Tab)
        && !goes_to_page(&plan)
        && searched_text(&plan).is_none()
        && let Some(expect) = expected(args)
        && !puts_in(&plan, expect)
        // What was in the field before is known only once it is read back.
        && (plan.contains(&Submit) || !plan.iter().any(|s| matches!(s, InsertText(_))))
    {
        return Err("With text, expect must be part of the text written".into());
    }
    Ok(plan)
}

/// Whether what the plan writes contains `text`. Every written text is read
/// back whole, so any part of it is proven.
fn puts_in(plan: &[BatchStep], text: &str) -> bool {
    plan.iter()
        .filter_map(BatchStep::text)
        .any(|written| written.contains(text) || with_lines(written, plan).contains(text))
}

/// Whether the plan opens an address: what it expects is on the page then,
/// not in the field.
fn goes_to_page(plan: &[BatchStep]) -> bool {
    matches!(
        plan,
        [
            BatchStep::Address | BatchStep::NewTab,
            ..,
            BatchStep::Submit
        ]
    )
}

/// The text a plan looks for with Command+f. What it expects is in what the
/// app shows, not in the search field.
fn searched_text(plan: &[BatchStep]) -> Option<&str> {
    use BatchStep::*;
    match plan {
        [Find, WaitSearch, SelectAll, ReplaceText(text)]
        | [Find, WaitSearch, SelectAll, ReplaceText(text), Submit]
        | [Find, WaitSearch, TypeSearch(text)] => Some(text),
        _ => None,
    }
}

/// The whole value a focused edit leaves in its field.
fn edit_text(plan: &[BatchStep]) -> Option<&str> {
    plan.iter().find_map(|s| match s {
        BatchStep::ReplaceText(text) => Some(text.as_str()),
        _ => None,
    })
}

/// The whole value of the field after a replacement and the lines added to it.
fn whole_text(plan: &[BatchStep]) -> Option<String> {
    Some(with_lines(edit_text(plan)?, plan))
}

/// `first` and the lines a plan adds to it.
fn with_lines(first: &str, plan: &[BatchStep]) -> String {
    let mut whole = first.to_owned();
    for step in plan {
        if let BatchStep::AddLine(line) = step {
            whole.push('\n');
            whole.push_str(line);
        }
    }
    whole
}

/// The text a plan submits with Return.
fn submitted_text(plan: &[BatchStep]) -> Option<&str> {
    use BatchStep::*;
    match plan {
        [
            ..,
            ReplaceText(text) | InsertText(text) | AddLine(text) | SetField { value: text, .. },
            Submit,
        ] => Some(text),
        _ => None,
    }
}

/// Whether the plan writes or submits in what is already open. That must be
/// a window the caller has seen: a message must not go to a conversation
/// nobody looked at.
fn needs_seen_window(plan: &[BatchStep]) -> bool {
    use BatchStep::*;
    !matches!(plan.first(), Some(New | NewTab))
        && (plan.contains(&WaitText(None))
            || plan.contains(&Submit)
            || plan.contains(&Enter)
            || plan.iter().any(|s| matches!(s, AddLine(_))))
}

/// The separate changes a finished plan made: opening an item is one, and so
/// is each text written, Return included. Keys and scrolls together are one.
fn changes(plan: &[BatchStep]) -> usize {
    let opened = matches!(
        plan.first(),
        Some(BatchStep::New | BatchStep::NewTab | BatchStep::Open(_))
    );
    let written = plan
        .iter()
        .filter(|s| s.writes_text() || matches!(s, BatchStep::AddLine(_)))
        .count();
    (usize::from(opened) + written).max(1)
}

/// Text for a field, which may have several lines: it is set as the field's
/// value, so a line break is never a Return key that sends half of it.
fn written(value: &Value) -> Result<String, String> {
    let text = value.as_str().unwrap_or_default().replace("\r\n", "\n");
    single_line(&text.replace('\n', " ").into()).map_err(|_| {
        "Expected text up to 1024 bytes. Write longer text with type_text".to_string()
    })?;
    Ok(text)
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
        && (plan.contains(&BatchStep::New)
            || plan.contains(&BatchStep::NewTab)
            || !plan
                .iter()
                .any(|s| s.writes_text() || matches!(s, BatchStep::Scroll { .. })))
}

pub(super) fn mutation_count(args: &Value) -> Result<u32, String> {
    if let Some(sequence) = sequence::mutation_count(args) {
        return sequence;
    }
    let plan = parse(args)?;
    // A line is the Return key and its text.
    let lines = plan
        .iter()
        .filter(|s| matches!(s, BatchStep::AddLine(_)))
        .count();
    let inputs = (plan.iter().filter(|s| !s.probe()).count() + lines) as u32;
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
/// The same for a page that has to load first.
const PAGE_WAIT: Duration = Duration::from_secs(6);
/// How long a click has to take away the text the keys after it should bring.
const CLEAR_WAIT: Duration = Duration::from_millis(500);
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

/// The prepared answer once the app shows the result as `shown`. An answer
/// that is the expected text itself was written before anyone saw it, so it
/// becomes what the app shows. Any other wording is the model's own.
fn answer(args: &Value, shown: Option<&str>) -> Option<String> {
    let reply = prepared_reply(args)?;
    match shown {
        Some(shown) if expected(args).is_some_and(|text| text.trim() == reply.trim()) => {
            Some(shown.to_string())
        }
        _ => Some(reply),
    }
}

/// What a batch that wrote nothing, or opened an address, led to. `None` if
/// it was for something else.
fn led_to<'a>(
    page: bool,
    submitted: Option<&'a str>,
    writes: bool,
    expect: Option<&'a str>,
    before: &AppSnapshot,
    after: &AppSnapshot,
) -> Option<Readback<'a>> {
    match expect {
        _ if page => Some(Readback::page(submitted, expect, before, after)),
        Some(text) if submitted.is_none() && !writes => {
            Some(Readback::display(text, before, after))
        }
        _ => None,
    }
}

// Only the verifier can select the completed-read guidance. A label in an
// application window can contain arbitrary text, including our own markers.
const VERIFIED_NEXT: &str = "\n[NEXT] Verification complete for this result. If this settles the request, \
    answer now from the verified value. No additional get_app_state is needed for it.";

enum Readback<'a> {
    /// The page an address opened.
    Opened(String),
    Display(&'a str),
    /// The search field holds what was looked for, and the app shows this.
    Found(&'a str),
    Replacement(&'a str),
    Fields(usize),
    /// A field that held text before the edit holds this now.
    Holds(&'a str),
    /// The edit is right, and its field does not hold what was expected.
    Lacks(&'a str),
    Tabbed(usize),
    Submitted(&'a str, Submission),
    Unchanged(&'a str),
    Missing(&'a str),
    Observation,
}

/// Whether a page that was just opened shows `text`: on the page or as its
/// title.
fn page_shows(snapshot: &AppSnapshot, text: &str) -> bool {
    snapshot.displays(text)
        // Until a page is there, a browser's title is the address typed.
        || (snapshot.page.is_some()
            && types::display_text(&snapshot.window_title).contains(text.trim()))
}

/// Whether the window shows the page `typed` names, however either is
/// written (`example.com` opens `https://www.example.com/`).
fn at_address(snapshot: &AppSnapshot, typed: &str) -> bool {
    fn plain(address: &str) -> &str {
        let address = address.trim();
        let address = address.split_once("://").map_or(address, |(_, rest)| rest);
        let address = address.split('#').next().unwrap_or_default();
        address
            .strip_prefix("www.")
            .unwrap_or(address)
            .trim_end_matches('/')
    }
    !plain(typed).is_empty()
        && snapshot
            .page
            .as_deref()
            .is_some_and(|page| plain(page) == plain(typed))
}

impl<'a> Readback<'a> {
    /// What opening `address` led to. The page it left may have shown the
    /// same text; the address tells the two apart.
    fn page(
        address: Option<&'a str>,
        expect: Option<&'a str>,
        before: &AppSnapshot,
        after: &AppSnapshot,
    ) -> Self {
        let there = address.is_some_and(|address| at_address(after, address));
        match expect {
            Some(text) if !page_shows(after, text) => Self::Missing(text),
            Some(text) if there || !page_shows(before, text) => Self::Display(text),
            Some(text) => Self::Unchanged(text),
            None if there => Self::Opened(after.page.clone().unwrap_or_default()),
            None => Self::Observation,
        }
    }

    fn display(text: &'a str, before: &AppSnapshot, after: &AppSnapshot) -> Self {
        match (before.displays(text), after.displays(text)) {
            (false, true) => Self::Display(text),
            (true, true) => Self::Unchanged(text),
            (_, false) => Self::Missing(text),
        }
    }

    /// What a search led to. It adds nothing to what the app shows, so text
    /// that was there before counts.
    fn search(shown: &'a str, after: &AppSnapshot) -> Self {
        match after.displays(shown) {
            true => Self::Found(shown),
            false => Self::Missing(shown),
        }
    }

    fn confirmed(&self) -> bool {
        matches!(
            self,
            Self::Display(_)
                | Self::Found(_)
                | Self::Opened(_)
                | Self::Replacement(_)
                | Self::Fields(_)
                | Self::Holds(_)
                | Self::Submitted(_, Submission::Shown)
        )
    }

    fn summary(&self) -> String {
        match self {
            Self::Opened(page) => format!("[CONFIRMED] The window shows the page {page}"),
            Self::Display(text) => format!("[CONFIRMED] Newly displayed value = {text:?}"),
            Self::Found(text) => format!(
                "[CONFIRMED] The search field holds what was searched for, and the app shows {text:?}"
            ),
            Self::Replacement(text) => format!(
                "[CONFIRMED] Complete focused field value read back after replacement = {text:?}"
            ),
            Self::Fields(n) => {
                format!("[CONFIRMED] Full values of all {n} edited fields matched on readback.")
            }
            Self::Holds(text) => {
                format!("[CONFIRMED] The text was written, and its field now holds {text:?}")
            }
            Self::Lacks(text) => format!(
                "[NOT CONFIRMED] The text was written and read back, but its field does not hold \
                 {text:?}. Do not write it again. Judge by the state below."
            ),
            Self::Tabbed(n) => format!(
                "[NOT CONFIRMED] Each of the {n} texts was in its field right after it was typed. \
                 An app may change a field when Tab leaves it (a recipient, a date): check the \
                 fields in the state below."
            ),
            Self::Submitted(text, Submission::Shown) => format!(
                "[CONFIRMED] Return submitted {text:?}: its field is empty again and the app now shows it."
            ),
            Self::Submitted(_, Submission::Taken) => {
                "[NOT CONFIRMED] Return was pressed and the field no longer holds the text, but \
                 the app does not show it as sent. Check the state below. Do not send it again \
                 unless it is missing there."
                    .into()
            }
            Self::Submitted(_, Submission::Held) => {
                "[NOT CONFIRMED] Return was pressed and the field still holds the text. A search \
                 or address field keeps it; a message was not sent. Judge by the state below."
                    .into()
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
    steps: std::ops::Range<usize>,
    timeout: Duration,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    for i in steps {
        let step = &plan[i];
        let result = loop {
            if Instant::now() >= deadline {
                let on = input.waits_on().map(|on| format!(". {on}"));
                break Err(format!(
                    "Timed out waiting for the expected UI{}",
                    on.unwrap_or_default()
                ));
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
        let mut plan = parse(args)?;
        let mut generation = optional_generation(args);
        let app = required_str(args, "app")?;
        if app.trim().is_empty() {
            return Err("Batch requires an explicit app".into());
        }
        let resolved = self.resolve_app(&app).await?;
        let key = self.snapshot_key(&resolved.bundle_id, ctx);
        if matches!(plan.first(), Some(BatchStep::Address | BatchStep::NewTab))
            && !types::is_browser_bundle(&resolved.bundle_id)
        {
            return Err("Only a web browser takes Command+l or Command+t in a batch".into());
        }
        let seat = self.seats.of(&ctx.session_id);
        let _turn = self.app_turn(&seat, &resolved, ctx).await?;
        let mut cache = seat.cache.lock().await;
        if generation.is_none() && needs_seen_window(&plan) {
            // The state this task saw last. Any input since has dropped it.
            generation = cache.current_generation(&key);
            if generation.is_none() {
                // Nothing is sent to a window nobody looked at. The look comes
                // back with the refusal, so it costs no call of its own.
                let mut look = ctx.clone();
                look.target = Some(resolved.clone());
                look.capture_image = false;
                self.ensure_action_approvals(
                    &look,
                    args,
                    &app,
                    ComputerActionKind::GetAppState,
                    Some(&resolved.bundle_id),
                    Some(&resolved.name),
                    ActionClass::Observation,
                    None,
                )
                .await?;
                let seen = self
                    .harness
                    .get_app_state(&resolved.bundle_id, &look, &mut cache)
                    .await?;
                return Err(format!(
                    "Nothing was typed or sent: this window had not been looked at yet. Its \
                     state is below. If it is the right place, send the same batch again with \
                     snapshot_generation={}.\n{}",
                    seen.generation,
                    format_full_tree(&seen)
                ));
            }
        }
        if let Some(generation) = generation {
            let snapshot = cache.validate_generation(&key, generation)?;
            if snapshot.generation != generation || snapshot.pid != resolved.pid {
                return Err(
                    "Batch requires the exact current app snapshot. Call get_app_state.".into(),
                );
            }
        }
        let opens = match (plan.first(), generation) {
            (Some(BatchStep::Open(target)), Some(generation)) => {
                let index = resolve_target_index(target, &cache, &key, generation)?
                    .ok_or("Name the element to click")?;
                let element = cache.element_by_index(&key, generation, index)?.clone();
                // Confirming, unknown and secure targets keep their own call,
                // where the owner is asked.
                if classify_target(ComputerActionKind::Click, Some(&element))
                    != ActionClass::LocalMutation
                {
                    return Err("This click cannot be in a batch. Click it on its own.".into());
                }
                Some(element)
            }
            _ => None,
        };
        // Clicking a field to write in it is writing in that field.
        if let Some(field) = opens.as_ref().filter(|e| policy::is_text_input_element(e)) {
            let text = edit_text(&plan).ok_or("Nothing to write")?.to_owned();
            // Typing must not write over a draft; replacing was asked to.
            let replaces = args["actions"]
                .as_array()
                .is_some_and(|steps| steps.iter().any(|s| s["action"] == "replace_text"));
            // In place of the click, the wait, the selection and the text.
            plan.splice(
                ..4,
                [BatchStep::SetField {
                    index: field.index,
                    value: text,
                    empty: !replaces,
                }],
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
        let mut bound = ctx.clone();
        bound.target = Some(resolved.clone());
        // Editors and scroll panes must already own focus. Do not bring a
        // different document forward to make an edit possible.
        if generation.is_none() {
            let mut look = bound.clone();
            look.capture_image = false;
            look.image_required = false;
            if needs_activation(&plan, args) && !self.harness.works_behind(&resolved) {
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
        let mut input = self.harness.begin_batch(
            &resolved,
            &before,
            // Another agent may have come forward since the activation.
            generation.is_some() || needs_activation(&plan, args),
        )?;
        let fields = form_targets(&plan, &before)?;
        if !fields.is_empty() {
            input.bind_fields(&fields)?;
        } else if let Some(element) = &opens {
            input.bind_open(element)?;
        }
        let edits = plan.iter().filter(|s| s.writes_text()).count();
        self.input_begins();
        let timeout = self.config.action_timeout();
        // A repeated calculation: its result shows already. Once the click
        // has cleared it, showing it again is new.
        let shown = expected(args).filter(|text| {
            matches!(plan.as_slice(), [BatchStep::Open(_), BatchStep::Key(_), ..])
                && before.displays(text)
        });
        let mut cleared = None;
        let mut next = 0;
        if let Some(text) = shown {
            next = 1;
            run(input.as_mut(), &plan, 0..next, timeout).await?;
            let mut look = bound.clone();
            look.capture_image = false;
            look.image_required = false;
            let deadline = Instant::now() + CLEAR_WAIT;
            loop {
                let now = self
                    .harness
                    .get_app_state(&resolved.bundle_id, &look, &mut cache)
                    .await
                    .map_err(|e| {
                        format!(
                            "The click was made and no key was pressed: {e}. Inspect before \
                             retrying."
                        )
                    })?;
                // The keys make this state old too.
                cache.invalidate(&key);
                if !now.displays(text) {
                    cleared = Some(now);
                    break;
                }
                if Instant::now() >= deadline {
                    break;
                }
                tokio::time::sleep(EXPECT_POLL).await;
            }
        }
        run(input.as_mut(), &plan, next..plan.len(), timeout).await?;
        let refresh_failed = |e: String| {
            format!("All batch inputs were sent, refresh failed: {e}. Inspect before retrying.")
        };
        let edit_failed = |e: &str| {
            format!("Input was attempted. {e}. Inspect before retrying. Do not replay the batch.")
        };
        let page = goes_to_page(&plan);
        let submitted = submitted_text(&plan);
        let searched = searched_text(&plan);
        let expect = match searched {
            // The text looked for, unless something beside it is expected.
            Some(text) => expected(args)
                .filter(|expect| !text.contains(expect))
                .or(Some(text)),
            None => expected(args).filter(|_| edits == 0 || page),
        };
        let awaited = submitted.is_some()
            || match searched {
                Some(_) => expect != searched,
                None => expect.is_some(),
            };
        // A display can redraw later. The last tree read *is* the fresh
        // observation. Only a requested image requires a separate capture.
        let mut read = bound.clone();
        if awaited {
            read.capture_image = false;
        }
        // The answer is written, so once its result is confirmed nobody
        // looks at a picture of it.
        let writes = edits > 0 || searched.is_some();
        let start = cleared.as_ref().unwrap_or(&before);
        let answered = prepared_reply(args).is_some()
            && !self.config.mirror_screenshots_to_channel
            && !self.harness.screen_is_locked()
            && !self
                .pins
                .has_unverified_coordinate_click(&ctx.task_id)
                .await;
        let deadline = Instant::now()
            + match page {
                true => PAGE_WAIT,
                false => EXPECT_WAIT,
            };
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
            if awaited && !read.capture_image {
                let arrived = match expect {
                    Some(text) if page => page_shows(&snapshot, text),
                    Some(text) => snapshot.displays(text),
                    None if page => submitted.is_some_and(|typed| at_address(&snapshot, typed)),
                    None => input.submission(&snapshot) == Submission::Shown,
                };
                if !arrived && Instant::now() < deadline {
                    tokio::time::sleep(EXPECT_POLL).await;
                    continue;
                }
                let done = answered
                    && led_to(page, submitted, writes, expect, start, &snapshot)
                        .is_some_and(|result| result.confirmed());
                if bound.capture_image && !done {
                    read.capture_image = true;
                    continue;
                }
            }
            break snapshot;
        };
        drop(cache);
        let whole = whole_text(&plan);
        let shown = expect.and_then(|text| after.shown_as(text));
        let as_shown = shown.as_deref().or(expect);
        let checked = if let Some(result) = led_to(page, submitted, writes, as_shown, start, &after)
        {
            result
        } else if let (Some(text), Some(_)) = (expect, searched)
            // Return in a search may also open what it found.
            && (submitted.is_none() || input.submission(&after) == Submission::Held)
        {
            if edits > 0 && submitted.is_none() {
                input.verify_edits(edits).map_err(|e| edit_failed(&e))?;
            }
            match Readback::search(text, &after) {
                // Nobody said that the app shows the text just so.
                Readback::Missing(_) if expect == searched => Readback::Observation,
                read => read,
            }
        } else if let Some(text) = submitted {
            Readback::Submitted(text, input.submission(&after))
        } else if edits > 0 {
            input.verify_edits(edits).map_err(|e| edit_failed(&e))?;
            // A full replacement has an exact, bounded result. Never present
            // inserted text as the entire field or echo surrounding private text.
            match (expected(args), whole.as_deref()) {
                _ if plan.contains(&BatchStep::Tab) => Readback::Tabbed(edits),
                (Some(text), _) if !puts_in(&plan, text) => match input.field_holds(text) {
                    true => Readback::Holds(text),
                    false => Readback::Lacks(text),
                },
                (_, Some(text)) => Readback::Replacement(text),
                _ => Readback::Fields(edits),
            }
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
        let reported = match &checked {
            Readback::Display(text) | Readback::Replacement(text) | Readback::Holds(text) => {
                Some(text.to_string())
            }
            _ if !plan.is_empty()
                && plan
                    .iter()
                    .all(|s| calculation(s) || *s == BatchStep::Enter) =>
            {
                after.new_number(&before)
            }
            _ => None,
        };
        let found = match generation {
            Some(_) => String::new(),
            // The page it left says nothing about the one it went to.
            None if page => format!("[before this input] window_title={}\n", before.window_title),
            None => types::format_display_before(&before),
        };
        let around = match (as_shown, &checked) {
            (Some(text), Readback::Display(_)) if page => types::format_around(&after, text),
            (Some(text), Readback::Found(_)) => types::format_around(&after, text),
            _ => String::new(),
        };
        let body = format!(
            "Completed {} batch steps and get_app_state after input (fresh snapshot {}).\n{}\n{around}{found}{}",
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
        outcome.metadata.changes_made = changes(&plan);
        outcome.metadata.unconfirmed =
            !checked.confirmed() && !matches!(checked, Readback::Observation);
        outcome.metadata.value = Some(reported.unwrap_or_default());
        if settled && !self.harness.screen_is_locked() {
            outcome.metadata.ready_reply = answer(args, shown.as_deref());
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
        assert_eq!(
            parse(&digits("2.5+7=")).unwrap(),
            ["2", ".", "5", "+", "7", "="].map(|key| BatchStep::Key(key.into()))
        );
        for invalid in ["7", "", "7a", "Shift+7", "12345678901234567"] {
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
    fn return_between_texts_goes_on_in_the_same_field() {
        let text = |t: &str| json!({"action":"type_text","text":t});
        let key = |k: &str| json!({"action":"press_key","key":k});
        let wait = json!({"action":"wait_for","element_role":"AXTextArea"});
        let both = "one\ntwo";
        let call = |steps: Value| json!({"actions":steps,"expect":both});
        let new = call(json!([
            key("Command+n"),
            wait,
            text("one"),
            key("Return"),
            wait,
            text("two")
        ]));
        let plan = parse(&new).unwrap();
        assert_eq!(plan.last(), Some(&BatchStep::AddLine("two".into())));
        assert_eq!(whole_text(&plan).as_deref(), Some(both));
        assert!(!needs_seen_window(&plan) && submitted_text(&plan).is_none());
        // The new item, each text and the Return key.
        assert_eq!(changes(&plan), 3);
        assert_eq!(
            mutation_count(&new).unwrap(),
            mutation_count(&json!({"actions":[key("Command+n"),text("one")]})).unwrap() + 2
        );
        // In an open window it is Return in a place that must have been seen.
        let open = parse(&call(json!([
            wait,
            text("one"),
            key("Return"),
            text("two"),
            key("Return")
        ])))
        .unwrap();
        assert!(needs_seen_window(&open));
        assert_eq!(submitted_text(&open), Some("two"));
        for refused in [
            json!([key("Command+t"), text("one"), key("Return"), text("two")]),
            json!([key("Command+f"), {"action":"wait_for","element_role":"AXSearchField"},
                text("one"), key("Return"), text("two")]),
            json!([
                key("Command+n"),
                text("one"),
                key("Tab"),
                text("x"),
                key("Return"),
                text("two")
            ]),
            json!([key("Command+n"), text("one"), key("Return"), key("Down")]),
            json!([key("78"), key("Return"), text("two")]),
        ] {
            assert!(parse(&json!({"actions":refused})).is_err(), "{refused}");
        }
    }

    #[test]
    fn an_insertion_may_expect_what_its_field_held_before() {
        let wait = json!({"action":"wait_for","element_role":"AXTextArea"});
        let text = json!({"action":"type_text","text":"two"});
        let send = json!({"action":"press_key","key":"Return"});
        let plan = parse(&json!({"actions":[wait,text],"expect":"one\ntwo"})).unwrap();
        assert!(!puts_in(&plan, "one\ntwo") && puts_in(&plan, "tw"));
        assert!(Readback::Holds("one\ntwo").confirmed());
        assert!(!Readback::Lacks("one\ntwo").confirmed());
        // What a message is answered with is not in its field.
        assert!(parse(&json!({"actions":[wait,text,send],"expect":"one\ntwo"})).is_err());
        // A replacement is known whole before it is made.
        let replace = json!({"action":"replace_text","text":"two"});
        assert!(parse(&json!({"actions":[wait,replace],"expect":"one\ntwo"})).is_err());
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
        // Only an answer that is the expected text takes the app's writing.
        let answers = |reply: &str| {
            answer(
                &json!({"expect":"12311","reply":reply,"observe":"tree"}),
                Some("12,311"),
            )
        };
        assert_eq!(answers("12311").as_deref(), Some("12,311"));
        assert_eq!(answers("It is 12311").as_deref(), Some("It is 12311"));
        let own = json!({"expect":"12,311","reply":"12311"});
        assert_eq!(answer(&own, Some("12,311")).as_deref(), Some("12311"));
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
            empty: false,
        });
        let err = run(&mut input, &steps, 0..steps.len(), Duration::from_secs(1))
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

    #[test]
    fn return_submits_only_the_one_text_just_written() {
        use BatchStep::*;
        let new = json!({"action":"press_key","key":"Command+n"});
        let wait = json!({"action":"wait_for","element_role":"AXTextArea"});
        let text = json!({"action":"type_text","text":"hello"});
        let replace = json!({"action":"replace_text","text":"hello"});
        let send = json!({"action":"press_key","key":"Return"});
        let field = |i| json!({"action":"set_value","element_index":i,"value":"hello"});
        let sent = || vec![New, WaitNew, SelectAll, ReplaceText("hello".into()), Submit];
        for steps in [
            json!([new, text, send]),
            json!([new, wait, text, send]),
            json!([new, wait, replace, send]),
        ] {
            let args = json!({"actions":steps,"expect":"hello"});
            let plan = parse(&args).unwrap();
            assert_eq!(plan, sent());
            assert_eq!(submitted_text(&plan), Some("hello"));
            // Activation, Command+n, select, write and Return.
            assert_eq!(mutation_count(&args), Ok(5));
        }
        assert_eq!(changes(&sent()), 2);
        // A draft, not sent.
        let draft = parse(&json!({"actions":[new, text]})).unwrap();
        assert_eq!(submitted_text(&draft), None);
        let reply = json!({"snapshot_generation":3,"actions":[wait, text, send]});
        assert_eq!(submitted_text(&parse(&reply).unwrap()), Some("hello"));
        assert!(!needs_activation(&parse(&reply).unwrap(), &reply));
        // The model's own short form, in the window it saw.
        let short = parse(&json!({"actions":[text, send], "expect":"hello"})).unwrap();
        assert_eq!(short, [WaitText(None), InsertText("hello".into()), Submit]);
        // Held to the state the caller saw last; a new item needs none.
        assert!(needs_seen_window(&short));
        assert_eq!(changes(&short), 1);
        assert!(needs_seen_window(&parse(&reply).unwrap()));
        assert!(!needs_seen_window(&sent()));
        let named = json!({"action":"type_text","element_index":7,"text":"hello"});
        assert_eq!(
            parse(&json!({"snapshot_generation":3,"actions":[named, send]})).unwrap(),
            [
                SetField {
                    index: 7,
                    value: "hello".into(),
                    empty: true
                },
                Submit
            ]
        );
        assert!(parse(&json!({"actions":[named, send]})).is_err());
        let click = json!({"action":"click","element_title":"New chat"});
        let open = json!({"snapshot_generation":3,"actions":[click, text, send]});
        let mut opened = sent();
        opened[0] = Open(click.clone());
        assert_eq!(parse(&open).unwrap(), opened);
        assert_eq!(mutation_count(&open), Ok(4));
        for invalid in [
            json!([click, send]),
            json!([text, click]),
            json!([click, click, text]),
            json!([{"action":"click"}, text]),
            json!([{"action":"click","x":5,"y":5}, text]),
        ] {
            let args = json!({"snapshot_generation":3,"actions":invalid});
            assert!(parse(&args).is_err(), "{invalid}");
        }
        assert!(parse(&json!({"actions":[click, text, send]})).is_err());
        let form = json!({"snapshot_generation":3,"actions":[field(4), send]});
        assert_eq!(submitted_text(&parse(&form).unwrap()), Some("hello"));
        for invalid in [
            json!([new, send]),
            json!([send, text]),
            json!([wait, send]),
            json!([new, text, send, send]),
            json!([replace, new]),
            json!([new, {"action":"press_key","key":"78"}]),
            json!([new, {"action":"wait_for","element_role":"AXSearchField"}, text]),
        ] {
            assert!(parse(&json!({"actions":invalid})).is_err(), "{invalid}");
        }
        let two = json!({"snapshot_generation":3,"actions":[field(4), field(5), send]});
        assert!(parse(&two).is_err());
    }

    #[test]
    fn a_calculation_takes_a_click_before_it_and_return_after_it() {
        use BatchStep::*;
        let key = |key: &str| json!({"action":"press_key","key":key});
        let click = json!({"action":"click","element_title":"All Clear"});
        let call = |steps: Value| json!({"snapshot_generation":1,"actions":steps,"expect":"56"});
        let keys = || ["7", "*", "8"].map(|k| Key(k.into()));
        let whole = call(json!([click, key("7*8"), key("Return")]));
        let plan = parse(&whole).unwrap();
        assert_eq!(plan[0], Open(click.clone()));
        assert_eq!(plan[1..4], keys());
        assert_eq!(plan[4..], [Enter]);
        assert_eq!(mutation_count(&whole), Ok(5));
        assert_eq!(submitted_text(&plan), None);
        let short = parse(&call(json!([key("7*8"), key("Return")]))).unwrap();
        assert_eq!(short[..3], keys());
        assert_eq!(short[3..], [Enter]);
        // Return goes only to a window the caller saw.
        assert!(needs_seen_window(&plan) && needs_seen_window(&short));
        assert!(parse(&call(json!([click, key("7*8")]))).is_ok());
        let moved = parse(&call(json!([click, key("Down")]))).unwrap();
        assert_eq!(moved, [Open(click.clone()), Key("Down".into())]);
        let field = json!({"action":"wait_for","element_role":"AXTextArea"});
        let text = json!({"action":"type_text","text":"hello"});
        for invalid in [
            json!([key("Return"), key("7*8")]),
            json!([key("7*8"), key("Return"), key("Return")]),
            json!([key("7*8"), key("Return"), key("9")]),
            json!([key("Down"), key("Return")]),
            json!([click, key("Down"), key("Return")]),
            json!([click, field, key("Down")]),
            json!([key("Down"), key("7"), key("Return")]),
            json!([key("Command+n"), key("7*8"), key("Return")]),
            json!([click, field, key("7*8"), key("Return")]),
            json!([click, text, key("7*8"), key("Return")]),
            json!([click, key("7*8"), text]),
            json!([click, key("7*8"), click]),
        ] {
            assert!(parse(&call(invalid.clone())).is_err(), "{invalid}");
        }
    }

    #[test]
    fn tab_goes_on_to_the_next_empty_field() {
        use BatchStep::*;
        let text = |t: &str| json!({"action":"type_text","text":t});
        let tab = json!({"action":"press_key","key":"Tab"});
        let send = json!({"action":"press_key","key":"Return"});
        let click = json!({"action":"click","element_title":"To"});
        let insert = |t: &str| InsertText(t.into());
        let call = |steps: Value| json!({"snapshot_generation":3,"actions":steps});
        let form = call(json!([
            click,
            text("a"),
            tab,
            tab,
            text("b"),
            tab,
            text("c")
        ]));
        let plan = parse(&form).unwrap();
        assert_eq!(
            plan[4..],
            [
                Tab,
                WaitMoved,
                Tab,
                WaitMoved,
                WaitEmpty,
                insert("b"),
                Tab,
                WaitMoved,
                WaitEmpty,
                insert("c"),
            ]
        );
        assert_eq!(changes(&plan), 4);
        assert!(!Readback::Tabbed(3).confirmed());
        assert!(parse(&json!({"actions":[text("a"), tab, text("b")]})).is_ok());
        for invalid in [
            json!([tab, text("a")]),
            json!([click, tab, text("a")]),
            json!([text("a"), tab]),
            json!([text("a"), tab, send]),
            json!([text("a"), tab, text("b"), send]),
            json!([text("a"), tab, {"action":"press_key","key":"78"}]),
            json!([text("a"), tab, {"action":"set_value","element_index":2,"value":"b"}]),
        ] {
            assert!(parse(&call(invalid.clone())).is_err(), "{invalid}");
        }
    }

    #[test]
    fn an_address_is_typed_into_the_browser_in_one_call() {
        use BatchStep::*;
        let go = json!({"action":"press_key","key":"Command+l"});
        let url = json!({"action":"type_text","text":"https://example.invalid/"});
        let send = json!({"action":"press_key","key":"Return"});
        let plan = parse(&json!({"actions":[go, url, send]})).unwrap();
        assert_eq!(
            plan,
            [
                Address,
                WaitAddress,
                InsertText("https://example.invalid/".into()),
                Submit
            ]
        );
        assert_eq!(submitted_text(&plan), Some("https://example.invalid/"));
        // It leaves the page in front, so that page must have been seen.
        assert!(needs_seen_window(&plan));
        for invalid in [
            json!([go, send]),
            json!([go, go]),
            json!([url, go]),
            json!([go, url, {"action":"press_key","key":"Tab"}, url]),
            json!([go, {"action":"press_key","key":"78"}]),
        ] {
            assert!(parse(&json!({"actions":invalid})).is_err(), "{invalid}");
        }
    }

    #[test]
    fn a_new_tab_a_search_and_several_lines_each_take_one_call() {
        use BatchStep::*;
        let key = |key: &str| json!({"action":"press_key","key":key});
        let text = |text: &str| json!({"action":"type_text","text":text});
        let url = "https://example.invalid/";
        let tab =
            json!({"expect":"Example","actions":[key("Command+t"), text(url), key("Return")]});
        let plan = parse(&tab).unwrap();
        assert_eq!(plan, [NewTab, WaitNewTab, InsertText(url.into()), Submit]);
        // A tab of its own: no page somebody has to have seen is left.
        assert!(!needs_seen_window(&plan) && needs_activation(&plan, &tab));
        let twice = json!([key("Command+t"), key("Command+l"), text(url), key("Return")]);
        assert_eq!(parse(&json!({"actions":twice})).unwrap(), plan);

        let field = json!({"action":"wait_for","element_role":"AXSearchField"});
        let search = json!([key("Command+f"), field, text("Alice Rivera"), key("Return")]);
        assert_eq!(
            parse(&json!({"actions":search})).unwrap(),
            [
                Find,
                WaitSearch,
                SelectAll,
                ReplaceText("Alice Rivera".into()),
                Submit
            ]
        );

        let list = json!([key("Command+n"), text("1. Apple\r\n2. Pear")]);
        assert_eq!(
            edit_text(&parse(&json!({"actions":list})).unwrap()),
            Some("1. Apple\n2. Pear")
        );
        for invalid in [
            json!([key("Command+t"), text("https://example.invalid/\nx")]),
            json!([key("Command+t"), key("Command+t")]),
            json!([key("Command+n"), text("a\u{1b}b")]),
        ] {
            assert!(parse(&json!({"actions":invalid})).is_err(), "{invalid}");
        }
    }

    /// Live 2026-12-22: a page that opened as asked read as not confirmed,
    /// because its name was only in the window's title.
    #[test]
    fn an_opened_page_is_proven_by_its_address_or_title() {
        let window = |title: &str, page: Option<&str>| AppSnapshot {
            window_title: title.into(),
            page: page.map(str::to_owned),
            ..Default::default()
        };
        let start = window("Start", None);
        let zinc = window("Zinc - Example", Some("https://www.example.com/zinc/"));
        let typed = Some("example.com/zinc");
        assert!(Readback::page(typed, Some("Zinc"), &start, &zinc).confirmed());
        // The same page in a new tab: the title was there before too.
        assert!(Readback::page(typed, Some("Zinc"), &zinc, &zinc).confirmed());
        assert!(Readback::page(typed, None, &start, &zinc).confirmed());
        assert!(!Readback::page(typed, Some("Copper"), &start, &zinc).confirmed());
        // Another page than the one asked for, or none yet.
        let other = window("Sign in", Some("https://example.com/login?next=zinc"));
        assert!(!Readback::page(typed, None, &start, &other).confirmed());
        assert!(!Readback::page(typed, Some("Sign in"), &other, &other).confirmed());
        let loading = window("example.com/zinc", None);
        assert!(!Readback::page(typed, Some("zinc"), &start, &loading).confirmed());
    }

    /// Live 2026-12-22: finding a label on a page took three calls. The value
    /// expected beside it was refused, as the field would not hold it, and a
    /// find field that kept its text read as not confirmed.
    #[test]
    fn a_search_is_proven_by_what_the_app_shows() {
        let key = |key: &str| json!({"action":"press_key","key":key});
        let batch = |write: &str, submit: bool| {
            let mut actions = vec![
                key("Command+f"),
                json!({"action":"wait_for","element_role":"AXSearchField"}),
                json!({"action":write,"text":"Boiling point"}),
            ];
            actions.extend(submit.then(|| key("Return")));
            parse(&json!({"expect":"4098","actions":actions}))
        };
        for (write, submit) in [
            ("type_text", false),
            ("type_text", true),
            ("replace_text", true),
        ] {
            let plan = batch(write, submit).unwrap();
            assert_eq!(searched_text(&plan), Some("Boiling point"), "{write}");
        }
        let page = AppSnapshot {
            elements: ["Boiling point", "4098"]
                .map(|title| IndexedElement {
                    role: "AXStaticText".into(),
                    title: title.into(),
                    ..Default::default()
                })
                .into(),
            ..Default::default()
        };
        let read = Readback::search("4098", &page);
        assert!(read.confirmed() && read.summary().contains("4098"));
        assert!(!Readback::search("4099", &page).confirmed());
    }

    /// Live 2026-12-22: text added at the end was refused because the result
    /// it expected was only its last line.
    #[test]
    fn part_of_the_written_text_may_be_expected() {
        let batch = |expect: &str| {
            parse(&json!({"expect":expect,"actions":[
                {"action":"type_text","text":"Total: 465\nMelting point: 419.53"}]}))
        };
        assert!(batch("Melting point: 419.53").is_ok());
        // What else the field holds is read after the text went in.
        assert!(!puts_in(&batch("Total: 466").unwrap(), "Total: 466"));
    }

    #[test]
    fn a_batch_of_one_click_or_key_is_that_call() {
        let batch = |step: Value| {
            json!({"action":"batch","app":"Mail","snapshot_generation":3,"observe":"changes",
                "expect":"Message sent","reply":"Done.","actions":[step]})
        };
        assert_eq!(
            alone(&batch(json!({"action":"click","element_title":"Send"}))),
            Some(
                json!({"action":"click","app":"Mail","snapshot_generation":3,
                "observe":"tree","element_title":"Send"})
            )
        );
        let key = alone(&batch(json!({"action":"press_key","key":"Command+l"}))).unwrap();
        assert_eq!(key["action"], "press_key");
        assert_eq!(key["key"], "Command+l");
        assert_eq!(alone(&key), None);
        for same in [
            batch(json!({"action":"press_key","key":"789"})),
            batch(json!({"action":"click"})),
            batch(json!({"action":"click","element_index":1,"app":"Other"})),
            batch(json!({"action":"launch_app","app":"Other"})),
            json!({"action":"batch","app":"Mail","element_index":2,
                "actions":[{"action":"click","element_index":1}]}),
        ] {
            assert_eq!(alone(&same), None, "{same}");
        }
    }

    #[test]
    fn a_submission_is_confirmed_only_when_the_app_shows_it() {
        for (what, confirmed) in [
            (Submission::Shown, true),
            (Submission::Taken, false),
            (Submission::Held, false),
        ] {
            let read = Readback::Submitted("hello", what);
            assert_eq!(read.confirmed(), confirmed);
            assert_eq!(read.summary().starts_with("[CONFIRMED]"), confirmed);
        }
    }

    /// The new item never opens: nothing after the wait is sent.
    #[tokio::test(start_paused = true)]
    async fn nothing_is_typed_until_the_new_item_is_ready() {
        #[derive(Default)]
        struct Stuck(Vec<BatchStep>);
        impl BatchInput for Stuck {
            fn perform(&mut self, step: &BatchStep) -> Result<bool, String> {
                if step.probe() {
                    return Ok(false);
                }
                self.0.push(BatchStep::New);
                assert_eq!(*step, BatchStep::New);
                Ok(true)
            }
        }
        let plan = parse(&json!({"actions":[
            {"action":"press_key","key":"Command+n"},
            {"action":"type_text","text":"hello"},
            {"action":"press_key","key":"Return"}
        ]}))
        .unwrap();
        let mut input = Stuck::default();
        let error = run(&mut input, &plan, 0..plan.len(), Duration::from_secs(1))
            .await
            .unwrap_err();
        assert!(error.contains("step 2 of 5"), "{error}");
        assert_eq!(input.0.len(), 1);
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
        run(&mut input, &plan, 0..plan.len(), Duration::from_secs(1))
            .await
            .unwrap();
        assert_eq!(input.inputs, ["find", "query", "Down"]);
        assert_eq!(input.probes, 3);
        let mut input = RecordingInput {
            fail: true,
            ..Default::default()
        };
        let err = run(&mut input, &plan, 0..plan.len(), Duration::from_secs(1))
            .await
            .unwrap_err();
        assert!(err.contains("step 3 of 4"), "{err}");
        assert_eq!(input.inputs, ["find"]);
        let mut input = RecordingInput::default();
        let err = run(&mut input, &plan, 0..plan.len(), Duration::from_millis(10))
            .await
            .unwrap_err();
        assert!(err.contains("Timed out"), "{err}");
        assert_eq!(input.inputs, ["find"]);
    }
}
