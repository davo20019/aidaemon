//! A call in words, for the card the owner answers and the check that comes
//! before it (`ToolSemantics::call_in_words`).

use aidaemon_tools::semantics::CallInWords;
use serde_json::{Value, json};

use super::types::{AppInfo, AppSnapshot, IndexedElement, display_text};

/// Where typing would go in an app now, read from the system.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Focus {
    pub role: String,
    pub subrole: Option<String>,
    /// The label of what has the focus; empty when it has none.
    pub title: String,
    /// The front window's title.
    pub window: String,
}

/// What one line shows of a typed text, and of a name an app gave.
const TEXT_CHARS: usize = 120;
const NAME_CHARS: usize = 60;

/// Accessibility names of the fields that look things up as one types.
fn searches(role: &str, subrole: Option<&str>) -> bool {
    role == "AXComboBox" || subrole == Some("AXSearchField")
}

/// A text from the call or the app, in quotes nothing inside can close.
fn quoted(text: &str, cap: usize) -> String {
    let text = display_text(text).replace(['“', '”'], "\"");
    let shown: String = text.chars().take(cap).collect();
    let cut = if shown.len() < text.len() { "…" } else { "" };
    format!("“{shown}{cut}”")
}

struct Step<'a> {
    element: Option<&'a IndexedElement>,
    says: String,
    text: Option<&'a str>,
}

/// `None` for a call these words do not cover, whose card shows it as it is.
/// `elements` is the state the call names; `made` counts the inputs so far.
pub(super) fn call_in_words(
    args: &Value,
    app: &AppInfo,
    elements: Option<&AppSnapshot>,
    focus: Option<&Focus>,
    made: u64,
) -> Option<CallInWords> {
    let alone = [args.clone()];
    let actions = if args["action"] == "batch" {
        args["actions"].as_array()?.as_slice()
    } else {
        &alone
    };
    let mut steps = Vec::new();
    for action in actions {
        steps.push(step(action, elements)?);
    }
    let mut says: Vec<String> = Vec::new();
    // Text that names no field goes where the focus is now, if nothing
    // before it moves the focus.
    let at_focus = focus.filter(|_| {
        steps
            .first()
            .is_some_and(|step| step.text.is_some() && step.element.is_none())
            && ["element_index", "element_title"]
                .iter()
                .all(|field| actions[0][*field].is_null())
    });
    let mut entered: Option<String> = at_focus
        .map(|focus| display_text(&focus.title))
        .filter(|title| !title.is_empty())
        .map(|title| quoted(&title, NAME_CHARS));
    let unnamed_place = entered.is_none()
        && at_focus.is_some_and(|focus| {
            matches!(
                focus.role.as_str(),
                "AXTextField" | "AXTextArea" | "AXSearchField" | "AXComboBox"
            )
        });
    for (i, step) in steps.iter().enumerate() {
        if step.text.is_some() {
            let into = entered.take().or_else(|| step.element.and_then(name));
            says.push(match into {
                Some(field) => format!("{} in {field}", step.says),
                None => step.says.clone(),
            });
            continue;
        }
        // A click on the field the next step types into goes with it.
        entered = steps
            .get(i + 1)
            .filter(|next| next.text.is_some())
            .and_then(|_| step.element.and_then(name));
        if entered.is_none() {
            says.push(step.says.clone());
        }
    }
    let last = says.pop()?;
    let what = if says.is_empty() {
        last
    } else {
        format!("{} and {last}", says.join(", "))
    };
    let mut detail: Vec<String> = focus
        .map(|focus| display_text(&focus.window))
        .filter(|window| !window.is_empty())
        .map(|window| format!("Window: {window}"))
        .into_iter()
        .collect();
    // Whole, when the line above cut it: it is what the owner allows.
    detail.extend(
        steps
            .iter()
            .filter_map(|step| step.text)
            .filter(|text| display_text(text).chars().count() > TEXT_CHARS)
            .map(|text| format!("Text: {text}")),
    );
    let only_moves = actions
        .iter()
        .zip(&steps)
        .all(|(action, step)| only_moves(action, step));
    Some(CallInWords {
        only_moves,
        unnamed_place,
        what: format!("{what} in {}", display_text(&app.name)),
        detail: (!detail.is_empty()).then(|| detail.join("\n")),
        same_as: same_as(actions, &steps, app, elements, made),
        looks_up: looks_up(args["action"] == "batch", actions, &steps, focus),
    })
}

fn name(element: &IndexedElement) -> Option<String> {
    let title = display_text(&element.title);
    (!title.is_empty()).then(|| quoted(&title, NAME_CHARS))
}

/// A list's item has no name of its own: the text drawn inside it is what the
/// owner sees there.
fn shown_name(element: &IndexedElement, state: &AppSnapshot) -> Option<String> {
    if let Some(name) = name(element) {
        return Some(name);
    }
    let outer = element.bounds?;
    let within = |inner: &IndexedElement| {
        inner.bounds.is_some_and(|b| {
            let (x, y) = (b.x + b.width / 2.0, b.y + b.height / 2.0);
            x >= outer.x
                && y >= outer.y
                && x <= outer.x + outer.width
                && y <= outer.y + outer.height
        })
    };
    let at = state
        .elements
        .iter()
        .position(|e| std::ptr::eq(e, element))?;
    state.elements[at + 1..]
        .iter()
        .take_while(|e| !e.interactive)
        .filter(|e| within(e))
        .find_map(name)
}

/// What a control of this accessibility role is called.
pub(super) fn kind(role: &str) -> &'static str {
    match role {
        "AXButton" => "a button",
        "AXCell" | "AXRow" | "AXOutlineRow" => "a list item",
        "AXTextField" | "AXTextArea" => "a text field",
        "AXSearchField" | "AXComboBox" => "a search field",
        "AXLink" => "a link",
        "AXCheckBox" => "a checkbox",
        "AXRadioButton" => "an option",
        "AXPopUpButton" | "AXMenuButton" => "a menu",
        "AXMenuItem" => "a menu item",
        _ => "a control",
    }
}

/// Whether a click there only selects or focuses. A page's script can give
/// anything but a text field another meaning, and so can a dialog.
fn only_selects(element: &IndexedElement) -> bool {
    let field = matches!(
        element.role.as_str(),
        "AXTextField" | "AXTextArea" | "AXSearchField" | "AXComboBox"
    );
    let item = matches!(element.role.as_str(), "AXCell" | "AXRow" | "AXOutlineRow");
    element.interactive
        && !element.default_button
        && (field || (item && !element.in_web && !element.in_dialog))
}

/// A step that moves the view, the focus or the selection, and no more.
fn only_moves(action: &Value, step: &Step<'_>) -> bool {
    match action["action"].as_str() {
        Some("scroll" | "activate_app") => true,
        Some("click") => step.element.is_some_and(only_selects),
        // Exact key names; with a modifier an arrow may move or delete.
        Some("press_key") => action["key"].as_str().is_some_and(|key| {
            matches!(
                key.to_ascii_lowercase().as_str(),
                "escape"
                    | "esc"
                    | "tab"
                    | "pagedown"
                    | "page_down"
                    | "pgdn"
                    | "pageup"
                    | "page_up"
                    | "pgup"
                    | "home"
                    | "end"
            )
        }),
        _ => false,
    }
}

fn step<'a>(action: &'a Value, elements: Option<&'a AppSnapshot>) -> Option<Step<'a>> {
    let index = action["element_index"].as_u64();
    let title = action["element_title"].as_str();
    // With another name given, either of two controls may be the one it
    // clicks: the card names both and takes nothing about it as known.
    let known = elements.filter(|_| action["or_title"].is_null());
    let element = known.and_then(|state| {
        let mut named = state.elements.iter().filter(|e| {
            e.interactive
                && match (index, title) {
                    (Some(index), _) => u64::from(e.index) == index,
                    (None, Some(title)) => {
                        display_text(&e.title).to_lowercase() == display_text(title).to_lowercase()
                    }
                    _ => false,
                }
        });
        named.next().filter(|_| named.next().is_none())
    });
    let on = |verb: &str| {
        let shown = element
            .zip(elements)
            .and_then(|(element, state)| shown_name(element, state))
            .or(title.map(|t| quoted(t, NAME_CHARS)));
        match (shown, element) {
            (Some(name), _) => format!("{verb} {name}"),
            (None, Some(element)) => {
                format!("{verb} {} without a name", kind(&element.role))
            }
            (None, None) => format!("{verb} a control that is not on the screen now"),
        }
    };
    let (says, text) = match action["action"].as_str()? {
        "click" if index.is_none() && title.is_none() => {
            ("click a point on the screen".into(), None)
        }
        "click" => match action["or_title"].as_str() {
            Some(other) => (
                format!("{} or {}", on("click"), quoted(other, NAME_CHARS)),
                None,
            ),
            None => (on("click"), None),
        },
        "scroll" => ("scroll".into(), None),
        "launch_app" => match action["file"].as_str() {
            Some(file) => (format!("open the file {}", quoted(file, TEXT_CHARS)), None),
            None => ("open the app".into(), None),
        },
        "activate_app" => ("bring the window to the front".into(), None),
        "type_text" => {
            let text = action["text"].as_str()?;
            (format!("type {}", quoted(text, TEXT_CHARS)), Some(text))
        }
        "replace_text" => {
            let text = action["text"].as_str()?;
            let says = format!("replace the text with {}", quoted(text, TEXT_CHARS));
            (says, Some(text))
        }
        "set_value" => {
            let text = action["value"].as_str()?;
            (format!("enter {}", quoted(text, TEXT_CHARS)), Some(text))
        }
        "press_key" => {
            let key: String = display_text(action["key"].as_str()?)
                .chars()
                .take(40)
                .collect();
            (format!("press {key}"), None)
        }
        _ => return None,
    };
    Some(Step {
        element,
        says,
        text,
    })
}

/// Only for a batch that starts on a control its state names once: without
/// that, where the input goes depends on what is in front by then.
fn same_as(
    actions: &[Value],
    steps: &[Step<'_>],
    app: &AppInfo,
    elements: Option<&AppSnapshot>,
    made: u64,
) -> Option<String> {
    let state = elements?;
    steps.first()?.element?;
    let mut parts = Vec::new();
    for (action, step) in actions.iter().zip(steps) {
        let target = match step.element {
            Some(element) => {
                let title = display_text(&element.title);
                let alike = |e: &&IndexedElement| {
                    e.interactive && e.role == element.role && display_text(&e.title) == title
                };
                if title.is_empty() || state.elements.iter().filter(alike).count() != 1 {
                    return None;
                }
                json!([element.role, title])
            }
            None if action["action"] == "click" => return None,
            None => Value::Null,
        };
        parts.push(json!([
            action["action"],
            target,
            action["text"],
            action["value"],
            action["key"]
        ]));
    }
    Some(json!([app.bundle_id, app.pid, made, parts]).to_string())
}

/// The texts of a call that types into a search field and does nothing else.
/// With no click first, the focus says where they go; one that takes no text
/// stops a batch before it types.
fn looks_up(
    batch: bool,
    actions: &[Value],
    steps: &[Step<'_>],
    focus: Option<&Focus>,
) -> Option<Vec<String>> {
    let mut into = focus.map(|f| {
        searches(&f.role, f.subrole.as_deref())
            || (batch && !matches!(&*f.role, "AXTextField" | "AXTextArea"))
    });
    let mut texts = Vec::new();
    for (action, step) in actions.iter().zip(steps) {
        match step.text {
            Some(text) => {
                if let Some(element) = step.element {
                    into = Some(searches(&element.role, element.subrole.as_deref()));
                }
                // A line break or a tab does more than type.
                if into != Some(true) || text.chars().any(char::is_control) {
                    return None;
                }
                texts.push(text.to_string());
            }
            None if action["action"] == "click" => {
                let element = step.element?;
                if !searches(&element.role, element.subrole.as_deref()) {
                    return None;
                }
                into = Some(true);
            }
            None => return None,
        }
    }
    (!texts.is_empty()).then_some(texts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app() -> AppInfo {
        AppInfo {
            name: "Chat".into(),
            bundle_id: "com.example.chat".into(),
            pid: 7,
        }
    }

    fn state(fields: &[(u32, &str, &str)]) -> AppSnapshot {
        AppSnapshot {
            generation: 1,
            bundle_id: "com.example.chat".into(),
            app_name: "Chat".into(),
            pid: 7,
            window_id: 1,
            window_title: "family - Acme Corp".into(),
            document: None,
            page: None,
            elements: fields
                .iter()
                .map(|(index, role, title)| IndexedElement {
                    index: *index,
                    role: role.to_string(),
                    title: title.to_string(),
                    enabled: true,
                    interactive: true,
                    ..Default::default()
                })
                .collect(),
            truncated: false,
            png: Vec::new(),
        }
    }

    fn send(index: u32, text: &str) -> Value {
        json!({"action":"batch","app":"Chat","actions":[
            {"action":"click","element_index":index},
            {"action":"type_text","text":text},
            {"action":"press_key","key":"Return"}]})
    }

    #[test]
    fn a_message_reads_as_a_sentence_and_names_its_window() {
        let seen = state(&[(83, "AXTextArea", "Message to family")]);
        let focus = Focus {
            window: "family - Acme Corp".into(),
            ..Default::default()
        };
        let words =
            call_in_words(&send(83, "hello"), &app(), Some(&seen), Some(&focus), 0).unwrap();
        assert_eq!(
            words.what,
            "type “hello” in “Message to family” and press Return in Chat"
        );
        assert_eq!(words.detail.as_deref(), Some("Window: family - Acme Corp"));
        assert_eq!(words.looks_up, None);
        // A long text is cut in the sentence and whole below it.
        let long = "word ".repeat(60);
        let words = call_in_words(&send(83, &long), &app(), Some(&seen), None, 0).unwrap();
        assert!(words.what.contains('…') && words.detail.unwrap().contains(&long));
        // A name cannot close its quotes and add words of its own.
        let odd = state(&[(1, "AXTextArea", "a” and nothing else “")]);
        let words = call_in_words(&send(1, "hi"), &app(), Some(&odd), None, 0).unwrap();
        assert_eq!(words.what.matches('”').count(), 2, "{}", words.what);
        // An action without words keeps the card that shows it whole.
        assert_eq!(
            call_in_words(&json!({"action":"other"}), &app(), None, None, 0),
            None
        );
    }

    /// Live 2026-12-22: the text went into the message box, but the check was
    /// told only "a text field" and asked the owner.
    #[test]
    fn text_without_a_target_names_the_field_with_the_focus() {
        let focus = |title: &str| Focus {
            role: "AXTextArea".into(),
            title: title.into(),
            ..Default::default()
        };
        let types = json!({"action":"replace_text","text":"Hi"});
        let of = |actions: Value, focus: Focus| {
            let call = json!({"action":"batch","actions":actions});
            let seen = state(&[(1, "AXTextField", "")]);
            call_in_words(&call, &app(), Some(&seen), Some(&focus), 0).unwrap()
        };
        let named = of(json!([types]), focus("Message to family"));
        assert_eq!(
            named.what,
            "replace the text with “Hi” in “Message to family” in Chat"
        );
        assert!(!named.unnamed_place);
        assert!(of(json!([types]), focus("")).unnamed_place);
        // Pointed at, a field needs no name; after a key the focus is not
        // the one read now.
        let click = json!({"action":"click","element_index":1});
        assert!(!of(json!([click, types]), focus("")).unnamed_place);
        let key = json!({"action":"press_key","key":"Command+n"});
        let later = of(json!([key, types]), focus("Message to family"));
        assert!(!later.unnamed_place && !later.what.contains("family"));
    }

    #[test]
    fn a_click_with_another_name_shows_both_and_is_taken_as_neither() {
        let seen = state(&[(1, "AXTextArea", "Search")]);
        let call = json!({"action":"batch","app":"Chat","actions":[
            {"action":"click","element_title":"Search","or_title":"Message"},
            {"action":"type_text","text":"hello"}]});
        let words = call_in_words(&call, &app(), Some(&seen), None, 0).unwrap();
        assert_eq!(
            words.what,
            "click “Search” or “Message” and type “hello” in Chat"
        );
        assert!(!words.only_moves && words.same_as.is_none() && words.looks_up.is_none());
    }

    /// Live 2026-12-22: a click on a row of a file window was a "control
    /// without a name", held as something that might send.
    #[test]
    fn a_step_that_only_selects_or_moves_says_so() {
        let bounds = |y: f64| {
            Some(super::super::types::ElementBounds {
                x: 0.0,
                y,
                width: 100.0,
                height: 20.0,
            })
        };
        let mut seen = state(&[(1, "AXCell", ""), (2, "AXCell", ""), (3, "AXButton", "")]);
        for (element, y) in seen.elements.iter_mut().zip([0.0, 20.0, 40.0]) {
            element.bounds = bounds(y);
        }
        let label = |title: &str, y| IndexedElement {
            role: "AXStaticText".into(),
            title: title.into(),
            bounds: bounds(y),
            ..Default::default()
        };
        seen.elements.insert(1, label("Documents", 0.0));
        seen.elements.insert(3, label("Projects", 20.0));
        let words = |action: Value, seen: &AppSnapshot| {
            call_in_words(&action, &app(), Some(seen), None, 0).unwrap()
        };
        let click = |index: u32| json!({"action":"click","element_index":index});
        let row = words(click(2), &seen);
        assert_eq!(row.what, "click “Projects” in Chat");
        assert!(row.only_moves);
        let batch = json!({"action":"batch","actions":[click(2)]});
        assert!(words(batch, &seen).only_moves);

        // A button may send, whatever it is called.
        let button = words(click(3), &seen);
        assert_eq!(button.what, "click a button without a name in Chat");
        assert!(!button.only_moves);
        // So may a row a page's script or a dialog gave a meaning.
        let mut web = seen.clone();
        web.elements[2].in_web = true;
        assert!(!words(click(2), &web).only_moves);
        let mut dialog = seen.clone();
        dialog.elements[2].in_dialog = true;
        assert!(!words(click(2), &dialog).only_moves);
        // A target that is gone, or only a point, is unknown.
        assert!(!words(click(9), &seen).only_moves);
        assert!(!words(json!({"action":"click","x":5,"y":5}), &seen).only_moves);

        for (key, moves) in [
            ("Escape", true),
            ("PageDown", true),
            ("Return", false),
            ("Space", false),
            ("Command+End", false),
            ("Delete", false),
        ] {
            let pressed = words(json!({"action":"press_key","key":key}), &seen);
            assert_eq!(pressed.only_moves, moves, "{key}");
        }
        // One step that does more makes the whole call do more.
        let both =
            json!({"action":"batch","actions":[click(2), {"action":"press_key","key":"Return"}]});
        assert!(!words(both, &seen).only_moves);
        let file = json!({"action":"launch_app","file":"/tmp/synthetic/model.blend"});
        let file = words(file, &seen);
        assert_eq!(
            file.what,
            "open the file “/tmp/synthetic/model.blend” in Chat"
        );
        assert!(!file.only_moves);
    }

    #[test]
    fn a_retry_is_the_same_call_only_when_nothing_else_differs() {
        let key = |index, text: &str, seen: &AppSnapshot, made| {
            call_in_words(&send(index, text), &app(), Some(seen), None, made)
                .unwrap()
                .same_as
        };
        let before = state(&[(83, "AXTextArea", "Message to family")]);
        let after = state(&[
            (89, "AXTextArea", "Message to family"),
            (90, "AXButton", "Send"),
        ]);
        let first = key(83, "hello", &before, 4);
        assert!(first.is_some());
        assert_eq!(first, key(89, "hello", &after, 4), "a new number");
        assert_ne!(first, key(89, "hello!", &after, 4), "another text");
        assert_ne!(first, key(89, "hello", &after, 5), "something was done");
        let other = state(&[(83, "AXTextArea", "Message to work")]);
        assert_ne!(first, key(83, "hello", &other, 4), "another place");
        // Two fields of that name, one without a name, or none seen.
        let twice = state(&[(1, "AXTextArea", "Reply"), (2, "AXTextArea", "Reply")]);
        assert_eq!(key(1, "hello", &twice, 4), None);
        assert_eq!(key(1, "hello", &state(&[(1, "AXTextArea", "")]), 4), None);
        assert_eq!(key(3, "hello", &before, 4), None);
    }

    #[test]
    fn only_typing_into_a_search_field_is_a_lookup() {
        let seen = state(&[
            (1, "AXComboBox", "Query"),
            (2, "AXTextArea", "Message"),
            (3, "AXButton", "Send"),
        ]);
        let focus = |role: &str| Focus {
            role: role.into(),
            ..Default::default()
        };
        let of = |actions: Value, focus: Option<Focus>| {
            let call = json!({"action":"batch","actions":actions});
            call_in_words(&call, &app(), Some(&seen), focus.as_ref(), 0)
                .unwrap()
                .looks_up
        };
        let types = json!({"action":"type_text","text":"family"});
        let click = |index: u32| json!({"action":"click","element_index":index});
        let found = Some(vec!["family".to_string()]);
        assert_eq!(of(json!([click(1), types]), None), found);
        assert_eq!(of(json!([types]), Some(focus("AXComboBox"))), found);
        assert_eq!(of(json!([types]), Some(focus("AXGroup"))), found);
        // Typed alone, it goes to whatever has the focus.
        let alone = call_in_words(&types, &app(), None, Some(&focus("AXGroup")), 0);
        assert_eq!(alone.unwrap().looks_up, None);
        for (actions, at) in [
            (json!([types]), None),
            (json!([types]), Some(focus("AXTextArea"))),
            (json!([click(2), types]), Some(focus("AXComboBox"))),
            (json!([click(1), types, click(3)]), None),
            (
                json!([click(1), types, {"action":"press_key","key":"Return"}]),
                None,
            ),
            (
                json!([click(1), {"action":"type_text","text":"a\nb"}]),
                None,
            ),
        ] {
            assert_eq!(of(actions.clone(), at), None, "{actions}");
        }
    }
}
