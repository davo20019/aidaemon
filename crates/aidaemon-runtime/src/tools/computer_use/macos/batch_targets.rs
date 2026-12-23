//! Retain the actual AX recipients for a single batch. Never synthesize
//! select-all, text or wheel events against whatever has focus at send time.
use super::super::policy::is_secure_element;
use super::*;

const SELECTED: &str = "AXSelectedText";
const SELECTION: &str = "AXSelectedTextRange";

struct Field {
    element: AXUIElement,
    index: Option<u32>,
    original: String,
    selection: Option<(usize, usize)>,
    written: Option<String>,
    /// The text of the write itself.
    text: Option<String>,
    /// Tab has gone on from it, and the app may have changed it since.
    left: bool,
}

#[derive(Default)]
pub(super) struct Targets {
    fields: Vec<Field>,
    scroll: Option<(AXUIElement, AXUIElement)>,
    /// How often the app showed the submitted text before it was submitted.
    shown_before: usize,
}

/// A web page's editor reports a line break after its text, even when empty.
fn same_text(a: Option<&str>, b: Option<&str>) -> bool {
    a.map(|s| s.trim_end_matches('\n')) == b.map(|s| s.trim_end_matches('\n'))
}

pub(super) fn blank(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim_end_matches('\n').is_empty())
}

/// A new item is trusted once its window has held still this long.
const NEW_SETTLE: Duration = Duration::from_millis(100);
const NEW_WAIT: Duration = Duration::from_secs(2);
/// How long Return has to begin a new line.
const LINE_WAIT: Duration = Duration::from_millis(500);

/// Command+n was pressed: what was in front before it, and since when
/// something else is.
pub(super) struct NewItem {
    pub(super) title: Option<String>,
    windows: usize,
    pressed: Instant,
    changed: Option<Instant>,
}

/// Whether a window only helps the app's main one, such as a browser's find
/// bar: neither a window of its own nor a dialog that asks something.
fn is_panel(subrole: Option<&str>) -> bool {
    matches!(subrole, Some("AXUnknown" | "AXFloatingWindow"))
}

/// Whether the app itself names `element` as what has the focus. The library
/// cannot compare two elements, so this goes by role and exact place.
fn has_the_focus(app: &AppInfo, element: &AXUIElement) -> bool {
    let at = |e: &AXUIElement| {
        Some((
            optional_string_attr(e, AX_ROLE_ATTRIBUTE)?,
            element_bounds(e)?,
        ))
    };
    front::own(app, "AXFocusedUIElement")
        .ok()
        .flatten()
        .and_then(|focus| at(&focus))
        .is_some_and(|focus| Some(focus) == at(element))
}

fn check_recipient(app: &AppInfo, element: &AXUIElement, focused: bool) -> Result<(), String> {
    if element.pid().ok() != Some(app.pid)
        || (focused && optional_bool_attr(element, AX_FOCUSED_ATTRIBUTE) != Some(true))
        || !element
            .element_attribute("AXWindow")
            .ok()
            .flatten()
            .is_some_and(|w| {
                w.pid().ok() == Some(app.pid)
                    && (optional_bool_attr(&w, AX_MAIN_ATTRIBUTE) == Some(true)
                        || (is_panel(optional_string_attr(&w, AX_SUBROLE_ATTRIBUTE).as_deref())
                            && has_the_focus(app, element)))
            })
    {
        return Err("The batch target changed or lost focus".into());
    }
    Ok(())
}

fn check_field(app: &AppInfo, field: &AXUIElement, focused: bool) -> Result<(), String> {
    check_recipient(app, field, focused)?;
    let el = IndexedElement {
        role: optional_string_attr(field, AX_ROLE_ATTRIBUTE).unwrap_or_default(),
        subrole: match field.string_attribute(AX_SUBROLE_ATTRIBUTE) {
            Ok(value) => value,
            // Standard AppKit fields omit AXSubrole. Distinguish the
            // unsupported attribute from a transient read failure.
            Err(axuielement::AXError::AttributeUnsupported(_)) => None,
            Err(e) => return Err(e.to_string()),
        },
        ..Default::default()
    };
    let enabled = match field.bool_attribute(AX_ENABLED_ATTRIBUTE) {
        Ok(Some(enabled)) => enabled,
        // NSTextView exposes editability through AXValue/AXSelectedText
        // settable state, checked when binding. An explicit false always wins.
        Err(axuielement::AXError::AttributeUnsupported(_)) | Ok(None) => el.role == "AXTextArea",
        Err(e) => return Err(e.to_string()),
    };
    if !matches!(
        el.role.as_str(),
        "AXTextArea" | "AXTextField" | "AXSearchField"
    ) || is_secure_element(&el)
        || !enabled
    {
        return Err("Expected an enabled, non-secure text field".into());
    }
    Ok(())
}

fn selection(field: &AXUIElement) -> Result<(usize, usize), String> {
    let r = field
        .range_attribute(SELECTION)
        .ok()
        .flatten()
        .ok_or("Cannot read selection")?;
    Ok((
        r.location.try_into().map_err(|_| "Invalid selection")?,
        r.length.try_into().map_err(|_| "Invalid selection")?,
    ))
}

// macOS selection offsets count UTF-16 code units. Reject split surrogate
// pairs, stale ranges and out-of-bounds positions before attempting a write.
fn inserting(original: &str, (start, len): (usize, usize), text: &str) -> Result<String, String> {
    let units: Vec<u16> = original.encode_utf16().collect();
    let end = start
        .checked_add(len)
        .filter(|&end| end <= units.len())
        .ok_or("Invalid selection")?;
    let left = String::from_utf16(&units[..start]).map_err(|_| "Invalid selection start")?;
    let right = String::from_utf16(&units[end..]).map_err(|_| "Invalid selection end")?;
    Ok(format!("{left}{text}{right}"))
}

/// Where the cursor is right after `text` was written over `selection`, or as
/// the whole value.
fn after_written(selection: Option<(usize, usize)>, text: &str) -> usize {
    selection.map_or(0, |(start, _)| start) + text.encode_utf16().count()
}

/// Whether the browser's own address field has the focus with all of its text
/// selected: a field of the page must never take an address for one.
pub(super) fn address_ready(focus: &AXUIElement, element: &IndexedElement) -> bool {
    if element.role != "AXTextField" {
        return false;
    }
    let mut current = focus.clone();
    // Up to the window. A chain that does not end there proves nothing.
    let mut own = false;
    for _ in 0..32 {
        match optional_string_attr(&current, AX_ROLE_ATTRIBUTE).as_deref() {
            Some("AXWebArea") => return false,
            Some("AXWindow") => {
                own = true;
                break;
            }
            _ => {}
        }
        let Ok(Some(parent)) = current.element_attribute(AX_PARENT_ATTRIBUTE) else {
            break;
        };
        current = parent;
    }
    let text = optional_string_attr(focus, AX_VALUE_ATTRIBUTE).unwrap_or_default();
    own && selection(focus) == Ok((0, text.encode_utf16().count()))
}

fn ready(app: &AppInfo, hands: &front::Hands) -> Result<(), String> {
    hands.check(app)?;
    if screen_is_locked() || super::super::live_desktop::owner_holds() {
        return Err("Desktop control interrupted".into());
    }
    Ok(())
}

impl Field {
    fn pin(
        app: &AppInfo,
        element: AXUIElement,
        index: Option<u32>,
        insert: bool,
    ) -> Result<Self, String> {
        check_field(app, &element, index.is_none())?;
        // An empty field's whole value is what is typed into it. A web page's
        // editor can accept a selected-text write and do nothing.
        let insert = insert
            && !(blank(optional_string_attr(&element, AX_VALUE_ATTRIBUTE).as_deref())
                && element
                    .is_attribute_settable(AX_VALUE_ATTRIBUTE)
                    .unwrap_or(false));
        let attribute = if insert { SELECTED } else { AX_VALUE_ATTRIBUTE };
        if !element.is_attribute_settable(attribute).unwrap_or(false) {
            return Err("This field does not support direct editing".into());
        }
        let original =
            optional_string_attr(&element, AX_VALUE_ATTRIBUTE).ok_or("Cannot read field value")?;
        let selection = if insert {
            Some(selection(&element)?)
        } else {
            None
        };
        Ok(Self {
            element,
            index,
            original,
            selection,
            written: None,
            text: None,
            left: false,
        })
    }

    fn write(&mut self, app: &AppInfo, hands: &front::Hands, text: &str) -> Result<(), String> {
        let e = &self.element;
        check_field(app, e, self.index.is_none())?;
        if self.written.is_some()
            || optional_string_attr(e, AX_VALUE_ATTRIBUTE).as_ref() != Some(&self.original)
        {
            return Err("Field changed before input".into());
        }
        let (attribute, expected) = match self.selection {
            Some(range) if selection(e)? == range => {
                (SELECTED, inserting(&self.original, range, text)?)
            }
            Some(_) => return Err("Selection moved before input".into()),
            None => (AX_VALUE_ATTRIBUTE, text.to_owned()),
        };
        if text.contains('\n')
            && optional_string_attr(e, AX_ROLE_ATTRIBUTE).as_deref() != Some("AXTextArea")
        {
            return Err("This field holds one line. Nothing was typed".into());
        }
        ready(app, hands)?;
        // An exact value already present needs no write.
        if expected != self.original {
            e.set_string_attribute(attribute, text)
                .map_err(|e| e.to_string())?;
        }
        self.written = Some(expected);
        self.text = Some(text.to_owned());
        // A web page takes the value a moment after the write returns.
        for _ in 0..10 {
            if same_text(
                optional_string_attr(&self.element, AX_VALUE_ATTRIBUTE).as_deref(),
                self.written.as_deref(),
            ) {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        self.verify(app)
    }

    fn verify(&self, app: &AppInfo) -> Result<(), String> {
        check_field(app, &self.element, self.index.is_none())?;
        if self.written.is_none()
            || !same_text(
                optional_string_attr(&self.element, AX_VALUE_ATTRIBUTE).as_deref(),
                self.written.as_deref(),
            )
        {
            return Err("The edited field did not confirm its full value".into());
        }
        Ok(())
    }
}

fn take_focus(e: &AXUIElement) -> Result<(), String> {
    if optional_bool_attr(e, AX_FOCUSED_ATTRIBUTE) != Some(true) {
        e.set_bool_attribute(AX_FOCUSED_ATTRIBUTE, true)
            .map_err(|e| e.to_string())?;
        for _ in 0..10 {
            if optional_bool_attr(e, AX_FOCUSED_ATTRIBUTE) == Some(true) {
                break;
            }
            std::thread::sleep(Duration::from_millis(30));
        }
    }
    Ok(())
}

impl MacBatch {
    fn window_count(&self) -> usize {
        AXUIElement::from_pid(self.app.pid)
            .and_then(|app| windows_for_app(&app).ok())
            .map_or(0, |windows| windows.len())
    }

    /// Press Command+n, or click what opens the item, noting what is in front.
    pub(super) fn open_item(&mut self) -> Result<(), String> {
        let item = NewItem {
            title: optional_string_attr(&self.window, AX_TITLE_ATTRIBUTE),
            windows: self.window_count(),
            pressed: Instant::now(),
            changed: None,
        };
        match self.opens.take() {
            Some(wanted) => {
                let live = self.find_again(&wanted)?;
                ready(&self.app, &self.hands)?;
                let pressed = |live: &AXUIElement| live.perform_action(AX_PRESS_ACTION).is_ok();
                if matches!(self.hands, front::Hands::Behind) {
                    if !pressed(&live) {
                        return Err(
                            "This control cannot be pressed here. Click it on its own".into()
                        );
                    }
                // A web page may take an accessibility press without acting.
                } else if renders_web(&self.app) || !pressed(&live) {
                    click_element(&IndexedElement {
                        bounds: element_bounds(&live),
                        ..wanted
                    })?;
                }
            }
            None => {
                ready(&self.app, &self.hands)?;
                self.hands.press(&self.app, "Command+n")?;
            }
        }
        self.new_item = Some(item);
        Ok(())
    }

    /// Whether the new item is in front with an empty text field in focus.
    /// Until the app has switched, the old item's own field still has the
    /// focus, so its role alone proves nothing: the window must have changed.
    pub(super) fn new_item_ready(&mut self) -> Result<bool, String> {
        self.hands.check(&self.app)?;
        let windows = self.window_count();
        let hands = &self.hands;
        let item = self.new_item.as_mut().ok_or("Nothing was opened")?;
        let window = hands
            .window(&self.app)
            .ok()
            .flatten()
            .filter(|w| w.pid().ok() == Some(self.app.pid));
        let title = window
            .as_ref()
            .and_then(|w| optional_string_attr(w, AX_TITLE_ATTRIBUTE));
        let Some(window) = window.filter(|_| title != item.title || windows > item.windows) else {
            item.changed = None;
            return if item.pressed.elapsed() > NEW_WAIT {
                Err(
                    "The window did not change (that item may already be open). Nothing was typed"
                        .into(),
                )
            } else {
                Ok(false)
            };
        };
        if item.changed.get_or_insert_with(Instant::now).elapsed() < NEW_SETTLE {
            return Ok(false);
        }
        let Some(focus) = hands.focused(&self.app).ok().flatten() else {
            return Ok(false);
        };
        if check_field(&self.app, &focus, true).is_err() {
            return Ok(false);
        }
        if optional_string_attr(&focus, AX_VALUE_ATTRIBUTE).is_some_and(|v| !v.trim().is_empty()) {
            return Err("The new item already has text in it. Nothing was typed".into());
        }
        item.title = title;
        self.window = window;
        self.key_target = Some(focus);
        Ok(true)
    }

    /// Tab, out of the field this batch wrote last, or on from the last Tab.
    pub(super) fn press_tab(&mut self) -> Result<(), String> {
        let field = self.targets.fields.last().ok_or("Nothing was written")?;
        if !field.left {
            take_focus(&field.element)?;
            field.verify(&self.app)?;
            check_recipient(&self.app, &field.element, true)?;
        }
        let from = self
            .hands
            .focused(&self.app)?
            .ok_or("Cannot verify focus")?;
        // It says when the focus has left it, before anything more is typed.
        check_recipient(&self.app, &from, true)?;
        ready(&self.app, &self.hands)?;
        self.hands.press(&self.app, "Tab")?;
        if let Some(field) = self.targets.fields.last_mut() {
            field.left = true;
        }
        self.tab_from = Some(from);
        self.key_target = None;
        Ok(())
    }

    /// Return, in the field this batch wrote and nowhere else.
    pub(super) fn submit(&mut self) -> Result<(), String> {
        let [field] = self.targets.fields.as_slice() else {
            return Err("No single field to submit".into());
        };
        let e = &field.element;
        take_focus(e)?;
        let text = field.text.as_deref().ok_or("Nothing was written")?;
        let elements = walk_tree(&self.window, self.limits).elements;
        // The field holds the text too, as read-only text inside it.
        let own = walk_tree(e, self.limits).elements;
        let shown_before = super::super::types::times_displayed(&elements, text)
            .saturating_sub(super::super::types::times_displayed(&own, text));
        // Last, right before the key: the same item, the same field, in focus
        // and holding exactly what was written.
        if let Some(item) = &self.new_item
            && optional_string_attr(&self.window, AX_TITLE_ATTRIBUTE) != item.title
        {
            return Err("The new item changed before it was submitted".into());
        }
        field.verify(&self.app)?;
        check_recipient(&self.app, e, true)?;
        ready(&self.app, &self.hands)?;
        self.hands.press(&self.app, "Return")?;
        self.targets.shown_before = shown_before;
        Ok(())
    }

    /// Return and then `text`, in the field this batch wrote. What Return does
    /// is the app's: it may send the text or take a suggestion. More is typed
    /// only when the field holds the same as before and one line break after
    /// what was written.
    pub(super) fn add_line(&mut self, text: &str) -> Result<(), String> {
        let [field] = self.targets.fields.as_slice() else {
            return Err("No single field to go on in".into());
        };
        take_focus(&field.element)?;
        let element = field.element.clone();
        let index = field.index;
        let value = || optional_string_attr(&element, AX_VALUE_ATTRIBUTE);
        let before = value().ok_or("Cannot read field value")?;
        let end = after_written(
            field.selection,
            field.text.as_deref().ok_or("Nothing was written")?,
        );
        if selection(&element)? != (end, 0) {
            return Err("The cursor is not after the text. Return was not pressed".into());
        }
        let expected = inserting(&before, (end, 0), "\n")?;
        self.submit()?;
        let pressed = Instant::now();
        while value().as_ref() != Some(&expected) || selection(&element) != Ok((end + 1, 0)) {
            if pressed.elapsed() > LINE_WAIT {
                return Err(
                    "Return was pressed and did not begin a new line in this field: it may have \
                     sent the text. The text after it was not typed"
                        .into(),
                );
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let mut line = Field::pin(&self.app, element.clone(), index, true)?;
        line.write(&self.app, &self.hands, text)?;
        self.targets.fields = vec![line];
        Ok(())
    }

    pub(super) fn holds(&self, text: &str) -> bool {
        self.targets.fields.iter().any(|field| {
            optional_string_attr(&field.element, AX_VALUE_ATTRIBUTE)
                .is_some_and(|value| value.contains(text))
        })
    }

    pub(super) fn submitted(&self, after: &AppSnapshot) -> Submission {
        let Some(field) = self.targets.fields.first() else {
            return Submission::Held;
        };
        let text = field.text.as_deref().unwrap_or_default();
        // A field that is gone holds nothing.
        if optional_string_attr(&field.element, AX_VALUE_ATTRIBUTE)
            .is_some_and(|value| value.contains(text))
        {
            Submission::Held
        } else if super::super::types::times_displayed(&after.elements, text)
            > self.targets.shown_before
        {
            Submission::Shown
        } else {
            Submission::Taken
        }
    }

    /// The live control a snapshot listed. Content added around it moves its
    /// number, so it may have another one now, but it must be the only control
    /// with the same role, label and place.
    fn find_again(&self, wanted: &IndexedElement) -> Result<AXUIElement, String> {
        let live = |index| {
            find_live_interactive(
                &self.window,
                0,
                &self.limits,
                &Instant::now(),
                &mut 0,
                index,
            )
        };
        let same = |e: &AXUIElement| {
            optional_string_attr(e, AX_ROLE_ATTRIBUTE).as_ref() == Some(&wanted.role)
                && optional_string_attr(e, AX_SUBROLE_ATTRIBUTE) == wanted.subrole
                && element_bounds(e) == wanted.bounds
                && pick_label(e) == wanted.title
        };
        if let Some(found) = live(wanted.index).filter(same) {
            return Ok(found);
        }
        let WalkState {
            elements: now,
            truncated,
            ..
        } = walk_tree(&self.window, self.limits);
        let mut matches = now.iter().filter(|e| {
            e.interactive
                && e.role == wanted.role
                && e.subrole == wanted.subrole
                && e.bounds == wanted.bounds
                && e.title == wanted.title
        });
        if let (Some(only), None, false) = (matches.next(), matches.next(), truncated)
            && let Some(found) = live(only.index).filter(same)
        {
            return Ok(found);
        }
        tracing::info!(
            role = %wanted.role,
            place_taken_by_same_role = now
                .iter()
                .any(|e| e.interactive && e.role == wanted.role && e.bounds == wanted.bounds),
            truncated,
            "computer_use batch target is gone"
        );
        Err("The window changed and this control is not where it was. Inspect it again.".into())
    }

    pub(super) fn bind_form(&mut self, fields: &[&IndexedElement]) -> Result<(), String> {
        for field in fields {
            let live = self.find_again(field)?;
            // Later steps name the field by the number the caller saw.
            let pinned = Field::pin(&self.app, live, Some(field.index), false)?;
            self.targets.fields.push(pinned);
        }
        Ok(())
    }

    pub(super) fn pin_text(&mut self, focus: AXUIElement, insert: bool) -> Result<(), String> {
        if let Some(target) = &self.key_target {
            check_recipient(&self.app, target, true)?;
        }
        let field = Field::pin(&self.app, focus, None, insert)?;
        self.targets.fields.push(field);
        Ok(())
    }

    pub(super) fn require_empty(&self, index: u32) -> Result<(), String> {
        let field = self.targets.fields.iter().find(|f| f.index == Some(index));
        if !field.is_some_and(|f| blank(Some(&f.original))) {
            return Err("This field already holds text. Use set_value to replace it".into());
        }
        Ok(())
    }

    pub(super) fn write_text(&mut self, index: Option<u32>, text: &str) -> Result<(), String> {
        let field = self
            .targets
            .fields
            .iter_mut()
            .find(|f| f.index == index && f.written.is_none())
            .ok_or("No pinned text field")?;
        field.write(&self.app, &self.hands, text)
    }

    pub(super) fn confirm_fields(&self, count: usize) -> Result<(), String> {
        ready(&self.app, &self.hands)?;
        if self.targets.fields.len() != count {
            return Err("Incomplete field set".into());
        }
        for field in self.targets.fields.iter().filter(|f| !f.left) {
            field.verify(&self.app)?;
        }
        Ok(())
    }

    pub(super) fn scroll_pane(
        &mut self,
        focus: AXUIElement,
        horizontal: bool,
        forward: bool,
    ) -> Result<(), String> {
        if self.targets.scroll.is_none() {
            self.targets.scroll = pane_around(&self.app, &focus).map(|pane| (focus, pane));
        }
        let (target, pane) = self
            .targets
            .scroll
            .as_ref()
            .ok_or("No scroll area at focus")?;
        check_recipient(&self.app, target, true)?;
        check_recipient(&self.app, pane, false)?;
        if optional_string_attr(pane, AX_ROLE_ATTRIBUTE).as_deref() != Some("AXScrollArea")
            || optional_bool_attr(pane, AX_ENABLED_ATTRIBUTE) == Some(false)
        {
            return Err("The scroll pane is no longer available".into());
        }
        check_recipient(&self.app, pane, false)?;
        move_pane(pane, horizontal, forward, 1.0, || {
            check_recipient(&self.app, target, true)?;
            ready(&self.app, &self.hands)
        })
    }
}

/// The scroll area `element` is in.
pub(super) fn pane_around(app: &AppInfo, element: &AXUIElement) -> Option<AXUIElement> {
    let mut current = element.clone();
    for _ in 0..16 {
        if current.pid().ok() != Some(app.pid) {
            return None;
        }
        if optional_string_attr(&current, AX_ROLE_ATTRIBUTE).as_deref() == Some("AXScrollArea") {
            return Some(current);
        }
        current = current
            .element_attribute(AX_PARENT_ATTRIBUTE)
            .ok()
            .flatten()?;
    }
    None
}

/// Move `pane` by its own scrollbar. `last` runs right before the move.
pub(super) fn move_pane(
    pane: &AXUIElement,
    horizontal: bool,
    forward: bool,
    pages: f64,
    last: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    // AppKit can advertise AXScrollDownByPage but reject the action.
    // Use only this pane's own normalized scrollbar, never a wheel event.
    let (link, orientation) = if horizontal {
        ("AXHorizontalScrollBar", "AXHorizontalOrientation")
    } else {
        ("AXVerticalScrollBar", "AXVerticalOrientation")
    };
    let bar = pane
        .element_attribute(link)
        .ok()
        .flatten()
        .ok_or("Missing scrollbar")?;
    if optional_string_attr(&bar, AX_ROLE_ATTRIBUTE).as_deref() != Some("AXScrollBar")
        || optional_string_attr(&bar, "AXOrientation").as_deref() != Some(orientation)
        || optional_bool_attr(&bar, AX_ENABLED_ATTRIBUTE) != Some(true)
        || !bar
            .is_attribute_settable(AX_VALUE_ATTRIBUTE)
            .unwrap_or(false)
    {
        return Err("Unsupported scrollbar".into());
    }
    let extent = |attr| {
        let size = pane
            .size_attribute(attr)
            .ok()
            .flatten()
            .ok_or("Missing scroll geometry")?;
        Ok::<_, String>(if horizontal { size.width } else { size.height })
    };
    let position = || {
        bar.f64_attribute(AX_VALUE_ATTRIBUTE)
            .ok()
            .flatten()
            .filter(|v| (0.0..=1.0).contains(v))
            .ok_or("Unknown scroll position")
    };
    let from = position()?;
    let to = page_position(
        from,
        extent("AXSize")?,
        extent("AXContentSize")?,
        forward,
        pages,
    )?;
    if to != from {
        last()?;
        bar.set_f64_attribute(AX_VALUE_ATTRIBUTE, to)
            .map_err(|e| e.to_string())?;
        let actual = position()?;
        if (forward && actual <= from) || (!forward && actual >= from) {
            return Err("Scrollbar did not confirm movement".into());
        }
    }
    Ok(())
}

fn page_position(
    from: f64,
    viewport: f64,
    content: f64,
    forward: bool,
    pages: f64,
) -> Result<f64, String> {
    if !viewport.is_finite() || !content.is_finite() || viewport <= 0.0 || content <= viewport {
        return Err("No measurable scroll range".into());
    }
    let step = pages * viewport / (content - viewport);
    Ok((from + if forward { step } else { -step }).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_dialog_or_another_window_is_not_a_panel() {
        assert!(is_panel(Some("AXUnknown")) && is_panel(Some("AXFloatingWindow")));
        for other in [
            Some("AXStandardWindow"),
            Some("AXDialog"),
            Some("AXSystemDialog"),
            None,
        ] {
            assert!(!is_panel(other), "{other:?}");
        }
    }

    #[test]
    fn page_scroll_respects_range_and_edges() {
        assert_eq!(page_position(0.0, 100.0, 500.0, true, 1.0).unwrap(), 0.25);
        assert_eq!(page_position(0.2, 100.0, 500.0, false, 1.0).unwrap(), 0.0);
        assert_eq!(page_position(0.9, 100.0, 500.0, true, 1.0).unwrap(), 1.0);
        assert!(page_position(0.0, 100.0, 100.0, true, 1.0).is_err());
        assert!(page_position(0.0, 0.0, 100.0, true, 1.0).is_err());
        assert!(page_position(0.0, 100.0, f64::NAN, true, 1.0).is_err());
    }

    #[test]
    fn selected_text_uses_utf16_offsets() {
        assert_eq!(inserting("a🍏b", (1, 2), "X").unwrap(), "aXb");
        // A line goes right after the text, whatever follows it.
        assert_eq!(after_written(None, "a🍏"), 3);
        let end = after_written(Some((1, 2)), "XY");
        assert_eq!(inserting("aXYb", (end, 0), "\n").unwrap(), "aXY\nb");
        assert_eq!(inserting("a🍏b", (3, 0), "X").unwrap(), "a🍏Xb");
        assert!(inserting("a🍏b", (2, 0), "X").is_err());
        assert!(inserting("abc", (1, usize::MAX), "X").is_err());
    }
}
