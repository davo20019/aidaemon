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
}

#[derive(Default)]
pub(super) struct Targets {
    fields: Vec<Field>,
    scroll: Option<(AXUIElement, AXUIElement)>,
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
                    && optional_bool_attr(&w, AX_MAIN_ATTRIBUTE) == Some(true)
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

fn ready(app: &AppInfo) -> Result<(), String> {
    verify_foreground(app)?;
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
        })
    }

    fn write(&mut self, app: &AppInfo, text: &str) -> Result<(), String> {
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
        ready(app)?;
        // An exact value already present needs no write.
        if expected != self.original {
            e.set_string_attribute(attribute, text)
                .map_err(|e| e.to_string())?;
        }
        self.written = Some(expected);
        // A web page takes the value a moment after the write returns.
        for _ in 0..10 {
            if optional_string_attr(&self.element, AX_VALUE_ATTRIBUTE) == self.written {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        self.verify(app)
    }

    fn verify(&self, app: &AppInfo) -> Result<(), String> {
        check_field(app, &self.element, self.index.is_none())?;
        if self.written.is_none()
            || optional_string_attr(&self.element, AX_VALUE_ATTRIBUTE) != self.written
        {
            return Err("The edited field did not confirm its full value".into());
        }
        Ok(())
    }
}

impl MacBatch {
    pub(super) fn bind_form(&mut self, fields: &[&IndexedElement]) -> Result<(), String> {
        let start = Instant::now();
        for field in fields {
            let live =
                find_live_interactive(&self.window, 0, &self.limits, &start, &mut 0, field.index)
                    .ok_or("Field is no longer present")?;
            // Index alone is unsafe when a form has re-rendered.
            if optional_string_attr(&live, AX_ROLE_ATTRIBUTE).as_ref() != Some(&field.role)
                || optional_string_attr(&live, AX_SUBROLE_ATTRIBUTE) != field.subrole
                || element_bounds(&live) != field.bounds
                || pick_label(&live) != field.title
            {
                return Err("Form changed. Inspect it again.".into());
            }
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

    pub(super) fn write_text(&mut self, index: Option<u32>, text: &str) -> Result<(), String> {
        let field = self
            .targets
            .fields
            .iter_mut()
            .find(|f| f.index == index)
            .ok_or("No pinned text field")?;
        field.write(&self.app, text)
    }

    pub(super) fn confirm_fields(&self, count: usize) -> Result<(), String> {
        ready(&self.app)?;
        if self.targets.fields.len() != count {
            return Err("Incomplete field set".into());
        }
        for field in &self.targets.fields {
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
            let mut current = focus.clone();
            for _ in 0..16 {
                if current.pid().ok() != Some(self.app.pid) {
                    break;
                }
                if optional_string_attr(&current, AX_ROLE_ATTRIBUTE).as_deref()
                    == Some("AXScrollArea")
                {
                    self.targets.scroll = Some((focus, current));
                    break;
                }
                let Ok(Some(parent)) = current.element_attribute(AX_PARENT_ATTRIBUTE) else {
                    break;
                };
                current = parent;
            }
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
        check_recipient(&self.app, &bar, false)?;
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
        let to = page_position(from, extent("AXSize")?, extent("AXContentSize")?, forward)?;
        if to != from {
            check_recipient(&self.app, target, true)?;
            ready(&self.app)?;
            bar.set_f64_attribute(AX_VALUE_ATTRIBUTE, to)
                .map_err(|e| e.to_string())?;
            let actual = position()?;
            if (forward && actual <= from) || (!forward && actual >= from) {
                return Err("Scrollbar did not confirm movement".into());
            }
        }
        Ok(())
    }
}

fn page_position(from: f64, viewport: f64, content: f64, forward: bool) -> Result<f64, String> {
    if !viewport.is_finite() || !content.is_finite() || viewport <= 0.0 || content <= viewport {
        return Err("No measurable scroll range".into());
    }
    let step = viewport / (content - viewport);
    Ok((from + if forward { step } else { -step }).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn page_scroll_respects_range_and_edges() {
        assert_eq!(page_position(0.0, 100.0, 500.0, true).unwrap(), 0.25);
        assert_eq!(page_position(0.2, 100.0, 500.0, false).unwrap(), 0.0);
        assert_eq!(page_position(0.9, 100.0, 500.0, true).unwrap(), 1.0);
        assert!(page_position(0.0, 100.0, 100.0, true).is_err());
        assert!(page_position(0.0, 0.0, 100.0, true).is_err());
        assert!(page_position(0.0, 100.0, f64::NAN, true).is_err());
    }

    #[test]
    fn selected_text_uses_utf16_offsets() {
        assert_eq!(inserting("a🍏b", (1, 2), "X").unwrap(), "aXb");
        assert_eq!(inserting("a🍏b", (3, 0), "X").unwrap(), "a🍏Xb");
        assert!(inserting("a🍏b", (2, 0), "X").is_err());
        assert!(inserting("abc", (1, usize::MAX), "X").is_err());
    }
}
