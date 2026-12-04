//! Browser action risk classification.
//!
//! This module provides a lightweight, self-contained classifier that assigns a
//! [`BrowserActionRisk`] to every browser action *before* it executes.  Task 7
//! (approval enforcement) consumes this output — this module has NO side effects
//! and makes NO approval decisions itself.
//!
//! ## Class definitions
//!
//! | Class            | Actions                                 | Notes                                   |
//! |------------------|-----------------------------------------|-----------------------------------------|
//! | `Observation`    | get_text, screenshot, scroll, wait, list_tabs | Read-only; no page mutations       |
//! | `Navigation`     | navigate, new_tab, switch_tab           | Changes current URL / active tab        |
//! | `Mutation`       | click, fill, execute_js                 | Alters page state; `execute_js` always sensitive |
//! | `Administrative` | render_pdf, close, close_tab, set_mode  | Local rendering/lifecycle operations |
//!
//! Unknown actions (not in the schema) default to `Mutation` with
//! `sensitive = false`.  This is the *most
//! restrictive sane default*: Task 7 will prompt for anything Mutation-or-above,
//! so an unrecognised action is never silently treated as a free observation.
//!
//! ## Point of action
//!
//! Whether a click or fill needs the owner every time is decided from typed
//! DOM facts about the element it targets ([`ElementFacts`], read from the
//! live page by a constant script), never from words in the selector, the
//! script or the page: an opaque selector (`#btn-3`) names nothing. See
//! [`click_needs_owner`] and [`fill_needs_owner`]; facts that cannot be read
//! count as point of action.

// `classify` is intentionally public so Task 7 can call it.  It has no callers
// yet (Task 7 is a separate commit), so `` prevents a spurious
// Clippy warning until Task 7 wires approval enforcement.

pub use aidaemon_tools::web::local_site_key;
use aidaemon_tools::web::{BlockedHostClass, classify_blocked_host};

// ─── Network policy glue (SSRF) ─────────────────────────────────────────────────
//
// ONE source of truth for "what is a blocked host" lives in
// `web_fetch::classify_blocked_host` / `validate_url_for_ssrf`. This module only
// adapts that shared decision into a SECRET-SAFE, structured error for the
// browser tool: the returned message names ONLY the host class — never the URL,
// path, query, or any embedded credentials. (The classifier never receives the
// chance to echo caller data: it returns a fixed enum, and we render only its
// `.label()`.)

/// A request that the private-network policy refuses to allow. Carries only the
/// host CLASS — by construction it cannot leak the URL or any secret.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockedRequest {
    pub class: BlockedHostClass,
}

impl BlockedRequest {
    /// A user/LLM-facing, secret-free message: only the fixed host-class label.
    pub fn message(self) -> String {
        format!("Navigation blocked: target is a {}", self.class.label())
    }

    /// Only a loopback target can be opened with the owner's approval.
    pub fn is_loopback(self) -> bool {
        self.class == BlockedHostClass::Loopback
    }
}

/// Validate a URL against the shared private-network policy.
///
/// Returns `Ok(())` for an allowed public http(s) URL, or `Err(BlockedRequest)`
/// naming only the host class for anything the shared policy blocks (loopback,
/// RFC1918/unique-local private ranges, link-local/metadata, IPv4-mapped IPv6,
/// disallowed schemes, malformed URLs).
///
/// This is the single seam every browser code path (tool-initiated navigation,
/// final-URL revalidation, and — if/when CDP interception lands — per-request
/// interception) should call, so the policy never diverges between surfaces.
pub fn validate_network_url(url: &str) -> Result<(), BlockedRequest> {
    match classify_blocked_host(url) {
        None => Ok(()),
        Some(class) => Err(BlockedRequest { class }),
    }
}

// ─── Types ────────────────────────────────────────────────────────────────────

/// Coarse risk category for a browser action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrowserRiskClass {
    /// Read-only: get_text, screenshot, wait, list_tabs.
    Observation,
    /// Changes the active URL or tab: navigate, new_tab, switch_tab.
    Navigation,
    /// Modifies page state: click, fill, execute_js.
    Mutation,
    /// Local rendering/lifecycle operations: render_pdf, close, close_tab,
    /// set_mode.
    ///
    /// Not listed in the task's three named buckets but required for exhaustive
    /// coverage.  Task 7 can treat these as low-risk (session teardown / mode
    /// switch) or prompt at its discretion.
    Administrative,
}

/// Full risk descriptor for a single browser action invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrowserActionRisk {
    /// Coarse class (see [`BrowserRiskClass`]).
    pub class: BrowserRiskClass,
    /// `true` when the action has elevated inherent risk regardless of context.
    /// `execute_js` is **always** sensitive because arbitrary JavaScript can
    /// exfiltrate credentials, submit forms, or perform account actions.
    pub sensitive: bool,
}

// ─── Element facts ────────────────────────────────────────────────────────────

/// Typed DOM facts about the element a click or fill targets, read from the
/// live page by [`ELEMENT_FACTS_FN`]. The facts describe the nearest
/// interactive element at or above the selector's match (a label resolves to
/// its control). Text on the page (labels, accessible names) is never part
/// of the decision.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(default)]
pub struct ElementFacts {
    /// Lowercase tag name.
    pub tag: String,
    /// The explicit ARIA `role` attribute, lowercased.
    pub role: Option<String>,
    /// For an `<input>`, its `type` property, lowercased.
    pub input_type: Option<String>,
    /// The `autocomplete` attribute, lowercased (a token list).
    pub autocomplete: Option<String>,
    /// Scheme of the nearest `a[href]` ancestor-or-self, if any
    /// (`https`, `javascript`, ...).
    pub link_scheme: Option<String>,
    /// That link carries a `download` attribute.
    pub link_download: bool,
    /// The element is a submit control of a form (`button` of type submit,
    /// `input` of type submit or image).
    pub submits_form: bool,
    /// The effective method of the element's form (`formmethod` on the
    /// submitter, else the form's `method`), lowercased; `None` outside a form.
    pub form_method: Option<String>,
    /// The form is marked as a search (`role=search`, a `<search>` ancestor,
    /// or an `input type=search` inside it).
    pub search_form: bool,
    /// A disclosure control: `<summary>`, or `aria-expanded` /
    /// `aria-haspopup` present.
    pub disclosure: bool,
    /// A fillable target: a text-like `<input>`, a `<textarea>`, a value
    /// control (`range`, `color`, `date`, `number`, …), or contenteditable
    /// content. `<select>`, checkbox/radio, file and button inputs are not
    /// `editable`; the fill policy judges them by their tag/input type.
    pub editable: bool,
}

/// Constant JS function bound to the resolved element (`this`) through
/// `call_js_fn`; the selector is never interpolated into script source. It
/// returns the JSON shape of [`ElementFacts`].
pub const ELEMENT_FACTS_FN: &str = r#"function() {
  const INTERACTIVE = 'a[href],button,input,select,textarea,summary,label,option,'
    + '[contenteditable=""],[contenteditable="true"],[role="button"],[role="link"],'
    + '[role="tab"],[role="menuitem"],[role="menuitemcheckbox"],[role="menuitemradio"],'
    + '[role="option"],[role="checkbox"],[role="radio"],[role="switch"],[role="treeitem"],'
    + '[role="combobox"],[role="textbox"],[role="searchbox"]';
  let el = (this.closest && this.closest(INTERACTIVE)) || this;
  if (el.tagName === 'LABEL' && el.control) el = el.control;
  const tag = String(el.tagName || '').toLowerCase();
  const attr = (name) => {
    const value = el.getAttribute ? el.getAttribute(name) : null;
    return value === null ? null : value.trim().toLowerCase();
  };
  const link = el.closest ? el.closest('a[href]') : null;
  let linkScheme = null;
  if (link) {
    try { linkScheme = new URL(link.href, document.baseURI).protocol.replace(':', '').toLowerCase(); }
    catch (_) { linkScheme = 'invalid'; }
  }
  const type = typeof el.type === 'string' ? el.type.toLowerCase() : null;
  const form = el.form || (el.closest ? el.closest('form') : null);
  const submits = !!form && ((tag === 'button' && type === 'submit')
    || (tag === 'input' && (type === 'submit' || type === 'image')));
  let method = null;
  if (form) {
    method = ((submits && el.getAttribute('formmethod')) || form.getAttribute('method') || 'get')
      .trim().toLowerCase();
  }
  const search = !!form && ((form.getAttribute('role') || '').toLowerCase() === 'search'
    || !!form.closest('search,[role="search"]')
    || !!form.querySelector('input[type="search"]'));
  const nonText = ['button', 'submit', 'reset', 'image', 'checkbox', 'radio', 'file',
    'hidden'];
  const editable = !!el.isContentEditable || tag === 'textarea'
    || (tag === 'input' && !nonText.includes(type));
  return {
    tag,
    role: attr('role'),
    input_type: tag === 'input' ? type : null,
    autocomplete: attr('autocomplete'),
    link_scheme: linkScheme,
    link_download: !!link && link.hasAttribute('download'),
    submits_form: submits,
    form_method: method,
    search_form: search,
    disclosure: tag === 'summary' || (el.hasAttribute && (el.hasAttribute('aria-expanded')
      || el.hasAttribute('aria-haspopup'))),
    editable,
  };
}"#;

/// What reading a target's facts found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetFacts {
    /// The session has no page yet: the call runs on a fresh blank page,
    /// where nothing can be submitted.
    NoPage,
    /// No element matches the selector.
    Missing,
    /// The element's facts.
    Element(ElementFacts),
    /// The facts could not be read; treated as point of action.
    Unreadable,
}

/// How far the owner's approval of a click or fill reaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionScope {
    /// Navigation or local page state: at most the session's ordinary
    /// approval.
    Ordinary,
    /// A button or handler-driven element: what it does is a script the DOM
    /// cannot show, but not a form, a secret or a download. The first such
    /// click on a site asks; the owner's session approval covers that site
    /// (its origin) for the rest of the browser session.
    Site,
    /// Point of action: asks every time, whatever was approved before.
    PointOfAction,
}

impl TargetFacts {
    /// How far an approval of `action` on this target reaches. A missing
    /// element or a blank page cannot be acted on, so they are ordinary;
    /// facts that could not be read are point of action (fail safe).
    pub fn scope(&self, action: &str) -> ActionScope {
        match self {
            Self::NoPage | Self::Missing => ActionScope::Ordinary,
            Self::Unreadable => ActionScope::PointOfAction,
            Self::Element(facts) => match action {
                "click" => click_scope(facts),
                "fill" => fill_scope(facts),
                _ => ActionScope::PointOfAction,
            },
        }
    }

    /// Whether `action` on this target needs the owner for this exact call.
    pub fn needs_owner(&self, action: &str) -> bool {
        self.scope(action) == ActionScope::PointOfAction
    }

    /// Whether `action` on this target remains a one-time point of action even
    /// on a local dev site owned by the current work (`WorkOwned`): credentials,
    /// payment/OTP autofill fields, file uploads, downloads, non-HTTP(S) link
    /// schemes, or unreadable DOM facts.
    pub fn is_sensitive_even_when_work_owned(&self, action: &str) -> bool {
        match self {
            Self::NoPage | Self::Missing => false,
            Self::Unreadable => true,
            Self::Element(facts) => match action {
                "fill" => {
                    matches!(facts.input_type.as_deref(), Some("password" | "file"))
                        || has_sensitive_autocomplete(facts)
                }
                "click" => match facts.link_scheme.as_deref() {
                    Some("http" | "https") => facts.link_download,
                    Some(_) => true,
                    None => false,
                },
                _ => true,
            },
        }
    }
}

fn has_sensitive_autocomplete(facts: &ElementFacts) -> bool {
    facts.autocomplete.as_deref().is_some_and(|tokens| {
        tokens.split_ascii_whitespace().any(|token| {
            token.starts_with("cc-")
                || matches!(
                    token,
                    "current-password" | "new-password" | "one-time-code" | "transaction-amount"
                )
        })
    })
}

fn role_is(facts: &ElementFacts, roles: &[&str]) -> bool {
    facts
        .role
        .as_deref()
        .is_some_and(|role| roles.contains(&role))
}

/// How far approving a click on this element reaches. Point of action:
/// submitting a form with a non-GET method (POST/PUT/dialog/etc.), including a
/// search form. Ordinary: a web link, a disclosure, a selection control,
/// focusing a text field, or a search form's GET submit. Site-scoped: a GET
/// form submit (filters, "Apply", pagination) and other handler-driven elements
/// whose effect is a script the DOM cannot show. A link that is not a plain web
/// link (a `javascript:` or other scheme, a download) is point of action.
pub fn click_scope(facts: &ElementFacts) -> ActionScope {
    if facts.submits_form {
        let method = facts.form_method.as_deref().unwrap_or("get");
        let posts = method != "get";
        return if posts {
            ActionScope::PointOfAction
        } else if facts.search_form {
            ActionScope::Ordinary
        } else {
            ActionScope::Site
        };
    }
    match facts.link_scheme.as_deref() {
        Some("http" | "https") if !facts.link_download => return ActionScope::Ordinary,
        Some(_) => return ActionScope::PointOfAction,
        None => {}
    }
    if role_is(facts, &["link"]) || facts.disclosure || facts.tag == "summary" {
        return ActionScope::Ordinary;
    }
    let selection = matches!(facts.tag.as_str(), "select" | "option")
        || matches!(facts.input_type.as_deref(), Some("checkbox" | "radio"))
        || role_is(facts, &["tab", "option", "treeitem", "combobox"]);
    if selection || facts.editable {
        ActionScope::Ordinary
    } else {
        ActionScope::Site
    }
}

/// Whether clicking this element needs the owner every time.
pub fn click_needs_owner(facts: &ElementFacts) -> bool {
    click_scope(facts) == ActionScope::PointOfAction
}

/// The origin (`scheme://host[:port]`) of `url`, parsed as a URL: the key
/// a site-scoped approval covers. `None` for an opaque origin (`about:`,
/// `data:`, a malformed URL), which no approval can cover.
pub fn site_origin(url: &str) -> Option<String> {
    let origin = reqwest::Url::parse(url.trim()).ok()?.origin();
    origin.is_tuple().then(|| origin.ascii_serialization())
}

/// How far approving a fill on this element reaches, judged from typed DOM
/// effects — never from the selector or the page's words.
///
/// Point of action: a password or payment/one-time-code autofill field, a file
/// input, or an element that cannot be filled at all (its effect is unknown).
/// Site-scoped: a `<select>` in a non-GET form, where an `onchange` handler can
/// submit the form. Ordinary: text-like inputs, `<textarea>`, contenteditable
/// content, value controls (range/color/date/time/month/week/datetime-local/
/// number), and `<select>` outside a form or in a GET form. `autocomplete` is a
/// typed token list (HTML autofill field names), matched exactly per token.
pub fn fill_scope(facts: &ElementFacts) -> ActionScope {
    if matches!(facts.input_type.as_deref(), Some("password" | "file"))
        || has_sensitive_autocomplete(facts)
    {
        return ActionScope::PointOfAction;
    }
    if facts.tag == "select" {
        let posts = !matches!(facts.form_method.as_deref(), None | Some("get"));
        return if posts {
            ActionScope::Site
        } else {
            ActionScope::Ordinary
        };
    }
    if !facts.editable {
        return ActionScope::PointOfAction;
    }
    ActionScope::Ordinary
}

/// Whether filling this element needs the owner every time.
pub fn fill_needs_owner(facts: &ElementFacts) -> bool {
    fill_scope(facts) == ActionScope::PointOfAction
}

// ─── Classifier ───────────────────────────────────────────────────────────────

/// Classify the risk of a browser action.
///
/// # Parameters
/// - `action`   — the action string from the tool call (`"click"`, `"navigate"`, …).
///
/// # Returns
/// A [`BrowserActionRisk`] that describes the class and sensitivity. Whether a
/// click or fill is point of action comes from its target's [`ElementFacts`].
pub fn classify(action: &str) -> BrowserActionRisk {
    match action {
        // ── Observation ───────────────────────────────────────────────────────
        "get_text" | "inspect_page" | "screenshot" | "scroll" | "wait" | "list_tabs"
        | "get_console_logs" | "get_network_errors" => BrowserActionRisk {
            class: BrowserRiskClass::Observation,
            sensitive: false,
        },

        // ── Navigation ────────────────────────────────────────────────────────
        "navigate" | "new_tab" | "switch_tab" => BrowserActionRisk {
            class: BrowserRiskClass::Navigation,
            sensitive: false,
        },

        // ── Mutation: click / fill ────────────────────────────────────────────
        "click" | "fill" => BrowserActionRisk {
            class: BrowserRiskClass::Mutation,
            sensitive: false,
        },

        // ── Mutation: execute_js ──────────────────────────────────────────────
        "execute_js" => BrowserActionRisk {
            class: BrowserRiskClass::Mutation,
            // Always sensitive: arbitrary JS can exfiltrate credentials, submit
            // forms, or perform account actions regardless of script content.
            sensitive: true,
        },

        // ── Administrative ────────────────────────────────────────────────────
        "render_pdf" | "close" | "close_tab" | "set_mode" => BrowserActionRisk {
            class: BrowserRiskClass::Administrative,
            sensitive: false,
        },

        // ── Unknown ───────────────────────────────────────────────────────────
        // Default to the most restrictive sane class so that a future action
        // added to the schema is never accidentally treated as a free observation.
        _ => BrowserActionRisk {
            class: BrowserRiskClass::Mutation,
            sensitive: false,
        },
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actions_map_to_their_class() {
        let cases = [
            ("navigate", BrowserRiskClass::Navigation),
            ("screenshot", BrowserRiskClass::Observation),
            ("render_pdf", BrowserRiskClass::Administrative),
            ("click", BrowserRiskClass::Mutation),
            ("fill", BrowserRiskClass::Mutation),
            ("get_text", BrowserRiskClass::Observation),
            ("inspect_page", BrowserRiskClass::Observation),
            ("scroll", BrowserRiskClass::Observation),
            ("execute_js", BrowserRiskClass::Mutation),
            ("wait", BrowserRiskClass::Observation),
            ("list_tabs", BrowserRiskClass::Observation),
            ("get_console_logs", BrowserRiskClass::Observation),
            ("get_network_errors", BrowserRiskClass::Observation),
            ("new_tab", BrowserRiskClass::Navigation),
            ("switch_tab", BrowserRiskClass::Navigation),
            ("close_tab", BrowserRiskClass::Administrative),
            ("set_mode", BrowserRiskClass::Administrative),
            ("close", BrowserRiskClass::Administrative),
            ("teleport_browser", BrowserRiskClass::Mutation),
        ];
        for (action, class) in cases {
            let risk = classify(action);
            assert_eq!(risk.class, class, "{action}");
            assert_eq!(risk.sensitive, action == "execute_js", "{action}");
        }
    }

    fn element(tag: &str) -> ElementFacts {
        ElementFacts {
            tag: tag.to_string(),
            ..ElementFacts::default()
        }
    }

    fn submit(method: Option<&str>, search: bool) -> ElementFacts {
        ElementFacts {
            input_type: None,
            submits_form: true,
            form_method: method.map(str::to_string),
            search_form: search,
            ..element("button")
        }
    }

    /// The selector says nothing: the same opaque selector is ordinary on a
    /// link and point of action on a form's submit button.
    #[test]
    fn opaque_selectors_are_judged_by_their_element() {
        let link = ElementFacts {
            link_scheme: Some("https".into()),
            ..element("a")
        };
        assert!(!click_needs_owner(&link));
        assert!(click_needs_owner(&submit(Some("post"), false)));
        // A GET submit is site-scoped; POST is point of action.
        assert!(!click_needs_owner(&submit(None, false)));
        assert!(!click_needs_owner(&submit(Some("get"), false)));
    }

    #[test]
    fn a_search_forms_get_submit_is_ordinary_but_a_posted_one_is_not() {
        assert!(!click_needs_owner(&submit(Some("get"), true)));
        assert!(!click_needs_owner(&submit(None, true)));
        assert!(click_needs_owner(&submit(Some("post"), true)));
    }

    /// A plain button's effect is a script the DOM cannot show, so it is
    /// site-scoped; a link that is not a plain web link asks every time.
    #[test]
    fn handler_driven_buttons_are_site_scoped() {
        for facts in [
            element("button"),
            ElementFacts {
                role: Some("button".into()),
                ..element("div")
            },
            ElementFacts {
                role: Some("switch".into()),
                ..element("div")
            },
            element("div"),
        ] {
            assert_eq!(click_scope(&facts), ActionScope::Site, "{facts:?}");
            assert!(!click_needs_owner(&facts), "{facts:?}");
        }
        for facts in [
            ElementFacts {
                link_scheme: Some("javascript".into()),
                ..element("a")
            },
            ElementFacts {
                link_scheme: Some("https".into()),
                link_download: true,
                ..element("a")
            },
            ElementFacts {
                link_scheme: Some("invalid".into()),
                ..element("a")
            },
        ] {
            assert_eq!(click_scope(&facts), ActionScope::PointOfAction, "{facts:?}");
        }
        assert_eq!(
            click_scope(&submit(Some("post"), false)),
            ActionScope::PointOfAction
        );
    }

    /// A GET form submit (filters, Apply, pagination) is site-scoped, but a
    /// search form's GET submit stays ordinary and POST submits stay point of
    /// action.
    #[test]
    fn get_form_submit_scopes_by_search_and_method() {
        for facts in [
            submit(Some("get"), false),
            submit(None, false),
            ElementFacts {
                tag: "input".into(),
                input_type: Some("submit".into()),
                submits_form: true,
                form_method: Some("get".into()),
                ..Default::default()
            },
        ] {
            assert_eq!(click_scope(&facts), ActionScope::Site, "{facts:?}");
        }
        for facts in [submit(Some("get"), true), submit(None, true)] {
            assert_eq!(click_scope(&facts), ActionScope::Ordinary, "{facts:?}");
        }
        for facts in [submit(Some("post"), false), submit(Some("post"), true)] {
            assert_eq!(click_scope(&facts), ActionScope::PointOfAction, "{facts:?}");
        }
    }

    #[test]
    fn a_site_is_its_parsed_origin() {
        assert_eq!(
            site_origin("https://Shop.Example.test/cart?id=1#x").as_deref(),
            Some("https://shop.example.test")
        );
        assert_eq!(
            site_origin("https://shop.example.test:443/").as_deref(),
            Some("https://shop.example.test")
        );
        assert_eq!(
            site_origin("http://shop.example.test:8080/a").as_deref(),
            Some("http://shop.example.test:8080")
        );
        assert_eq!(
            site_origin("https://user:secret@shop.example.test/").as_deref(),
            Some("https://shop.example.test")
        );
        assert_eq!(site_origin("about:blank"), None);
        assert_eq!(site_origin("data:text/html,hi"), None);
    }

    #[test]
    fn local_ui_state_clicks_are_ordinary() {
        let ordinary = [
            ElementFacts {
                disclosure: true,
                ..element("button")
            },
            element("summary"),
            element("select"),
            ElementFacts {
                input_type: Some("checkbox".into()),
                ..element("input")
            },
            ElementFacts {
                role: Some("tab".into()),
                ..element("div")
            },
            ElementFacts {
                input_type: Some("text".into()),
                editable: true,
                ..element("input")
            },
        ];
        for facts in ordinary {
            assert!(!click_needs_owner(&facts), "{facts:?}");
        }
    }

    #[test]
    fn filling_a_secret_or_payment_field_needs_the_owner() {
        let text = ElementFacts {
            input_type: Some("text".into()),
            editable: true,
            ..element("input")
        };
        assert!(!fill_needs_owner(&text));
        assert!(fill_needs_owner(&ElementFacts {
            input_type: Some("password".into()),
            ..text.clone()
        }));
        for autocomplete in [
            "cc-number",
            "billing cc-csc",
            "current-password",
            "one-time-code",
            "new-password",
            "transaction-amount",
        ] {
            assert_eq!(
                fill_scope(&ElementFacts {
                    autocomplete: Some(autocomplete.into()),
                    ..text.clone()
                }),
                ActionScope::PointOfAction,
                "{autocomplete}"
            );
        }
        assert!(!fill_needs_owner(&ElementFacts {
            autocomplete: Some("email".into()),
            ..text.clone()
        }));
        assert_eq!(
            fill_scope(&ElementFacts {
                input_type: Some("file".into()),
                ..text.clone()
            }),
            ActionScope::PointOfAction
        );
        assert_eq!(fill_scope(&element("button")), ActionScope::PointOfAction);
    }

    /// Filling ordinary value controls is a page-local edit; a `<select>` in a
    /// non-GET form can auto-submit on change, so it is site-scoped.
    #[test]
    fn fill_scopes_track_typed_dom_effects() {
        let ordinary = [
            ElementFacts {
                input_type: Some("text".into()),
                editable: true,
                ..element("input")
            },
            ElementFacts {
                input_type: Some("range".into()),
                editable: true,
                ..element("input")
            },
            ElementFacts {
                input_type: Some("color".into()),
                editable: true,
                ..element("input")
            },
            ElementFacts {
                input_type: Some("date".into()),
                editable: true,
                ..element("input")
            },
            ElementFacts {
                input_type: Some("number".into()),
                editable: true,
                ..element("input")
            },
            ElementFacts {
                input_type: Some("time".into()),
                editable: true,
                ..element("input")
            },
            ElementFacts {
                editable: true,
                ..element("textarea")
            },
            ElementFacts {
                editable: true,
                ..element("div")
            },
            element("select"),
            ElementFacts {
                form_method: Some("get".into()),
                ..element("select")
            },
        ];
        for facts in ordinary {
            assert_eq!(fill_scope(&facts), ActionScope::Ordinary, "{facts:?}");
            assert_eq!(
                TargetFacts::Element(facts.clone()).scope("fill"),
                ActionScope::Ordinary
            );
            assert!(!fill_needs_owner(&facts), "{facts:?}");
        }
        for method in [Some("post"), Some("dialog"), Some("put")] {
            let facts = ElementFacts {
                form_method: method.map(str::to_string),
                ..element("select")
            };
            assert_eq!(fill_scope(&facts), ActionScope::Site, "{facts:?}");
            assert!(!fill_needs_owner(&facts), "{facts:?}");
        }
        assert_eq!(
            fill_scope(&ElementFacts {
                autocomplete: Some("cc-exp-month".into()),
                ..element("select")
            }),
            ActionScope::PointOfAction
        );
        // `ELEMENT_FACTS_FN` marks range/color as editable; the constant's
        // nonText list must not classify them as non-fillable buttons.
        assert!(!ELEMENT_FACTS_FN.contains("'range', 'color'"));
    }

    #[test]
    fn unreadable_facts_fail_safe() {
        assert!(TargetFacts::Unreadable.needs_owner("click"));
        assert!(TargetFacts::Unreadable.needs_owner("fill"));
        assert!(!TargetFacts::Missing.needs_owner("click"));
        assert!(!TargetFacts::NoPage.needs_owner("fill"));
        assert_eq!(
            TargetFacts::Unreadable.scope("click"),
            ActionScope::PointOfAction
        );
    }

    #[test]
    fn facts_deserialize_from_the_script_shape() {
        let facts: ElementFacts = serde_json::from_value(serde_json::json!({
            "tag": "button",
            "role": null,
            "input_type": null,
            "autocomplete": null,
            "link_scheme": null,
            "link_download": false,
            "submits_form": true,
            "form_method": "post",
            "search_form": false,
            "disclosure": false,
            "editable": false
        }))
        .unwrap();
        assert!(facts.submits_form);
        assert!(click_needs_owner(&facts));
    }
}
