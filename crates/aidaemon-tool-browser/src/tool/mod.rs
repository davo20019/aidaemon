use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;
use tracing::{info, warn};

use crate::settings::BrowserSettings;
use aidaemon_channels::hub::{MediaKind, MediaMessage};
use aidaemon_events::conversation::MessageAttachment;
use aidaemon_tools::OutcomeTool as Tool;
use aidaemon_tools::semantics::{
    ToolCallContext, ToolCallMetadata, ToolCallOutcome, ToolCallSemantics, ToolCapabilities,
    ToolMutationEffects, ToolTargetHintKind, ToolVerificationMode,
};

use policy::BrowserRiskClass;

mod backend;
mod diagnostics;
pub mod live;
pub mod policy;
mod session;
#[cfg(test)]
mod smoke;
#[cfg(test)]
mod tests;

use backend::{BrowserBackend, ChromiumoxideBackend, PageHandle};
use diagnostics::BrowserDiagnosticsStore;
use session::{BrowserSessionRegistry, TabView};

use tokio::sync::OwnedMutexGuard;

/// The warning on a card for a sensitive (`execute_js`) action.
/// How long an Allow Once answer on a local-site card lasts. The approval
/// has to outlive the navigation: reading or screenshotting the page rechecks
/// its host.
const LOCAL_SITE_ONCE: std::time::Duration = std::time::Duration::from_secs(10 * 60);

const POINT_OF_ACTION_SENSITIVE: &str = "This can read or access private data on the page.";
/// The extra warning when the owner typed into this tab (a sign-in).
const OWNER_TYPED_HERE: &str =
    "You typed into this page yourself; a script could read what you entered.";
/// The warning on a card for a click or fill whose target's DOM facts make
/// it a point of action (see `policy::TargetFacts::needs_owner`).
const POINT_OF_ACTION_CONSEQUENTIAL: &str =
    "This may submit forms, make purchases, delete data, or send messages.";
/// The refusal when a click or fill reaches a point-of-action target that was
/// not approved as one (the page changed after the call was judged).
const POINT_OF_ACTION_CHANGED: &str = "Approval required: the element this action targets \
     now needs the owner's approval for this exact action (the page changed after the call \
     was judged). Nothing was done; retry the action to ask the owner.";

/// The refusal when a site-scoped click reaches a site the owner has not
/// approved buttons on (the page moved to another site after the call was
/// judged).
const BUTTON_SITE_CHANGED: &str = "Approval required: the button this click targets is on a \
     site the owner has not approved buttons on (the page changed after the call was judged). \
     Nothing was done; retry the action to ask the owner.";

/// The refusal when a work-owned local dev site clearance no longer applies
/// under the action lock (the page moved to another site, hit a daemon
/// listener, or the owner typed into the tab after the call was judged).
const WORK_OWNED_SITE_CHANGED: &str = "Approval required: this tab is no longer on the \
     work-owned local site cleared for this action (or you typed into it after the call was \
     judged). Nothing was done; retry the action to ask the owner.";

/// Maximum allowed size of a `script` argument for `execute_js`. Generous for
/// legitimate automation (64 KiB covers virtually any real workflow) while
/// bounding potential abuse via enormous payloads.
const MAX_SCRIPT_BYTES: usize = 64 * 1024;

/// Fixed, caller-unmodifiable DOM inspection used by `inspect_page`. It exposes
/// the common research fields that previously pushed the model toward arbitrary
/// `execute_js`, while omitting form values, cookies, storage, and URL queries or
/// fragments. Because callers cannot inject code into this script, the action is
/// a normal read-only observation and does not need point-of-action approval.
const INSPECT_PAGE_SCRIPT: &str = r#"(() => {
  const cleanUrl = (value) => {
    try {
      const url = new URL(value, document.baseURI);
      return `${url.origin}${url.pathname}`;
    } catch (_) {
      return "";
    }
  };
  const text = (value, max = 500) => String(value || "").replace(/\s+/g, ' ').trim().slice(0, max);
  const active = document.activeElement;
  return {
    title: text(document.title, 300),
    url: cleanUrl(location.href),
    links: [...document.querySelectorAll("a[href]")].map((a) => ({
      text: text(a.innerText || a.getAttribute("aria-label"), 200),
      href: cleanUrl(a.href)
    })).filter((item) => item.text || item.href).slice(0, 120),
    forms: [...document.forms].map((form) => ({
      action: cleanUrl(form.action || location.href),
      method: String(form.method || "get").toUpperCase(),
      inputs: [...form.elements].map((element) => {
        const tag = String(element.tagName || '').toLowerCase();
        const type = String(element.type || '').toLowerCase();
        const out = {
          name: text(element.name, 120),
          type: text(type, 60),
          placeholder: text(element.placeholder, 200),
          ariaLabel: text(element.getAttribute && element.getAttribute("aria-label"), 200),
          required: Boolean(element.required),
          disabled: Boolean(element.disabled),
          readonly: Boolean(element.readOnly),
          checked: (type === 'checkbox' || type === 'radio') ? Boolean(element.checked) : undefined
        };
        if (tag === 'select') {
          out.multiple = Boolean(element.multiple);
          out.options = [...(element.options || [])].slice(0, 40).map((opt) => ({
            text: text(opt.textContent || opt.label, 120),
            label: text(opt.label, 120),
            selected: Boolean(opt.selected),
            disabled: Boolean(opt.disabled)
          }));
        }
        return out;
      }).slice(0, 80)
    })).slice(0, 40),
    iframes: [...document.querySelectorAll("iframe[src]")]
      .map((frame) => cleanUrl(frame.src)).filter(Boolean).slice(0, 40),
    images: [...document.images].map((img) => ({
      alt: text(img.getAttribute('alt'), 200),
      src: cleanUrl(img.currentSrc || img.src),
      complete: Boolean(img.complete),
      naturalWidth: Number(img.naturalWidth || 0),
      naturalHeight: Number(img.naturalHeight || 0)
    })).filter((img) => img.src || img.alt).slice(0, 60),
    activeElement: active && active !== document.body ? {
      tag: text(active.tagName, 40).toLowerCase(),
      id: text(active.id, 120),
      name: text(active.name, 120),
      role: text(active.getAttribute && active.getAttribute('role'), 80)
    } : null,
    scrollY: Math.round(window.scrollY || window.pageYOffset || 0),
    scrollHeight: Math.max(
      document.documentElement ? (document.documentElement.scrollHeight || 0) : 0,
      document.body ? (document.body.scrollHeight || 0) : 0
    ),
    viewportHeight: Math.round(window.innerHeight || 0),
    text: text(document.body && document.body.innerText, 12000)
  };
})()"#;

/// Patterns whose presence in a script argument means the script is attempting
/// to use a privileged browser-management API that bypasses the session/tab
/// model or the approval boundary. Scripts matching any of these are rejected
/// before evaluation.
///
/// Rationale for each entry:
/// - `window.open` — spawns tabs outside the BrowserTool session/tab model,
///   making them invisible to the registry and unaccountable to the caller.
/// - `chrome.` — the chrome.* namespace (chrome.debugger, chrome.management,
///   chrome.tabs, chrome.runtime, etc.) exposes privileged extension/DevTools
///   APIs that can detach the debugger, enumerate/modify tabs across all
///   sessions, or exfiltrate data via cross-context messaging. Any access to
///   this namespace is blocked.
const JS_DENYLIST: &[&str] = &["window.open", "chrome."];

/// Validate script constraints before the approval gate so that a doomed
/// script is never sent for user approval and never touches the backend.
///
/// Returns `Ok(())` when the script passes all checks, or `Err(reason)` with
/// a user-facing error message when a check fails. The reason MUST NOT echo
/// the script body — it names only the violated constraint.
fn validate_script_constraints(script: &str) -> Result<(), String> {
    // 1. Size cap: reject scripts larger than MAX_SCRIPT_BYTES.
    let byte_len = script.len();
    if byte_len > MAX_SCRIPT_BYTES {
        return Err(format!(
            "Script too large: {} bytes (max {}). Split the work into smaller steps.",
            byte_len, MAX_SCRIPT_BYTES
        ));
    }

    // 2. Browser-management API denylist: reject scripts referencing privileged
    //    browser-management APIs that bypass the session/tab model. Each pattern
    //    is specific enough (not a natural-language single word) that substring
    //    matching is appropriate per the project's keyword-matching guidelines.
    for &pattern in JS_DENYLIST {
        if script.contains(pattern) {
            return Err(format!(
                "Script uses a disallowed browser-management API ('{}' is not permitted). \
                 Use BrowserTool tab actions (new_tab, switch_tab, close_tab) for tab management.",
                pattern
            ));
        }
    }

    Ok(())
}

/// The condition the `wait` action polls for. `Present` is the default and
/// preserves the historical behavior (element exists in the DOM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitCondition {
    /// Element matching the selector exists in the DOM (default).
    Present,
    /// Element is present AND laid out / not hidden via CSS.
    Visible,
    /// Element's `disabled` property is falsy.
    Enabled,
    /// Element is absent OR laid out as hidden.
    Hidden,
    /// Element's text contains the provided needle.
    TextContains,
}

impl WaitCondition {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "present" => Ok(Self::Present),
            "visible" => Ok(Self::Visible),
            "enabled" => Ok(Self::Enabled),
            "hidden" => Ok(Self::Hidden),
            "text_contains" => Ok(Self::TextContains),
            other => Err(format!(
                "Invalid wait condition '{}'. Valid: present, visible, enabled, hidden, text_contains",
                other
            )),
        }
    }

    fn success_message(self, selector: &str, needle: Option<&str>) -> String {
        match self {
            Self::Present => format!("Element '{}' found", selector),
            Self::Visible => format!("Element '{}' is visible", selector),
            Self::Enabled => format!("Element '{}' is enabled", selector),
            Self::Hidden => format!("Element '{}' is hidden", selector),
            Self::TextContains => format!(
                "Element '{}' text contains the expected value ({} chars)",
                selector,
                needle.unwrap_or("").len()
            ),
        }
    }

    fn timeout_message(self, selector: &str, needle: Option<&str>, secs: u64) -> String {
        let what = match self {
            Self::Present => format!("element '{}' not found", selector),
            Self::Visible => format!("element '{}' not visible", selector),
            Self::Enabled => format!("element '{}' not enabled", selector),
            Self::Hidden => format!("element '{}' still visible", selector),
            Self::TextContains => format!(
                "element '{}' text did not contain the expected value ({} chars)",
                selector,
                needle.unwrap_or("").len()
            ),
        };
        format!("Timeout: {} after {}s", what, secs)
    }
}

/// A page's address as a caption names it: no scheme, no bare trailing
/// slash.
fn short_page_name(display_url: &str) -> &str {
    let name = display_url
        .strip_prefix("https://")
        .or_else(|| display_url.strip_prefix("http://"))
        .unwrap_or(display_url);
    match name.strip_suffix('/') {
        Some(host) if !host.contains('/') => host,
        _ => name,
    }
}

/// Decision returned by the approval gate. `Allow` lets the action reach the
/// backend; `Deny` blocks it with a user-facing reason BEFORE any page/backend
/// method is touched.
enum GateDecision {
    /// The call may run, as far as `clearance` reaches.
    Allow {
        clearance: Clearance,
    },
    Deny(String),
}

/// How far the gate's decision reaches when the click or fill re-reads its
/// target under the action lock.
#[derive(Debug, Clone, Default)]
struct Clearance {
    /// The call may run even at a point of action: the owner approved this
    /// exact point-of-action call, or the call is owner-confirmed scheduled
    /// work.
    point_of_action: bool,
    /// The site (origin) whose button the owner approved this exact click
    /// on, once.
    button_site: Option<String>,
    /// The work-owned local dev site (origin) cleared for this call without a
    /// card; re-verified under the action lock before execution.
    work_owned_site: Option<String>,
    /// `render_pdf`: the digest of the source file's content the gate
    /// judged (and the owner approved, when it asked). The render refuses
    /// any other content.
    render_source: Option<String>,
}

/// The card for letting the browser open a site on this computer. It names
/// only the site, never the path or query (a login link is a credential).
fn local_site_request(key: &str) -> aidaemon_core::OwnerApprovalRequest {
    let minutes = LOCAL_SITE_ONCE.as_secs() / 60;
    aidaemon_core::OwnerApprovalRequest {
        card: Some(Box::new(aidaemon_core::ApprovalCard::new(
            aidaemon_core::CardAction::OpenLocalSite {
                site: key.to_string(),
                once_minutes: minutes,
            },
        ))),
        effects: Vec::new(),
        summary: format!(
            "Let the browser open {key}, a site on this computer? Approve only if you \
             asked for it. Allow Once lasts {minutes} minutes; Allow Session or Always \
             lasts until this browser session ends."
        ),
        subject: format!("browser local site {key}"),
        risk: aidaemon_core::ApprovalRisk::High,
        warnings: Vec::new(),
    }
}

/// What an owner's approval of a browser card may grant, captured when the
/// card is minted so `record_owner_answer` never recomputes scope against a
/// tab that navigated while the card waited.
#[derive(Debug, Clone)]
enum PendingBrowserGrant {
    LocalSite(String),
    ButtonSite(String),
    OrdinarySite(String),
    OnceOnly,
}

impl PendingBrowserGrant {
    fn to_grant_offer(&self) -> aidaemon_tools::semantics::GrantOffer {
        use aidaemon_tools::semantics::{GrantOffer, GrantScope};
        match self {
            Self::LocalSite(key) => GrantOffer::session(GrantScope::Custom {
                class: "browser_local_site".to_string(),
                target: key.clone(),
            }),
            Self::ButtonSite(site) => GrantOffer::session(GrantScope::SiteActs {
                origin: site.clone(),
                tier: "buttons".to_string(),
            }),
            Self::OrdinarySite(site) => GrantOffer::session(GrantScope::SiteActs {
                origin: site.clone(),
                tier: "ordinary".to_string(),
            }),
            Self::OnceOnly => GrantOffer::exact_call_once(),
        }
    }
}

/// Captured subject and grant scope for a pending browser approval card.
#[derive(Debug, Clone)]
struct PendingBrowserOffer {
    subject: String,
    grant: PendingBrowserGrant,
}

/// What a browser call needs from the owner before it runs.
enum BrowserApproval {
    /// The call runs without asking the owner.
    NotNeeded {
        /// Set when cleared because the active tab is on a work-owned local
        /// dev site; re-checked under the action lock before execution.
        work_owned_site: Option<String>,
    },
    /// The owner must approve `request` first. A point-of-action approval
    /// covers only this call; an ordinary mutation's session approval marks
    /// the session approved.
    Ask {
        request: aidaemon_core::OwnerApprovalRequest,
        point_of_action: bool,
        /// A site-scoped click's site (origin): a session approval of the
        /// card covers buttons on it; Allow Once only this click.
        button_site: Option<String>,
        /// Typed scope offered on this card (captured for `approval_grant`
        /// and `record_owner_answer`).
        grant: PendingBrowserGrant,
    },
}

/// The card for a click on a site-scoped target (a button whose effect is a
/// script) on `site`, an origin.
fn button_site_request(
    site: &str,
    selector: Option<&str>,
    subject: String,
) -> aidaemon_core::OwnerApprovalRequest {
    let summary = match selector {
        Some(selector) => format!("Click \"{selector}\" on {site}"),
        None => format!("Click on {site}"),
    };
    aidaemon_core::OwnerApprovalRequest {
        card: Some(Box::new(aidaemon_core::ApprovalCard::new(
            aidaemon_core::CardAction::ClickOnSite {
                site: site.to_string(),
                target: selector.map(str::to_string),
            },
        ))),
        effects: Vec::new(),
        summary: format!(
            "{summary}? Allow Once covers only this click; Allow Session or Always covers \
             buttons on {site} until this browser session ends."
        ),
        subject,
        risk: aidaemon_core::ApprovalRisk::High,
        warnings: Vec::new(),
    }
}

/// The parsed, approval-relevant fields of a single browser tool call. Bundled
/// so the gate and prompt builder take one borrow instead of many positional
/// args. The `value` (fill text) is only hashed into the approval subject; it
/// must never reach the prompt.
struct ActionArgs<'a> {
    action: &'a str,
    url: Option<&'a str>,
    selector: Option<&'a str>,
    script: Option<&'a str>,
    tab_id: Option<&'a str>,
    value: Option<&'a str>,
    /// `render_pdf`'s local HTML source.
    source_path: Option<&'a str>,
    session_id: &'a str,
    /// Runtime-injected proof that this call belongs to owner-confirmed
    /// scheduled automation. The dispatcher strips model-supplied underscore
    /// fields before setting this flag, so callers cannot self-authorize.
    trusted_session: bool,
}

/// Reduce a full URL to its origin (`scheme://host[:port]`), dropping any
/// userinfo, path, query, and fragment — all of which can carry secrets
/// (credentials, session tokens, reset codes) and must never be surfaced in a
/// tab listing.
///
/// Parsing is deliberately dependency-free string surgery:
/// - For a `scheme://...` URL, take the authority (everything before the first
///   `/`, `?`, or `#`), then drop any `userinfo@` prefix, keeping only the
///   `host[:port]`. So `https://user:pass@host/p?x=secret` → `https://host`.
/// - For inputs without a `scheme://authority` form (e.g. `about:blank`,
///   `data:`, or a schemeless `host.com/path?x=secret`), cut at the first `/`,
///   `?`, or `#`, stripping any path/query/fragment so none of it can leak.
pub(super) fn redact_origin(url: &str) -> String {
    let url = url.trim();
    if url.is_empty() {
        return String::new();
    }
    // Find the scheme separator.
    if let Some(scheme_end) = url.find("://") {
        let after_scheme = scheme_end + 3;
        let authority_and_rest = &url[after_scheme..];
        // Authority ends at the first '/', '?', or '#'.
        let authority_len = authority_and_rest
            .find(['/', '?', '#'])
            .unwrap_or(authority_and_rest.len());
        let authority = &authority_and_rest[..authority_len];
        // Drop any `userinfo@` prefix so embedded credentials never survive:
        // keep only the host[:port] after the LAST '@'.
        let host = match authority.rfind('@') {
            Some(at) => &authority[at + 1..],
            None => authority,
        };
        return format!("{}://{}", &url[..scheme_end], host);
    }
    // No scheme://authority form (e.g. about:blank, data:, mailto:, or a
    // schemeless host/path). Strip any path/query/fragment by cutting at the
    // first '/', '?', or '#' so no path can leak.
    let cut = url.find(['/', '?', '#']).unwrap_or(url.len());
    url[..cut].to_string()
}

/// Redact a URL for DISPLAY in a screenshot caption / action result: keep the
/// scheme, host, and PATH (useful context for the user) but strip the query
/// string and fragment, which can carry session tokens, auth codes, or other
/// secrets. Anything from the first `?` or `#` onward is dropped.
///
/// Examples:
/// - `https://host.com/a/b?token=SECRET#frag` → `https://host.com/a/b`
/// - `https://host.com/path`                  → `https://host.com/path`
/// - `about:blank`                            → `about:blank`
fn redact_url_for_display(url: &str) -> String {
    let url = url.trim();
    let cut = url.find(['?', '#']).unwrap_or(url.len());
    url[..cut].to_string()
}

/// The `inspect_page` output budget. The script caps its own strings, but a
/// page with many links/forms can still serialize past this; shrink structured
/// fields (never string-slice the JSON) so the result stays valid, parseable
/// JSON within the same budget callers already see.
const INSPECT_PAGE_MAX_CHARS: usize = 4000;

/// Size a `inspect_page` value to [`INSPECT_PAGE_MAX_CHARS`] without ever
/// slicing the serialized JSON mid-object. Long string fields and list tails
/// are trimmed structurally; a minimal summary is the last resort.
fn inspect_page_output(mut value: Value) -> String {
    let mut text_limit = 1800usize;
    let mut string_limit = 400usize;
    let mut keep = 120usize;
    for _ in 0..8 {
        let pretty = serde_json::to_string_pretty(&value).unwrap_or_default();
        if pretty.len() <= INSPECT_PAGE_MAX_CHARS {
            return pretty;
        }
        shrink_long_strings(&mut value, string_limit);
        if let Some(object) = value.as_object_mut() {
            if let Some(Value::String(text)) = object.get_mut("text") {
                *text = aidaemon_tools::text::truncate_ellipsis(text, text_limit);
            }
            for key in ["links", "forms", "iframes", "images"] {
                if let Some(Value::Array(items)) = object.get_mut(key) {
                    if items.len() > keep {
                        items.truncate(keep);
                    } else if !items.is_empty() {
                        let half = items.len() / 2;
                        items.truncate(half);
                    }
                }
            }
        }
        text_limit = (text_limit / 2).max(200);
        string_limit = (string_limit / 2).max(120);
        keep = (keep / 2).max(4);
    }
    let compact = serde_json::to_string(&value).unwrap_or_default();
    if compact.len() <= INSPECT_PAGE_MAX_CHARS {
        return compact;
    }
    serde_json::json!({
        "truncated": true,
        "message": "Page inspection was too large; use get_text with a selector for more detail."
    })
    .to_string()
}

/// Truncate every string in the inspection value, not just top-level `text`:
/// a data-URI image source or an untrusted form attribute can be arbitrarily
/// long when the script's own caps do not apply.
fn shrink_long_strings(value: &mut Value, max_chars: usize) {
    match value {
        Value::String(text) => *text = aidaemon_tools::text::truncate_ellipsis(text, max_chars),
        Value::Array(items) => {
            for item in items {
                shrink_long_strings(item, max_chars);
            }
        }
        Value::Object(object) => {
            for item in object.values_mut() {
                shrink_long_strings(item, max_chars);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

const RENDER_REACHES_BEYOND: &str = "Rendering runs the page in the browser: its scripts run, \
and it can load files on this computer and from the internet. The rendered PDF and preview \
come back to the agent.";

/// `render_pdf` refuses a source file whose content is not the one judged.
const RENDER_SOURCE_CHANGED: &str = "The HTML source changed after it was checked (or approved), \
so it was not rendered. Run render_pdf again to have the current file checked.";

/// The SHA-256 of a `render_pdf` source file's content, `None` when it
/// cannot be read. The approval card and the render are bound to it, so a
/// file swapped after the card was shown is not the file that renders.
fn render_source_digest(
    backend: &aidaemon_tools::backend::SharedExecutionBackend,
    raw_source: &str,
) -> Option<String> {
    let source = aidaemon_tools::fs_utils::validate_path(&**backend, raw_source).ok()?;
    let bytes = std::fs::read(source).ok()?;
    Some(hex::encode(Sha256::digest(&bytes)))
}

/// A private copy of a `render_pdf` source for Chromium to load: the exact
/// bytes whose digest the gate judged, in a fresh owner-only directory under
/// the system temp folder (confined runs cannot write there: bubblewrap gives
/// them their own `/tmp`, seatbelt allows writes only in their roots). A
/// `<base>` element points relative links at the source's own folder, so the
/// page's images and styles resolve as before. Removed on drop.
struct PrivateRenderCopy {
    dir: std::path::PathBuf,
    file: std::path::PathBuf,
}

impl PrivateRenderCopy {
    fn of(source: &std::path::Path, judged: &str) -> Result<Self, String> {
        let bytes = std::fs::read(source).map_err(|_| RENDER_SOURCE_CHANGED.to_string())?;
        if hex::encode(Sha256::digest(&bytes)) != judged {
            return Err(RENDER_SOURCE_CHANGED.to_string());
        }
        let folder = source
            .parent()
            .and_then(|parent| reqwest::Url::from_directory_path(parent).ok())
            .ok_or_else(|| "Could not convert source_path to a local file URL".to_string())?;
        let page = with_base_href(&bytes, folder.as_str());
        let dir = std::env::temp_dir().join(format!("aidaemon-render-{}", uuid::Uuid::new_v4()));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder
            .create(&dir)
            .map_err(|e| format!("Could not prepare the page for rendering: {e}"))?;
        let copy = Self {
            file: dir.join(source.file_name().unwrap_or_else(|| "page.html".as_ref())),
            dir,
        };
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let written = options.open(&copy.file).and_then(|mut file| {
            use std::io::Write;
            file.write_all(&page)?;
            file.sync_all()
        });
        written.map_err(|e| format!("Could not prepare the page for rendering: {e}"))?;
        // The copy must hold exactly what was written.
        let back = std::fs::read(&copy.file).map_err(|_| RENDER_SOURCE_CHANGED.to_string())?;
        if Sha256::digest(&back) != Sha256::digest(&page) {
            return Err(RENDER_SOURCE_CHANGED.to_string());
        }
        Ok(copy)
    }
}

impl Drop for PrivateRenderCopy {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// `page` with a `<base href>` naming `folder`, placed right after the
/// opening `<head>` tag (else `<html>`, else the doctype, else first), so
/// it is the document's first base element. Tag names are matched as the
/// HTML machine format they are (ASCII case-insensitive), not as prose.
fn with_base_href(page: &[u8], folder: &str) -> Vec<u8> {
    let href = folder
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    let base = format!("<base href=\"{href}\">");
    let lower = page.to_ascii_lowercase();
    let after_tag = |tag: &[u8]| {
        let mut from = 0;
        while let Some(at) = lower[from..]
            .windows(tag.len())
            .position(|window| window == tag)
            .map(|at| from + at)
        {
            let next = lower.get(at + tag.len()).copied();
            if matches!(next, Some(b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/')) {
                return lower[at..]
                    .iter()
                    .position(|&b| b == b'>')
                    .map(|end| at + end + 1);
            }
            from = at + tag.len();
        }
        None
    };
    let at = after_tag(b"<head")
        .or_else(|| after_tag(b"<html"))
        .or_else(|| after_tag(b"<!doctype"))
        .unwrap_or(0);
    let mut out = Vec::with_capacity(page.len() + base.len());
    out.extend_from_slice(&page[..at]);
    out.extend_from_slice(base.as_bytes());
    out.extend_from_slice(&page[at..]);
    out
}

/// What a `render_pdf` source page reaches beyond its own folder's files,
/// in words for the card, or `None` when it reaches nothing else: no
/// script or inline handler, no frame/object/embed, no remote or `file:`
/// URL, and no relative reference that leaves its folder. Read from the
/// HTML's own markup (a machine format), the same file the render opens.
/// A source that cannot be read reaches unknown things.
fn render_source_reach(
    backend: &aidaemon_tools::backend::SharedExecutionBackend,
    raw_source: &str,
) -> Option<String> {
    let Ok(source) = aidaemon_tools::fs_utils::validate_path(&**backend, raw_source) else {
        // `run_action` refuses it before rendering; nothing to approve.
        return None;
    };
    let Ok(html) = std::fs::read_to_string(&source) else {
        return Some("could not be read beforehand, so what it loads is unknown".to_string());
    };
    let lower = html.to_ascii_lowercase();
    // Markup tags and attribute names: HTML is a machine format.
    for (marker, what) in [
        ("<script", "runs scripts"),
        ("<iframe", "embeds other pages"),
        ("<frame", "embeds other pages"),
        ("<object", "embeds objects"),
        ("<embed", "embeds objects"),
        ("<link rel=\"import", "imports other pages"),
        ("javascript:", "runs scripts"),
        ("http-equiv=\"refresh", "redirects elsewhere"),
    ] {
        if lower.contains(marker) {
            return Some(what.to_string());
        }
    }
    if inline_handler(&lower) {
        return Some("runs scripts".to_string());
    }
    for reference in html_references(&html) {
        let reference = reference.trim();
        let lower = reference.to_ascii_lowercase();
        if reference.is_empty()
            || reference.starts_with('#')
            || lower.starts_with("data:")
            || lower.starts_with("mailto:")
        {
            continue;
        }
        if lower.contains("://") || reference.starts_with("//") || lower.starts_with("file:") {
            let origin = redact_origin(reference);
            let shown = if origin.is_empty() {
                reference.chars().take(60).collect::<String>()
            } else {
                origin
            };
            return Some(format!("loads {shown}"));
        }
        if reference.starts_with('/')
            || reference.starts_with('\\')
            || std::path::Path::new(reference)
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Some(format!("loads a file outside its folder ({reference})"));
        }
    }
    None
}

/// Whether the markup has an inline event handler attribute (`onload=`,
/// `onerror=` ...).
fn inline_handler(lower_html: &str) -> bool {
    let bytes = lower_html.as_bytes();
    lower_html.match_indices("on").any(|(at, _)| {
        let before_ok = at > 0 && matches!(bytes[at - 1], b' ' | b'\t' | b'\n' | b'\r' | b'/');
        let rest = &lower_html[at + 2..];
        let name_len = rest.bytes().take_while(u8::is_ascii_lowercase).count();
        before_ok && name_len > 0 && rest[name_len..].trim_start().starts_with('=')
    })
}

/// The values of `src`, `href`, `srcset`, `poster`, `data`, `action` and
/// `formaction` attributes and CSS `url(...)` / `@import` references.
fn html_references(html: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = html.to_ascii_lowercase();
    for attribute in [
        "src",
        "href",
        "srcset",
        "poster",
        "data",
        "action",
        "formaction",
        "xlink:href",
    ] {
        let needle = format!("{attribute}=");
        for (at, _) in lower.match_indices(&needle) {
            let before = lower[..at].chars().last();
            if before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '-' || c == ':') {
                continue;
            }
            let value = html[at + needle.len()..].trim_start();
            let (quote, body) = match value.chars().next() {
                Some(q @ ('"' | '\'')) => (Some(q), &value[1..]),
                _ => (None, value),
            };
            let end = match quote {
                Some(q) => body.find(q).unwrap_or(body.len()),
                None => body
                    .find(|c: char| c.is_whitespace() || c == '>')
                    .unwrap_or(body.len()),
            };
            let value = &body[..end];
            if attribute == "srcset" {
                out.extend(
                    value
                        .split(',')
                        .filter_map(|part| part.split_whitespace().next())
                        .map(str::to_string),
                );
            } else {
                out.push(value.to_string());
            }
        }
    }
    for (at, _) in lower.match_indices("url(") {
        let body = &html[at + 4..];
        let end = body.find(')').unwrap_or(body.len());
        out.push(body[..end].trim().trim_matches(['"', '\'']).to_string());
    }
    for (at, _) in lower.match_indices("@import") {
        let body = html[at + 7..].trim_start();
        if let Some(rest) = body.strip_prefix(['"', '\'']) {
            let end = rest.find(['"', '\'']).unwrap_or(rest.len());
            out.push(rest[..end].to_string());
        }
    }
    out
}

/// Whether `action` goes where its `url` argument says (navigation).
fn uses_url(action: &str) -> bool {
    matches!(action, "navigate" | "new_tab")
}

/// How much of a script an `execute_js` card shows.
const SCRIPT_PREVIEW_CHARS: usize = 600;

/// A short, owner-facing preview of a script for a command/detail block.
/// Fences inside the script cannot close a markdown code block.
fn execute_js_preview(script: &str) -> String {
    let total_chars = script.chars().count();
    let mut preview: String = script.chars().take(SCRIPT_PREVIEW_CHARS).collect();
    if preview.chars().count() < total_chars {
        preview.push_str("\n…");
    }
    preview.replace("```", "`\u{200b}``")
}

/// The typed card for an `execute_js` call: `what` names the origin only
/// (never a URL's path/query/fragment); `detail` is the script preview the
/// owner is asked to approve. `summary` remains the legacy prompt string so
/// existing channels that render only a summary still work unchanged.
fn execute_js_card(origin: &str, script: Option<&str>) -> aidaemon_core::ApprovalCard {
    aidaemon_core::ApprovalCard::new(aidaemon_core::CardAction::Use {
        what: format!("run JavaScript on {origin}"),
        detail: Some(execute_js_preview(script.unwrap_or_default())),
    })
}

/// User-facing description of a browser action for approval prompts.
/// Never includes fill values. An `execute_js` card shows the script the
/// owner is approving (its first part when long), with its size and a
/// digest binding the exact script.
fn format_browser_approval_prompt(
    action: &str,
    origin: &str,
    selector: Option<&str>,
    tab_id: Option<&str>,
    script: Option<&str>,
    _risk: &policy::BrowserActionRisk,
) -> String {
    match action {
        "list_tabs" => "List open browser tabs".to_string(),
        "close" => "Close browser".to_string(),
        "close_tab" => {
            format!("Close browser tab {}", tab_id.unwrap_or("?"))
        }
        "navigate" => format!("Open website: {origin}"),
        "new_tab" => format!("Open new tab: {origin}"),
        "switch_tab" => {
            format!("Switch to browser tab {}", tab_id.unwrap_or("?"))
        }
        "execute_js" => {
            let script = script.unwrap_or_default();
            let bytes = script.len();
            // A short digest distinguishes different same-sized scripts without
            // exposing their potentially sensitive contents in chat or logs.
            let digest = hex::encode(Sha256::digest(script.as_bytes()));
            let preview = execute_js_preview(script);
            format!(
                "Run JavaScript on {origin} ({bytes} bytes, id {}):\n```js\n{preview}\n```",
                &digest[..12]
            )
        }
        "click" => {
            if let Some(sel) = selector {
                return format!("Click \"{sel}\" on {origin}");
            }
            format!("Click on {origin}")
        }
        "fill" => {
            if let Some(sel) = selector {
                return format!("Fill in \"{sel}\" on {origin}");
            }
            format!("Fill in a form field on {origin}")
        }
        "get_text" => format!("Read page text from {origin}"),
        "screenshot" => format!("Take screenshot of {origin}"),
        "wait" => format!("Wait on {origin}"),
        "set_mode" => format!("Change browser mode on {origin}"),
        _ => format!("Browser action on {origin}"),
    }
}

/// Telegram-safe upper bounds for an outbound screenshot, enforced BEFORE the
/// image is enqueued onto the media channel. A VIEWPORT capture at the default
/// window size is always within these; a `full_page` capture of a tall page can
/// exceed them, in which case we return a clear error instead of enqueuing an
/// image that the channel would silently reject (the production bug:
/// `PHOTO_INVALID_DIMENSIONS`, dropped with only a `warn!`).
///
/// Telegram rejects `sendPhoto` when width+height > 10000, when the aspect ratio
/// exceeds ~20:1, or when the file is larger than 10MB. We stay safely under each.
const MAX_SCREENSHOT_DIM_SUM: u32 = 9000;
const MAX_SCREENSHOT_RATIO: u32 = 18;
const MAX_SCREENSHOT_BYTES: usize = 9_000_000;

/// Upper bound on a screenshot delivered as a DOCUMENT (Telegram `sendDocument`
/// accepts large PNGs — ~50MB, no pixel-dimension limit — where `sendPhoto`
/// rejects them). Kept safely under Telegram's 50MB bot limit. A capture over
/// the photo caps but under this is sent as a file; over this it is refused.
const MAX_SCREENSHOT_DOCUMENT_BYTES: usize = 49 * 1024 * 1024;

/// How an oversized-vs-in-cap screenshot should be delivered, decided purely by
/// encoded byte length + whether it is within the photo caps. Pulled out as a
/// pure function so all three branches are unit-testable without allocating a
/// real 49MB buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScreenshotDelivery {
    /// Within the photo caps → deliver inline as a `MediaKind::Photo`.
    Photo,
    /// Over the photo caps but within `MAX_SCREENSHOT_DOCUMENT_BYTES` → deliver
    /// as a `MediaKind::Document` (file attachment).
    Document,
    /// Over `MAX_SCREENSHOT_DOCUMENT_BYTES` → cannot be delivered at all.
    TooLarge,
}

/// Decide how to deliver a screenshot from its encoded byte length and whether
/// it exceeded the photo caps (`oversize_reason`: `None` = within photo caps,
/// `Some(_)` = over them — mirrors [`screenshot_oversize_reason`]'s output).
fn screenshot_delivery_kind(
    byte_len: usize,
    oversize_reason: Option<String>,
) -> ScreenshotDelivery {
    match oversize_reason {
        None => ScreenshotDelivery::Photo,
        Some(_) if byte_len <= MAX_SCREENSHOT_DOCUMENT_BYTES => ScreenshotDelivery::Document,
        Some(_) => ScreenshotDelivery::TooLarge,
    }
}

/// Parse the pixel dimensions of a PNG from its header WITHOUT decoding the
/// image (no `image` crate dependency). A PNG is the 8-byte signature followed
/// by the IHDR chunk; width is the big-endian `u32` at bytes `[16..20]` and
/// height at `[20..24]`. Returns `None` if the buffer is too short or does not
/// begin with the PNG signature.
fn png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    const PNG_SIGNATURE: [u8; 8] = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
    if bytes.len() < 24 || bytes[..8] != PNG_SIGNATURE {
        return None;
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    Some((width, height))
}

/// Whether a captured screenshot is within the channel-safe caps. Returns the
/// offending `(width, height)` when the PNG header is parseable AND the image is
/// too large by dimension-sum, aspect ratio, or encoded byte length. A buffer
/// whose PNG header is unparseable is judged on byte length alone (we can't know
/// its dimensions, but a too-large encoding is still rejected).
fn screenshot_oversize_reason(bytes: &[u8]) -> Option<String> {
    if bytes.len() > MAX_SCREENSHOT_BYTES {
        return Some(format!(
            "encoded size {} bytes exceeds the {} byte limit",
            bytes.len(),
            MAX_SCREENSHOT_BYTES
        ));
    }
    if let Some((w, h)) = png_dimensions(bytes) {
        if w.saturating_add(h) > MAX_SCREENSHOT_DIM_SUM {
            return Some(format!("dimensions {}x{}", w, h));
        }
        let (lo, hi) = if w >= h { (h, w) } else { (w, h) };
        if lo > 0 && hi / lo > MAX_SCREENSHOT_RATIO {
            return Some(format!("aspect ratio of {}x{}", w, h));
        }
    }
    None
}

/// What a call's host keeps about the request's files: its file fence (the
/// delivery ledger, when agents share the work) and the files the request's
/// own work produced.
#[derive(Clone, Copy, Default)]
struct CallFiles<'a> {
    fence: Option<&'a std::sync::Arc<dyn aidaemon_tools::semantics::FileFence>>,
    produced: Option<&'a aidaemon_tools::semantics::ProducedFiles>,
}

/// Why a browser action did not complete: words the model reads as the
/// tool's answer, or a typed timeout raised as [`aidaemon_tools::ToolTimedOut`].
#[derive(Debug)]
enum ActionError {
    Failed(String),
    TimedOut(String),
}

impl From<String> for ActionError {
    fn from(text: String) -> Self {
        ActionError::Failed(text)
    }
}

/// Result of a browser action dispatch — text for the LLM plus optional vision attachments.
struct DispatchResult {
    text: String,
    attachments: Vec<MessageAttachment>,
    /// What the action turned out to do, when that is more than its
    /// arguments declared (`call_semantics`).
    semantics: Option<ToolCallSemantics>,
}

impl DispatchResult {
    fn text_only(text: String) -> Self {
        Self {
            text,
            attachments: Vec::new(),
            semantics: None,
        }
    }

    /// The text of an action that ran on the page at `url`, which its
    /// arguments cannot name.
    fn on_page(text: String, url: Option<String>) -> Self {
        Self {
            semantics: url.map(|url| on_page(ToolCallSemantics::default(), Some(url))),
            ..Self::text_only(text)
        }
    }
}

/// `semantics` with the page the action ran on as its target, as the live
/// page gave it: the receipt then proves work on that page and no other.
fn on_page(semantics: ToolCallSemantics, url: Option<String>) -> ToolCallSemantics {
    match url {
        Some(url) => semantics.with_target_hint(
            ToolTargetHintKind::Url,
            aidaemon_tools::sanitize::redact_secrets_only(&url),
        ),
        None => semantics,
    }
}

pub struct BrowserTool {
    backend: Arc<dyn BrowserBackend>,
    /// The agent workspace; `render_pdf` is only offered on a local one.
    execution_backend: aidaemon_tools::backend::SharedExecutionBackend,
    media_tx: mpsc::Sender<MediaMessage>,
    /// Shared inbox for persisting screenshots for agent vision context.
    inbox_dir: PathBuf,
    /// Per-session page state, keyed by the call's typed
    /// `ToolCallContext::session_id`. Shared with the live surfaces.
    sessions: Arc<BrowserSessionRegistry>,
    /// What the live surfaces and the tool share: tabs the owner holds or
    /// typed into, and where to report tab changes.
    live: Arc<live::LiveState>,
    /// The viewport the browser opens with.
    viewport: aidaemon_surfaces::Size,
    /// The owner's approvals of exact calls, delivered by the agent kernel
    /// (`record_owner_answer`) after the card `owner_approval_request` asked
    /// for, and consumed by the call. The tool never asks the owner itself.
    owner_answers: aidaemon_tools::owner_answers::OwnerAnsweredCalls,
    /// Minted approval offers captured when `owner_approval_request` builds a
    /// card, keyed by `(session_id, args_digest)` so `approval_grant` and
    /// `record_owner_answer` record the exact origin/scope shown on the card
    /// even if the tab navigates while waiting.
    pending_offers:
        tokio::sync::Mutex<std::collections::HashMap<(String, String), PendingBrowserOffer>>,
    /// Bounded navigation/DOM-ready timeout (resolved + clamped from config).
    /// Used by `action_navigate` after `goto` and by the `action_click`
    /// nav-race when a click triggers a navigation.
    nav_timeout: Duration,
    /// Default `wait`-action element-poll timeout (resolved + clamped). A
    /// per-call `timeout_secs` arg overrides this (also clamped to the same
    /// bound).
    element_timeout: Duration,
    /// Overall per-action ceiling for the click nav-race. The short stable-DOM
    /// fallback for a NON-navigating click is a small fraction of this so a
    /// click that doesn't navigate returns fast.
    action_timeout: Duration,
    /// Console logs and network load failures, scoped per session/tab.
    diagnostics: BrowserDiagnosticsStore,
}

/// Upper bound on the element-poll timeout, mirroring `BrowserSettings`'s
/// `element_timeout` clamp, applied to a per-call `timeout_secs` override.
const MAX_ELEMENT_TIMEOUT_SECS: u64 = 120;
/// A launched browser nobody used for this long is closed (the window goes
/// away; the profile and its sign-ins stay).
const IDLE_CLOSE_AFTER: Duration = Duration::from_secs(5 * 60);
/// How often the idle browser is looked for.
const IDLE_CHECK_EVERY: Duration = Duration::from_secs(30);

/// Interval between element-state polls in the `wait` action. With a paused
/// clock, tests advance by this step to drive the loop deterministically.
const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// How long an ordinary click waits for the page to react before it returns.
const CLICK_SETTLE: Duration = Duration::from_millis(300);
/// The same for a click that sends or changes something: a server answers it.
const CLICK_EFFECT_SETTLE: Duration = Duration::from_millis(1500);
/// How often the page is looked at meanwhile.
const CLICK_POLL: Duration = Duration::from_millis(50);

fn validate_pdf_filename(filename: &str) -> Result<(), String> {
    if filename.is_empty()
        || filename.len() > 240
        || filename.contains('/')
        || filename.contains('\\')
        || filename.chars().any(char::is_control)
        || Path::new(filename)
            .file_name()
            .and_then(|name| name.to_str())
            != Some(filename)
    {
        return Err(
            "output_filename must be a plain filename without directories or control characters"
                .to_string(),
        );
    }
    let is_pdf = Path::new(filename)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"));
    if !is_pdf {
        return Err("output_filename must end in .pdf".to_string());
    }
    Ok(())
}

/// Characters of page text returned with `navigate` / `new_tab`.
const NAVIGATION_PREVIEW_CHARS: usize = 1500;

/// A short, secret-redacted text preview of the page just opened, so one
/// call shows what loaded (a model otherwise spends a `get_text` or a
/// screenshot, which is also posted to the chat, just to look). Best effort:
/// a failed read yields no preview, never a failed navigation.
/// The main document's HTTP status, from the page's own navigation timing
/// entry (Chromium 109+); `0` or absent when the browser does not say.
const DOCUMENT_STATUS_JS: &str = "(() => { const e = performance.getEntriesByType('navigation')[0]; \
     return e && e.responseStatus ? e.responseStatus : null; })()";

/// "Navigated to <reached URL> (HTTP <status>, redirected from <asked>) ·
/// title \"<title>\"", leaving out what the browser did not say.
fn navigated_line(
    requested: &str,
    reached: Option<&str>,
    status: Option<u64>,
    title: Option<&str>,
) -> String {
    let reached = reached.unwrap_or(requested);
    let mut notes = Vec::new();
    if let Some(status) = status {
        notes.push(format!("HTTP {status}"));
    }
    if reached.trim_end_matches('/') != requested.trim_end_matches('/') {
        notes.push(format!("redirected from {requested}"));
    }
    let mut line = format!("Navigated to {reached}");
    if !notes.is_empty() {
        line.push_str(&format!(" ({})", notes.join(", ")));
    }
    if let Some(title) = title {
        line.push_str(&format!(" \u{b7} title \"{title}\""));
    }
    line
}

async fn page_text_preview(page: &dyn PageHandle) -> String {
    let Ok(text) = page.body_text().await else {
        return String::new();
    };
    format_page_preview(&text)
}

fn format_page_preview(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return String::new();
    }
    let total = collapsed.chars().count();
    let shown: String = collapsed.chars().take(NAVIGATION_PREVIEW_CHARS).collect();
    let more = if total > NAVIGATION_PREVIEW_CHARS {
        format!(
            "\n[Preview: first {NAVIGATION_PREVIEW_CHARS} of {total} characters. Use get_text \
             (optionally with a selector) for the rest.]"
        )
    } else {
        String::new()
    };
    format!(
        "\n\nPage text:\n{}{}",
        aidaemon_tools::sanitize::redact_secrets(&shown),
        more
    )
}

impl BrowserTool {
    /// Construct the browser tool, resolving and validating the session
    /// isolation mode up front.
    ///
    /// Returns an `Err` (surfaced at startup) when the configuration would
    /// falsely claim per-session cookie isolation — e.g. `browser_context`
    /// mode requested alongside a shared persistent profile or remote-debugging
    /// Chrome. On success, logs the resolved mode and whether sessions SHARE
    /// cookies, without logging any profile path contents.
    pub fn new(
        config: BrowserSettings,
        media_tx: mpsc::Sender<MediaMessage>,
        inbox_dir: impl Into<PathBuf>,
        execution_backend: aidaemon_tools::backend::SharedExecutionBackend,
    ) -> Result<Self, String> {
        // Resolve + clamp the bounded timeouts BEFORE `config` is moved into the
        // backend.
        let nav_timeout = config.nav_timeout();
        let element_timeout = config.element_timeout();
        let action_timeout = config.action_timeout();
        let viewport = aidaemon_surfaces::Size {
            w: config.screenshot_width,
            h: config.screenshot_height,
        };
        let backend = ChromiumoxideBackend::new(config)?;
        let mode = backend.session_isolation();
        let (mode_label, shares_cookies) = match mode {
            crate::settings::SessionIsolation::Page => ("page", true),
            crate::settings::SessionIsolation::BrowserContext => ("browser_context", false),
        };
        info!(
            isolation = mode_label,
            shares_cookies,
            "browser sessions share cookies: {shares_cookies} (isolation={mode_label})"
        );
        Ok(Self {
            backend: Arc::new(backend),
            execution_backend,
            media_tx,
            inbox_dir: inbox_dir.into(),
            sessions: Arc::new(BrowserSessionRegistry::new()),
            live: Arc::default(),
            viewport,
            owner_answers: Default::default(),
            pending_offers: Default::default(),
            nav_timeout,
            element_timeout,
            action_timeout,
            diagnostics: BrowserDiagnosticsStore::new(),
        })
    }

    /// Test-only constructor that injects an arbitrary backend (e.g. the mock).
    /// Actions that need the owner run only after the kernel delivered an
    /// approval (see `aidaemon_tools::testing::call_through_kernel`).
    #[cfg(test)]
    pub fn with_backend(
        backend: Arc<dyn BrowserBackend>,
        media_tx: mpsc::Sender<MediaMessage>,
    ) -> Self {
        Self {
            backend,
            media_tx,
            inbox_dir: std::env::temp_dir().join("aidaemon-browser-test-inbox"),
            execution_backend: aidaemon_tools::testing::active_execution_backend(),
            sessions: Arc::new(BrowserSessionRegistry::new()),
            live: Arc::default(),
            viewport: aidaemon_surfaces::Size { w: 1280, h: 720 },
            owner_answers: Default::default(),
            pending_offers: Default::default(),
            nav_timeout: Duration::from_secs(30),
            element_timeout: Duration::from_secs(10),
            action_timeout: Duration::from_secs(30),
            diagnostics: BrowserDiagnosticsStore::new(),
        }
    }

    /// Test-only: override the resolved navigation/element/action timeouts so
    /// the bounded-wait paths run under a paused fake clock without depending on
    /// the production defaults.
    #[cfg(test)]
    pub fn with_timeouts(mut self, nav: Duration, element: Duration, action: Duration) -> Self {
        self.nav_timeout = nav;
        self.element_timeout = element;
        self.action_timeout = action;
        self
    }

    /// Test-only: direct generated artifacts into an isolated temporary inbox.
    #[cfg(test)]
    pub fn with_inbox_dir(mut self, inbox_dir: impl Into<PathBuf>) -> Self {
        self.inbox_dir = inbox_dir.into();
        self
    }

    /// This browser's tabs as live surfaces the owner can watch and control
    /// from a paired app.
    pub fn surface_backend(&self) -> Arc<live::BrowserSurface> {
        Arc::new(live::BrowserSurface::new(
            self.backend.clone(),
            self.sessions.clone(),
            self.live.clone(),
            self.viewport,
        ))
    }

    /// Delete the sign-ins the agent's own browser profile kept (the
    /// owner's "Forget sign-ins"). Refused for a profile that is the
    /// owner's own. Every open tab closes.
    pub async fn forget_sign_ins(&self) -> Result<String, String> {
        let done = self.backend.forget_sign_ins().await?;
        self.sessions.invalidate_all_pages().await;
        self.live.notify();
        Ok(done)
    }

    /// Read the active tab's last-known URL (cached in the session registry)
    /// WITHOUT touching the backend, so the approval prompt can show a redacted
    /// origin before any page method runs. Returns `None` if the session has no
    /// active tab yet or its URL is unknown.
    async fn active_origin_for_prompt(&self, session_id: &str) -> Option<String> {
        let tabs = self.sessions.list_tabs(session_id).await;
        let active = tabs.iter().find(|t| t.active).or_else(|| tabs.first())?;
        active
            .url
            .as_deref()
            .map(redact_origin)
            .filter(|o| !o.is_empty())
    }

    /// Build the secret-safe approval prompt string for an action.
    ///
    /// NEVER include: the `fill` value, the full `execute_js` script (only its
    /// byte length and a short digest), or full URLs with path/query/fragment
    /// (origins are redacted via [`redact_origin`]).
    async fn build_prompt(
        &self,
        args: &ActionArgs<'_>,
        risk: &policy::BrowserActionRisk,
    ) -> String {
        // Origin: navigation shows where it goes (the url arg); every other
        // action shows the page it acts on, read live from the active tab
        // (never a url argument the action does not use, nor a cached one
        // when the live page answers).
        let origin = match args.url.filter(|_| uses_url(args.action)) {
            Some(u) => {
                let r = redact_origin(u);
                if r.is_empty() {
                    "current page".to_string()
                } else {
                    r
                }
            }
            None => match self.active_site(args.session_id).await {
                Some(site) => site,
                None => self
                    .active_origin_for_prompt(args.session_id)
                    .await
                    .unwrap_or_else(|| "current page".to_string()),
            },
        };

        format_browser_approval_prompt(
            args.action,
            &origin,
            args.selector,
            args.tab_id,
            args.script,
            risk,
        )
    }

    /// What `args` needs from the owner. Runs BEFORE any backend/page method
    /// is touched, both when the kernel judges the call
    /// (`owner_approval_request`) and when the call runs (`approval_gate`),
    /// from the same session state, so the card the owner saw and the call
    /// that runs agree.
    ///
    /// Per-class rules:
    /// - `Observation` (get_text/inspect_page/screenshot/wait/list_tabs): never ask.
    /// - `Administrative` (close/close_tab/set_mode): never ask — local
    ///   lifecycle / mode switch, not a consequential web side effect.
    /// - `sensitive` (`execute_js`): point-of-action — ALWAYS ask, every call,
    ///   regardless of scheduled or session authority.
    /// - A click/fill whose target's DOM facts make it a point of action
    ///   (`policy::TargetFacts::needs_owner`) is point-of-action for interactive sessions,
    ///   but an owner-confirmed scheduled run may execute the exact dispatcher-
    ///   issued call without waking the owner.
    /// - A site-scoped click (a button or handler-driven element,
    ///   `policy::ActionScope::Site`) asks once per site (origin of the page's
    ///   URL): a session approval of that card covers buttons on the site for
    ///   the browser session. On a page with no origin it is point of action.
    /// - Opening a site on this computer: ask once per site, in every kind of
    ///   session, unless the owner already let this session open it, the
    ///   work set the site up itself, or the owner's request names it
    ///   ([`aidaemon_tools::local_sites`]).
    /// - Other `Navigation` (`navigate`/`new_tab`/`switch_tab`): never ask. Public
    ///   HTTP(S) targets are validated against network/private-host policy before
    ///   this gate, while tab-only operations have no external side effect.
    /// - Ordinary mutation: session-level only. Allowed without asking once
    ///   the session is approved; otherwise ask.
    async fn approval_need(&self, args: &ActionArgs<'_>) -> BrowserApproval {
        if let Some(key) = self.unapproved_local_site(args).await {
            return BrowserApproval::Ask {
                request: local_site_request(&key),
                point_of_action: false,
                button_site: None,
                grant: PendingBrowserGrant::LocalSite(key),
            };
        }

        let risk = policy::classify(args.action);

        // Rendering a page loads what the page names: a script, a remote
        // resource or a local file outside its own folder reaches beyond
        // the HTML the call hands over, so the owner sees it first.
        if args.action == "render_pdf"
            && let Some(reach) = args
                .source_path
                .and_then(|path| render_source_reach(&self.execution_backend, path))
        {
            let summary = format!(
                "Render {} to PDF? The page {reach}.",
                args.source_path.unwrap_or_default()
            );
            // The approval covers this content of the file, not its path:
            // a file changed after the card no longer matches it.
            let content = args
                .source_path
                .and_then(|path| render_source_digest(&self.execution_backend, path))
                .unwrap_or_default();
            return BrowserApproval::Ask {
                request: aidaemon_core::OwnerApprovalRequest {
                    card: None,
                    effects: Vec::new(),
                    subject: format!(
                        "{} [content {}]",
                        Self::call_subject(args, &summary),
                        content.get(..16).unwrap_or("unreadable")
                    ),
                    summary,
                    risk: aidaemon_core::ApprovalRisk::High,
                    warnings: vec![RENDER_REACHES_BEYOND.to_string()],
                },
                point_of_action: true,
                button_site: None,
                grant: PendingBrowserGrant::OnceOnly,
            };
        }

        // Free actions: never ask. Navigation reaches this point only after
        // its requested URL has passed the shared public-network preflight in
        // `run_action`; switching/opening an empty tab is local browser state.
        if matches!(
            risk.class,
            BrowserRiskClass::Observation
                | BrowserRiskClass::Navigation
                | BrowserRiskClass::Administrative
        ) {
            return BrowserApproval::NotNeeded {
                work_owned_site: None,
            };
        }

        // The scheduler already carries durable owner confirmation, and the
        // common dispatcher sets this fact only for the exact call. Arbitrary
        // JS remains sensitive and always requires a live owner decision.
        if args.trusted_session && !risk.sensitive {
            return BrowserApproval::NotNeeded {
                work_owned_site: None,
            };
        }

        // How far an approval of a click or fill reaches comes from its
        // target's typed DOM facts, never from the words in its selector.
        let target_facts = if matches!(args.action, "click" | "fill") {
            Some(self.target_facts(args.session_id, args.selector).await)
        } else {
            None
        };

        // A local dev site the current work itself set up or serves from its
        // own write scope (never a daemon listener, never a tab the owner typed
        // into) is already inside the run's write authority. Normal dev/test
        // interactions (fills, selects, clicks, submits, and JS) need no card
        // there; passwords, payment/OTP autofill fields, file uploads,
        // downloads, non-HTTP(S) links, and unreadable elements still ask once.
        if !args.trusted_session
            && let Some(site) = self.active_work_owned_site(args.session_id).await
        {
            let sensitive_target = target_facts
                .as_ref()
                .is_some_and(|facts| facts.is_sensitive_even_when_work_owned(args.action));
            if !sensitive_target {
                return BrowserApproval::NotNeeded {
                    work_owned_site: Some(site),
                };
            }
        }

        let scope = match &target_facts {
            Some(facts) => facts.scope(args.action),
            None => policy::ActionScope::Ordinary,
        };
        // A site-scoped click whose site cannot be told (an opaque page)
        // cannot be covered by a site approval, so it asks every time.
        let button_site = match scope {
            policy::ActionScope::Site => self.active_site(args.session_id).await,
            _ => None,
        };
        let consequential = scope == policy::ActionScope::PointOfAction
            || (scope == policy::ActionScope::Site && button_site.is_none());
        let point_of_action = risk.sensitive || consequential;

        if !point_of_action && let Some(site) = &button_site {
            if self
                .sessions
                .is_button_site_approved(args.session_id, site)
                .await
            {
                return BrowserApproval::NotNeeded {
                    work_owned_site: None,
                };
            }
            let summary = self.build_prompt(args, &risk).await;
            return BrowserApproval::Ask {
                request: button_site_request(
                    site,
                    args.selector,
                    Self::call_subject(args, &summary),
                ),
                point_of_action: false,
                button_site: Some(site.clone()),
                grant: PendingBrowserGrant::ButtonSite(site.clone()),
            };
        }

        // Session-level fast path: a session approved on this site skips the
        // card for ordinary mutation there — but NEVER for point-of-action,
        // and never on another site or a page with no origin.
        let page_site = self.active_site(args.session_id).await;
        if !point_of_action
            && let Some(site) = &page_site
            && self
                .sessions
                .is_session_approved(args.session_id, site)
                .await
        {
            return BrowserApproval::NotNeeded {
                work_owned_site: None,
            };
        }

        let mut warnings = Vec::new();
        if risk.sensitive {
            warnings.push(POINT_OF_ACTION_SENSITIVE.to_string());
            if self.owner_typed_active_tab(args.session_id).await {
                warnings.push(OWNER_TYPED_HERE.to_string());
            }
        }
        if consequential {
            warnings.push(POINT_OF_ACTION_CONSEQUENTIAL.to_string());
        }
        let summary = self.build_prompt(args, &risk).await;
        let subject = Self::call_subject(args, &summary);
        let card = if args.action == "execute_js" {
            let origin = match &page_site {
                Some(site) => site.clone(),
                None => self
                    .active_origin_for_prompt(args.session_id)
                    .await
                    .unwrap_or_else(|| "current page".to_string()),
            };
            Some(Box::new(execute_js_card(&origin, args.script)))
        } else {
            None
        };
        let grant = if point_of_action {
            PendingBrowserGrant::OnceOnly
        } else if let Some(site) = &page_site {
            PendingBrowserGrant::OrdinarySite(site.clone())
        } else {
            PendingBrowserGrant::OnceOnly
        };
        BrowserApproval::Ask {
            request: aidaemon_core::OwnerApprovalRequest {
                card,
                effects: Vec::new(),
                summary,
                subject,
                // Even the reusable ordinary-mutation card grants control over
                // a logged-in browser session, so it is a real authority
                // boundary rather than a medium-risk interruption.
                risk: aidaemon_core::ApprovalRisk::High,
                warnings,
            },
            point_of_action,
            button_site: None,
            grant,
        }
    }

    /// The subject that binds the exact call (the hidden fill value and
    /// script included, by digest only) to what the owner saw.
    fn call_subject(args: &ActionArgs<'_>, summary: &str) -> String {
        let exact = json!([
            args.action,
            args.url,
            args.selector,
            args.script,
            args.tab_id,
            args.value,
            args.source_path,
        ])
        .to_string();
        let digest = hex::encode(Sha256::digest(exact.as_bytes()));
        format!("{summary} [call {}]", &digest[..16])
    }

    /// The live URL of the session's active page (else the last one recorded).
    async fn active_url(&self, session_id: &str) -> Option<String> {
        let target = self.sessions.active_target_id(session_id).await?;
        let tab = self.sessions.tab(session_id, &target).await?;
        match tab.page.url().await {
            Some(url) => Some(url),
            None => {
                self.sessions
                    .list_tabs(session_id)
                    .await
                    .into_iter()
                    .find(|view| view.active)?
                    .url
            }
        }
    }

    /// The site (origin) of the session's active page, from its live URL
    /// (else the last one recorded); `None` with no page or an opaque origin.
    async fn active_site(&self, session_id: &str) -> Option<String> {
        let url = self.active_url(session_id).await?;
        policy::site_origin(&url)
    }

    /// Whether the owner typed into this session's active tab.
    async fn owner_typed_active_tab(&self, session_id: &str) -> bool {
        match self.sessions.active_target_id(session_id).await {
            Some(target) => self.live.owner_typed(&target),
            None => false,
        }
    }

    /// The origin of the session's active page if and only if it is a
    /// work-owned local dev site (created by or served from this run's write
    /// scope), NOT one of the daemon's own listeners, and NOT a tab the owner
    /// typed into.
    async fn active_work_owned_site(&self, session_id: &str) -> Option<String> {
        let url = self.active_url(session_id).await?;
        if aidaemon_tools::local_sites::is_daemon_listener(&url) {
            return None;
        }
        let key = policy::local_site_key(&url)?;
        if !aidaemon_tools::local_sites::is_work_owned(&self.sessions.grant_key(session_id), &key) {
            return None;
        }
        if self.owner_typed_active_tab(session_id).await {
            return None;
        }
        policy::site_origin(&url)
    }

    /// Verify under the action lock that `page`'s live URL is still the
    /// work-owned local dev site cleared for this call (not a daemon listener,
    /// still work-owned, same origin, and owner has not typed into the tab).
    async fn verify_work_owned_on_page(
        &self,
        page: &dyn PageHandle,
        session_id: &str,
        cleared_site: &str,
    ) -> Result<(), String> {
        if self.owner_typed_active_tab(session_id).await {
            warn!("owner typed into browser tab after work-owned clearance; denying");
            return Err(WORK_OWNED_SITE_CHANGED.to_string());
        }
        let Some(live_url) = page.url().await else {
            return Err(WORK_OWNED_SITE_CHANGED.to_string());
        };
        if aidaemon_tools::local_sites::is_daemon_listener(&live_url) {
            warn!("browser page reached a daemon listener under work-owned clearance; denying");
            return Err(WORK_OWNED_SITE_CHANGED.to_string());
        }
        let Some(key) = policy::local_site_key(&live_url) else {
            warn!("browser page left local site under work-owned clearance; denying");
            return Err(WORK_OWNED_SITE_CHANGED.to_string());
        };
        if !aidaemon_tools::local_sites::is_work_owned(&self.sessions.grant_key(session_id), &key) {
            return Err(WORK_OWNED_SITE_CHANGED.to_string());
        }
        if policy::site_origin(&live_url).as_deref() != Some(cleared_site) {
            warn!("browser page changed origin under work-owned clearance; denying");
            return Err(WORK_OWNED_SITE_CHANGED.to_string());
        }
        Ok(())
    }

    /// The typed facts of the element `selector` targets on the session's
    /// active page, read without creating a page or taking the action lock.
    async fn target_facts(&self, session_id: &str, selector: Option<&str>) -> policy::TargetFacts {
        let Some(selector) = selector else {
            return policy::TargetFacts::Missing;
        };
        let Some(target) = self.sessions.active_target_id(session_id).await else {
            return policy::TargetFacts::NoPage;
        };
        let Some(tab) = self.sessions.tab(session_id, &target).await else {
            return policy::TargetFacts::NoPage;
        };
        self.facts_on(&*tab.page, selector).await
    }

    /// Read `selector`'s facts on `page`, bounded by the action timeout. A
    /// read that fails or times out is [`policy::TargetFacts::Unreadable`].
    async fn facts_on(&self, page: &dyn PageHandle, selector: &str) -> policy::TargetFacts {
        match tokio::time::timeout(self.action_timeout, page.element_facts(selector)).await {
            Ok(Ok(Some(facts))) => policy::TargetFacts::Element(facts),
            Ok(Ok(None)) => policy::TargetFacts::Missing,
            Ok(Err(_)) | Err(_) => policy::TargetFacts::Unreadable,
        }
    }

    /// Re-read the target's facts under the action lock, just before the
    /// click or fill: a target that is now a point of action runs only when
    /// the call was cleared as one, and a site-scoped one only on a site the
    /// owner approved buttons on (for the session, or this click once).
    /// Returns the facts the action runs on.
    async fn recheck_target(
        &self,
        page: &dyn PageHandle,
        session_id: &str,
        action: &str,
        selector: &str,
        clearance: &Clearance,
    ) -> Result<policy::TargetFacts, String> {
        let facts = self.facts_on(page, selector).await;
        if facts == policy::TargetFacts::Missing {
            return Err(format!("Element not found '{selector}'"));
        }
        if clearance.point_of_action {
            return Ok(facts);
        }
        if let Some(cleared_site) = clearance.work_owned_site.as_deref() {
            self.verify_work_owned_on_page(page, session_id, cleared_site)
                .await?;
            if facts.is_sensitive_even_when_work_owned(action) {
                warn!(
                    action,
                    "browser target became sensitive on work-owned site after clearance; denying"
                );
                return Err(POINT_OF_ACTION_CHANGED.to_string());
            }
            return Ok(facts);
        }
        match facts.scope(action) {
            policy::ActionScope::PointOfAction => {
                warn!(
                    action,
                    "browser target became a point of action after approval; denying"
                );
                Err(POINT_OF_ACTION_CHANGED.to_string())
            }
            policy::ActionScope::Site => {
                let site = match page.url().await {
                    Some(url) => policy::site_origin(&url),
                    None => None,
                };
                let approved = match &site {
                    Some(site) => {
                        clearance.button_site.as_ref() == Some(site)
                            || self
                                .sessions
                                .is_button_site_approved(session_id, site)
                                .await
                    }
                    None => false,
                };
                if approved {
                    Ok(facts)
                } else {
                    warn!(
                        action,
                        "browser button is on a site the owner has not approved; denying"
                    );
                    Err(BUTTON_SITE_CHANGED.to_string())
                }
            }
            policy::ActionScope::Ordinary => Ok(facts),
        }
    }

    /// The approval gate at execution. Returns [`GateDecision::Allow`] only
    /// when the action needs no owner approval or the kernel delivered the
    /// owner's approval of this exact call; it never asks the owner itself.
    async fn approval_gate(&self, args: &ActionArgs<'_>) -> GateDecision {
        // `render_pdf` is judged from the file's content: read its digest
        // before and after judging, so the verdict is for one content.
        let source_digest = || {
            (args.action == "render_pdf")
                .then(|| {
                    args.source_path
                        .and_then(|path| render_source_digest(&self.execution_backend, path))
                })
                .flatten()
        };
        let render_source = source_digest();
        let need = self.approval_need(args).await;
        if render_source != source_digest() {
            return GateDecision::Deny(RENDER_SOURCE_CHANGED.to_string());
        }
        match need {
            BrowserApproval::NotNeeded { work_owned_site } => GateDecision::Allow {
                clearance: Clearance {
                    point_of_action: args.trusted_session,
                    button_site: None,
                    work_owned_site,
                    render_source,
                },
            },
            BrowserApproval::Ask {
                request,
                point_of_action,
                button_site,
                grant: _,
            } => {
                if self.owner_answers.take(args.session_id, &request.subject) {
                    GateDecision::Allow {
                        clearance: Clearance {
                            point_of_action: point_of_action || args.trusted_session,
                            button_site,
                            work_owned_site: None,
                            render_source,
                        },
                    }
                } else {
                    warn!(
                        action = args.action,
                        "browser action requires the owner's approval and the kernel delivered none for it; denying"
                    );
                    GateDecision::Deny(
                        "Approval required: the owner has not approved this exact browser action through the agent kernel (or the page changed since the approval card). Action denied."
                            .to_string(),
                    )
                }
            }
        }
    }

    /// The approval-relevant fields of a call's arguments, in `session_id`.
    fn action_args<'a>(
        args: &'a Value,
        session_id: &'a str,
        trusted_session: bool,
    ) -> Option<ActionArgs<'a>> {
        Some(ActionArgs {
            action: args.get("action").and_then(|v| v.as_str())?,
            // Only navigation uses a url; for any other action it is ignored,
            // so it can never name the page a card shows.
            url: args.get("url").and_then(|v| v.as_str()).filter(|_| {
                args.get("action")
                    .and_then(|v| v.as_str())
                    .is_some_and(uses_url)
            }),
            selector: args.get("selector").and_then(|v| v.as_str()),
            script: args.get("script").and_then(|v| v.as_str()),
            tab_id: args.get("tab_id").and_then(|v| v.as_str()),
            value: args.get("value").and_then(|v| v.as_str()),
            source_path: args.get("source_path").and_then(|v| v.as_str()),
            session_id,
            trusted_session,
        })
    }

    /// Digest of a call's raw JSON arguments for keying a captured pending
    /// offer between `owner_approval_request`, `approval_grant`, and
    /// `record_owner_answer`.
    fn pending_offer_key(session_id: &str, arguments: &Value) -> (String, String) {
        let digest = hex::encode(Sha256::digest(arguments.to_string().as_bytes()));
        (session_id.to_string(), digest[..16].to_string())
    }

    async fn store_pending_offer(
        &self,
        session_id: &str,
        arguments: &Value,
        offer: PendingBrowserOffer,
    ) {
        const MAX_PENDING_OFFERS: usize = 64;
        let mut offers = self.pending_offers.lock().await;
        if offers.len() >= MAX_PENDING_OFFERS {
            offers.clear();
        }
        offers.insert(Self::pending_offer_key(session_id, arguments), offer);
    }

    /// The card the kernel sends for a call, judged from the session state
    /// the call will run in. A call `run_action` refuses before its gate (no
    /// session, a rejected script, a target that cannot be approved) asks nothing.
    async fn kernel_approval_need(
        &self,
        arguments: &Value,
        facts: &ToolCallContext,
    ) -> Option<(aidaemon_core::OwnerApprovalRequest, PendingBrowserGrant)> {
        let session_id = facts.session_id.as_str();
        if session_id.is_empty() {
            return None;
        }
        self.sessions
            .bind_grant_session(session_id, facts.grants_session());
        let args = Self::action_args(arguments, session_id, facts.trusted_session)?;
        if args.action == "execute_js"
            && validate_script_constraints(args.script.unwrap_or("")).is_err()
        {
            return None;
        }
        match self.approval_need(&args).await {
            BrowserApproval::NotNeeded { .. } => None,
            BrowserApproval::Ask { request, grant, .. } => Some((request, grant)),
        }
    }

    /// Resolve this session's page and acquire its action lock, held for the
    /// WHOLE action via the returned owned guard.
    ///
    /// The flow is: `ensure_ready()` (global browser launch) → resolve/create
    /// the session's page via the registry → take the per-session action lock.
    /// The action lock serializes a single session's own calls while letting
    /// DIFFERENT sessions proceed concurrently — it is NOT the global browser
    /// mutex, so distinct sessions do not serialize on each other.
    async fn page_for(
        &self,
        session_id: &str,
    ) -> Result<(Arc<dyn PageHandle>, OwnedMutexGuard<()>), String> {
        // Reject empty session id BEFORE launching the browser.
        if session_id.is_empty() {
            return Err("browser actions require a session id".to_string());
        }

        self.backend.ensure_ready().await?;
        let (page, action_lock) = self
            .sessions
            .get_or_create_page(session_id, &*self.backend)
            .await?;
        if let Some(tab_id) = self.sessions.active_target_id(session_id).await {
            self.diagnostics
                .ensure_listeners(&page, session_id, &tab_id)
                .await;
        }
        // While the owner controls this session's tab the action waits for
        // them; that time is the owner's, not the turn's work.
        let _waiting = self
            .live
            .owner_holds(session_id)
            .then(aidaemon_channels::owner_wait::OwnerWaitClock::begin_waiting)
            .flatten();
        let guard = action_lock.lock_owned().await;
        Ok((page, guard))
    }

    /// The shared network policy, plus the local sites the owner let this
    /// session open.
    async fn check_network(
        &self,
        session_id: &str,
        url: &str,
    ) -> Result<(), policy::BlockedRequest> {
        let Err(blocked) = policy::validate_network_url(url) else {
            return Ok(());
        };
        if blocked.is_loopback()
            && let Some(key) = policy::local_site_key(url)
            && self.local_site_allowed(session_id, &key).await
        {
            return Ok(());
        }
        Err(blocked)
    }

    /// Whether `session_id` may open the local site `key`: the owner let
    /// it, or the work set the site up itself or was asked for it by the
    /// owner's request ([`aidaemon_tools::local_sites`]).
    async fn local_site_allowed(&self, session_id: &str, key: &str) -> bool {
        aidaemon_tools::local_sites::is_noted(&self.sessions.grant_key(session_id), key)
            || self.sessions.is_local_site_approved(session_id, key).await
    }

    /// The local site this call would open that the owner has not approved
    /// for this session.
    async fn unapproved_local_site(&self, args: &ActionArgs<'_>) -> Option<String> {
        if !matches!(args.action, "navigate" | "new_tab") {
            return None;
        }
        let key = policy::local_site_key(args.url?)?;
        (!self.local_site_allowed(args.session_id, &key).await).then_some(key)
    }

    /// Defense-in-depth gate for observation/JS actions: read the page's LIVE
    /// committed URL and re-validate it against the shared private-network policy
    /// BEFORE reading/capturing/evaluating any page content.
    ///
    /// Per-request subresource interception is deferred (see the `PageHandle::url`
    /// doc + the `#[ignore]`d feasibility stub), so a page can still reach a
    /// blocked host AFTER load via a meta-refresh, JS-driven `location` change, or
    /// nested frame. The final-URL revalidation in `action_navigate`/`action_new_tab`
    /// only catches redirects at navigation time — it cannot catch a post-load
    /// redirect. This helper closes that gap for the exfiltration vectors named in
    /// the finding: by re-checking the live URL right before each observation/JS
    /// action, a post-load redirect to a private host cannot be read out,
    /// screenshotted, or evaluated.
    ///
    /// On block, returns a structured host-CLASS error only — never the URL,
    /// path, query, or any embedded credentials. Otherwise returns the URL.
    async fn ensure_current_url_allowed(
        &self,
        page: &Arc<dyn PageHandle>,
        session_id: &str,
    ) -> Result<Option<String>, String> {
        let current_url = page.url().await;
        if let Some(current_url) = &current_url
            && let Err(blocked) = self.check_network(session_id, current_url).await
        {
            warn!(
                class = blocked.class.label(),
                "observation/JS action refused: current page is on a blocked host"
            );
            return Err(format!(
                "Action blocked: current page is a {}",
                blocked.class.label()
            ));
        }
        Ok(current_url)
    }

    async fn action_navigate(&self, args: &Value, session_id: &str) -> Result<String, String> {
        let url = args
            .get("url")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing required parameter: url".to_string())?;

        // Pre-flight SSRF check on the requested URL. The error names ONLY the
        // host class (loopback/private/link-local) — never the URL, path,
        // query, or credentials — via the shared policy seam.
        if let Err(blocked) = self.check_network(session_id, url).await {
            return Err(blocked.message());
        }

        let (page, _guard) = self.page_for(session_id).await?;

        page.goto(url).await?;

        // Wait for the navigation lifecycle / DOM-ready signal instead of a
        // blind fixed sleep, bounded by `nav_timeout`. A page that never fires
        // `load` does NOT hard-fail navigate — `wait_for_navigation` returns
        // best-effort on its internal timeout. A genuine connection-class error
        // here propagates so `dispatch_with_recovery` can classify it.
        let faults = self.backend.connection_faults();
        if let Err(e) = page.wait_for_navigation(self.nav_timeout).await {
            // If the wait itself failed for a connection reason, the recovery
            // wrapper handles it; surface it. The local timeout never reaches
            // here (it returns Ok). See the connection-reset note below.
            if self.connection_lost_since(faults) {
                return Err(e);
            }
            warn!(error = %e, "navigation wait reported a non-connection error; proceeding to URL revalidation");
        }

        // Revalidate the FINAL committed URL. A server-side redirect can land on
        // a blocked host (e.g. a public redirector → http://127.0.0.1/...) even
        // though the requested URL was public and per-request subresource
        // interception is deferred (see the Task 8 report / CDP feasibility
        // note). If the committed URL is blocked, treat the navigation as
        // blocked and surface ONLY the host class — never the committed URL,
        // which may carry a path/query/token.
        let final_url = page.url().await;
        if let Some(final_url) = final_url.as_deref()
            && let Err(blocked) = self.check_network(session_id, final_url).await
        {
            warn!(
                class = blocked.class.label(),
                "navigation landed on a blocked host after redirect; blocking"
            );
            // Neutralize the committed state: the page is currently sitting on
            // the blocked host, so a subsequent get_text/screenshot/execute_js
            // could read/capture/evaluate the blocked content even though we're
            // about to return an error. Reset to about:blank so nothing on the
            // blocked host remains observable. Best-effort: a failure here does
            // not change the outcome (the action is still blocked).
            let _ = page.goto("about:blank").await;
            return Err(format!(
                "Navigation blocked: redirected to a {}",
                blocked.class.label()
            ));
        }

        if let Some(final_url) = final_url.clone() {
            self.sessions
                .update_active_tab_url(session_id, final_url)
                .await;
        }
        self.sessions.set_acted_on(session_id, None).await;

        // Where the navigation ended, its HTTP status and the page title, so
        // the model need not check them with curl (live 2026-11-14 to 11-20:
        // the reply named the URL asked for, never the one reached, and 9
        // navigations were followed by a curl status check).
        let status = page
            .evaluate(DOCUMENT_STATUS_JS)
            .await
            .ok()
            .flatten()
            .and_then(|value| value.as_u64())
            .filter(|status| *status > 0);
        let title = page
            .title()
            .await
            .map(|title| title.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|title| !title.is_empty());
        let preview = page_text_preview(page.as_ref()).await;
        Ok(format!(
            "{}{}",
            navigated_line(url, final_url.as_deref(), status, title.as_deref()),
            preview
        ))
    }

    async fn action_screenshot(
        &self,
        args: &Value,
        session_id: &str,
        files: CallFiles<'_>,
    ) -> Result<DispatchResult, String> {
        let fence = files.fence;
        // `page_for` already rejects an empty session id before any capture; we
        // additionally guard the media-delivery path below so an empty id can
        // never reach the channel.
        let (page, _guard) = self.page_for(session_id).await?;

        // Defense-in-depth: refuse to capture if the live committed URL is a
        // blocked host (e.g. reached via post-load JS-redirect/meta-refresh).
        let page_url = self.ensure_current_url_allowed(&page, session_id).await?;

        let looked = self
            .looked_at(ToolCallSemantics::default(), session_id, page_url)
            .await;

        let selector = args.get("selector").and_then(|v| v.as_str());
        // Default to a VIEWPORT capture; full-page must be opted into explicitly.
        // A selector capture ignores full_page (the element bounds define it).
        let full_page = args
            .get("full_page")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let png_bytes = page.screenshot(selector, full_page).await?;

        // Redacted page URL (query + fragment stripped) for the caption AND any
        // URL echoed back in the result string — neither must leak a token.
        let display_url = page
            .url()
            .await
            .map(|u| redact_url_for_display(&u))
            .unwrap_or_else(|| "current page".to_string());
        // A short caption: the page without its scheme or a bare trailing
        // slash ("Screenshot of demo.ddev.site").
        let caption = format!("Screenshot of {}", short_page_name(&display_url));

        // Guard the delivery path: never enqueue media with an empty session id.
        if session_id.is_empty() {
            return Err("browser actions require a session id".to_string());
        }

        let saved_attachment = aidaemon_events::attachments::save_tool_observation_image(
            &self.inbox_dir,
            &png_bytes,
            "screenshot.png",
            "image/png",
            "browser",
        )
        .map_err(|e| format!("Screenshot captured but failed to save for vision context: {e}"))?;

        // Every capture is noted with what it shows, as the request's own
        // artifact: a later send_file of this saved path (by any run of the
        // request) delivers this page's screenshot, never a file of its own
        // beside it, and the untrusted-call check knows the request made it.
        let kind = aidaemon_tools::semantics::DeliverableKind::Screenshot {
            page: short_page_name(&display_url).to_string(),
        };
        if let Some(produced) = files.produced {
            produced.note_capture(
                &saved_attachment.local_path,
                saved_attachment.resource_id.as_deref(),
                &kind,
            );
        }

        // A capture is an observation; only the one the call declares the
        // owner's deliverable is sent. Every other capture (checking a page
        // that may have redirected or is not ready yet) is kept for the agent
        // to look at, never delivered (live 2026-11-13: a helper's check of
        // a WordPress site caught its install page, and that capture reached
        // the owner beside the homepage they asked for). Whether a capture is
        // the deliverable is the call's typed declaration, never read from
        // the page's address.
        let deliver = args
            .get("deliver")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if !deliver {
            return Ok(DispatchResult {
                text: format!(
                    "Screenshot captured and kept, not sent: {caption}. It is for you to look \
                     at. If it shows what the owner asked for, send it with send_file, or \
                     capture again with deliver: true.\nSaved to: {}",
                    saved_attachment.local_path
                ),
                attachments: vec![saved_attachment],
                semantics: Some(looked),
            });
        }

        // Decide HOW to deliver based on size. A viewport capture is always a
        // Photo. A full-page capture of a long page can exceed Telegram's
        // sendPhoto caps (PHOTO_INVALID_DIMENSIONS); rather than refusing it, we
        // fall back to sendDocument, which accepts large PNGs (~50MB, no pixel
        // limit) — the full page actually arrives as a viewable image file. Only
        // a capture larger than even the document cap is refused.
        let oversize_reason = screenshot_oversize_reason(&png_bytes);
        let delivery = screenshot_delivery_kind(png_bytes.len(), oversize_reason);

        // `as_file` selects the honest, mode-aware success string below.
        let (media, as_file) = match delivery {
            ScreenshotDelivery::Photo => (MediaKind::Photo { data: png_bytes }, false),
            ScreenshotDelivery::Document => (
                MediaKind::Document {
                    file_path: saved_attachment.local_path.clone(),
                    filename: saved_attachment.filename.clone(),
                },
                true,
            ),
            ScreenshotDelivery::TooLarge => {
                return Err(format!(
                    "Screenshot is too large to deliver even as a file ({} bytes, max {}). \
                     Capture a specific element with a selector.",
                    png_bytes.len(),
                    MAX_SCREENSHOT_DOCUMENT_BYTES
                ));
            }
        };
        let deliverable = aidaemon_tools::semantics::Deliverable {
            kind: kind.clone(),
            caption: caption.clone(),
            send: screenshot_send(self.media_tx.clone(), session_id, &caption, media),
        };

        // A helper's declared screenshot is its run's deliverable: kept on
        // its record and sent once, when the run ends, as the last capture
        // of this page it declared (live 2026-11-13: a helper declared a
        // WordPress homepage before its theme was on, then sent the styled
        // one, and the owner got both).
        let deliverable = match fence {
            Some(fence) => match fence.declare_deliverable(deliverable).await {
                aidaemon_tools::semantics::DeliveryPlan::Now(deliverable) => deliverable,
                aidaemon_tools::semantics::DeliveryPlan::AtRunEnd { replaced } => {
                    let replaced = if replaced {
                        " It replaces the earlier screenshot of this page you declared."
                    } else {
                        ""
                    };
                    return Ok(DispatchResult {
                        text: format!(
                            "Screenshot captured and kept as your deliverable: {caption}. It is \
                             sent to the owner once, when your run ends; a later deliver: true \
                             capture of the same page replaces it.{replaced} Don't send it \
                             with send_file.\nSaved to: {}",
                            saved_attachment.local_path
                        ),
                        attachments: vec![saved_attachment],
                        semantics: Some(looked),
                    });
                }
            },
            None => deliverable,
        };

        // One request delivers a page's screenshot once: the first agent of
        // the request to send it owns that delivery (live 2026-11-13: a
        // helper sent the Drupal homepage, then the main agent sent it again).
        // A later capture is kept for looking at, not sent.
        let subject = kind.subject();
        if let Some(fence) = fence
            && let Err(delivered) = fence.claim_delivery(&subject).await
        {
            return Ok(DispatchResult {
                text: format!(
                    "Screenshot captured, not sent: {} already sent the owner a screenshot \
                         of {} at {} in this request, and each is sent once. This capture is \
                         only for you to look at.\nSaved to: {}",
                    delivered.by,
                    short_page_name(&display_url),
                    delivered.owner_time(),
                    saved_attachment.local_path
                ),
                attachments: vec![saved_attachment],
                semantics: Some(looked),
            });
        }
        if let Err(reason) = (deliverable.send)().await {
            if let Some(fence) = fence {
                fence.release_delivery(&subject).await;
            }
            return Err(reason);
        }
        let base = if as_file {
            format!(
                "Screenshot captured and delivered to chat as a file (the full page was too \
                 large for an inline image). {caption}"
            )
        } else {
            format!("Screenshot captured and delivered to chat. {caption}")
        };
        let text = format!("{base}\nSaved to: {}", saved_attachment.local_path);

        // Reaching here means the channel confirmed the image arrived, so the
        // receipt says so: a delivery of the saved capture. A checklist item
        // to send a screenshot is closed by this call, not by sending the
        // same file a second time.
        let semantics = delivered_screenshot_semantics(&saved_attachment.local_path);
        Ok(DispatchResult {
            text,
            attachments: vec![saved_attachment],
            semantics: Some(semantics),
        })
    }

    /// Render a local HTML document through Chromium's native print pipeline.
    ///
    /// This is intentionally a dedicated browser action instead of a shell
    /// recipe: office converters treat PostScript as editable text, ImageMagick
    /// shells out to optional Ghostscript, and Quick Look can wait forever. CDP
    /// gives us one deterministic renderer, a hard timeout, print backgrounds,
    /// and CSS `@page` sizing in a single operation.
    async fn action_render_pdf(
        &self,
        args: &Value,
        clearance: &Clearance,
    ) -> Result<DispatchResult, ActionError> {
        if self.execution_backend.kind() != aidaemon_tools::backend::BackendKind::Local {
            return Err(ActionError::Failed(
                "render_pdf is only available with local execution".to_string(),
            ));
        }

        let raw_source = args
            .get("source_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing required parameter: source_path".to_string())?;
        let source = aidaemon_tools::fs_utils::validate_path(&*self.execution_backend, raw_source)
            .map_err(|e| format!("Invalid source_path: {e}"))?;
        let source = dunce::canonicalize(&source)
            .map_err(|e| format!("Could not resolve HTML source: {e}"))?;
        if !source.is_file() {
            return Err(ActionError::Failed(
                "source_path must identify a regular HTML file".to_string(),
            ));
        }
        let is_html = source
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("html") || ext.eq_ignore_ascii_case("htm"));
        if !is_html {
            return Err(ActionError::Failed(
                "render_pdf accepts only .html or .htm source files".to_string(),
            ));
        }

        let default_filename = source
            .file_stem()
            .and_then(|stem| stem.to_str())
            .filter(|stem| !stem.trim().is_empty())
            .map(|stem| format!("{stem}.pdf"))
            .unwrap_or_else(|| "document.pdf".to_string());
        let output_filename = args
            .get("output_filename")
            .and_then(|v| v.as_str())
            .unwrap_or(&default_filename)
            .trim();
        validate_pdf_filename(output_filename)?;

        // Only the content the gate judged renders: the file is read once,
        // checked against that digest, and Chromium loads a private copy of
        // those exact bytes, so nothing can swap the file between the check
        // and Chromium's read. The copy is removed when it goes out of scope.
        let Some(judged) = clearance.render_source.as_deref() else {
            return Err(ActionError::Failed(RENDER_SOURCE_CHANGED.to_string()));
        };
        let copy = PrivateRenderCopy::of(&source, judged)?;
        let source_url = reqwest::Url::from_file_path(&copy.file)
            .map_err(|_| "Could not convert source_path to a local file URL".to_string())?;

        // Use a disposable page/context so rendering never navigates away from
        // the session's active tab or destroys in-progress browser state.
        self.backend.ensure_ready().await?;
        let (target_id, context_id, page) = self.backend.create_page().await?;
        let context_ids = context_id.into_iter().collect::<Vec<_>>();

        let render = tokio::time::timeout(self.action_timeout, async {
            page.goto(source_url.as_str()).await?;
            page.wait_for_navigation(self.nav_timeout.min(self.action_timeout))
                .await?;
            page.render_pdf().await
        })
        .await;

        let pdf_bytes = match render {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(error)) => {
                self.backend
                    .dispose_session(std::slice::from_ref(&target_id), &context_ids)
                    .await;
                return Err(ActionError::Failed(error));
            }
            Err(_) => {
                self.backend
                    .dispose_session(std::slice::from_ref(&target_id), &context_ids)
                    .await;
                return Err(ActionError::TimedOut(format!(
                    "Chromium PDF rendering timed out after {} seconds; no PDF was produced",
                    self.action_timeout.as_secs()
                )));
            }
        };

        // A source-page preview is useful visual evidence for the agent. It is
        // best-effort and separately bounded: a very tall page must not turn a
        // successful PDF render into another hung conversion.
        let preview =
            match tokio::time::timeout(Duration::from_secs(5), page.screenshot(None, true)).await {
                Ok(Ok(bytes)) if !bytes.is_empty() => Some(bytes),
                Ok(Err(error)) => {
                    warn!(error = %error, "PDF rendered but source preview capture failed");
                    None
                }
                Err(_) => {
                    warn!("PDF rendered but source preview capture timed out");
                    None
                }
                _ => None,
            };

        self.backend
            .dispose_session(std::slice::from_ref(&target_id), &context_ids)
            .await;

        if pdf_bytes.len() < 32 || !pdf_bytes.starts_with(b"%PDF-") {
            return Err(ActionError::Failed(
                "Chromium returned invalid PDF data; no output file was saved".to_string(),
            ));
        }

        // A per-render directory prevents accidental overwrites while preserving
        // the clean requested basename when `send_file` delivers the artifact.
        let output_dir = self
            .inbox_dir
            .join("browser-render")
            .join(uuid::Uuid::new_v4().to_string());
        tokio::fs::create_dir_all(&output_dir)
            .await
            .map_err(|e| format!("Failed to create PDF output directory: {e}"))?;
        let output_path = output_dir.join(output_filename);
        tokio::fs::write(&output_path, &pdf_bytes)
            .await
            .map_err(|e| format!("Failed to save rendered PDF: {e}"))?;

        let mut attachments = vec![aidaemon_events::attachments::tool_artifact_attachment(
            &output_path,
            output_filename.to_string(),
            "application/pdf".to_string(),
            pdf_bytes.len() as u64,
            "browser",
        )];
        if let Some(preview_bytes) = preview {
            let preview_hint = format!(
                "{}-preview.png",
                Path::new(output_filename)
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or("document")
            );
            match aidaemon_events::attachments::save_tool_observation_image(
                &self.inbox_dir,
                &preview_bytes,
                &preview_hint,
                "image/png",
                "browser",
            ) {
                Ok(attachment) => attachments.push(attachment),
                Err(error) => warn!(error = %error, "PDF rendered but preview could not be saved"),
            }
        }

        Ok(DispatchResult {
            text: format!(
                "PDF rendered with Chromium ({} bytes) and saved to: {}\n\
                 The PDF has not been sent. Inspect the attached source preview, then call send_file with this exact path.",
                pdf_bytes.len(),
                output_path.display()
            ),
            attachments,
            semantics: None,
        })
    }

    async fn action_click(
        &self,
        args: &Value,
        session_id: &str,
        clearance: &Clearance,
    ) -> Result<DispatchResult, String> {
        let selector = args
            .get("selector")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing required parameter: selector".to_string())?;

        // Resolve the session's (active) page FIRST so that creating a session's
        // first page does not itself look like a popup. Then snapshot the
        // browser's live targets BEFORE the click so we can detect a popup
        // (target=_blank / window.open) the click may spawn.
        let (page, _guard) = self.page_for(session_id).await?;
        let facts = self
            .recheck_target(&*page, session_id, "click", selector, clearance)
            .await?;

        // The clicking session's active target id — the ONLY legitimate opener
        // for a popup we should attribute to this session.
        let clicker_target_id = self.sessions.active_target_id(session_id).await;

        let known_before: Vec<String> = self
            .backend
            .list_targets()
            .await
            .map(|ts| ts.into_iter().map(|t| t.target_id).collect())
            .unwrap_or_default();

        // The page the click ran on: it may lead to another.
        let (semantics, acted_on) = match click_semantics(&facts) {
            Some(semantics) => {
                let url = page.url().await;
                (Some(on_page(semantics, url.clone())), url)
            }
            None => (None, None),
        };
        let before = page.mark().await;
        page.click(selector).await?;
        self.sessions.set_acted_on(session_id, acted_on).await;

        let faults = self.backend.connection_faults();
        self.settle_after_click(&*page, before, semantics.is_some())
            .await;
        if self.connection_lost_since(faults) {
            return Err("Browser connection lost after the click".to_string());
        }

        // Popup detection: diff the live targets against what the session knew
        // before. A brand-new target is registered as a tab in this session
        // ONLY when its CDP `openerId` is this session's active page — so a
        // target=_blank click never silently leaves later actions stranded on
        // the old implicit page, yet a tab opened by a DIFFERENT session (or
        // independently) is never misattributed to us. The new tab is NOT
        // auto-activated; the current tab stays active unless the caller
        // explicitly switches.
        let new_tab_id = self
            .detect_and_register_popup(session_id, &known_before, clicker_target_id.as_deref())
            .await;

        // A same-tab click may have navigated. Refresh the last-known URL so a
        // later point-of-action prompt names the actual site origin.
        if let Some(current_url) = page.url().await
            && self.check_network(session_id, &current_url).await.is_ok()
        {
            self.sessions
                .update_active_tab_url(session_id, current_url)
                .await;
        }

        let text = match new_tab_id {
            Some(tab_id) => format!(
                "Clicked element '{}' (opened new tab: {})",
                selector, tab_id
            ),
            None => format!("Clicked element '{}'", selector),
        };
        Ok(DispatchResult {
            text,
            attachments: Vec::new(),
            semantics,
        })
    }

    /// Wait until the page has reacted to a click, so what is read next is
    /// what the click led to: a new document that is parsed, or a changed page
    /// that has stopped changing. A page that does nothing is waited for only
    /// `CLICK_SETTLE`, or `CLICK_EFFECT_SETTLE` where a server must answer; a
    /// new document that has begun, as long as a navigation is.
    async fn settle_after_click(
        &self,
        page: &dyn PageHandle,
        before: Option<backend::PageMark>,
        has_effect: bool,
    ) {
        let settle = if has_effect {
            CLICK_EFFECT_SETTLE
        } else {
            CLICK_SETTLE
        };
        let begun = tokio::time::Instant::now();
        let mut limit = settle;
        let mut last = before.clone();
        while begun.elapsed() < limit {
            tokio::time::sleep(CLICK_POLL).await;
            let now = page.mark().await;
            if let (Some(before), Some(now)) = (&before, &now)
                && before.document != now.document
            {
                if now.ready {
                    return;
                }
                limit = self.nav_timeout.min(self.action_timeout);
            } else if now.is_some() && now != before && now == last {
                return;
            }
            last = now;
        }
    }

    /// The result of an action that only looked at the active page.
    async fn look(&self, text: String, session_id: &str, url: Option<String>) -> DispatchResult {
        DispatchResult {
            semantics: Some(
                self.looked_at(ToolCallSemantics::default(), session_id, url)
                    .await,
            ),
            ..DispatchResult::text_only(text)
        }
    }

    /// The pages a look at the active page is a look at: itself, and the one
    /// whose click led to it, as its outcome.
    async fn looked_at(
        &self,
        semantics: ToolCallSemantics,
        session_id: &str,
        url: Option<String>,
    ) -> ToolCallSemantics {
        let acted_on = self
            .sessions
            .acted_on(session_id)
            .await
            .filter(|acted_on| url.is_some() && url.as_ref() != Some(acted_on));
        on_page(on_page(semantics, url), acted_on)
    }

    /// After an action that may spawn a popup, diff the browser's live targets
    /// against `known_before`. Register the FIRST net-new target whose CDP
    /// `openerId` equals `clicker_target_id` (the clicking session's active
    /// page) as a tab in the session (not active) and return its opaque tab id.
    ///
    /// A net-new target with a DIFFERENT opener — or no opener — is NOT
    /// attributed to this session: under concurrent timing it belongs to
    /// another session or was opened independently, and binding it here would be
    /// a cross-session info leak (the clicker could then switch/read its page).
    /// Returns `None` when no eligible new target appeared, when this session
    /// has no resolvable active target, or when the diff couldn't be computed.
    async fn detect_and_register_popup(
        &self,
        session_id: &str,
        known_before: &[String],
        clicker_target_id: Option<&str>,
    ) -> Option<String> {
        // Without a known active target for the clicker, we cannot prove a
        // popup's opener belongs to this session — refuse to attribute anything.
        let clicker_target_id = clicker_target_id?;

        let targets = self.backend.list_targets().await.ok()?;
        for t in targets {
            if known_before.iter().any(|k| k == &t.target_id) {
                continue;
            }
            // Only attribute a net-new target whose opener is THIS session's
            // active page. Any other opener (a different session's tab) or no
            // opener at all is rejected — never bound into this session.
            if t.opener_id.as_deref() != Some(clicker_target_id) {
                continue;
            }
            // The popup is ours. Bind a page handle to it so the session can
            // operate on it later, then register it.
            let page = self.backend.page_for_target(&t.target_id).await.ok()?;
            let registered = self
                .sessions
                .add_tab(
                    session_id,
                    &t.target_id,
                    page,
                    t.url.clone(),
                    t.title.clone(),
                    // A popup inherits its opener's browser context (which the
                    // session already tracks on its opener tab), so we record no
                    // additional context id here — avoids a double-dispose of the
                    // same context on eviction.
                    /* context_id */
                    None,
                    /* make_active */ false,
                )
                .await;
            if let Some(id) = registered {
                return Some(id);
            }
        }
        None
    }

    async fn action_fill(
        &self,
        args: &Value,
        session_id: &str,
        clearance: &Clearance,
    ) -> Result<DispatchResult, String> {
        let selector = args
            .get("selector")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing required parameter: selector".to_string())?;
        let value = args
            .get("value")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing required parameter: value".to_string())?;

        let (page, _guard) = self.page_for(session_id).await?;
        self.recheck_target(&*page, session_id, "fill", selector, clearance)
            .await?;

        let page_url = page.url().await;
        page.replace_text(selector, value).await?;

        tracing::info!(
            action = "fill",
            selector,
            value_bytes = value.len(),
            "browser fill"
        );

        Ok(DispatchResult::on_page(
            format!("Filled '{}'", selector),
            page_url,
        ))
    }

    async fn action_get_text(
        &self,
        args: &Value,
        session_id: &str,
    ) -> Result<DispatchResult, String> {
        let (page, _guard) = self.page_for(session_id).await?;

        // Defense-in-depth: refuse to read if the live committed URL is a blocked
        // host (e.g. reached via post-load JS-redirect/meta-refresh).
        let page_url = self.ensure_current_url_allowed(&page, session_id).await?;

        let text = if let Some(selector) = args.get("selector").and_then(|v| v.as_str()) {
            page.inner_text(selector).await?
        } else {
            page.body_text().await?
        };

        // Truncate if very long.
        let text = aidaemon_tools::text::truncate_with_note(&text, 4000);

        // Apply secret redaction AFTER truncation. DOM content can contain
        // tokens, API keys, or bearer tokens embedded in the page — these must
        // not reach the user or event persistence in their raw form.
        let text = aidaemon_tools::sanitize::redact_secrets(&text);

        Ok(self.look(text, session_id, page_url).await)
    }

    /// Return a bounded, structured snapshot of the current page without
    /// accepting caller-supplied JavaScript. This covers the common research
    /// need for title, text, links, forms, and iframes while keeping arbitrary
    /// script execution behind point-of-action approval.
    async fn action_inspect_page(&self, session_id: &str) -> Result<DispatchResult, String> {
        let (page, _guard) = self.page_for(session_id).await?;
        let page_url = self.ensure_current_url_allowed(&page, session_id).await?;

        let result = page.evaluate(INSPECT_PAGE_SCRIPT).await?;
        let value_str = match result {
            Some(value) => inspect_page_output(value),
            None => "{}".to_string(),
        };
        let text = aidaemon_tools::sanitize::redact_secrets(&value_str);
        Ok(self.look(text, session_id, page_url).await)
    }

    async fn action_scroll(&self, args: &Value, session_id: &str) -> Result<String, String> {
        let direction = args
            .get("direction")
            .and_then(|value| value.as_str())
            .unwrap_or("down");
        let amount = args
            .get("amount")
            .and_then(|value| value.as_i64())
            .unwrap_or(700);
        if !(1..=5000).contains(&amount) {
            return Err("Parameter 'amount' must be between 1 and 5000 pixels".to_string());
        }

        let delta_y = match direction {
            "down" => amount,
            "up" => -amount,
            _ => return Err("Parameter 'direction' must be 'up' or 'down'".to_string()),
        };

        let (page, _guard) = self.page_for(session_id).await?;
        page.scroll_by(delta_y).await?;
        Ok(format!("Scrolled {direction} {amount} pixels"))
    }

    /// Under the action lock, verify that a non-point-of-action `execute_js`
    /// clearance still applies to the live page (still the work-owned local
    /// dev site, not a daemon listener, and owner has not typed into the tab).
    async fn recheck_js_clearance(
        &self,
        page: &dyn PageHandle,
        session_id: &str,
        clearance: &Clearance,
    ) -> Result<(), String> {
        if clearance.point_of_action {
            return Ok(());
        }
        let Some(cleared_site) = clearance.work_owned_site.as_deref() else {
            return Err(WORK_OWNED_SITE_CHANGED.to_string());
        };
        self.verify_work_owned_on_page(page, session_id, cleared_site)
            .await
    }

    async fn action_execute_js(
        &self,
        args: &Value,
        session_id: &str,
        clearance: &Clearance,
    ) -> Result<DispatchResult, String> {
        let script = args
            .get("script")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing required parameter: script".to_string())?;

        let (page, _guard) = self.page_for(session_id).await?;

        // Defense-in-depth: refuse to evaluate if the live committed URL is a
        // blocked host (e.g. reached via post-load JS-redirect/meta-refresh).
        // This runs AFTER the approval gate (which fires in `call()` before
        // dispatch) but BEFORE the script is evaluated, so an approved execute_js
        // still cannot read out a private host the page redirected to post-load.
        let page_url = self.ensure_current_url_allowed(&page, session_id).await?;
        self.recheck_js_clearance(&*page, session_id, clearance)
            .await?;

        let result = page.evaluate(script).await?;

        // Arbitrary JavaScript can change `location`. Preserve the last observed
        // public URL so the next approval prompt names the resulting origin.
        if let Some(current_url) = page.url().await
            && self.check_network(session_id, &current_url).await.is_ok()
        {
            self.sessions
                .update_active_tab_url(session_id, current_url)
                .await;
        }

        let value_str = match result {
            Some(v) => serde_json::to_string_pretty(&v).unwrap_or_else(|_| format!("{:?}", v)),
            None => "(no return value)".to_string(),
        };

        let value_str = aidaemon_tools::text::truncate_with_note(&value_str, 4000);

        // Apply secret redaction AFTER truncation so the redacted form is what
        // reaches the user and event persistence — never the raw secret.
        let value_str = aidaemon_tools::sanitize::redact_secrets(&value_str);

        Ok(DispatchResult::on_page(value_str, page_url))
    }

    async fn action_wait(&self, args: &Value, session_id: &str) -> Result<DispatchResult, String> {
        let selector = args
            .get("selector")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing required parameter: selector".to_string())?;

        // Condition: defaults to `present` (the historical behavior). Any unknown
        // value is rejected up front so a typo doesn't silently fall through.
        let condition = args
            .get("condition")
            .and_then(|v| v.as_str())
            .unwrap_or("present");
        let condition = WaitCondition::parse(condition)?;

        // For `text_contains` a needle is required (accept either `text` or the
        // shared `value` arg).
        let needle = args
            .get("text")
            .and_then(|v| v.as_str())
            .or_else(|| args.get("value").and_then(|v| v.as_str()));
        if condition == WaitCondition::TextContains && needle.unwrap_or("").is_empty() {
            return Err(
                "Missing required parameter for condition 'text_contains': text (or value)"
                    .to_string(),
            );
        }

        // Resolve the per-call timeout: a provided `timeout_secs` overrides the
        // configured default, clamped to the same bound the config applies.
        let timeout = match args.get("timeout_secs").and_then(|v| v.as_u64()) {
            Some(secs) => Duration::from_secs(secs.clamp(1, MAX_ELEMENT_TIMEOUT_SECS)),
            None => self.element_timeout,
        };

        let (page, _guard) = self.page_for(session_id).await?;

        let deadline = tokio::time::Instant::now() + timeout;
        let timeout_secs = timeout.as_secs();

        loop {
            // Evaluate the condition once. A connection-class error from a state
            // probe is surfaced so `dispatch_with_recovery` can classify it; a
            // benign "not yet" simply keeps polling.
            let faults = self.backend.connection_faults();
            match self
                .evaluate_wait_condition(&page, condition, selector, needle)
                .await
            {
                Ok(true) => {
                    let text = condition.success_message(selector, needle);
                    return Ok(self.look(text, session_id, page.url().await).await);
                }
                Ok(false) => {}
                Err(e) => {
                    if self.connection_lost_since(faults) {
                        return Err(e);
                    }
                    // Non-connection probe error (e.g. transient) — treat as
                    // "not satisfied yet" and keep polling within the deadline.
                }
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(condition.timeout_message(selector, needle, timeout_secs));
            }
            tokio::time::sleep(WAIT_POLL_INTERVAL).await;
        }
    }

    /// Evaluate a single `wait` condition against the page. Returns `Ok(true)`
    /// when satisfied, `Ok(false)` when not-yet, `Err` on a probe failure.
    ///
    /// Element state is checked WITHOUT interpolating the selector into a JS
    /// source string (Task 14 rule): `present` uses the CDP DOM query
    /// (`find_element`); `visible`/`hidden`/`enabled` use element-bound constant
    /// predicates via the `PageHandle` state methods; `text_contains` reads the
    /// element's own `inner_text`.
    async fn evaluate_wait_condition(
        &self,
        page: &Arc<dyn PageHandle>,
        condition: WaitCondition,
        selector: &str,
        needle: Option<&str>,
    ) -> Result<bool, String> {
        match condition {
            WaitCondition::Present => Ok(page.find_element(selector).await.is_ok()),
            WaitCondition::Visible => page.is_element_visible(selector).await,
            WaitCondition::Enabled => {
                // Enabled implies present; an absent element reads as not-enabled
                // via the state probe, so no extra presence check is needed.
                page.is_element_enabled(selector).await
            }
            WaitCondition::Hidden => {
                // Hidden == not visible (absent or laid-out-hidden). The
                // visibility probe returns false for an absent element, so the
                // negation covers both cases.
                Ok(!page.is_element_visible(selector).await?)
            }
            WaitCondition::TextContains => {
                let needle = needle.unwrap_or("");
                // A missing element yields no text → not satisfied yet.
                let faults = self.backend.connection_faults();
                match page.inner_text(selector).await {
                    Ok(text) => Ok(text.contains(needle)),
                    Err(e) if self.connection_lost_since(faults) => Err(e),
                    Err(_) => Ok(false),
                }
            }
        }
    }

    async fn action_set_mode(&self, args: &Value) -> Result<String, String> {
        let mode = args.get("value").and_then(|v| v.as_str()).ok_or_else(|| {
            "Missing required parameter: value (\"visible\" or \"headless\")".to_string()
        })?;

        let new_headless = match mode {
            "visible" | "headed" => false,
            "headless" => true,
            _ => {
                return Err(format!(
                    "Invalid mode '{}'. Use 'visible' or 'headless'.",
                    mode
                ));
            }
        };

        self.backend.set_headless_mode(new_headless, mode).await
    }

    async fn action_close(&self) -> Result<String, String> {
        // Route through the backend's graceful shutdown (launched →
        // close()+wait()+timeout+fallback; attached → detach without a
        // browser-close command). All cached session pages are now stale handles
        // into a torn-down connection, so drop them too.
        //
        // Nothing closes the browser on process exit: under launchd/systemd the
        // service's processes go with it, but a launched Chrome outlives a
        // process killed any other way. An ATTACHED Chrome is never closed.
        self.close_browser().await
    }

    async fn close_browser(&self) -> Result<String, String> {
        let result = self.backend.shutdown().await;
        self.sessions.invalidate_all_pages().await;
        self.diagnostics.reset_attached().await;
        self.live.notify();
        result
    }

    /// Close the browser when nothing used it for `after`: no agent action
    /// ran or started, and the owner is not on one of its tabs (a handoff
    /// waiting, control, or a live view). Sign-ins stay in the profile; the
    /// next action launches the browser again. Returns whether it closed.
    async fn close_if_idle(&self, now: tokio::time::Instant, after: Duration) -> bool {
        if !self.backend.is_connected().await || self.live.owner_engaged() {
            return false;
        }
        let Some(idle_since) = now.checked_sub(after) else {
            return false;
        };
        // Held across the close: an action that starts now waits, then runs
        // on a fresh browser.
        let Some(_quiet) = self.sessions.quiet_since(idle_since).await else {
            return false;
        };
        let closed = self.close_browser().await;
        info!(
            ?closed,
            idle_secs = after.as_secs(),
            "closed the idle browser"
        );
        true
    }

    /// Close the browser once nothing used it for 5 minutes and the owner is on
    /// none of its tabs, for as long as the tool lives. Needs a tokio runtime.
    pub fn start_idle_close(self: &Arc<Self>) {
        let tool = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(IDLE_CHECK_EVERY);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                let Some(tool) = tool.upgrade() else { return };
                tool.close_if_idle(tokio::time::Instant::now(), IDLE_CLOSE_AFTER)
                    .await;
            }
        });
    }

    /// Dispatch a single action to its handler (no recovery). Pulled out of
    /// `call()` so the recovery wrapper can re-invoke it for an observation retry.
    async fn dispatch_action(
        &self,
        action: &str,
        args: &Value,
        session_id: &str,
        files: CallFiles<'_>,
        clearance: &Clearance,
    ) -> Result<DispatchResult, ActionError> {
        let text_result: Result<DispatchResult, String> = match action {
            "navigate" => self
                .action_navigate(args, session_id)
                .await
                .map(DispatchResult::text_only),
            "screenshot" => self.action_screenshot(args, session_id, files).await,
            "render_pdf" => return self.action_render_pdf(args, clearance).await,
            "click" => self.action_click(args, session_id, clearance).await,
            "fill" => self.action_fill(args, session_id, clearance).await,
            "get_text" => self.action_get_text(args, session_id).await,
            "inspect_page" => self.action_inspect_page(session_id).await,
            "scroll" => self
                .action_scroll(args, session_id)
                .await
                .map(DispatchResult::text_only),
            "execute_js" => self.action_execute_js(args, session_id, clearance).await,
            "wait" => self.action_wait(args, session_id).await,
            "list_tabs" => self
                .action_list_tabs(session_id)
                .await
                .map(DispatchResult::text_only),
            "get_console_logs" => self
                .action_get_console_logs(args, session_id)
                .await
                .map(DispatchResult::text_only),
            "get_network_errors" => self
                .action_get_network_errors(args, session_id)
                .await
                .map(DispatchResult::text_only),
            "new_tab" => self
                .action_new_tab(args, session_id)
                .await
                .map(DispatchResult::text_only),
            "switch_tab" => self
                .action_switch_tab(args, session_id)
                .await
                .map(DispatchResult::text_only),
            "close_tab" => self
                .action_close_tab(args, session_id)
                .await
                .map(DispatchResult::text_only),
            "set_mode" => self
                .action_set_mode(args)
                .await
                .map(DispatchResult::text_only),
            "close" => self.action_close().await.map(DispatchResult::text_only),
            _ => Err(format!(
                "Unknown browser action: '{}'. Valid actions: navigate, screenshot, render_pdf, click, fill, get_text, inspect_page, scroll, execute_js, wait, list_tabs, get_console_logs, get_network_errors, new_tab, switch_tab, close_tab, set_mode, close",
                action
            )),
        };
        text_result.map_err(ActionError::Failed)
    }

    /// Whether an action is safe to AUTOMATICALLY replay after a connection-class
    /// failure + reconnect. Only observation/navigation/administrative actions
    /// are idempotent enough to re-run blindly. Mutations (`click`, `fill`,
    /// `execute_js`) may have PARTIALLY executed before the disconnect (the CDP
    /// command could have reached Chrome and run before the websocket tore down),
    /// so their state after a disconnect is UNCERTAIN — replaying could double a
    /// submit/purchase/delete. We never auto-replay them.
    ///
    /// Uses the shared `policy::classify` so the observation-vs-mutation boundary
    /// has a single source of truth.
    fn action_is_safe_to_replay(action: &str) -> bool {
        let risk = policy::classify(action);
        matches!(
            risk.class,
            BrowserRiskClass::Observation
                | BrowserRiskClass::Navigation
                | BrowserRiskClass::Administrative
        )
    }

    /// Whether a transport failure was recorded since `faults` was read
    /// ([`backend::BrowserBackend::connection_faults`]).
    fn connection_lost_since(&self, faults: u64) -> bool {
        self.backend.connection_faults() != faults
    }

    /// Run an action with disconnect recovery layered on top of `dispatch_action`.
    ///
    /// On a CONNECTION-CLASS error (a typed transport failure recorded while the
    /// action ran, `connection_lost_since`) — the
    /// websocket/CDP connection to Chrome died, distinct from an ordinary page
    /// error like "element not found" — recovery splits by idempotency, which is
    /// known HERE (the tool layer) via the action's risk class:
    ///
    /// - **Observation / navigation / administrative (idempotent):** invalidate
    ///   ALL cached session pages (a dead browser kills every session's pages),
    ///   `reconnect()` ONCE, then retry the action ONE time against a fresh page.
    ///   If it fails again, surface that error.
    /// - **Mutation (`click`/`fill`/`execute_js`):** NEVER auto-replay — the
    ///   action may have partially executed before the disconnect (uncertain
    ///   state). Still reconnect + invalidate so the NEXT action works, but
    ///   surface a clear "could not be confirmed; re-issue manually" error.
    ///
    /// A non-connection error is returned verbatim with no reconnect.
    async fn dispatch_with_recovery(
        &self,
        action: &str,
        args: &Value,
        session_id: &str,
        files: CallFiles<'_>,
        clearance: &Clearance,
    ) -> Result<DispatchResult, ActionError> {
        let faults = self.backend.connection_faults();
        let first = self
            .dispatch_action(action, args, session_id, files, clearance)
            .await;
        let err = match first {
            Ok(ok) => return Ok(ok),
            Err(e) => e,
        };

        // Only connection-class failures trigger recovery: a typed transport
        // failure was recorded while the action ran. A normal page error
        // ("Element not found", a script exception, "Timeout", ...) is
        // surfaced as-is, whatever its text says.
        if !self.connection_lost_since(faults) {
            return Err(err);
        }

        warn!(
            action,
            "browser action hit a connection-class error; attempting recovery"
        );

        // A dead browser invalidates EVERY session's pages — drop them all so
        // the next page resolution mints fresh handles against the new
        // connection. Then reconnect exactly once.
        self.sessions.invalidate_all_pages().await;
        self.diagnostics.reset_attached().await;
        if let Err(reconnect_err) = self.backend.reconnect().await {
            return Err(ActionError::Failed(format!(
                "Browser connection lost and reconnect failed: {}. \
                 The action did not complete; please retry.",
                reconnect_err
            )));
        }

        if Self::action_is_safe_to_replay(action) {
            // Idempotent: retry once against a freshly-minted page.
            info!(action, "retrying idempotent browser action after reconnect");
            return self
                .dispatch_action(action, args, session_id, files, clearance)
                .await;
        }

        // Mutation: NEVER auto-replay. The connection is restored for subsequent
        // actions, but this action's effect is uncertain.
        warn!(
            action,
            "mutation hit a disconnect; NOT replaying (uncertain state)"
        );
        Err(ActionError::Failed(format!(
            "Browser connection was lost while performing '{}'. The action could NOT be \
             confirmed and may have partially completed — it was NOT retried automatically to \
             avoid duplicating it. The connection has been restored; re-issue the action \
             manually if needed after checking the page state.",
            action
        )))
    }

    /// Resolve the tab id for diagnostics actions: explicit `tab_id` arg or the
    /// session's active tab.
    async fn resolve_tab_id(&self, args: &Value, session_id: &str) -> Result<String, String> {
        if let Some(tab_id) = args.get("tab_id").and_then(|v| v.as_str()) {
            if tab_id.is_empty() {
                return Err("tab_id must not be empty".to_string());
            }
            let tabs = self.sessions.list_tabs(session_id).await;
            if !tabs.iter().any(|t| t.tab_id == tab_id) {
                return Err(format!(
                    "Unknown tab '{}'. It does not belong to this session. Use list_tabs to see open tabs.",
                    tab_id
                ));
            }
            return Ok(tab_id.to_string());
        }
        self.sessions
            .active_target_id(session_id)
            .await
            .ok_or_else(|| {
                "No active tab in this session. Use list_tabs or new_tab first.".to_string()
            })
    }

    async fn action_get_console_logs(
        &self,
        args: &Value,
        session_id: &str,
    ) -> Result<String, String> {
        let (_page, _guard) = self.page_for(session_id).await?;
        let tab_id = self.resolve_tab_id(args, session_id).await?;
        Ok(self
            .diagnostics
            .format_console_logs(session_id, &tab_id)
            .await)
    }

    async fn action_get_network_errors(
        &self,
        args: &Value,
        session_id: &str,
    ) -> Result<String, String> {
        let (_page, _guard) = self.page_for(session_id).await?;
        let tab_id = self.resolve_tab_id(args, session_id).await?;
        Ok(self
            .diagnostics
            .format_network_errors(session_id, &tab_id)
            .await)
    }

    /// `list_tabs`: render this session's tabs — opaque id, title, REDACTED
    /// origin (never the full URL — paths/queries can carry secrets), and which
    /// is active. Ensures the session has at least one tab first (so a fresh
    /// session reports its single page rather than "no tabs").
    async fn action_list_tabs(&self, session_id: &str) -> Result<String, String> {
        // Touch page_for to guarantee the session exists with its first tab.
        let (_page, _guard) = self.page_for(session_id).await?;

        let tabs = self.sessions.list_tabs(session_id).await;
        if tabs.is_empty() {
            return Ok("No open tabs.".to_string());
        }
        Ok(Self::format_tab_list(&tabs))
    }

    fn format_tab_list(tabs: &[TabView]) -> String {
        let mut out = format!("Open tabs ({}):", tabs.len());
        for tab in tabs {
            let marker = if tab.active { " [active]" } else { "" };
            let title = tab.title.as_deref().unwrap_or("(untitled)");
            let origin = tab
                .url
                .as_deref()
                .map(redact_origin)
                .filter(|o| !o.is_empty())
                .unwrap_or_else(|| "(no url)".to_string());
            out.push_str(&format!(
                "\n- {}{}: \"{}\" — {}",
                tab.tab_id, marker, title, origin
            ));
        }
        out
    }

    /// `new_tab`: open a new tab (a new page in this session's context),
    /// optionally navigating it to `url` (SSRF-validated). The new tab becomes
    /// active, since opening a tab implies you want to use it. Returns its
    /// opaque tab id.
    async fn action_new_tab(&self, args: &Value, session_id: &str) -> Result<String, String> {
        // Ensure the session exists (and has its first tab) before adding more.
        let (_page, _guard) = self.page_for(session_id).await?;

        let url = args.get("url").and_then(|v| v.as_str());
        if let Some(url) = url {
            // Pre-flight SSRF check (host class only — no URL/secret leak).
            if let Err(blocked) = self.check_network(session_id, url).await {
                return Err(blocked.message());
            }
        }

        let (target_id, context_id, page) = self.backend.create_page().await?;
        if let Some(url) = url {
            page.goto(url).await?;
            // Bounded navigation readiness instead of a fixed 2s sleep (see
            // `action_navigate`). Best-effort: a never-`load` page proceeds to
            // URL revalidation; a connection error propagates.
            let faults = self.backend.connection_faults();
            if let Err(e) = page.wait_for_navigation(self.nav_timeout).await {
                if self.connection_lost_since(faults) {
                    return Err(e);
                }
                warn!(error = %e, "new_tab navigation wait reported a non-connection error");
            }
        }
        let current_url = page.url().await;

        // Revalidate the new tab's FINAL committed URL the same way navigate
        // does, so a redirect to a blocked host can't leave a live tab pointed
        // at an internal address. Close the tab and report the host class only.
        if let Some(ref final_url) = current_url
            && let Err(blocked) = self.check_network(session_id, final_url).await
        {
            warn!(
                class = blocked.class.label(),
                "new tab landed on a blocked host after redirect; closing"
            );
            // Best-effort backend cleanup — the tab was never registered.
            let _ = self.backend.close_target(&target_id).await;
            return Err(format!(
                "Navigation blocked: redirected to a {}",
                blocked.class.label()
            ));
        }

        let preview = if url.is_some() {
            page_text_preview(page.as_ref()).await
        } else {
            String::new()
        };
        let tab_id = self
            .sessions
            .add_tab(
                session_id,
                &target_id,
                page,
                current_url,
                None,
                context_id,
                /* make_active */ true,
            )
            .await
            .ok_or_else(|| "failed to register new tab for this session".to_string())?;

        match url {
            Some(url) => Ok(format!("Opened new tab {} at {}{}", tab_id, url, preview)),
            None => Ok(format!("Opened new tab {} (active)", tab_id)),
        }
    }

    /// `switch_tab`: make `tab_id` the session's active tab. The id is validated
    /// to belong to THIS session — a tab id from another session is rejected.
    async fn action_switch_tab(&self, args: &Value, session_id: &str) -> Result<String, String> {
        // Ensure the session exists before validating ownership.
        let (_page, _guard) = self.page_for(session_id).await?;

        let tab_id = args
            .get("tab_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing required parameter: tab_id".to_string())?;

        let view = self.sessions.switch_tab(session_id, tab_id).await?;
        let origin = view
            .url
            .as_deref()
            .map(redact_origin)
            .filter(|o| !o.is_empty())
            .unwrap_or_else(|| "(no url)".to_string());
        Ok(format!("Switched to tab {} — {}", view.tab_id, origin))
    }

    /// `close_tab`: close `tab_id` (validated to belong to this session) and
    /// report the new active tab, if any remains.
    async fn action_close_tab(&self, args: &Value, session_id: &str) -> Result<String, String> {
        // Ensure the session exists before validating ownership.
        let (_page, _guard) = self.page_for(session_id).await?;

        let tab_id = args
            .get("tab_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing required parameter: tab_id".to_string())?;

        let (target_id, new_active) = self.sessions.close_tab(session_id, tab_id).await?;

        // Best-effort backend close; the tab is already removed from the session
        // so a backend failure doesn't leave a dangling session reference.
        if let Err(e) = self.backend.close_target(&target_id).await {
            warn!(tab_id, error = %e, "backend close_target failed after session removal");
        }
        self.diagnostics.drop_tab(session_id, tab_id).await;

        match new_active {
            Some(active) => Ok(format!(
                "Closed tab {}. Active tab is now {}.",
                tab_id, active
            )),
            None => Ok(format!(
                "Closed tab {}. No tabs remain open in this session.",
                tab_id
            )),
        }
    }

    async fn run_action(
        &self,
        arguments: &str,
        facts: &ToolCallContext,
    ) -> anyhow::Result<DispatchResult> {
        let args: Value = serde_json::from_str(arguments)?;

        let action = args
            .get("action")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: action"))?;

        let session_id = facts.session_id.as_str();
        self.sessions
            .bind_grant_session(session_id, facts.grants_session());

        let needs_session = !matches!(action, "close" | "set_mode");
        if needs_session && session_id.is_empty() {
            return Ok(DispatchResult::text_only(
                "Error: browser actions require a session id".to_string(),
            ));
        }

        if action == "execute_js" {
            let script = args.get("script").and_then(|v| v.as_str()).unwrap_or("");
            if let Err(reason) = validate_script_constraints(script) {
                warn!(action, "execute_js script rejected by constraint check");
                return Ok(DispatchResult::text_only(format!("Error: {}", reason)));
            }
        }

        // Validate navigation before the approval gate. Public read-only
        // navigation is approval-free, while private, local, malformed, and
        // unsupported targets fail closed without first asking the user to
        // approve an action that cannot run.
        if matches!(action, "navigate" | "new_tab") {
            let url = args.get("url").and_then(|v| v.as_str());
            if action == "navigate" && url.is_none() {
                return Ok(DispatchResult::text_only(
                    "Error: Missing required parameter: url".to_string(),
                ));
            }
            if let Some(url) = url
                && let Err(blocked) = self.check_network(session_id, url).await
            {
                // A local site goes on to the owner's approval gate.
                if policy::local_site_key(url).is_none() {
                    return Ok(DispatchResult::text_only(format!(
                        "Error: {}",
                        blocked.message()
                    )));
                }
            }
        }

        let action_args = ActionArgs {
            action,
            // As the kernel judged it (`action_args`): only navigation's url.
            url: args
                .get("url")
                .and_then(|v| v.as_str())
                .filter(|_| uses_url(action)),
            selector: args.get("selector").and_then(|v| v.as_str()),
            script: args.get("script").and_then(|v| v.as_str()),
            tab_id: args.get("tab_id").and_then(|v| v.as_str()),
            value: args.get("value").and_then(|v| v.as_str()),
            source_path: args.get("source_path").and_then(|v| v.as_str()),
            session_id,
            trusted_session: facts.trusted_session,
        };
        let clearance = match self.approval_gate(&action_args).await {
            GateDecision::Allow { clearance } => clearance,
            GateDecision::Deny(reason) => {
                warn!(action, "Browser action blocked by approval gate");
                return Ok(DispatchResult::text_only(format!("Error: {}", reason)));
            }
        };

        let fence = aidaemon_tools::semantics::file_fence(facts).cloned();
        let files = CallFiles {
            fence: fence.as_ref(),
            produced: aidaemon_tools::semantics::produced_files(facts),
        };
        match self
            .dispatch_with_recovery(action, &args, session_id, files, &clearance)
            .await
        {
            Ok(result) => Ok(result),
            // A timeout is raised typed, so the dispatcher records a
            // retryable timed-out outcome rather than a failure.
            Err(ActionError::TimedOut(text)) => {
                warn!(action, error = %text, "Browser action timed out");
                Err(aidaemon_tools::ToolTimedOut(text).into())
            }
            Err(ActionError::Failed(err_text)) => {
                warn!(action, error = %err_text, "Browser action failed");
                Ok(DispatchResult::text_only(format!("Error: {}", err_text)))
            }
        }
    }
}

#[async_trait]
impl Tool for BrowserTool {
    fn name(&self) -> &str {
        "browser"
    }

    /// Browser mutations have no safe durable scope: an ordinary mutation's
    /// card offers at most session approval, and a point-of-action card
    /// (`execute_js`, a consequential click or fill) only this call.
    fn approval_card_kind(
        &self,
        request: &aidaemon_core::OwnerApprovalRequest,
    ) -> aidaemon_tools::semantics::ApprovalKind {
        let point_of_action = request.warnings.iter().any(|warning| {
            warning == POINT_OF_ACTION_SENSITIVE || warning == POINT_OF_ACTION_CONSEQUENTIAL
        });
        if point_of_action {
            aidaemon_tools::semantics::ApprovalKind::CommandOnce
        } else {
            aidaemon_tools::semantics::ApprovalKind::Command
        }
    }

    /// Typed scope and lifetime offered on a browser approval card:
    /// point-of-action cards are strictly `Once`; site-scoped clicks, ordinary
    /// mutations, and local-site opens are capped at `Session` so the runtime
    /// never advertises a durable "Always allow" grant.
    async fn approval_grant(
        &self,
        call: &aidaemon_tools::semantics::ApprovalCall<'_>,
        facts: &ToolCallContext,
    ) -> Option<aidaemon_tools::semantics::GrantOffer> {
        let session_id = facts.session_id.as_str();
        if session_id.is_empty() {
            return None;
        }
        let key = Self::pending_offer_key(session_id, call.arguments);
        if let Some(pending) = self.pending_offers.lock().await.get(&key) {
            return Some(pending.grant.to_grant_offer());
        }
        self.kernel_approval_need(call.arguments, facts)
            .await
            .map(|(_, grant)| grant.to_grant_offer())
    }

    /// Keep the owner's approval for the exact offer minted on the card: a
    /// point-of-action or Allow Once approval covers this exact call alone;
    /// a session approval applies to the captured site/scope shown on the
    /// card (never recomputed from a tab that moved while waiting).
    async fn record_owner_answer(
        &self,
        call: &aidaemon_tools::semantics::ApprovalCall<'_>,
        facts: &ToolCallContext,
        response: Option<aidaemon_tools::semantics::ApprovalResponse>,
    ) {
        use aidaemon_tools::semantics::ApprovalResponse;
        let session_id = facts.session_id.as_str();
        let key = Self::pending_offer_key(session_id, call.arguments);
        let captured = self.pending_offers.lock().await.remove(&key);
        let Some(response) = response else {
            return;
        };
        if matches!(response, ApprovalResponse::Deny) {
            return;
        }
        let pending = match captured {
            Some(pending) => pending,
            None => match self.kernel_approval_need(call.arguments, facts).await {
                Some((request, grant)) => PendingBrowserOffer {
                    subject: request.subject,
                    grant,
                },
                None => return,
            },
        };
        let session_wide = matches!(
            response,
            ApprovalResponse::AllowSession | ApprovalResponse::AllowAlways
        );
        match pending.grant {
            PendingBrowserGrant::LocalSite(local_key) => {
                let expires_at = matches!(response, ApprovalResponse::AllowOnce)
                    .then(|| tokio::time::Instant::now() + LOCAL_SITE_ONCE);
                self.sessions
                    .approve_local_site(session_id, local_key, expires_at)
                    .await;
            }
            PendingBrowserGrant::ButtonSite(site) if session_wide => {
                self.sessions.approve_button_site(session_id, site).await;
            }
            PendingBrowserGrant::OrdinarySite(site) if session_wide => {
                self.sessions.mark_session_approved(session_id, &site).await;
            }
            PendingBrowserGrant::ButtonSite(_)
            | PendingBrowserGrant::OrdinarySite(_)
            | PendingBrowserGrant::OnceOnly => {
                self.owner_answers.approve(session_id, &pending.subject);
            }
        }
    }

    fn description(&self) -> &str {
        "Control a persistent browser of the agent's own, without the owner's sign-ins, for JavaScript/login-required pages and interactive website tasks. For readable public research, prefer web_search/web_fetch; use browser when those cannot access the content. Validated public navigation and read-only inspection do not require approval; opening a site on this computer asks the owner once per site; page mutations may require approval, and execute_js always requires one-time approval. Use only opaque tab IDs returned by the tool."
    }

    fn schema(&self) -> Value {
        json!({
            "name": "browser",
            "description": self.description(),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["navigate", "screenshot", "render_pdf", "click", "fill", "get_text", "inspect_page", "scroll", "execute_js", "wait", "list_tabs", "get_console_logs", "get_network_errors", "new_tab", "switch_tab", "close_tab", "set_mode", "close"],
                        "description": "The browser action to perform"
                    },
                    "source_path": {
                        "type": "string",
                        "description": "Local .html or .htm source path for 'render_pdf'"
                    },
                    "output_filename": {
                        "type": "string",
                        "description": "Plain .pdf filename for 'render_pdf' (default: source basename with .pdf); directories are not allowed"
                    },
                    "url": {
                        "type": "string",
                        "description": "URL to navigate to (for 'navigate', or optionally for 'new_tab')"
                    },
                    "selector": {
                        "type": "string",
                        "description": "Stable CSS selector for click/fill/get_text/wait/screenshot. Prefer id, data-*, name, or aria attributes. Never convert a querySelectorAll array index into :nth-of-type(); DOM indexes go stale and :nth-of-type is sibling-relative. Re-observe after page changes."
                    },
                    "deliver": {
                        "type": "boolean",
                        "description": "For 'screenshot': true declares this capture the deliverable the owner's request asked for: it is sent now, or, in a helper's run, once when the run ends (the last such capture of each page). Default false: the capture is saved and kept for you to look at, not sent. Leave it false for any capture that checks a page (it may have redirected or not be ready); set it only when you know the page is the one asked for, or send a kept capture later with send_file."
                    },
                    "full_page": {
                        "type": "boolean",
                        "description": "For 'screenshot' WITHOUT a selector: capture the entire scrollable page instead of just the visible viewport (default false). Full-page captures of long pages may be too large to deliver and will be rejected — prefer the default viewport or a selector."
                    },
                    "value": {
                        "type": "string",
                        "description": "Text to type (for 'fill') or mode to set (for 'set_mode': 'visible' or 'headless')"
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["up", "down"],
                        "description": "Direction for 'scroll' (default: down)"
                    },
                    "amount": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 5000,
                        "description": "Distance in pixels for 'scroll' (default: 700)"
                    },
                    "script": {
                        "type": "string",
                        "description": "JavaScript code to execute (for 'execute_js' action)"
                    },
                    "timeout_secs": {
                        "type": "integer",
                        "description": "Timeout in seconds for 'wait' action (default from config, clamped 1..=120)"
                    },
                    "condition": {
                        "type": "string",
                        "enum": ["present", "visible", "enabled", "hidden", "text_contains"],
                        "description": "Condition for 'wait' (default: present). present=in DOM; visible=laid out & not hidden; enabled=not disabled; hidden=absent or hidden; text_contains=element text contains 'text'."
                    },
                    "text": {
                        "type": "string",
                        "description": "Needle for the 'wait' action's 'text_contains' condition (the substring to wait for in the element's text)"
                    },
                    "tab_id": {
                        "type": "string",
                        "description": "Opaque tab id from list_tabs/new_tab (required for 'switch_tab' and 'close_tab'; optional for 'get_console_logs' and 'get_network_errors' — defaults to the active tab)"
                    }
                },
                "required": ["action"],
                "additionalProperties": false
            }
        })
    }

    async fn execute(
        &self,
        arguments: &str,
        facts: &aidaemon_tools::semantics::ToolCallContext,
    ) -> anyhow::Result<aidaemon_tools::semantics::ToolCallOutcome> {
        let status_tx = aidaemon_tools::status::status_sender(facts);
        let facts = facts.clone();

        let _ = status_tx;
        let result = self.run_action(arguments, &facts).await;
        // Tabs may have opened, closed or moved: the live surfaces refresh.
        self.live.notify();
        let result = result?;
        Ok(ToolCallOutcome {
            output: result.text,
            metadata: ToolCallMetadata {
                attachments: result.attachments,
                semantics: result.semantics.unwrap_or_default(),
                ..ToolCallMetadata::default()
            },
            finish: None,
        })
    }
}

#[async_trait]
impl aidaemon_tools::semantics::ToolSemantics for BrowserTool {
    /// What a call sends out, for the outside-content check: opening a page
    /// sends its URL (which can carry data in its path or query), and text
    /// typed into a page or a script run on it is text the model composed.
    fn call_outbound(&self, arguments: &str) -> aidaemon_core::Outbound {
        let Ok(args) = serde_json::from_str::<Value>(arguments) else {
            return aidaemon_core::Outbound::Composed;
        };
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .map(|action| action.trim().to_ascii_lowercase());
        match action.as_deref() {
            Some("navigate" | "new_tab") => match args.get("url").and_then(Value::as_str) {
                Some(url) if !url.trim().is_empty() => {
                    aidaemon_core::Outbound::Exact(vec![url.to_string()])
                }
                _ => aidaemon_core::Outbound::Nothing,
            },
            Some("fill" | "execute_js") => aidaemon_core::Outbound::Composed,
            _ => aidaemon_core::Outbound::Nothing,
        }
    }

    async fn call_address(&self, arguments: &str, session_id: &str) -> Option<String> {
        let args = serde_json::from_str::<Value>(arguments).ok()?;
        let text = |key: &str| {
            args.get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
        };
        // Only navigation goes where `url` says; anything else acts on the
        // page that is open, whatever a stray `url` claims. Another tab, or
        // one the owner typed into, is not vouched for.
        if uses_url(&text("action")?.to_ascii_lowercase()) {
            return text("url").map(str::to_string);
        }
        if text("tab_id").is_some() || self.owner_typed_active_tab(session_id).await {
            return None;
        }
        self.active_url(session_id).await
    }

    fn dispatch_facts(&self) -> aidaemon_tools::semantics::ToolDispatchFacts {
        aidaemon_tools::semantics::ToolDispatchFacts {
            // The owner's answers are kept per call and per session by the
            // tool (`record_owner_answer`), never as kernel session grants.
            keeps_own_grants: true,
            network_reach: aidaemon_tools::semantics::NetworkReach::PublicAndLoopback,
            file_guard: aidaemon_tools::semantics::FileGuard::SensitiveReads,
            evidence: aidaemon_tools::semantics::EvidenceSource::RemoteRead,
            semantic_scope: Some(aidaemon_tools::semantics::ToolSemanticScope::ExternalRemote),
            ..Default::default()
        }
    }

    /// `render_pdf` publishes the file it opens. Only the guard is told about
    /// that source: declaring it as a task read would change the scope check.
    fn guarded_paths(&self, arguments: &str) -> (Vec<String>, Vec<String>) {
        (browser_guarded_reads(arguments), Vec::new())
    }

    /// A page mutation or `execute_js` asks the owner, judged from the
    /// session's current page (the card shows its origin); the call that
    /// runs must match the card the owner approved.
    async fn owner_approval_request(
        &self,
        call: &aidaemon_tools::semantics::ApprovalCall<'_>,
        facts: &ToolCallContext,
    ) -> aidaemon_tools::semantics::OwnerApprovalNeed {
        match self.kernel_approval_need(call.arguments, facts).await {
            Some((request, grant)) => {
                self.store_pending_offer(
                    facts.session_id.as_str(),
                    call.arguments,
                    PendingBrowserOffer {
                        subject: request.subject.clone(),
                        grant,
                    },
                )
                .await;
                aidaemon_tools::semantics::OwnerApprovalNeed::Ask(request)
            }
            None => aidaemon_tools::semantics::OwnerApprovalNeed::Unjudged,
        }
    }

    fn capabilities(&self) -> ToolCapabilities {
        ToolCapabilities {
            read_only: false,
            external_side_effect: true,
            needs_approval: true,
            idempotent: false,
            high_impact_write: false,
        }
    }

    fn call_effects(&self, arguments: &str) -> aidaemon_core::CallEffects {
        browser_call_effects(arguments)
    }

    fn call_semantics(&self, arguments: &str) -> ToolCallSemantics {
        let args = serde_json::from_str::<Value>(arguments).ok();
        let action = args
            .as_ref()
            .and_then(|value| value.get("action"))
            .and_then(|value| value.as_str())
            .map(|value| value.trim().to_ascii_lowercase());
        let url = args
            .as_ref()
            .and_then(|value| value.get("url"))
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        let script = args
            .as_ref()
            .and_then(|value| value.get("script"))
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        let output_filename = args
            .as_ref()
            .and_then(|value| value.get("output_filename"))
            .and_then(|value| value.as_str())
            .unwrap_or_default();

        browser_call_semantics(action.as_deref(), url, script, output_filename)
    }
}

/// The typed effects of a browser call: opening a page is egress to its
/// host. Acting on the current page (`click`, `fill`, `execute_js`) would be
/// egress to that page's host, which is tracked per session and not known
/// from the arguments, so it is undeclared, as is any action that writes or
/// changes the browser. Actions that only read the open page declare none.
fn browser_guarded_reads(arguments: &str) -> Vec<String> {
    let args = serde_json::from_str::<Value>(arguments).unwrap_or_default();
    let render = args
        .get("action")
        .and_then(Value::as_str)
        .is_some_and(|action| action.trim().eq_ignore_ascii_case("render_pdf"));
    args.get("source_path")
        .and_then(Value::as_str)
        .filter(|_| render)
        .map(str::to_string)
        .into_iter()
        .collect()
}

fn browser_call_effects(arguments: &str) -> aidaemon_core::CallEffects {
    let args = serde_json::from_str::<Value>(arguments).unwrap_or_default();
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .map(|action| action.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let url = args
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|url| !url.is_empty());
    match (action.as_str(), url) {
        ("navigate" | "new_tab", Some(url)) => reqwest::Url::parse(url)
            .ok()
            .and_then(|url| aidaemon_tools::command_effects::url_host_effect(&url))
            .map_or_else(aidaemon_core::CallEffects::unknown, |key| {
                aidaemon_core::CallEffects {
                    keys: vec![key],
                    complete: true,
                    understood: false,
                }
            }),
        // A blank tab.
        ("new_tab", None) => aidaemon_core::CallEffects::none(),
        (
            "screenshot" | "get_text" | "inspect_page" | "list_tabs" | "get_console_logs"
            | "get_network_errors" | "wait",
            _,
        ) => aidaemon_core::CallEffects::none(),
        _ => aidaemon_core::CallEffects::unknown(),
    }
}

/// The receipt of a screenshot the chat confirmed receiving: the page was
/// observed and its capture, saved at `local_path`, was delivered.
/// The send of one screenshot: hand it to the media listener and wait
/// (bounded) for the channel's own receipt, so "sent" is never claimed for
/// an image the channel refused. Run now, or when a helper's run ends.
fn screenshot_send(
    media_tx: tokio::sync::mpsc::Sender<MediaMessage>,
    session_id: &str,
    caption: &str,
    kind: MediaKind,
) -> aidaemon_tools::semantics::DeliverySend {
    let session_id = session_id.to_string();
    let caption = caption.to_string();
    Box::new(move || {
        Box::pin(async move {
            let (result_tx, result_rx) = tokio::sync::oneshot::channel::<Result<(), String>>();
            media_tx
                .send(MediaMessage {
                    session_id,
                    caption,
                    kind,
                    result_tx: Some(result_tx),
                })
                .await
                .map_err(|e| format!("Failed to send screenshot to chat: {e}"))?;
            match tokio::time::timeout(Duration::from_secs(30), result_rx).await {
                Ok(Ok(Ok(()))) => Ok(()),
                Ok(Ok(Err(reason))) => Err(format!(
                    "Screenshot captured but could NOT be delivered to chat: {reason}. The \
                     image was not sent."
                )),
                Ok(Err(_)) => Err("Screenshot captured but delivery could not be confirmed \
                     (the delivery channel was dropped). The image may not have been sent."
                    .to_string()),
                Err(_) => Err("Screenshot captured but delivery could not be confirmed \
                     within the timeout. The image may not have been sent."
                    .to_string()),
            }
        })
    })
}

fn delivered_screenshot_semantics(local_path: &str) -> ToolCallSemantics {
    ToolCallSemantics::observation_and_mutation_with(ToolMutationEffects::EXTERNAL_DELIVERY)
        .with_target_hint(ToolTargetHintKind::Path, local_path)
}

fn browser_call_semantics(
    action: Option<&str>,
    url: &str,
    script: &str,
    output_filename: &str,
) -> ToolCallSemantics {
    match action {
        Some("navigate") => {
            ToolCallSemantics::observation().with_target_hint(ToolTargetHintKind::Url, url)
        }
        Some("get_text" | "inspect_page") => ToolCallSemantics::observation()
            .with_verification_mode(ToolVerificationMode::ResultContent),
        Some("scroll") => ToolCallSemantics::observation(),
        Some("wait") => ToolCallSemantics::observation()
            .with_verification_mode(ToolVerificationMode::ResultContent),
        Some("screenshot") => ToolCallSemantics::observation(),
        Some("render_pdf") => {
            ToolCallSemantics::mutation_with(ToolMutationEffects::LOCAL_WORKSPACE_WRITE)
                .with_target_hint(ToolTargetHintKind::Path, output_filename)
        }
        Some("list_tabs") => ToolCallSemantics::observation(),
        Some("get_console_logs" | "get_network_errors") => ToolCallSemantics::observation()
            .with_verification_mode(ToolVerificationMode::ResultContent),
        Some("new_tab" | "switch_tab") => ToolCallSemantics::observation(),
        // A browser click usually changes only local navigation/UI state, and
        // its arguments cannot say otherwise (a selector is opaque). What a
        // click did is reported after it runs, from its target's DOM facts
        // (`click_semantics`); a stale tab selector in a read-only
        // investigation must not trigger mutation reconciliation.
        Some("click") => ToolCallSemantics::observation(),
        Some("fill") => ToolCallSemantics::mutation_with(ToolMutationEffects::REMOTE_MUTATION),
        Some("execute_js") => {
            if browser_script_has_mutation_signal(script) {
                ToolCallSemantics::mutation_with(ToolMutationEffects::REMOTE_MUTATION)
            } else {
                ToolCallSemantics::observation()
                    .with_verification_mode(ToolVerificationMode::ResultContent)
            }
        }
        Some("close" | "set_mode" | "close_tab") => ToolCallSemantics::administrative(),
        _ => ToolCallSemantics::mutation_with(ToolMutationEffects::UNSPECIFIED),
    }
}

/// What a click did, from the DOM facts of the target it ran on. A click
/// that needed the owner changed remote state; submitting a form also
/// delivered its fields. Nothing is guessed from words: a deploy or a post
/// done by clicking is not told apart from any other remote change. An
/// ordinary click keeps its declared (observation) semantics.
fn click_semantics(facts: &policy::TargetFacts) -> Option<ToolCallSemantics> {
    if facts.scope("click") == policy::ActionScope::Ordinary {
        return None;
    }
    let submits = matches!(facts, policy::TargetFacts::Element(element) if element.submits_form);
    let effects = if submits {
        ToolMutationEffects::REMOTE_MUTATION.union(ToolMutationEffects::EXTERNAL_DELIVERY)
    } else {
        ToolMutationEffects::REMOTE_MUTATION
    };
    Some(ToolCallSemantics::mutation_with(effects))
}

fn browser_script_has_mutation_signal(script: &str) -> bool {
    let compact = script.to_ascii_lowercase().replace(char::is_whitespace, "");
    [
        ".click(",
        ".submit(",
        ".remove(",
        ".append(",
        ".appendchild(",
        ".insertbefore(",
        ".setattribute(",
        ".dispatchevent(",
        "fetch(",
        "xmlhttprequest",
        "localstorage.setitem(",
        "sessionstorage.setitem(",
        "document.cookie=",
        "window.location=",
        "location.href=",
        ".innerhtml=",
        ".textcontent=",
        ".value=",
    ]
    .iter()
    .any(|signal| compact.contains(signal))
}

#[cfg(test)]
mod prompt_tests {
    use super::{
        browser_call_semantics, browser_script_has_mutation_signal, format_browser_approval_prompt,
        navigated_line,
    };
    use crate::tool::policy::{self, BrowserRiskClass};
    use aidaemon_tools::semantics::ToolMutationEffects;

    fn sample_risk() -> policy::BrowserActionRisk {
        policy::BrowserActionRisk {
            class: BrowserRiskClass::Navigation,
            sensitive: false,
        }
    }

    #[test]
    fn read_only_dom_extraction_is_observation_semantics() {
        let script = "JSON.stringify([...document.querySelectorAll('button')].map((b,i)=>({i,text:b.innerText})))";
        let semantics = browser_call_semantics(Some("execute_js"), "", script, "");
        assert!(semantics.observes_state());
        assert!(!semantics.mutates_state());
        assert!(!browser_script_has_mutation_signal(script));
    }

    #[test]
    fn consequential_browser_actions_remain_mutations() {
        assert!(browser_script_has_mutation_signal(
            "document.querySelector('#publish').click()"
        ));
        // A click's selector declares nothing either way; what it did comes
        // from its target's facts once it ran.
        assert!(browser_call_semantics(Some("click"), "", "", "").observes_state());
        assert!(!browser_call_semantics(Some("click"), "", "", "").mutates_state());
    }

    /// Effects come from the target's facts, never from words in a selector.
    #[test]
    fn click_effects_come_from_the_targets_facts() {
        use super::click_semantics;
        use policy::{ElementFacts, TargetFacts};
        let link = TargetFacts::Element(ElementFacts {
            tag: "a".into(),
            link_scheme: Some("https".into()),
            ..ElementFacts::default()
        });
        assert!(click_semantics(&link).is_none());
        let submit = TargetFacts::Element(ElementFacts {
            tag: "button".into(),
            submits_form: true,
            form_method: Some("post".into()),
            ..ElementFacts::default()
        });
        let effects = click_semantics(&submit).unwrap().mutation_effects;
        assert!(effects.contains(ToolMutationEffects::EXTERNAL_DELIVERY));
        assert!(!effects.contains(ToolMutationEffects::REMOTE_DEPLOY));
        let button = TargetFacts::Element(ElementFacts {
            tag: "button".into(),
            ..ElementFacts::default()
        });
        let effects = click_semantics(&button).unwrap().mutation_effects;
        assert_eq!(effects, ToolMutationEffects::REMOTE_MUTATION);
        assert!(click_semantics(&TargetFacts::Unreadable).is_some());
    }

    #[test]
    fn only_render_pdf_names_a_guarded_read() {
        let render = r#"{"action":"render_pdf","source_path":"/synthetic/page.html"}"#;
        assert_eq!(
            super::browser_guarded_reads(render),
            ["/synthetic/page.html"]
        );
        let other = r#"{"action":"navigate","source_path":"/synthetic/page.html"}"#;
        assert!(super::browser_guarded_reads(other).is_empty());
    }

    #[test]
    fn render_pdf_records_a_local_workspace_write() {
        let semantics = browser_call_semantics(Some("render_pdf"), "", "", "investor-brief.pdf");
        assert!(semantics.mutates_state());
        assert!(
            semantics
                .mutation_effects
                .contains(ToolMutationEffects::LOCAL_WORKSPACE_WRITE)
        );
        assert_eq!(semantics.target_hints.len(), 1);
        assert_eq!(semantics.target_hints[0].value, "investor-brief.pdf");
    }

    #[test]
    fn navigation_names_the_reached_url_status_and_title() {
        assert_eq!(
            navigated_line(
                "http://shop.example/old",
                Some("https://shop.example/new"),
                Some(200),
                Some("Synthetic Shop")
            ),
            "Navigated to https://shop.example/new (HTTP 200, redirected from http://shop.example/old) \u{b7} title \"Synthetic Shop\""
        );
        assert_eq!(
            navigated_line(
                "https://shop.example/",
                Some("https://shop.example"),
                Some(404),
                None
            ),
            "Navigated to https://shop.example (HTTP 404)"
        );
        assert_eq!(
            navigated_line("https://shop.example/", None, None, None),
            "Navigated to https://shop.example/"
        );
    }

    #[test]
    fn navigate_prompt_is_plain_language() {
        let prompt = format_browser_approval_prompt(
            "navigate",
            "https://newtarget.com",
            None,
            None,
            None,
            &sample_risk(),
        );
        assert_eq!(prompt, "Open website: https://newtarget.com");
        assert!(!prompt.contains("[target:"));
        assert!(!prompt.contains("[risk:"));
    }

    /// The owner approves the script they can read: the card shows it (the
    /// first part of a long one), and a fence in it cannot close the block.
    #[test]
    fn execute_js_prompt_shows_the_script() {
        let prompt = format_browser_approval_prompt(
            "execute_js",
            "https://example.com",
            None,
            None,
            Some("document.title = 'x'"),
            &sample_risk(),
        );
        assert!(prompt.starts_with("Run JavaScript on https://example.com (20 bytes, id "));
        assert!(
            prompt.contains("```js\ndocument.title = 'x'\n```"),
            "{prompt}"
        );
        let long = "a".repeat(super::SCRIPT_PREVIEW_CHARS + 50);
        let prompt = format_browser_approval_prompt(
            "execute_js",
            "https://example.com",
            None,
            None,
            Some(&long),
            &sample_risk(),
        );
        assert!(prompt.contains('…') && !prompt.contains(&long));
        let fenced = format_browser_approval_prompt(
            "execute_js",
            "https://example.com",
            None,
            None,
            Some("x``` trailing"),
            &sample_risk(),
        );
        assert_eq!(fenced.matches("```").count(), 2, "{fenced}");
    }

    #[test]
    fn execute_js_prompt_distinguishes_same_sized_scripts() {
        let first = format_browser_approval_prompt(
            "execute_js",
            "https://example.com",
            None,
            None,
            Some("1 + 1"),
            &sample_risk(),
        );
        let second = format_browser_approval_prompt(
            "execute_js",
            "https://example.com",
            None,
            None,
            Some("2 + 2"),
            &sample_risk(),
        );
        assert_ne!(first, second);
        assert!(first.contains("5 bytes"));
        assert!(second.contains("5 bytes"));
    }
}
