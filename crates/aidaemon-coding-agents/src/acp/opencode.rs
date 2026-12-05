//! OpenCode's sign-ins: one per model provider it is logged in to, each an
//! API key or a subscription plan's OAuth sign-in, kept in its `auth.json`.
//!
//! A plan's terms may not allow another AI agent to hand it work (a Claude
//! plan's do not), so when work is handed to OpenCode its launch turns off
//! every provider it is signed in to with OAuth (`disabled_providers`, in
//! the config it reads from `OPENCODE_CONFIG_CONTENT`): it then works only
//! on its API-key providers. The owner's own prompts use them all.
//!
//! OpenCode lets itself edit files and run commands unasked by default, so
//! every launch sets its permissions to ask (`permission`): each action
//! then comes to AIDaemon's host, which judges it in the checked mode and
//! answers yes in full access.

/// The variable OpenCode reads extra config from, merged over its own.
const CONFIG_VARIABLE: &str = "OPENCODE_CONFIG_CONTENT";

/// What its own sign-in adds to a launch whose work another agent handed
/// it: its OAuth providers turned off, and its actions asked.
pub(super) fn delegated() -> Result<crate::SignedIn, String> {
    let auth = match std::fs::read_to_string(auth_path()?) {
        Ok(text) => Some(text),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(format!("its sign-ins could not be read: {error}")),
    };
    let existing = std::env::var(CONFIG_VARIABLE).ok();
    let config = without_plans(auth.as_deref(), existing.as_deref())?;
    let config = asking(config.as_deref().or(existing.as_deref()));
    Ok(signed(config))
}

/// What the owner's own launch of it adds: its actions asked.
pub(super) fn own() -> Result<crate::SignedIn, String> {
    let existing = std::env::var(CONFIG_VARIABLE).ok();
    Ok(signed(asking(existing.as_deref())))
}

fn signed(config: String) -> crate::SignedIn {
    crate::SignedIn {
        env: vec![(CONFIG_VARIABLE.to_string(), config)],
        ..crate::SignedIn::default()
    }
}

/// The permissions OpenCode asks about (its config's `permission`).
const ASKED: [&str; 3] = ["edit", "bash", "webfetch"];

/// The ACP tool kinds of [`ASKED`]'s tools (`edit`, `execute`, `fetch`):
/// each such call asks before it acts (or is denied by the owner's own
/// config), so a precondition it raises first (`external_directory`) is
/// judged when the call itself asks.
pub(super) const ASKED_KINDS: [&str; 3] = ["edit", "execute", "fetch"];

/// `existing` (a config, if any) with each of [`ASKED`] set to ask, unless
/// it already denies it.
fn asking(existing: Option<&str>) -> String {
    let mut config = existing
        .and_then(|text| serde_json::from_str::<serde_json::Value>(text).ok())
        .filter(serde_json::Value::is_object)
        .unwrap_or_else(|| serde_json::json!({}));
    let permission = &mut config["permission"];
    if !permission.is_object() {
        *permission = serde_json::json!({});
    }
    for key in ASKED {
        // Machine format: its config's permission values ("allow" | "ask" | "deny").
        if permission[key].as_str() != Some("deny") {
            permission[key] = serde_json::json!("ask");
        }
    }
    config.to_string()
}

/// Where OpenCode keeps its sign-ins: `$XDG_DATA_HOME/opencode/auth.json`,
/// else `~/.local/share/opencode/auth.json` (on every OS).
fn auth_path() -> Result<std::path::PathBuf, String> {
    let data = std::env::var_os("XDG_DATA_HOME")
        .filter(|dir| !dir.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| dirs::home_dir().map(|home| home.join(".local").join("share")))
        .ok_or("there is no home folder to find its sign-ins in")?;
    Ok(data.join("opencode").join("auth.json"))
}

/// The config that turns off each provider `auth` (its `auth.json`) signs
/// in to with OAuth, merged into `existing` (the config variable already
/// set, if any). `None`: there is none to turn off, so nothing changes.
fn without_plans(auth: Option<&str>, existing: Option<&str>) -> Result<Option<String>, String> {
    let Some(auth) = auth else {
        return Ok(None);
    };
    // Machine format: its auth file, `{ "<provider>": { "type": "oauth" | "api" | ... } }`.
    let auth: serde_json::Value = serde_json::from_str(auth)
        .map_err(|error| format!("its sign-ins are unreadable: {error}"))?;
    let mut plans: Vec<&str> = auth
        .as_object()
        .ok_or("its sign-ins are unreadable: not an object")?
        .iter()
        .filter(|(_, entry)| entry.get("type").and_then(serde_json::Value::as_str) == Some("oauth"))
        .map(|(provider, _)| provider.as_str())
        .collect();
    if plans.is_empty() {
        return Ok(None);
    }
    plans.sort_unstable();
    let mut config = existing
        .and_then(|text| serde_json::from_str::<serde_json::Value>(text).ok())
        .filter(serde_json::Value::is_object)
        .unwrap_or_else(|| serde_json::json!({}));
    let disabled = &mut config["disabled_providers"];
    if !disabled.is_array() {
        *disabled = serde_json::json!([]);
    }
    if let Some(list) = disabled.as_array_mut() {
        for provider in plans {
            if !list.iter().any(|known| known.as_str() == Some(provider)) {
                list.push(serde_json::json!(provider));
            }
        }
    }
    Ok(Some(config.to_string()))
}

/// Extract the `error.error` value from an OpenCode primary `stream error`
/// logfmt line on stderr (`--print-logs --log-level ERROR`) for
/// `expected_session_id`.
///
/// OpenCode's ACP server can log a fatal LLM stream error and leave
/// `session/prompt` unanswered indefinitely. Reading its structured logfmt
/// fields lets the host surface the provider's own error rather than waiting
/// for the idle limit.
pub(super) fn parse_stream_error(line: &str, expected_session_id: &str) -> Option<String> {
    if expected_session_id.is_empty() {
        return None;
    }
    let mut level: Option<String> = None;
    let mut message: Option<String> = None;
    let mut session_id: Option<String> = None;
    let mut small: Option<String> = None;
    let mut error_text: Option<String> = None;

    // Machine format: OpenCode's logfmt stderr lines (`key=value` or
    // `key="quoted value"`).
    for (key, value) in parse_logfmt(line) {
        match key {
            "level" => level = Some(value),
            "message" => message = Some(value),
            "session.id" => session_id = Some(value),
            "small" => small = Some(value),
            "error.error" => error_text = Some(value),
            _ => {}
        }
    }

    if level.as_deref() != Some("ERROR")
        || message.as_deref() != Some("stream error")
        || session_id.as_deref() != Some(expected_session_id)
        || small.as_deref() != Some("false")
    {
        return None;
    }

    error_text
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
}

/// Parse one logfmt line into `(key, unescaped_value)` pairs.
fn parse_logfmt(line: &str) -> Vec<(&str, String)> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut pairs = Vec::new();

    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let key_start = i;
        while i < len && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] != b'=' {
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            continue;
        }
        let key = &line[key_start..i];
        i += 1; // skip '='
        if i >= len {
            pairs.push((key, String::new()));
            break;
        }
        let value = if bytes[i] == b'"' {
            i += 1; // skip opening quote
            let mut out = String::new();
            while i < len {
                let b = bytes[i];
                if b == b'\\' && i + 1 < len {
                    i += 1;
                    match bytes[i] {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => {
                            let ch = line[i..].chars().next().unwrap();
                            out.push('\\');
                            out.push(ch);
                            i += ch.len_utf8();
                            continue;
                        }
                    }
                    i += 1;
                } else if b == b'"' {
                    i += 1; // skip closing quote
                    break;
                } else {
                    let ch = line[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
            out
        } else {
            let val_start = i;
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            line[val_start..i].to_string()
        };
        if !key.is_empty() {
            pairs.push((key, value));
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disabled(config: &str) -> Vec<String> {
        serde_json::from_str::<serde_json::Value>(config).unwrap()["disabled_providers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn plan_sign_ins_are_turned_off_and_api_keys_kept() {
        let auth = r#"{"anthropic":{"type":"oauth","refresh":"r","access":"a","expires":1},
                       "openrouter":{"type":"api","key":"synthetic-key"},
                       "github-copilot":{"type":"oauth"}}"#;
        let config = without_plans(Some(auth), None).unwrap().unwrap();
        assert_eq!(disabled(&config), ["anthropic", "github-copilot"]);
        // Never carries a credential.
        assert!(!config.contains("synthetic-key"));
    }

    #[test]
    fn nothing_changes_without_a_plan_sign_in() {
        assert_eq!(without_plans(None, None).unwrap(), None);
        assert_eq!(
            without_plans(Some(r#"{"openrouter":{"type":"api","key":"k"}}"#), None).unwrap(),
            None
        );
        assert!(without_plans(Some("not json"), None).is_err());
    }

    #[test]
    fn every_launch_asks_and_keeps_a_deny() {
        let value: serde_json::Value = serde_json::from_str(&asking(None)).unwrap();
        for key in ASKED {
            assert_eq!(value["permission"][key], "ask");
        }
        let value: serde_json::Value = serde_json::from_str(&asking(Some(
            r#"{"model":"openrouter/synthetic","permission":{"bash":"deny","edit":"allow"}}"#,
        )))
        .unwrap();
        assert_eq!(value["permission"]["bash"], "deny");
        assert_eq!(value["permission"]["edit"], "ask");
        assert_eq!(value["model"], "openrouter/synthetic");
        // A plain "allow" for everything becomes asking.
        let value: serde_json::Value =
            serde_json::from_str(&asking(Some(r#"{"permission":"allow"}"#))).unwrap();
        assert_eq!(value["permission"]["webfetch"], "ask");
        // Plans turned off and actions asked, together.
        let config = without_plans(Some(r#"{"anthropic":{"type":"oauth"}}"#), None).unwrap();
        let value: serde_json::Value = serde_json::from_str(&asking(config.as_deref())).unwrap();
        assert_eq!(value["disabled_providers"][0], "anthropic");
        assert_eq!(value["permission"]["bash"], "ask");
    }

    #[test]
    fn config_already_set_is_kept() {
        let config = without_plans(
            Some(r#"{"anthropic":{"type":"oauth"}}"#),
            Some(r#"{"model":"openrouter/synthetic","disabled_providers":["groq","anthropic"]}"#),
        )
        .unwrap()
        .unwrap();
        assert_eq!(disabled(&config), ["groq", "anthropic"]);
        let value: serde_json::Value = serde_json::from_str(&config).unwrap();
        assert_eq!(value["model"], "openrouter/synthetic");
    }

    #[test]
    fn primary_stream_error_is_extracted_from_opencode_logfmt() {
        let primary = concat!(
            r#"timestamp=2026-12-04T23:12:25.406Z level=ERROR run=abc12345 "#,
            r#"message="stream error" providerID=opencode modelID=synthetic-free "#,
            r#"session.id=ses_synthetic123 small=false agent=build mode=primary "#,
            r#"error.error="AI_APICallError: Free usage limit reached. Subscribe to continue.""#
        );
        assert_eq!(
            parse_stream_error(primary, "ses_synthetic123").as_deref(),
            Some("AI_APICallError: Free usage limit reached. Subscribe to continue.")
        );
        // Background title-generator error (`small=true`) is ignored.
        let title = concat!(
            r#"timestamp=2026-12-04T23:12:31.059Z level=ERROR run=abc12345 "#,
            r#"message="stream error" providerID=opencode modelID=synthetic-free "#,
            r#"session.id=ses_synthetic123 small=true agent=title mode=primary "#,
            r#"error.error="AI_RetryError: Failed after 3 attempts.""#
        );
        assert_eq!(parse_stream_error(title, "ses_synthetic123"), None);
        // Different session or non-ERROR level is ignored.
        assert_eq!(parse_stream_error(primary, "ses_other"), None);
        let warn = primary.replace("level=ERROR", "level=WARN");
        assert_eq!(parse_stream_error(&warn, "ses_synthetic123"), None);
        let other_msg = primary.replace(r#"message="stream error""#, r#"message="cleanup failed""#);
        assert_eq!(parse_stream_error(&other_msg, "ses_synthetic123"), None);
        // Escaped quotes inside `error.error` are unescaped.
        let escaped = r#"level=ERROR message="stream error" session.id=ses_1 small=false error.error="Provider said \"quota exceeded\"""#;
        assert_eq!(
            parse_stream_error(escaped, "ses_1").as_deref(),
            Some(r#"Provider said "quota exceeded""#)
        );
        // Unknown escape before a multi-byte UTF-8 char and unterminated quotes never panic.
        let non_ascii_escape = r#"level=ERROR message="stream error" session.id=ses_1 small=false error.error="path \é broken"#;
        assert_eq!(
            parse_stream_error(non_ascii_escape, "ses_1").as_deref(),
            Some(r#"path \é broken"#)
        );
    }
}
