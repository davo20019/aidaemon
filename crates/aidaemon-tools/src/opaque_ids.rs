//! Opaque identifiers in machine formats (URL parts, JSON argument values):
//! the one rule for telling "which item" from "what to do".
//!
//! A call that differs from another only in the identifiers it names (which
//! message, which thread, which issue) does the same kind of thing to
//! another item. Approvals of a request shape (`http_request`) and the
//! untrusted-call verifier's verdicts both key on that: nothing that judges
//! the call sees what an identifier refers to, so its answer for one is its
//! answer for every one.

use serde_json::Value;

/// What an identifier is replaced with in a call's shape.
pub const ID_PLACEHOLDER: &str = "{id}";

/// Whether one URL path segment or query value names a single resource
/// rather than a kind of action (machine format: a URL part, never prose):
/// all digits, or at least 4 characters of letters, digits, `-` and `_`
/// with at least one digit (a message id, a UUID, an issue key such as
/// `ENG-123`), but not an API version (`v1`, `v1beta2`) or a name with a
/// version digit (`oauth2`). Action and collection names (`trash`, `send`,
/// `messages`) carry no digit.
pub fn is_identifier(part: &str) -> bool {
    if part.is_empty() {
        return false;
    }
    if part.bytes().all(|byte| byte.is_ascii_digit()) {
        return true;
    }
    let opaque = part.len() >= 4
        && part
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        && part.bytes().any(|byte| byte.is_ascii_digit());
    let version = part.len() <= 12
        && part
            .strip_prefix('v')
            .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
        && part.bytes().all(|byte| byte.is_ascii_alphanumeric());
    // A name with a version digit (`oauth2`, `ipv6`) is a word too.
    let versioned_name = part.len() >= 2
        && part[..part.len() - 1]
            .bytes()
            .all(|byte| byte.is_ascii_lowercase())
        && part.ends_with(|c: char| c.is_ascii_digit());
    opaque && !version && !versioned_name
}

/// Whether a JSON string argument is an opaque identifier: at least 8
/// characters of letters, digits, `-` and `_`, with both a letter and a
/// digit (a Gmail thread id, a UUID, a Slack channel id). Stricter than
/// [`is_identifier`]: an argument of digits alone may be an amount or a
/// count, and a short code may be a word, so neither is treated as one.
pub fn is_opaque_value(text: &str) -> bool {
    text.len() >= 8
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        && text.bytes().any(|byte| byte.is_ascii_digit())
        && text.bytes().any(|byte| byte.is_ascii_alphabetic())
}

/// `arguments` with every opaque identifier string ([`is_opaque_value`])
/// replaced by [`ID_PLACEHOLDER`]; keys, numbers, flags, addresses, paths
/// and text stay as they are.
pub fn shape_of_arguments(arguments: &Value) -> Value {
    match arguments {
        Value::String(text) if is_opaque_value(text) => Value::from(ID_PLACEHOLDER),
        Value::Array(items) => Value::Array(items.iter().map(shape_of_arguments).collect()),
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(key, value)| (key.clone(), shape_of_arguments(value)))
                .collect(),
        ),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Opaque ids and numbers are identifiers; action names, words and API
    /// versions are not.
    #[test]
    fn identifiers_are_opaque_ids_and_numbers() {
        for id in [
            "1a24bcd2d95596c8",
            "123",
            "0f8fad5b-d9cb-469f-a165-70867728950e",
            "msg_01AbCdEf9",
            "ENG-123",
            "C0123ABCD",
        ] {
            assert!(is_identifier(id), "{id}");
        }
        for part in [
            "",
            "gmail",
            "v1",
            "v1beta2",
            "v1alpha1",
            "users",
            "me",
            "messages",
            "trash",
            "batchModify",
            "oauth2",
            "ipv6",
        ] {
            assert!(!is_identifier(part), "{part}");
        }
    }

    #[test]
    fn only_ids_are_masked_in_arguments() {
        let call = json!({
            "threadId": "1a24434ec2e8b09f",
            "labels": ["Label_42abc", "INBOX"],
            "to": "jordan.lee@acme.test",
            "amount": "500",
            "limit": 50,
            "path": "/tmp/report2026.txt",
            "subject": "Weekly report 2",
        });
        assert_eq!(
            shape_of_arguments(&call),
            json!({
                "threadId": "{id}",
                "labels": ["{id}", "INBOX"],
                "to": "jordan.lee@acme.test",
                "amount": "500",
                "limit": 50,
                "path": "/tmp/report2026.txt",
                "subject": "Weekly report 2",
            })
        );
        let other = json!({ "threadId": "1a23f5dfd015e38c" });
        assert_eq!(
            shape_of_arguments(&json!({ "threadId": "1a24434ec2e8b09f" })),
            shape_of_arguments(&other)
        );
    }
}
