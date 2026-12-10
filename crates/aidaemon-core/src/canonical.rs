//! One canonical text form for a JSON value, so two values that differ only
//! in object key order are the same call, whatever serde_json's
//! `preserve_order` feature says (a downstream crate can turn it on).

use serde_json::Value;

/// `value` as compact JSON with every object's keys sorted, recursively.
/// The kernel's stuck detector keys calls by it, and hosts key their own
/// progress by it, so both agree on what a distinct call is.
pub fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String((*key).clone()).to_string());
                out.push(':');
                write_canonical(&map[*key], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn key_order_does_not_matter_at_any_depth() {
        let a = json!({"outer": {"b": 1, "a": 2}, "list": [{"y": 1, "x": 2}]});
        let b = json!({"list": [{"x": 2, "y": 1}], "outer": {"a": 2, "b": 1}});
        assert_eq!(canonical_json(&a), canonical_json(&b));
        assert_eq!(
            canonical_json(&a),
            r#"{"list":[{"x":2,"y":1}],"outer":{"a":2,"b":1}}"#
        );
    }

    /// Without `preserve_order` (this workspace) it is `Value::to_string`,
    /// so call fingerprints saved before it existed still match.
    #[test]
    fn matches_the_sorted_compact_form() {
        let value = json!({"path": "/tmp/a b", "n": 1.5, "flags": [true, null], "q": "\"x\""});
        assert_eq!(canonical_json(&value), value.to_string());
    }
}
