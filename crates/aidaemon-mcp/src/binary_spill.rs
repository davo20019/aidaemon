//! Base64-to-disk spill for tool results.
//!
//! Remote MCP servers (Google Drive's `download_file_content`, for example)
//! sometimes return a file inline as Base64 in a `tools/call` result. Feeding
//! that to a model blows the context window and costs tokens for bytes the
//! model cannot use. [`spill_base64_fields`] decodes large Base64 payloads to a
//! private file on disk and replaces the blob with a compact JSON summary that
//! points at the saved path.

use std::io::Write;
use std::path::{Path, PathBuf};

use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE, URL_SAFE_NO_PAD};
use serde_json::{Map, Value, json};
use uuid::Uuid;

/// Default cap on a single decoded blob (25 MiB).
pub const DEFAULT_MAX_BYTES: usize = 25 * 1024 * 1024;
/// Default smallest Base64 string worth spilling (4 KiB).
pub const DEFAULT_MIN_BASE64_CHARS: usize = 4 * 1024;

/// Knobs for [`spill_base64_fields`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BinarySpillConfig {
    /// Directory the decoded files are written to (created if missing).
    pub spill_dir: PathBuf,
    /// Largest decoded blob to write; larger payloads are an error.
    pub max_bytes: usize,
    /// Ignore Base64 strings shorter than this many characters.
    pub min_base64_chars: usize,
    /// Only spill results of these tool names. Empty means every tool.
    pub target_tools: Vec<String>,
}

impl BinarySpillConfig {
    /// A config writing to `spill_dir` with the conservative defaults.
    pub fn new(spill_dir: impl Into<PathBuf>) -> Self {
        Self {
            spill_dir: spill_dir.into(),
            max_bytes: DEFAULT_MAX_BYTES,
            min_base64_chars: DEFAULT_MIN_BASE64_CHARS,
            target_tools: Vec::new(),
        }
    }

    /// Override the decoded-size cap.
    pub fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Override the smallest Base64 string that is considered for spilling.
    pub fn with_min_base64_chars(mut self, min_base64_chars: usize) -> Self {
        self.min_base64_chars = min_base64_chars;
        self
    }

    /// Restrict spilling to the named tools.
    pub fn with_target_tools<I, S>(mut self, tools: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.target_tools = tools.into_iter().map(Into::into).collect();
        self
    }

    /// True when `tool_name` is in scope for this config.
    pub fn targets(&self, tool_name: &str) -> bool {
        self.target_tools.is_empty() || self.target_tools.iter().any(|tool| tool == tool_name)
    }
}

impl Default for BinarySpillConfig {
    fn default() -> Self {
        Self::new(std::env::temp_dir().join("aidaemon-mcp-spill"))
    }
}

/// One blob that was moved to disk.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SpillRecord {
    pub saved_path: PathBuf,
    pub bytes: usize,
    pub mime_type: String,
}

impl SpillRecord {
    pub fn summary(&self) -> Value {
        json!({
            "saved_path": self.saved_path.to_string_lossy(),
            "bytes": self.bytes,
            "mime_type": self.mime_type,
            "spilled_from_base64": true,
        })
    }
}

/// What went wrong while spilling.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum BinarySpillError {
    #[error("base64 payload of {bytes} bytes exceeds the {max_bytes} byte spill limit")]
    TooLarge { bytes: usize, max_bytes: usize },
    #[error("could not write the spilled file: {0}")]
    Io(String),
}

/// Decode large Base64 payloads in `result` to files under the configured
/// directory, replacing each blob with a summary object.
///
/// Returns the files written. When `tool_name` is not a target, nothing is
/// touched and the result is empty.
pub fn spill_base64_fields(
    config: &BinarySpillConfig,
    tool_name: &str,
    result: &mut Value,
) -> Result<Vec<SpillRecord>, BinarySpillError> {
    if !config.targets(tool_name) {
        return Ok(Vec::new());
    }
    let mut records = Vec::new();
    walk(result, None, config, &mut records)?;
    Ok(records)
}

fn walk(
    value: &mut Value,
    mime_hint: Option<String>,
    config: &BinarySpillConfig,
    records: &mut Vec<SpillRecord>,
) -> Result<(), BinarySpillError> {
    match value {
        Value::Array(items) => {
            for item in items {
                walk(item, mime_hint.clone(), config, records)?;
            }
        }
        Value::Object(map) => {
            let mime = object_mime(map).or(mime_hint);
            let keys: Vec<String> = map.keys().cloned().collect();
            for key in keys {
                let candidate = map
                    .get(&key)
                    .and_then(Value::as_str)
                    .filter(|_| is_candidate_key(&key))
                    .and_then(|text| classify(text, config.min_base64_chars));
                match candidate {
                    Some(Candidate::DataUri {
                        mime: uri_mime,
                        data,
                    }) => {
                        let mime = if uri_mime.is_empty() {
                            mime.clone().unwrap_or_else(default_mime)
                        } else {
                            uri_mime
                        };
                        if let Some(record) = spill_one(config, &data, &mime)? {
                            let summary = record.summary();
                            replace(map, &key, summary);
                            records.push(record);
                        }
                    }
                    Some(Candidate::Bare(data)) => {
                        let mime = mime.clone().unwrap_or_else(default_mime);
                        if let Some(record) = spill_one(config, &data, &mime)? {
                            let summary = record.summary();
                            replace(map, &key, summary);
                            records.push(record);
                        }
                    }
                    None => {
                        if let Some(child) = map.get_mut(&key) {
                            walk(child, mime.clone(), config, records)?;
                        }
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn replace(map: &mut Map<String, Value>, key: &str, summary: Value) {
    // A text block keeps its string shape (its JSON summary as text); every
    // other field becomes the structured summary object itself.
    let value = if key == "text" {
        Value::String(
            serde_json::to_string(&summary)
                .unwrap_or_else(|_| "{\"spilled_from_base64\":true}".into()),
        )
    } else {
        summary
    };
    map.insert(key.to_string(), value);
}

fn is_candidate_key(key: &str) -> bool {
    matches!(
        key,
        "blob" | "data" | "content" | "fileContent" | "file_content" | "text" | "base64"
    )
}

fn object_mime(map: &Map<String, Value>) -> Option<String> {
    ["mimeType", "mime_type", "contentType", "content_type"]
        .iter()
        .find_map(|key| map.get(*key).and_then(Value::as_str))
        .map(str::to_string)
}

fn default_mime() -> String {
    "application/octet-stream".to_string()
}

enum Candidate {
    DataUri { mime: String, data: String },
    Bare(String),
}

fn classify(text: &str, min_chars: usize) -> Option<Candidate> {
    if let Some(rest) = text.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',')?;
        if meta.ends_with(";base64") {
            if data.len() < min_chars {
                return None;
            }
            let mime = meta.trim_end_matches(";base64").to_string();
            return Some(Candidate::DataUri {
                mime,
                data: data.to_string(),
            });
        }
        return None;
    }
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.len() < min_chars {
        return None;
    }
    if !compact.len().is_multiple_of(4) {
        return None;
    }
    if !compact
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_'))
    {
        return None;
    }
    // A long all-Base64-alphabet run under a data-bearing key is far more
    // likely a blob than prose (which carries spaces and punctuation); the
    // `min_chars` floor keeps short strings out.
    Some(Candidate::Bare(compact))
}

fn spill_one(
    config: &BinarySpillConfig,
    encoded: &str,
    mime: &str,
) -> Result<Option<SpillRecord>, BinarySpillError> {
    let decoded = match STANDARD.decode(encoded) {
        Ok(bytes) => bytes,
        Err(_) => match URL_SAFE.decode(encoded) {
            Ok(bytes) => bytes,
            Err(_) => match URL_SAFE_NO_PAD.decode(encoded) {
                Ok(bytes) => bytes,
                Err(_) => return Ok(None),
            },
        },
    };
    if decoded.len() > config.max_bytes {
        return Err(BinarySpillError::TooLarge {
            bytes: decoded.len(),
            max_bytes: config.max_bytes,
        });
    }
    create_private_dir(&config.spill_dir)?;
    let path = unique_path(&config.spill_dir, mime);
    write_private(&path, &decoded)?;
    Ok(Some(SpillRecord {
        saved_path: path,
        bytes: decoded.len(),
        mime_type: mime.to_string(),
    }))
}

fn create_private_dir(dir: &Path) -> Result<(), BinarySpillError> {
    if dir.exists() {
        return Ok(());
    }
    std::fs::create_dir_all(dir).map_err(|e| BinarySpillError::Io(e.to_string()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| BinarySpillError::Io(e.to_string()))?;
    }
    Ok(())
}

fn write_private(path: &Path, bytes: &[u8]) -> Result<(), BinarySpillError> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(path)
        .map_err(|e| BinarySpillError::Io(e.to_string()))?;
    file.write_all(bytes)
        .map_err(|e| BinarySpillError::Io(e.to_string()))?;
    file.flush()
        .map_err(|e| BinarySpillError::Io(e.to_string()))?;
    Ok(())
}

fn unique_path(dir: &Path, mime: &str) -> PathBuf {
    dir.join(format!("{}.{}", Uuid::new_v4(), extension_for(mime)))
}

fn extension_for(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        "application/pdf" => "pdf",
        "text/plain" => "txt",
        "text/markdown" => "md",
        "text/csv" => "csv",
        "application/json" => "json",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => "docx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => "xlsx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation" => "pptx",
        "application/zip" => "zip",
        _ => "bin",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoded(bytes: &[u8]) -> String {
        STANDARD.encode(bytes)
    }

    fn config(dir: &Path) -> BinarySpillConfig {
        BinarySpillConfig::new(dir)
            .with_max_bytes(1024 * 1024)
            .with_min_base64_chars(16)
    }

    #[test]
    fn spills_a_text_data_uri_and_replaces_it() {
        let dir = tempfile::tempdir().unwrap();
        let payload = b"synthetic file contents for google drive";
        let uri = format!("data:text/plain;base64,{}", encoded(payload));
        let mut result = json!({
            "content": [{ "type": "text", "text": uri }]
        });
        let records =
            spill_base64_fields(&config(dir.path()), "download_file_content", &mut result)
                .expect("spills");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].bytes, payload.len());
        assert_eq!(records[0].mime_type, "text/plain");
        let saved = std::fs::read(&records[0].saved_path).unwrap();
        assert_eq!(saved, payload);
        // The text block now carries the JSON summary as text.
        let text = result["content"][0]["text"].as_str().expect("string");
        let summary: Value = serde_json::from_str(text).expect("summary json");
        assert_eq!(summary["spilled_from_base64"], true);
        assert_eq!(summary["bytes"], payload.len());
    }

    #[test]
    fn spills_a_blob_resource_block() {
        let dir = tempfile::tempdir().unwrap();
        let payload = b"\x89PNG\r\n\x1a\n synthetic png bytes";
        let mut result = json!({
            "content": [{
                "type": "resource",
                "resource": {
                    "uri": "file:///synthetic.png",
                    "mimeType": "image/png",
                    "blob": encoded(payload)
                }
            }]
        });
        let records =
            spill_base64_fields(&config(dir.path()), "download_file_content", &mut result)
                .expect("spills");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].mime_type, "image/png");
        assert_eq!(std::fs::read(&records[0].saved_path).unwrap(), payload);
        let summary = &result["content"][0]["resource"]["blob"];
        assert_eq!(summary["spilled_from_base64"], true);
        assert_eq!(summary["mime_type"], "image/png");
    }

    #[test]
    fn spills_structured_json_fields() {
        let dir = tempfile::tempdir().unwrap();
        let payload = b"structured spreadsheet bytes";
        let mut result = json!({
            "structuredContent": {
                "fileContent": encoded(payload),
                "mimeType": "text/csv"
            }
        });
        let records = spill_base64_fields(&config(dir.path()), "get_file_metadata", &mut result)
            .expect("spills");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].mime_type, "text/csv");
        assert_eq!(std::fs::read(&records[0].saved_path).unwrap(), payload);
        assert_eq!(
            result["structuredContent"]["fileContent"]["spilled_from_base64"],
            true
        );
    }

    #[test]
    fn ignores_small_payloads() {
        let dir = tempfile::tempdir().unwrap();
        let mut result = json!({ "content": [{ "type": "text", "text": encoded(b"tiny") }] });
        let records = spill_base64_fields(&config(dir.path()), "t", &mut result).expect("ok");
        assert!(records.is_empty());
    }

    #[test]
    fn enforces_the_size_limit() {
        let dir = tempfile::tempdir().unwrap();
        let payload = vec![b'a'; 2048];
        let mut result = json!({
            "content": [{
                "type": "resource",
                "resource": { "mimeType": "application/octet-stream", "blob": encoded(&payload) }
            }]
        });
        let cfg = BinarySpillConfig::new(dir.path())
            .with_max_bytes(1024)
            .with_min_base64_chars(16);
        let err = spill_base64_fields(&cfg, "t", &mut result).unwrap_err();
        assert!(matches!(err, BinarySpillError::TooLarge { .. }));
    }

    #[test]
    fn respects_target_tools() {
        let dir = tempfile::tempdir().unwrap();
        let payload = b"some payload that is long enough to spill";
        let mut result = json!({ "content": [{ "type": "text", "text": encoded(payload) }] });
        let cfg = config(dir.path()).with_target_tools(["download_file_content"]);
        let records = spill_base64_fields(&cfg, "other_tool", &mut result).expect("ok");
        assert!(records.is_empty());
    }

    #[test]
    fn writes_files_with_restrictive_permissions() {
        let dir = tempfile::tempdir().unwrap();
        let payload = b"permission check payload bytes";
        let mut result = json!({ "content": [{ "type": "text", "text": encoded(payload) }] });
        let records = spill_base64_fields(&config(dir.path()), "t", &mut result).expect("spills");
        assert_eq!(records.len(), 1);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&records[0].saved_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
    }
}
