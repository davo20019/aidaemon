use std::path::{Path, PathBuf};

pub struct ReadyMedia {
    pub canonical_path: PathBuf,
    pub filename: String,
    pub size_bytes: u64,
    pub recovered_into_inbox: bool,
}

/// Error variants carry the originally-requested path (or recovery context)
/// so callers can construct user-facing messages that include the relevant detail.
#[derive(Debug)]
pub enum DeliveryError {
    FileNotFound(String),
    NotRegularFile(String),
    Blocked(String),
    OutsideAllowedDirs(String),
    /// Recovery copy into the inbox failed. Carries the canonical source path
    /// (so the caller can render a correct `cp` example) and the error message.
    RecoveryFailed {
        path: PathBuf,
        error: String,
    },
}

/// Validate + recover a path for delivery. No transport — callers send `ReadyMedia` through their own sink.
pub fn prepare_delivery(
    requested_path: &str,
    _cwd: &Path,
    inbox_dir: &Path,
    outbox_dirs: &[PathBuf],
) -> Result<ReadyMedia, DeliveryError> {
    // 1. Expand ~ in the path
    let expanded = shellexpand::tilde(requested_path).to_string();
    let path = PathBuf::from(&expanded);

    // 2. Resource selection is exact. Never substitute a different file just
    // because it has the same basename in an allowed directory.
    if !path.exists() {
        return Err(DeliveryError::FileNotFound(requested_path.to_string()));
    }

    // 3. Must be a regular file
    let metadata = std::fs::metadata(&path)
        .map_err(|_| DeliveryError::FileNotFound(requested_path.to_string()))?;
    if !metadata.is_file() {
        return Err(DeliveryError::NotRegularFile(requested_path.to_string()));
    }

    // 4. Canonicalize to resolve symlinks and prevent traversal
    let mut canonical = dunce::canonicalize(&path)
        .map_err(|_| DeliveryError::FileNotFound(requested_path.to_string()))?;

    // 5. Block sensitive files BEFORE any recovery
    if is_path_blocked(&canonical) {
        return Err(DeliveryError::Blocked(requested_path.to_string()));
    }

    // 6. If outside allowed dirs, try auto-recovery from temp roots only
    let mut recovered_into_inbox = false;
    if !is_path_allowed(&canonical, inbox_dir, outbox_dirs) {
        if !is_recoverable_source(&canonical) {
            return Err(DeliveryError::OutsideAllowedDirs(
                requested_path.to_string(),
            ));
        }
        match recover_into_inbox(&canonical, inbox_dir) {
            Ok(copied) => {
                canonical = copied;
                recovered_into_inbox = true;
            }
            Err(e) => {
                return Err(DeliveryError::RecoveryFailed {
                    path: canonical,
                    error: e.to_string(),
                });
            }
        }
    }

    // 7. Compute filename and size
    let filename = canonical
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "file".to_string());

    // Re-read size from the canonical (possibly recovered) path
    let size_bytes = std::fs::metadata(&canonical).map(|m| m.len()).unwrap_or(0);

    Ok(ReadyMedia {
        canonical_path: canonical,
        filename,
        size_bytes,
        recovered_into_inbox,
    })
}

// ── Blocked path patterns ──────────────────────────────────────────────────

pub const BLOCKED_PATTERNS: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".env",
    "credentials",
    ".key",
    ".pem",
    ".aws/credentials",
    ".netrc",
    ".docker/config.json",
    "config.toml",
];

pub fn is_path_blocked(path: &Path) -> bool {
    let path_str = path.to_string_lossy();
    for pattern in BLOCKED_PATTERNS {
        if pattern.starts_with('.') || pattern.starts_with('/') {
            // Component-based check: .ssh, .gnupg, .env, .aws/credentials, etc.
            if path_str.contains(&format!("/{}", pattern))
                || path_str.contains(&format!("/{}/", pattern))
            {
                return true;
            }
        } else if pattern.starts_with("*.") {
            // Extension-based check (not used currently but future-proof)
            let ext = &pattern[1..]; // ".key", ".pem"
            if path_str.ends_with(ext) {
                return true;
            }
        } else {
            // Exact filename check
            if let Some(name) = path.file_name()
                && name.to_string_lossy() == *pattern
            {
                return true;
            }
            // Also check as path component
            if path_str.contains(&format!("/{}", pattern))
                || path_str.contains(&format!("/{}/", pattern))
            {
                return true;
            }
        }
    }
    // Also block files ending with .key or .pem
    if let Some(ext) = path.extension() {
        let ext = ext.to_string_lossy();
        if ext == "key" || ext == "pem" {
            return true;
        }
    }
    false
}

// ── Allowed-dir check ──────────────────────────────────────────────────────

pub fn is_path_allowed(canonical: &Path, inbox_dir: &Path, outbox_dirs: &[PathBuf]) -> bool {
    // `canonical` is canonical, so compare with each folder's canonical form
    // too (on macOS a temp inbox under /var is /private/var).
    let within = |dir: &Path| {
        canonical.starts_with(dir)
            || dunce::canonicalize(dir).is_ok_and(|d| canonical.starts_with(d))
    };
    // Allow files in inbox dir (agent returning processed files)
    if within(inbox_dir) {
        return true;
    }
    // Check against allowed outbox dirs
    outbox_dirs.iter().any(|d| within(d))
}

// ── Recoverable-source check ───────────────────────────────────────────────

/// Whether a canonical path is eligible for auto-recovery into the inbox.
/// Restricted to system temp roots (the only place agents legitimately write
/// scratch output) so recovery cannot become an arbitrary-file exfiltration
/// path. Roots are canonicalized so macOS `/tmp` → `/private/tmp` matches.
pub fn is_recoverable_source(canonical: &Path) -> bool {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(t) = dunce::canonicalize(std::env::temp_dir()) {
        roots.push(t);
    }
    for p in ["/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp"] {
        if let Ok(c) = dunce::canonicalize(Path::new(p)) {
            roots.push(c);
        }
    }
    roots.iter().any(|r| canonical.starts_with(r))
}

// ── Recovery into inbox ────────────────────────────────────────────────────

/// Copy a readable file from outside the delivery folders into the inbox so
/// it can be delivered: a copy as it is now, in a folder of its own, so a
/// later file of the same name (or the same file changed) never alters what
/// an earlier message shows. Returns the canonical path of the copy, which
/// keeps the file's name. Caller must have already run the blocked-pattern
/// check, and decided `src` may be sent (a temp root, `is_recoverable_source`,
/// or a file its run made).
pub fn recover_into_inbox(src: &Path, inbox_dir: &Path) -> std::io::Result<PathBuf> {
    let filename = src
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("file"));
    let folder = inbox_dir
        .join("sent")
        .join(&uuid::Uuid::new_v4().simple().to_string()[..12]);
    std::fs::create_dir_all(&folder)?;
    let dest = folder.join(filename);
    std::fs::copy(src, &dest)?;
    dunce::canonicalize(&dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_delivery_recovers_temp_file_into_inbox() {
        let tmp = tempfile::tempdir().unwrap();
        let inbox = tmp.path().join("inbox");
        // A file in a recognized temp root (the tempdir is under the OS temp root in CI).
        let src = std::env::temp_dir().join("fd_unit_probe_results.txt");
        std::fs::write(&src, b"line1\nline2\n").unwrap();

        let ready = prepare_delivery(src.to_str().unwrap(), tmp.path(), &inbox, &[])
            .expect("temp-root file should be recoverable");

        assert_eq!(ready.filename, "fd_unit_probe_results.txt");
        assert_eq!(ready.size_bytes, 12);
        assert!(ready.recovered_into_inbox);
        assert!(
            ready
                .canonical_path
                .starts_with(dunce::canonicalize(&inbox).unwrap())
        );
        let _ = std::fs::remove_file(&src);
    }

    #[test]
    fn each_recovered_copy_keeps_what_it_was_when_sent() {
        let tmp = tempfile::tempdir().unwrap();
        let inbox = tmp.path().join("inbox");
        let src = tmp.path().join("shot.png");
        std::fs::write(&src, b"first").unwrap();
        let first = recover_into_inbox(&src, &inbox).unwrap();
        std::fs::write(&src, b"second").unwrap();
        let second = recover_into_inbox(&src, &inbox).unwrap();
        assert_ne!(first, second);
        assert_eq!(first.file_name(), second.file_name());
        assert_eq!(std::fs::read(&first).unwrap(), b"first");
        assert_eq!(std::fs::read(&second).unwrap(), b"second");
    }

    #[test]
    fn prepare_delivery_blocks_sensitive_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let err = prepare_delivery("/etc/passwd", tmp.path(), &tmp.path().join("inbox"), &[]);
        assert!(matches!(
            err,
            Err(DeliveryError::Blocked(_)) | Err(DeliveryError::OutsideAllowedDirs(_))
        ));
    }

    #[test]
    fn prepare_delivery_reports_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let err = prepare_delivery(
            &tmp.path().join("does_not_exist.txt").to_string_lossy(),
            tmp.path(),
            &tmp.path().join("inbox"),
            &[],
        );
        assert!(matches!(err, Err(DeliveryError::FileNotFound(_))));
    }

    #[test]
    fn prepare_delivery_never_substitutes_a_matching_basename() {
        let tmp = tempfile::tempdir().unwrap();
        let inbox = tmp.path().join("inbox");
        std::fs::create_dir_all(&inbox).unwrap();
        std::fs::write(inbox.join("report.pdf"), b"old artifact").unwrap();

        let missing = tmp.path().join("missing").join("report.pdf");
        let err = prepare_delivery(&missing.to_string_lossy(), tmp.path(), &inbox, &[]);
        assert!(matches!(err, Err(DeliveryError::FileNotFound(_))));
    }
}
