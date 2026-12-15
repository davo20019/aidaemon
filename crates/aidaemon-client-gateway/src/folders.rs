//! Choosing a folder of the daemon's computer from another device (protocol
//! 1.93): a phone, the web app or another computer cannot open this
//! computer's own folder chooser, so the app browses folders through the
//! daemon, one at a time, and makes a new one where it may.
//!
//! Only folders are listed, never files. A folder is made only inside the
//! home folder ([`make_folder`]), the rule a project's missing folder
//! follows too.

use std::path::{Component, Path, PathBuf};

use aidaemon_client_protocol::{ErrorCode, FolderItem, FolderListing, ProtocolError};

/// The most folders one listing sends.
pub const MAX_FOLDERS: usize = 2000;

fn refused(why: impl Into<String>) -> ProtocolError {
    ProtocolError::new(ErrorCode::Invalid, why)
}

/// `path` as a folder of this computer: absolute, or `~` / `~/…` for
/// `home` (`~bob/x` is not `$HOME/bob/x`); absent or empty: `home`.
fn expand(path: Option<&str>, home: Option<&Path>) -> Result<PathBuf, ProtocolError> {
    let home = || {
        home.map(Path::to_path_buf)
            .ok_or_else(|| refused("This computer has no home folder to start from"))
    };
    let path = path.map(str::trim).unwrap_or("");
    // A machine format: a path's own `~` prefix.
    let full = if path.is_empty() || path == "~" {
        home()?
    } else if let Some(rest) = path.strip_prefix("~/") {
        home()?.join(rest.trim_start_matches('/'))
    } else {
        PathBuf::from(path)
    };
    if !full.is_absolute() {
        return Err(refused(format!("Give a folder's full path, not {path}")));
    }
    Ok(full)
}

/// The folders in folder `path` (`~`, `~/…` or absolute), hidden ones only when
/// `hidden`.
pub fn list(
    path: Option<&str>,
    hidden: bool,
    home: Option<&Path>,
) -> Result<FolderListing, ProtocolError> {
    let full = expand(path, home)?;
    let resolved = dunce::canonicalize(&full).map_err(|_| {
        ProtocolError::new(
            ErrorCode::FolderMissing,
            format!("There is no folder at {} on this computer", full.display()),
        )
    })?;
    if !resolved.is_dir() {
        return Err(refused(format!(
            "{} is a file, not a folder",
            resolved.display()
        )));
    }
    let entries = std::fs::read_dir(&resolved)
        .map_err(|e| refused(format!("Could not read {}: {e}", resolved.display())))?;
    let mut folders = Vec::new();
    for entry in entries.flatten() {
        // A name that is not text could not be chosen as one.
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let is_hidden = name.starts_with('.');
        if is_hidden && !hidden {
            continue;
        }
        // A link counts as the folder it leads to.
        let child = entry.path();
        if !child.is_dir() {
            continue;
        }
        folders.push(FolderItem {
            repository: child.join(".git").exists(),
            hidden: is_hidden,
            name,
        });
    }
    folders.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.name.cmp(&b.name))
    });
    let truncated = folders.len() > MAX_FOLDERS;
    folders.truncate(MAX_FOLDERS);
    let home_resolved = home.and_then(|h| dunce::canonicalize(h).ok());
    Ok(FolderListing {
        parent: resolved.parent().map(|p| p.to_string_lossy().into_owned()),
        home: home_resolved
            .as_ref()
            .map(|h| h.to_string_lossy().into_owned()),
        can_make: home_resolved
            .as_ref()
            .is_some_and(|h| resolved.starts_with(h)),
        path: resolved.to_string_lossy().into_owned(),
        folders,
        truncated,
    })
}

/// Make folder `name` in folder `parent` (only inside `home`), and list it.
pub fn make(parent: &str, name: &str, home: Option<&Path>) -> Result<FolderListing, ProtocolError> {
    let name = name.trim();
    let mut parts = Path::new(name).components();
    let one_name = matches!(parts.next(), Some(Component::Normal(_))) && parts.next().is_none();
    // A machine format: path separators in what must be one folder's name.
    if !one_name || name.contains(['/', '\\']) {
        return Err(refused("A folder's name can't hold / or be . or .."));
    }
    let home =
        home.ok_or_else(|| refused("This computer has no home folder to make folders in"))?;
    let folder = expand(Some(parent), Some(home))?.join(name);
    if folder.exists() {
        return Err(refused(format!("{} already exists", folder.display())));
    }
    make_folder(&folder, home)?;
    list(Some(&folder.to_string_lossy()), false, Some(home))
}

/// Make `path` and its missing parents, only under `home`: no `..`, and its
/// nearest existing parent (links resolved) is a folder inside `home`.
pub fn make_folder(path: &Path, home: &Path) -> Result<(), ProtocolError> {
    let outside = || {
        refused(format!(
            "Only a folder inside your home folder can be made; make {} yourself",
            path.display()
        ))
    };
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(outside());
    }
    let home = dunce::canonicalize(home).map_err(|_| outside())?;
    let parent = path
        .ancestors()
        .skip(1)
        .find(|p| p.exists())
        .ok_or_else(outside)?;
    let parent_resolved = dunce::canonicalize(parent).map_err(|_| outside())?;
    if !parent_resolved.starts_with(&home) {
        return Err(outside());
    }
    if !parent_resolved.is_dir() {
        return Err(refused(format!(
            "{} is a file, not a folder",
            parent_resolved.display()
        )));
    }
    std::fs::create_dir_all(path)
        .map_err(|e| refused(format!("Could not make {}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(listing: &FolderListing) -> Vec<&str> {
        listing.folders.iter().map(|f| f.name.as_str()).collect()
    }

    #[test]
    fn lists_folders_only_and_hidden_ones_when_asked() {
        let home = tempfile::tempdir().unwrap();
        let h = home.path();
        std::fs::create_dir_all(h.join("projects/acme-site/.git")).unwrap();
        std::fs::create_dir(h.join("Designs")).unwrap();
        std::fs::create_dir(h.join(".config")).unwrap();
        std::fs::write(h.join("notes.txt"), "synthetic").unwrap();

        let top = list(None, false, Some(h)).unwrap();
        assert_eq!(names(&top), ["Designs", "projects"]);
        assert!(top.can_make);
        assert_eq!(top.home.as_deref(), Some(top.path.as_str()));

        let all = list(Some("~"), true, Some(h)).unwrap();
        assert_eq!(names(&all), [".config", "Designs", "projects"]);
        assert!(all.folders[0].hidden);

        let projects = list(Some("~/projects"), false, Some(h)).unwrap();
        assert_eq!(names(&projects), ["acme-site"]);
        assert!(projects.folders[0].repository);
        assert_eq!(projects.parent, top.home);
    }

    #[test]
    fn refuses_what_is_not_a_folder() {
        let home = tempfile::tempdir().unwrap();
        let h = home.path();
        std::fs::write(h.join("notes.txt"), "synthetic").unwrap();
        assert!(list(Some("~/notes.txt"), false, Some(h)).is_err());
        let missing = list(Some("~/nowhere"), false, Some(h)).unwrap_err();
        assert_eq!(missing.code, ErrorCode::FolderMissing);
        assert!(list(Some("relative/path"), false, Some(h)).is_err());
        assert!(list(None, false, None).is_err());
    }

    #[test]
    fn makes_one_folder_only_inside_home() {
        let home = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let h = home.path();
        let made = make(&h.to_string_lossy(), "garden", Some(h)).unwrap();
        assert!(h.join("garden").is_dir());
        assert!(made.path.ends_with("garden"));
        assert!(made.can_make);

        for bad in ["", "..", ".", "a/b", "a\\b"] {
            assert!(make("~", bad, Some(h)).is_err(), "{bad:?} passed");
        }
        assert!(make("~", "garden", Some(h)).is_err(), "made twice");
        assert!(make(&outside.path().to_string_lossy(), "x", Some(h)).is_err());
        assert!(!outside.path().join("x").exists());
        assert!(
            !list(Some(&outside.path().to_string_lossy()), false, Some(h))
                .unwrap()
                .can_make
        );
    }
}
