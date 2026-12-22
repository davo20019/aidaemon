//! The files a command's own programs made: a script, a renderer or a build
//! writes files its command line never names, so no declared effect names
//! them either (live 2026-12-22: the owner was asked before AIDaemon sent
//! them the picture a Blender script of the same run had just rendered).
//!
//! Judged from the disk alone. [`FolderFiles::list`] lists the folders a
//! call works in just before it runs; once it succeeded,
//! [`FolderFiles::appeared`] gives the files that are there now, were not
//! there before, and began to exist while it ran. A file that was there
//! before never counts, even when it was saved over, and neither does an
//! older file moved in from elsewhere.

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Entries listed at most, nearest folders first. What lies in a folder the
/// listing did not reach is never said to have appeared.
const ENTRIES_MAX: usize = 4_000;
/// How far down a folder is listed.
const DEPTH_MAX: usize = 3;
/// Files that can appear in one call; more is an install or a checkout, not
/// something the owner is sent file by file.
const APPEARED_MAX: usize = 200;

/// What was in a call's folders just before it ran.
#[derive(Debug)]
pub struct FolderFiles {
    began: SystemTime,
    /// Every folder read whole.
    listed: Vec<PathBuf>,
    /// Everything seen in them.
    known: HashSet<PathBuf>,
}

impl FolderFiles {
    /// List `folders` (absolute, as the call declared them). The home
    /// folder and anything above it are listed at their top only: what is
    /// below belongs to every other program, and macOS asks the owner
    /// before some of it can be read.
    pub fn list(folders: &[PathBuf]) -> Self {
        let mut found = Self {
            began: SystemTime::now(),
            listed: Vec::new(),
            known: HashSet::new(),
        };
        let home = dirs::home_dir();
        let mut queue: VecDeque<(PathBuf, usize)> = folders
            .iter()
            .filter(|folder| folder.is_absolute())
            .map(|folder| {
                let above_home = home.as_ref().is_some_and(|home| home.starts_with(folder));
                (folder.clone(), if above_home { 0 } else { DEPTH_MAX })
            })
            .collect();
        let mut reached = HashSet::new();
        while let Some((folder, below)) = queue.pop_front() {
            if !reached.insert(folder.clone()) {
                continue;
            }
            let Some(entries) = entries_of(&folder, ENTRIES_MAX - found.known.len()) else {
                continue;
            };
            for (path, is_folder) in entries {
                if is_folder && below > 0 {
                    queue.push_back((path.clone(), below - 1));
                }
                found.known.insert(path);
            }
            found.listed.push(folder);
        }
        found
    }

    /// The files that began to exist in the listed folders, or in folders
    /// made there, since the listing. None when there are too many to be
    /// the call's own results.
    pub fn appeared(&self) -> Vec<PathBuf> {
        // Some disks keep times to the second or two.
        let since = self.began - Duration::from_secs(2);
        let mut appeared = Vec::new();
        let mut queue: VecDeque<(PathBuf, usize)> = self
            .listed
            .iter()
            .map(|folder| (folder.clone(), DEPTH_MAX))
            .collect();
        let mut seen = 0;
        while let Some((folder, below)) = queue.pop_front() {
            let Some(entries) = entries_of(&folder, (2 * ENTRIES_MAX).saturating_sub(seen)) else {
                continue;
            };
            seen += entries.len();
            for (path, is_folder) in entries {
                if self.known.contains(&path) {
                    continue;
                }
                let new = std::fs::symlink_metadata(&path).is_ok_and(|meta| {
                    (is_folder || meta.is_file())
                        // Not every disk keeps when a file began.
                        && meta.created().is_ok_and(|created| created >= since)
                });
                if !new {
                    continue;
                }
                if is_folder {
                    if below > 0 {
                        queue.push_back((path, below - 1));
                    }
                } else {
                    appeared.push(path);
                }
            }
        }
        if appeared.len() > APPEARED_MAX {
            return Vec::new();
        }
        appeared
    }
}

/// A folder's entries, each with whether it is a folder itself (a link is
/// not followed). `None` when it cannot be read whole, or holds more than
/// `most`.
fn entries_of(folder: &Path, most: usize) -> Option<Vec<(PathBuf, bool)>> {
    let mut entries = Vec::new();
    for entry in std::fs::read_dir(folder).ok()? {
        let entry = entry.ok()?;
        if entries.len() == most {
            return None;
        }
        entries.push((entry.path(), entry.file_type().ok()?.is_dir()));
    }
    Some(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A script's own output appears; a file that was there does not, saved
    /// over or not, and neither does an older one moved in.
    #[test]
    fn only_what_began_during_the_call_appears() {
        let base = tempfile::tempdir().unwrap();
        // Some disks keep no birth time: nothing appears there.
        if std::fs::metadata(base.path()).unwrap().created().is_err() {
            return;
        }
        let project = base.path().join("project");
        std::fs::create_dir_all(project.join("out")).unwrap();
        std::fs::write(project.join("notes.txt"), "the owner's").unwrap();
        let elsewhere = base.path().join("older.txt");
        std::fs::write(&elsewhere, "the owner's").unwrap();

        let mut before = FolderFiles::list(std::slice::from_ref(&project));
        // What was made just before counts as older.
        before.began += Duration::from_secs(4);
        std::fs::rename(&elsewhere, project.join("moved.txt")).unwrap();
        assert!(before.appeared().is_empty(), "{:?}", before.appeared());
        std::fs::remove_file(project.join("moved.txt")).unwrap();

        let before = FolderFiles::list(std::slice::from_ref(&project));
        // Saved over the careful way: written beside it, then renamed.
        std::fs::write(project.join("notes.tmp"), "changed").unwrap();
        std::fs::rename(project.join("notes.tmp"), project.join("notes.txt")).unwrap();
        std::fs::write(project.join("out/render.png"), "png").unwrap();
        std::fs::create_dir(project.join("cache")).unwrap();
        std::fs::write(project.join("cache/step.bin"), "x").unwrap();
        let mut appeared = before.appeared();
        appeared.sort();
        assert_eq!(
            appeared,
            vec![
                project.join("cache/step.bin"),
                project.join("out/render.png")
            ]
        );
    }

    /// An install's thousands of files are not each the request's result.
    #[test]
    fn a_flood_of_files_is_no_result() {
        let base = tempfile::tempdir().unwrap();
        let before = FolderFiles::list(&[base.path().to_path_buf()]);
        for n in 0..=APPEARED_MAX {
            std::fs::write(base.path().join(format!("{n}.js")), "x").unwrap();
        }
        assert!(before.appeared().is_empty());
    }
}
