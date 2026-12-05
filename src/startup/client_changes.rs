//! A session's code changes for the app's code view (`get_changes`): the git
//! repositories its tools worked in, each with its uncommitted changes.
//!
//! Which repositories comes from the session's recorded tool calls: the
//! paths file tools read or wrote, and the directories commands, CLI agents
//! and sub-agents were pointed at. What changed comes from git itself, so
//! edits made by a command or a CLI agent show too. Git runs read-only
//! (`GIT_OPTIONAL_LOCKS=0`): the owner and other sessions may be working in
//! the same tree.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use aidaemon_client_protocol::{
    CheckRun, FileChange, FileStatus, RepoChanges, RepoCommit, SessionChanges, WorktreeOf,
};
use serde_json::Value;

/// How many of the session's latest tool calls are read.
const CALLS_READ: i64 = 2000;
/// Repositories shown at most.
const MAX_REPOS: usize = 6;
/// Changed files listed per repository at most.
const MAX_FILES: usize = 500;
/// The patch per repository is cut at about this many bytes.
const MAX_PATCH_BYTES: usize = 512 * 1024;
/// An untracked file larger than this is listed but not shown in the patch.
const MAX_UNTRACKED_BYTES: u64 = 256 * 1024;
/// The changes of session `session_id`.
pub(crate) async fn session_changes(
    pool: &sqlx::SqlitePool,
    session_id: &str,
) -> anyhow::Result<SessionChanges> {
    let calls: Vec<(Option<String>, String)> = sqlx::query_as(
        "SELECT tool_name, data FROM events \
         WHERE session_id = ? AND event_type = 'tool_call' \
         ORDER BY id DESC LIMIT ?",
    )
    .bind(session_id)
    .bind(CALLS_READ)
    .fetch_all(pool)
    .await?;
    // The project's folder comes first: the conversation works there.
    let folder: Option<String> = sqlx::query_scalar(
        "SELECT p.path FROM session_work_projects s \
         JOIN work_projects p ON p.id = s.project_id \
         WHERE s.session_id = ? AND p.path IS NOT NULL",
    )
    .bind(session_id)
    .fetch_optional(pool)
    .await
    .ok()
    .flatten();
    let mut touched = touched_paths(calls.iter().filter_map(|(tool, data)| {
        let data: Value = serde_json::from_str(data).ok()?;
        let name = tool
            .clone()
            .or_else(|| data.get("name")?.as_str().map(str::to_string))?;
        Some((name, data.get("arguments").cloned().unwrap_or(Value::Null)))
    }));
    if let Some(folder) = folder.map(PathBuf::from) {
        // A coding-agent conversation with its own worktree of the folder
        // works there: its changes are the worktree's, and the checkout's
        // belong to whoever else works in it.
        match conversation_worktree_dir(&folder, session_id).await {
            Some(worktree) => {
                touched.seen.retain(|path| !path.starts_with(&folder));
                touched.seen.insert(0, worktree);
            }
            None if !touched.seen.contains(&folder) => touched.seen.insert(0, folder),
            None => {}
        }
    }
    let check = last_check_call(calls.iter().filter_map(|(tool, data)| {
        let data: Value = serde_json::from_str(data).ok()?;
        let name = tool
            .clone()
            .or_else(|| data.get("name")?.as_str().map(str::to_string))?;
        Some((name, data))
    }));
    // When it began working: commits since then show with its changes.
    let began: Option<String> = sqlx::query_scalar(
        "SELECT MIN(created_at) FROM events \
         WHERE session_id = ? AND event_type = 'tool_call'",
    )
    .bind(session_id)
    .fetch_one(pool)
    .await
    .ok()
    .flatten();
    touched.since_ms = began.as_deref().and_then(stored_ms);
    let mut changes = changes_for(touched).await?;
    if let Some((call_id, command)) = check {
        changes.last_check = check_result(pool, session_id, &call_id, command).await;
    }
    Ok(changes)
}

/// The last command a session ran after its last file write, latest call
/// first in `calls` (tool name, call data): its call id and command line.
/// `None` when it wrote nothing, or ran no command since.
pub(crate) fn last_check_call(
    calls: impl IntoIterator<Item = (String, Value)>,
) -> Option<(String, String)> {
    let mut check = None;
    for (tool, data) in calls {
        match tool.as_str() {
            "edit_file" | "write_file" => return check,
            "terminal" if check.is_none() => {
                let command = data.get("arguments").and_then(|args| {
                    first_str(args, &["command", "cmd"]).filter(|c| !c.trim().is_empty())
                });
                let id = data.get("tool_call_id").and_then(Value::as_str);
                if let (Some(command), Some(id)) = (command, id) {
                    check = Some((id.to_string(), command));
                }
            }
            _ => {}
        }
    }
    None
}

/// How check `call_id` ended, from its result; `None` while it runs.
async fn check_result(
    pool: &sqlx::SqlitePool,
    session_id: &str,
    call_id: &str,
    command: String,
) -> Option<CheckRun> {
    let (data, at): (String, String) = sqlx::query_as(
        "SELECT data, created_at FROM events \
         WHERE session_id = ? AND event_type = 'tool_result' \
         AND json_extract(data, '$.tool_call_id') = ? \
         ORDER BY id DESC LIMIT 1",
    )
    .bind(session_id)
    .bind(call_id)
    .fetch_optional(pool)
    .await
    .ok()
    .flatten()?;
    let data: Value = serde_json::from_str(&data).ok()?;
    let result = data
        .get("result")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let exit_code = exit_code(result);
    let failed = exit_code.is_some() || data.get("success") == Some(&Value::Bool(false));
    Some(CheckRun {
        command,
        passed: !failed,
        exit_code,
        at_ms: stored_ms(&at).unwrap_or_default(),
    })
}

/// The non-zero exit code the terminal tool marks its output with
/// (`[exit code: N]`, its last such line).
pub(crate) fn exit_code(output: &str) -> Option<i32> {
    output.lines().rev().find_map(|line| {
        line.trim()
            .strip_prefix("[exit code: ")?
            .strip_suffix(']')?
            .trim()
            .parse()
            .ok()
    })
}

use super::client_gateway::stored_ms;

/// Paths a session's tool calls name: `written` by its file tools, and
/// `seen` (worked in) by any of them.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Touched {
    pub written: BTreeSet<PathBuf>,
    pub seen: Vec<PathBuf>,
    /// When the session began working (its first tool call), in Unix
    /// milliseconds: the commits since are listed with its changes.
    pub since_ms: Option<u64>,
}

/// The paths in `calls` (tool name, arguments), latest first.
pub(crate) fn touched_paths(calls: impl IntoIterator<Item = (String, Value)>) -> Touched {
    let mut touched = Touched::default();
    let mut seen = BTreeSet::new();
    for (tool, args) in calls {
        let mut paths = Vec::new();
        let mut written = false;
        match tool.as_str() {
            "edit_file" | "write_file" => {
                written = true;
                paths.extend(first_str(&args, &["path", "file_path", "file", "filename"]));
            }
            "read_file" | "search_files" => {
                paths.extend(first_str(&args, &["path", "file_path", "file", "filename"]));
            }
            "terminal" | "cli_agent" => paths.extend(first_str(&args, &["working_dir"])),
            "spawn_agent" => {
                paths.extend(strings(args.get("scope")));
                if let Some(tasks) = args.get("tasks").and_then(Value::as_array) {
                    for task in tasks {
                        paths.extend(strings(task.get("scope")));
                    }
                }
            }
            _ => {}
        }
        for path in paths {
            let Some(path) = absolute(&path) else {
                continue;
            };
            if written {
                touched.written.insert(path.clone());
            }
            if seen.insert(path.clone()) {
                touched.seen.push(path);
            }
        }
    }
    touched
}

fn first_str(args: &Value, keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|key| args.get(*key)?.as_str())
        .map(str::to_string)
}

fn strings(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// `path` as an absolute path (`~/` expanded); `None` for a relative one,
/// which says nothing about where it was.
fn absolute(path: &str) -> Option<PathBuf> {
    let path = path.trim();
    let path = match path.strip_prefix("~/") {
        Some(rest) => dirs::home_dir()?.join(rest),
        None => PathBuf::from(path),
    };
    path.is_absolute().then_some(path)
}

/// The repositories `touched` names, latest first, with their changes.
pub(crate) async fn changes_for(touched: Touched) -> anyhow::Result<SessionChanges> {
    let mut roots: Vec<PathBuf> = Vec::new();
    for path in &touched.seen {
        if roots.len() >= MAX_REPOS {
            break;
        }
        let Some(dir) = existing_dir(path) else {
            continue;
        };
        if roots.iter().any(|root| dir.starts_with(root)) {
            continue;
        }
        if let Some(root) = repo_root(&dir).await
            && !roots.contains(&root)
        {
            roots.push(root);
        }
    }
    let mut repos = Vec::new();
    for root in roots {
        let written: BTreeSet<String> = touched
            .written
            .iter()
            .filter_map(|path| relative(&root, path))
            .collect();
        if let Some(mut repo) = repo_changes(&root, &written).await {
            if let Some(since) = touched.since_ms {
                repo.commits = commits_since(&root, since).await;
            }
            repos.push(repo);
        }
    }
    Ok(SessionChanges {
        repos,
        last_check: None,
    })
}

/// The nearest existing directory at or above `path`.
fn existing_dir(path: &Path) -> Option<PathBuf> {
    path.ancestors()
        .find(|dir| dir.is_dir())
        .map(Path::to_path_buf)
}

/// `path` relative to `root`, `/`-separated, when it is inside it.
fn relative(root: &Path, path: &Path) -> Option<String> {
    let canonical = canonical(path);
    let rest = canonical.strip_prefix(root).ok()?;
    let parts: Vec<String> = rest
        .components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect();
    (!parts.is_empty()).then(|| parts.join("/"))
}

/// `path` with its existing part resolved, so it compares with git's root.
pub(crate) fn canonical(path: &Path) -> PathBuf {
    for dir in path.ancestors() {
        // dunce: std's canonicalize, without Windows' `\\?\` prefix.
        if let Ok(real) = dunce::canonicalize(dir) {
            let rest = path.strip_prefix(dir).unwrap_or(Path::new(""));
            // Joining an empty rest would add a trailing separator.
            return if rest.as_os_str().is_empty() {
                real
            } else {
                real.join(rest)
            };
        }
    }
    path.to_path_buf()
}

/// The top of the git work tree holding `dir`.
pub(crate) async fn repo_root(dir: &Path) -> Option<PathBuf> {
    let out = git(dir, &["rev-parse", "--show-toplevel"]).await?;
    let top = String::from_utf8_lossy(&out).trim().to_string();
    (!top.is_empty()).then(|| canonical(Path::new(&top)))
}

/// Git's empty tree: what a repository with no commit yet is diffed against.
const EMPTY_TREE: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

async fn repo_changes(root: &Path, written: &BTreeSet<String>) -> Option<RepoChanges> {
    let branch = git(root, &["symbolic-ref", "--short", "-q", "HEAD"])
        .await
        .map(|out| String::from_utf8_lossy(&out).trim().to_string())
        .filter(|branch| !branch.is_empty());
    let base = if git(root, &["rev-parse", "-q", "--verify", "HEAD"])
        .await
        .is_some()
    {
        "HEAD"
    } else {
        EMPTY_TREE
    };
    let status = git(
        root,
        &["status", "--porcelain=v1", "-z", "--untracked-files=all"],
    )
    .await?;
    let numstat = git(root, &["diff", base, "--numstat", "-z", "-M"])
        .await
        .unwrap_or_default();
    let counts = parse_numstat(&numstat);

    let mut files: Vec<FileChange> = parse_status(&status)
        .into_iter()
        .take(MAX_FILES)
        .map(|(path, status)| {
            let (added, removed) = match status {
                FileStatus::Untracked => (line_count(&root.join(&path)), 0),
                _ => counts.get(&path).copied().unwrap_or((0, 0)),
            };
            FileChange {
                by_session: written.contains(&path),
                path,
                status,
                added,
                removed,
            }
        })
        .collect();
    files.sort_by(|a, b| b.by_session.cmp(&a.by_session).then(a.path.cmp(&b.path)));

    let mut patch = String::from_utf8_lossy(
        &git(root, &["diff", base, "--no-color", "--no-ext-diff", "-M"])
            .await
            .unwrap_or_default(),
    )
    .into_owned();
    for file in files.iter().filter(|f| f.status == FileStatus::Untracked) {
        if patch.len() >= MAX_PATCH_BYTES {
            break;
        }
        patch.push_str(&untracked_patch(&root.join(&file.path), &file.path));
    }
    let truncated = patch.len() > MAX_PATCH_BYTES;
    if truncated {
        let mut cut = patch.floor_char_boundary(MAX_PATCH_BYTES);
        // End on a whole line.
        cut = patch[..cut].rfind('\n').map_or(cut, |at| at + 1);
        patch.truncate(cut);
    }
    let worktree = worktree_of(root, branch.as_deref()).await;
    Some(RepoChanges {
        root: root.to_string_lossy().into_owned(),
        branch,
        files,
        patch,
        truncated,
        commits: Vec::new(),
        worktree,
    })
}

/// Commits listed per repository at most.
const MAX_COMMITS: usize = 10;
/// Each commit's patch is cut at about this many bytes.
const MAX_COMMIT_PATCH_BYTES: usize = 64 * 1024;

/// The commits on `root`'s checked-out branch since `since_ms`, newest
/// first, merges left out.
async fn commits_since(root: &Path, since_ms: u64) -> Vec<RepoCommit> {
    let since = format!("--since=@{}", since_ms / 1000);
    let max = format!("-n{MAX_COMMITS}");
    let Some(log) = git(
        root,
        &[
            "log",
            &since,
            &max,
            "--no-merges",
            "--format=%h%x1f%ct%x1f%s",
            "HEAD",
        ],
    )
    .await
    else {
        return Vec::new();
    };
    let mut commits = Vec::new();
    for line in String::from_utf8_lossy(&log).lines() {
        // `%h US %ct US %s`: the format asked for above (machine format).
        let mut fields = line.splitn(3, '\u{1f}');
        let (Some(id), Some(at), Some(subject)) = (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let files = git(
            root,
            &[
                "diff-tree",
                "--no-commit-id",
                "--name-only",
                "-r",
                "-z",
                "--root",
                id,
            ],
        )
        .await
        .map(|out| {
            out.split(|byte| *byte == 0)
                .filter(|name| !name.is_empty())
                .map(|name| String::from_utf8_lossy(name).into_owned())
                .collect()
        })
        .unwrap_or_default();
        let mut patch = String::from_utf8_lossy(
            &git(
                root,
                &[
                    "show",
                    "--format=",
                    "--no-color",
                    "--no-ext-diff",
                    "--no-textconv",
                    "-M",
                    id,
                ],
            )
            .await
            .unwrap_or_default(),
        )
        .into_owned();
        if patch.len() > MAX_COMMIT_PATCH_BYTES {
            let cut = patch.floor_char_boundary(MAX_COMMIT_PATCH_BYTES);
            let cut = patch[..cut].rfind('\n').map_or(cut, |at| at + 1);
            patch.truncate(cut);
        }
        commits.push(RepoCommit {
            id: id.to_string(),
            subject: subject.to_string(),
            files,
            patch,
            at_ms: at.parse::<u64>().unwrap_or(0) * 1000,
        });
    }
    commits
}

pub(crate) use aidaemon_client_gateway::git::parse_status;

/// `git diff --numstat -z` lines: path to (added, removed). A rename is
/// keyed by its new path; a binary file counts 0 and 0.
pub(crate) fn parse_numstat(out: &[u8]) -> BTreeMap<String, (u32, u32)> {
    let mut counts = BTreeMap::new();
    let mut fields = out.split(|b| *b == 0);
    while let Some(field) = fields.next() {
        if field.is_empty() {
            continue;
        }
        let text = String::from_utf8_lossy(field);
        let mut parts = text.splitn(3, '\t');
        let (Some(added), Some(removed), Some(path)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let path = if path.is_empty() {
            // A rename: old path, then new path, as their own fields.
            fields.next();
            match fields.next() {
                Some(new) => String::from_utf8_lossy(new).into_owned(),
                None => continue,
            }
        } else {
            path.to_string()
        };
        counts.insert(
            path,
            (added.parse().unwrap_or(0), removed.parse().unwrap_or(0)),
        );
    }
    counts
}

/// Lines in a small text file; 0 for a large, binary or unreadable one.
fn line_count(path: &Path) -> u32 {
    small_text(path).map_or(0, |text| text.lines().count() as u32)
}

fn small_text(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_UNTRACKED_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    if bytes.contains(&0) {
        return None;
    }
    String::from_utf8(bytes).ok()
}

/// A new file as a unified diff against nothing.
fn untracked_patch(path: &Path, shown: &str) -> String {
    let mut patch =
        format!("diff --git a/{shown} b/{shown}\nnew file\n--- /dev/null\n+++ b/{shown}\n");
    match small_text(path) {
        Some(text) if !text.is_empty() => {
            let lines: Vec<&str> = text.lines().collect();
            patch.push_str(&format!("@@ -0,0 +1,{} @@\n", lines.len()));
            for line in lines {
                patch.push('+');
                patch.push_str(line);
                patch.push('\n');
            }
        }
        Some(_) => {}
        None => patch.push_str("Binary or large file not shown\n"),
    }
    patch
}

/// Run git in `dir`; its stdout when it succeeds.
/// Undo the uncommitted changes to `path` in repository `root`, one the
/// session worked in: a changed or deleted file goes back to its last
/// commit, a new one is removed. The changes after. `Err`: nothing was
/// touched, and why, in plain words.
pub(crate) async fn revert_file(
    pool: &sqlx::SqlitePool,
    session_id: &str,
    root: &str,
    path: &str,
) -> Result<SessionChanges, String> {
    let changes = session_changes(pool, session_id)
        .await
        .map_err(|e| format!("Could not read the changes: {e}"))?;
    let repo = changes
        .repos
        .iter()
        .find(|r| r.root == root)
        .ok_or("That repository is not one this conversation worked in")?;
    let file = repo
        .files
        .iter()
        .find(|f| f.path == path)
        .ok_or("That file has no uncommitted changes")?;
    // Only a path inside the repository, as git listed it.
    if Path::new(path).is_absolute()
        || Path::new(path)
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err("That path is outside the repository".to_string());
    }
    let dir = Path::new(root);
    let done = match file.status {
        FileStatus::Untracked => std::fs::remove_file(dir.join(path)).is_ok(),
        FileStatus::Added => git(dir, &["rm", "-f", "-q", "--", path]).await.is_some(),
        FileStatus::Renamed => {
            return Err(
                "A rename is undone from a terminal (git restore on both paths)".to_string(),
            );
        }
        FileStatus::Modified | FileStatus::Deleted | FileStatus::Unknown => git(
            dir,
            &[
                "restore",
                "--source=HEAD",
                "--staged",
                "--worktree",
                "--",
                path,
            ],
        )
        .await
        .is_some(),
    };
    if !done {
        return Err(format!("Could not undo the changes to {path}"));
    }
    session_changes(pool, session_id)
        .await
        .map_err(|e| format!("Undone, but the changes could not be read again: {e}"))
}

/// Where conversation `session_id`'s own worktree of checkout `folder` is
/// checked out, if it has one.
pub(crate) async fn conversation_worktree_dir(folder: &Path, session_id: &str) -> Option<PathBuf> {
    let prefix = aidaemon_runtime::tools::cli_agent::conversation_branch_prefix(session_id)?;
    let listing = git(folder, &["worktree", "list", "--porcelain"]).await?;
    worktree_for_branch(&String::from_utf8_lossy(&listing), |branch| {
        branch.starts_with(&prefix)
    })
    .map(PathBuf::from)
    .filter(|dir| dir.is_dir())
    .map(|dir| canonical(&dir))
}

/// The folder `git worktree list --porcelain` (machine format: `worktree
/// <path>` then `branch refs/heads/<name>`) has a branch `wanted` out in.
fn worktree_for_branch(listing: &str, wanted: impl Fn(&str) -> bool) -> Option<String> {
    let mut path: Option<&str> = None;
    for line in listing.lines() {
        if let Some(found) = line.strip_prefix("worktree ") {
            path = Some(found);
        } else if let Some(branch) = line.strip_prefix("branch refs/heads/")
            && wanted(branch)
        {
            return path.map(str::to_string);
        }
    }
    None
}

/// The checkout repository `root` is a conversation's own worktree of,
/// when it is one (its branch is a conversation's).
async fn worktree_of(root: &Path, branch: Option<&str>) -> Option<WorktreeOf> {
    let branch =
        branch.filter(|b| aidaemon_runtime::tools::cli_agent::is_conversation_branch(b))?;
    let checkout = checkout_of(root).await?;
    if checkout == canonical(root) {
        return None;
    }
    let checkout_branch = git(&checkout, &["symbolic-ref", "--short", "-q", "HEAD"])
        .await
        .map(|out| String::from_utf8_lossy(&out).trim().to_string())
        .filter(|branch| !branch.is_empty());
    Some(WorktreeOf {
        merged: merged_into(&checkout, branch).await,
        checkout: checkout.to_string_lossy().into_owned(),
        checkout_branch,
    })
}

/// The checkout that repository `dir` shares its git folder with: itself,
/// or the one a linked worktree was made from.
async fn checkout_of(dir: &Path) -> Option<PathBuf> {
    let common = git(
        dir,
        &["rev-parse", "--path-format=absolute", "--git-common-dir"],
    )
    .await?;
    let common = String::from_utf8_lossy(&common).trim().to_string();
    Path::new(&common).parent().map(canonical)
}

/// Whether `branch` had work and all of it is in `checkout`'s `HEAD`
/// (merged, squashed or fast-forwarded): as the runtime decides a
/// conversation is done with its worktree.
pub(crate) async fn merged_into(checkout: &Path, branch: &str) -> bool {
    let reflog = git(
        checkout,
        &[
            "reflog",
            "show",
            "--format=%H",
            &format!("refs/heads/{branch}"),
        ],
    )
    .await
    .unwrap_or_default();
    if String::from_utf8_lossy(&reflog).lines().count() <= 1 {
        return false;
    }
    if git(checkout, &["merge-base", "--is-ancestor", branch, "HEAD"])
        .await
        .is_some()
    {
        return true;
    }
    let head = git(checkout, &["rev-parse", "HEAD^{tree}"]).await;
    let merged = git(checkout, &["merge-tree", "--write-tree", "HEAD", branch]).await;
    match (head, merged) {
        (Some(head), Some(merged)) => {
            let head = String::from_utf8_lossy(&head).trim().to_string();
            !head.is_empty()
                && String::from_utf8_lossy(&merged).lines().next() == Some(head.as_str())
        }
        _ => false,
    }
}

/// The conversation's worktree among its changes, at `root`: (its branch,
/// the checkout it belongs to).
async fn session_worktree(
    pool: &sqlx::SqlitePool,
    session_id: &str,
    root: &str,
) -> Result<(String, WorktreeOf), String> {
    let changes = session_changes(pool, session_id)
        .await
        .map_err(|e| format!("Could not read the changes: {e}"))?;
    let repo = changes
        .repos
        .into_iter()
        .find(|r| r.root == root)
        .ok_or("That repository is not one this conversation worked in")?;
    match (repo.branch, repo.worktree) {
        (Some(branch), Some(of)) => Ok((branch, of)),
        _ => Err("That repository is not this conversation's own worktree".to_string()),
    }
}

/// Commit what is uncommitted in worktree `dir` to its branch, as `why`.
async fn commit_leftovers(dir: &Path, why: &str) -> Result<(), String> {
    let status = git(dir, &["status", "--porcelain"])
        .await
        .ok_or("Could not read the worktree's state")?;
    if status.is_empty() {
        return Ok(());
    }
    git(dir, &["add", "-A"])
        .await
        .ok_or("Could not stage the worktree's changes")?;
    if git(dir, &["commit", "-q", "-m", why]).await.is_none() {
        // Only when the repository has no identity of its own.
        git(
            dir,
            &[
                "-c",
                "user.name=AIDaemon",
                "-c",
                "user.email=aidaemon@localhost",
                "commit",
                "-q",
                "-m",
                why,
            ],
        )
        .await
        .ok_or("Could not commit the worktree's changes")?;
    }
    Ok(())
}

/// Why a merge into the checkout did not happen ([`merge_into_checkout`]).
#[derive(Debug)]
struct MergeRefused {
    message: String,
    /// The checkout's own uncommitted changes were in the way.
    checkout_changes: bool,
}

impl From<String> for MergeRefused {
    fn from(message: String) -> Self {
        Self {
            message,
            checkout_changes: false,
        }
    }
}

impl From<&str> for MergeRefused {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

/// Merge `branch` of worktree `root` into its checkout ([`merge_worktree`]).
async fn merge_into_checkout(
    root: &str,
    branch: &str,
    of: &WorktreeOf,
) -> Result<(), MergeRefused> {
    if of.merged {
        return Err(format!("{branch} is already merged").into());
    }
    commit_leftovers(
        Path::new(root),
        "Work left uncommitted, committed to merge it",
    )
    .await?;
    let checkout = Path::new(&of.checkout);
    let into = of.checkout_branch.as_deref().unwrap_or("the checkout");
    if git(checkout, &["merge", "--no-edit", branch])
        .await
        .is_none()
    {
        let conflicted = git(checkout, &["diff", "--name-only", "--diff-filter=U"])
            .await
            .map(|out| String::from_utf8_lossy(&out).trim().to_string())
            .unwrap_or_default();
        let _ = git(checkout, &["merge", "--abort"]).await;
        return Err(if conflicted.is_empty() {
            MergeRefused {
                message: format!(
                    "Could not merge {branch} into {into}: the checkout has changes the merge \
                     would overwrite. Commit or stash them in {} and try again.",
                    of.checkout
                ),
                checkout_changes: true,
            }
        } else {
            format!(
                "Merging {branch} into {into} conflicts in {}. Nothing was merged: ask the \
                 agent to merge {into} into its branch and resolve them, then merge again.",
                conflicted.lines().collect::<Vec<_>>().join(", ")
            )
            .into()
        });
    }
    Ok(())
}

/// Move `branch` from worktree `root` into its checkout ([`check_out_worktree`]).
async fn check_out_into(root: &str, branch: &str, of: &WorktreeOf) -> Result<(), String> {
    let checkout = Path::new(&of.checkout);
    let dirty = git(checkout, &["status", "--porcelain", "--untracked-files=no"])
        .await
        .ok_or("Could not read the checkout's state")?;
    if !dirty.is_empty() {
        return Err(format!(
            "{} has uncommitted changes: commit or stash them before checking out {branch}",
            of.checkout
        ));
    }
    commit_leftovers(
        Path::new(root),
        "Work left uncommitted, committed to check it out",
    )
    .await?;
    git(checkout, &["worktree", "remove", root])
        .await
        .ok_or("Could not remove the conversation's worktree")?;
    if git(checkout, &["switch", branch]).await.is_none() {
        // Put the worktree back as it was.
        let _ = git(checkout, &["worktree", "add", root, branch]).await;
        return Err(format!("Could not switch {} to {branch}", of.checkout));
    }
    Ok(())
}

/// Conversation `session_id`'s own worktree of its project's folder, if it
/// has one checked out: (the worktree, its checkout).
pub(crate) async fn conversation_worktree_of(
    pool: &sqlx::SqlitePool,
    session_id: &str,
) -> Option<(PathBuf, PathBuf)> {
    let folder: Option<String> = sqlx::query_scalar(
        "SELECT p.path FROM session_work_projects s \
         JOIN work_projects p ON p.id = s.project_id \
         WHERE s.session_id = ? AND p.path IS NOT NULL",
    )
    .bind(session_id)
    .fetch_optional(pool)
    .await
    .ok()
    .flatten();
    let worktree = conversation_worktree_dir(&PathBuf::from(folder?), session_id).await?;
    let checkout = checkout_of(&worktree).await?;
    Some((worktree, checkout))
}

/// Whether conversation `session_id` has a coding-agent run that has not
/// ended (its record has no completion): its worktree is in use.
pub(crate) async fn has_unfinished_agent_run(pool: &sqlx::SqlitePool, session_id: &str) -> bool {
    sqlx::query_scalar::<_, i64>(
        "SELECT COUNT(*) FROM cli_agent_invocations \
         WHERE session_id = ? AND completed_at IS NULL",
    )
    .bind(session_id)
    .fetch_one(pool)
    .await
    // Unknown: as in use, so nothing is released under a running agent.
    .map_or(true, |count| count > 0)
}

/// Release the worktrees of archived conversations whose coding-agent run
/// has since ended: one archived while its agent worked, or whose run
/// crashed and was later closed as stale. Run with the stale-run cleanup.
pub(crate) async fn release_archived_worktrees(pool: &sqlx::SqlitePool) -> usize {
    let archived: Vec<String> = sqlx::query_scalar(
        "SELECT c.session_id FROM session_channels c \
         JOIN session_work_projects s ON s.session_id = c.session_id \
         WHERE c.archived = 1",
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    let mut released = 0;
    for session_id in archived {
        if has_unfinished_agent_run(pool, &session_id).await {
            continue;
        }
        if let Some((worktree, checkout)) = conversation_worktree_of(pool, &session_id).await {
            release_worktree(&worktree, &checkout, "archived").await;
            released += 1;
        }
    }
    released
}

/// Release a conversation's worktree (deleted or archived, `why` saying
/// which): its uncommitted work committed to its branch, the worktree
/// removed, and the branch deleted only when it holds nothing the checkout
/// lacks (else kept, with the work; reopening the conversation checks it
/// out again).
pub(crate) async fn release_worktree(worktree: &Path, checkout: &Path, why: &str) {
    let branch = git(worktree, &["symbolic-ref", "--short", "-q", "HEAD"])
        .await
        .map(|out| String::from_utf8_lossy(&out).trim().to_string())
        .filter(|branch| !branch.is_empty());
    let _ = commit_leftovers(
        worktree,
        &format!("Work left uncommitted when its conversation was {why}"),
    )
    .await;
    let removed = git(
        checkout,
        &["worktree", "remove", "--force", &worktree.to_string_lossy()],
    )
    .await
    .is_some();
    if let (true, Some(branch)) = (removed, branch) {
        let unused = git(
            checkout,
            &["rev-list", "--count", &format!("HEAD..{branch}")],
        )
        .await
        .is_some_and(|out| String::from_utf8_lossy(&out).trim() == "0");
        if unused || merged_into(checkout, &branch).await {
            let _ = git(checkout, &["branch", "-D", &branch]).await;
        }
        tracing::info!(%branch, deleted_branch = unused, "Released a conversation's worktree ({why})");
    }
}

/// Merge the branch of conversation `session_id`'s own worktree `root` into
/// the branch its checkout has out, its uncommitted work committed first.
/// A merge that conflicts is undone and refused, naming the files. The
/// changes after.
pub(crate) async fn merge_worktree(
    pool: &sqlx::SqlitePool,
    session_id: &str,
    root: &str,
) -> Result<SessionChanges, String> {
    let (branch, of) = session_worktree(pool, session_id, root).await?;
    if let Err(refused) = merge_into_checkout(root, &branch, &of).await {
        // Whose changes are in the way: the owner decides, so they are told.
        let whose = if refused.checkout_changes {
            super::client_conversations::shared_folder_owners(pool, session_id).await
        } else {
            None
        };
        return Err(match whose {
            Some(whose) => format!("{} {whose}", refused.message),
            None => refused.message,
        });
    }
    session_changes(pool, session_id)
        .await
        .map_err(|e| format!("Merged, but the changes could not be read again: {e}"))
}

/// Take conversation `session_id`'s worktree branch into its checkout: its
/// uncommitted work committed, the worktree removed and the checkout
/// switched to the branch (the conversation goes on working there).
/// Refused while the checkout has uncommitted changes. The changes after.
pub(crate) async fn check_out_worktree(
    pool: &sqlx::SqlitePool,
    session_id: &str,
    root: &str,
) -> Result<SessionChanges, String> {
    let (branch, of) = session_worktree(pool, session_id, root).await?;
    check_out_into(root, &branch, &of).await?;
    session_changes(pool, session_id)
        .await
        .map_err(|e| format!("Checked out, but the changes could not be read again: {e}"))
}

/// The local branches of project `project_id`'s repository, the checked-out
/// one first; a conversation's own worktree branch names its conversation.
pub(crate) async fn branches(
    pool: &sqlx::SqlitePool,
    project_id: &str,
) -> Result<Vec<aidaemon_client_protocol::BranchInfo>, String> {
    let folder: Option<String> =
        sqlx::query_scalar("SELECT path FROM work_projects WHERE id = ? AND path IS NOT NULL")
            .bind(project_id)
            .fetch_optional(pool)
            .await
            .map_err(|e| format!("Could not read the project: {e}"))?;
    let folder = folder.ok_or("That project has no folder")?;
    let dir = Path::new(&folder);
    let current = git(dir, &["symbolic-ref", "--short", "-q", "HEAD"])
        .await
        .map(|out| String::from_utf8_lossy(&out).trim().to_string());
    let listed = git(
        dir,
        &[
            "for-each-ref",
            "--sort=-committerdate",
            "--format=%(refname:short)",
            "refs/heads",
        ],
    )
    .await
    .ok_or("That project's folder is not a git repository")?;
    let sessions: Vec<String> =
        sqlx::query_scalar("SELECT session_id FROM session_work_projects WHERE project_id = ?")
            .bind(project_id)
            .fetch_all(pool)
            .await
            .unwrap_or_default();
    let owner = |branch: &str| {
        sessions.iter().find(|session| {
            aidaemon_runtime::tools::cli_agent::conversation_branch_prefix(session)
                .is_some_and(|prefix| branch.starts_with(&prefix))
        })
    };
    let mut branches: Vec<aidaemon_client_protocol::BranchInfo> = String::from_utf8_lossy(&listed)
        .lines()
        .filter(|name| !name.is_empty())
        .map(|name| aidaemon_client_protocol::BranchInfo {
            current: current.as_deref() == Some(name),
            session_id: owner(name).cloned(),
            name: name.to_string(),
        })
        .collect();
    branches.sort_by_key(|branch| !branch.current);
    Ok(branches)
}

/// A guarded git command in an agent-written repository
/// (`aidaemon_client_gateway::git::git`), off the async threads.
pub(crate) async fn git(dir: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let dir = dir.to_path_buf();
    let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    tokio::task::spawn_blocking(move || {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        aidaemon_client_gateway::git::git(&dir, &args)
    })
    .await
    .ok()
    .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_last_check_is_the_last_command_after_the_last_write() {
        let call = |name: &str, id: &str, args: Value| {
            (
                name.to_string(),
                json!({"tool_call_id": id, "name": name, "arguments": args}),
            )
        };
        // Latest first: a test after the edit, and an older build before it.
        let calls = vec![
            call("read_file", "c4", json!({"path": "/tmp/a.rs"})),
            call(
                "terminal",
                "c3",
                json!({"command": "cargo test -q contact"}),
            ),
            call("terminal", "c2", json!({"command": "git status"})),
            call("edit_file", "c1", json!({"path": "/tmp/a.rs"})),
            call("terminal", "c0", json!({"command": "cargo build"})),
        ];
        assert_eq!(
            last_check_call(calls),
            Some(("c3".to_string(), "cargo test -q contact".to_string()))
        );
        // An edit after the last command: nothing checked it yet.
        let unchecked = vec![
            call("write_file", "c2", json!({"path": "/tmp/b.rs"})),
            call("terminal", "c1", json!({"command": "cargo test"})),
        ];
        assert_eq!(last_check_call(unchecked), None);
        // No change at all: nothing to check.
        let read_only = vec![call("terminal", "c1", json!({"command": "ls"}))];
        assert_eq!(last_check_call(read_only), None);
        assert_eq!(exit_code("FAILED\n[exit code: 101]"), Some(101));
        assert_eq!(exit_code("test result: ok"), None);
    }

    #[test]
    fn touched_paths_marks_writes_and_keeps_every_place_worked_in() {
        let p = crate::testing::abs_path;
        let touched = touched_paths([
            (
                "edit_file".to_string(),
                json!({"path": p("/work/acme/src/lib.rs")}),
            ),
            (
                "write_file".to_string(),
                json!({"file_path": p("/work/acme/new.md")}),
            ),
            (
                "terminal".to_string(),
                json!({"working_dir": p("/work/acme")}),
            ),
            (
                "spawn_agent".to_string(),
                json!({"tasks": [{"scope": [p("/work/zeta")]}]}),
            ),
            ("read_file".to_string(), json!({"path": "relative.txt"})),
            ("web_fetch".to_string(), json!({"url": "https://x.invalid"})),
        ]);
        assert_eq!(
            touched.written,
            BTreeSet::from([
                PathBuf::from(p("/work/acme/new.md")),
                PathBuf::from(p("/work/acme/src/lib.rs"))
            ])
        );
        assert_eq!(
            touched.seen,
            vec![
                PathBuf::from(p("/work/acme/src/lib.rs")),
                PathBuf::from(p("/work/acme/new.md")),
                PathBuf::from(p("/work/acme")),
                PathBuf::from(p("/work/zeta")),
            ]
        );
    }

    #[test]
    fn status_and_numstat_parse_renames_deletes_and_untracked() {
        let status = b" M src/a.rs\0R  new.rs\0old.rs\0D  gone.rs\0A  added.rs\0?? notes.md\0";
        assert_eq!(
            parse_status(status),
            vec![
                ("src/a.rs".to_string(), FileStatus::Modified),
                ("new.rs".to_string(), FileStatus::Renamed),
                ("gone.rs".to_string(), FileStatus::Deleted),
                ("added.rs".to_string(), FileStatus::Added),
                ("notes.md".to_string(), FileStatus::Untracked),
            ]
        );
        let numstat = b"2\t1\tsrc/a.rs\x000\t0\t\x00old.rs\x00new.rs\x00-\t-\timg.png\0";
        let counts = parse_numstat(numstat);
        assert_eq!(counts.get("src/a.rs"), Some(&(2, 1)));
        assert_eq!(counts.get("new.rs"), Some(&(0, 0)));
        assert_eq!(counts.get("img.png"), Some(&(0, 0)));
    }

    fn run(dir: &Path, args: &[&str]) {
        let ok = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Alice Rivera")
            .env("GIT_AUTHOR_EMAIL", "alice@example.invalid")
            .env("GIT_COMMITTER_NAME", "Alice Rivera")
            .env("GIT_COMMITTER_EMAIL", "alice@example.invalid")
            .output()
            .expect("git runs")
            .status
            .success();
        assert!(ok, "git {args:?}");
    }

    #[tokio::test]
    async fn a_repository_the_session_wrote_in_shows_its_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("acme-site");
        std::fs::create_dir_all(repo.join("src")).unwrap();
        run(&repo, &["init", "-q", "-b", "main"]);
        std::fs::write(repo.join("src/contact.rs"), "fn send() {}\nfn main() {}\n").unwrap();
        run(&repo, &["add", "."]);
        run(&repo, &["commit", "-q", "-m", "start"]);

        std::fs::write(
            repo.join("src/contact.rs"),
            "fn send() {\n}\nfn main() {}\n",
        )
        .unwrap();
        std::fs::write(repo.join("notes.md"), "a note\n").unwrap();

        let touched = touched_paths([(
            "edit_file".to_string(),
            json!({"path": repo.join("src/contact.rs").to_string_lossy()}),
        )]);
        let changes = changes_for(touched).await.unwrap();
        assert_eq!(changes.repos.len(), 1);
        let found = &changes.repos[0];
        assert_eq!(found.branch.as_deref(), Some("main"));
        assert_eq!(
            found
                .files
                .iter()
                .map(|f| (f.path.as_str(), f.status, f.added, f.removed, f.by_session))
                .collect::<Vec<_>>(),
            vec![
                ("src/contact.rs", FileStatus::Modified, 2, 1, true),
                ("notes.md", FileStatus::Untracked, 1, 0, false),
            ]
        );
        assert!(found.patch.contains("+fn send() {"), "{}", found.patch);
        assert!(found.patch.contains("+++ b/notes.md"), "{}", found.patch);
        assert!(!found.truncated);
    }

    /// A change committed since the session began working shows with its
    /// changes; a commit from before it does not.
    #[tokio::test]
    async fn a_commit_made_while_the_session_worked_is_listed() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("acme-site");
        std::fs::create_dir_all(&repo).unwrap();
        run(&repo, &["init", "-q", "-b", "main"]);
        std::fs::write(repo.join("old.rs"), "fn old() {}\n").unwrap();
        run(&repo, &["add", "."]);
        let ok = std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["commit", "-q", "-m", "before"])
            .env("GIT_AUTHOR_NAME", "Alice Rivera")
            .env("GIT_AUTHOR_EMAIL", "alice@example.invalid")
            .env("GIT_COMMITTER_NAME", "Alice Rivera")
            .env("GIT_COMMITTER_EMAIL", "alice@example.invalid")
            .env("GIT_AUTHOR_DATE", "2001-01-01T00:00:00Z")
            .env("GIT_COMMITTER_DATE", "2001-01-01T00:00:00Z")
            .status()
            .unwrap()
            .success();
        assert!(ok);
        std::fs::write(repo.join("greet.rs"), "fn farewell() {}\n").unwrap();
        run(&repo, &["add", "."]);
        run(&repo, &["commit", "-q", "-m", "Add farewell"]);

        let mut touched = touched_paths([(
            "cli_agent".to_string(),
            json!({"working_dir": repo.to_string_lossy()}),
        )]);
        // Began working in 2020: after the first commit, before the second.
        touched.since_ms = Some(1_577_836_800_000);
        let changes = changes_for(touched).await.unwrap();
        let found = &changes.repos[0];
        assert!(found.files.is_empty());
        assert_eq!(found.commits.len(), 1, "{:?}", found.commits);
        let commit = &found.commits[0];
        assert_eq!(commit.subject, "Add farewell");
        assert_eq!(commit.files, ["greet.rs"]);
        assert!(
            commit.patch.contains("+fn farewell() {}"),
            "{}",
            commit.patch
        );
        assert!(commit.at_ms > 1_577_836_800_000);
    }

    #[tokio::test]
    async fn a_session_outside_any_repository_has_no_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let touched = touched_paths([(
            "write_file".to_string(),
            json!({"path": tmp.path().join("loose.txt").to_string_lossy()}),
        )]);
        assert!(changes_for(touched).await.unwrap().repos.is_empty());
    }

    /// A repository with a conversation's worktree of it: (checkout,
    /// worktree, its branch). The worktree's branch has one commit.
    fn repo_with_conversation_worktree() -> (tempfile::TempDir, PathBuf, PathBuf, String) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("acme")).unwrap();
        let checkout = canonical(&dir.path().join("acme"));
        run(&checkout, &["init", "-q", "-b", "main"]);
        // The product's own git calls (a merge's commit) need an identity,
        // which a CI runner has none of.
        run(&checkout, &["config", "user.name", "Alice Rivera"]);
        run(
            &checkout,
            &["config", "user.email", "alice@example.invalid"],
        );
        // Windows runners check files out with CRLF; keep them byte for byte.
        run(&checkout, &["config", "core.autocrlf", "false"]);
        std::fs::write(checkout.join("README.md"), "acme\n").unwrap();
        run(&checkout, &["add", "."]);
        run(&checkout, &["commit", "-q", "-m", "initial"]);
        let branch = "aidaemon/peer-conv-5a8e1c2b3d4f-3adec2".to_string();
        let worktree = dir.path().join("conv");
        run(
            &checkout,
            &[
                "worktree",
                "add",
                "-q",
                "-b",
                &branch,
                worktree.to_str().unwrap(),
            ],
        );
        let worktree = canonical(&worktree);
        std::fs::write(worktree.join("form.rs"), "fn form() {}\n").unwrap();
        run(&worktree, &["add", "form.rs"]);
        run(&worktree, &["commit", "-q", "-m", "Add the form"]);
        (dir, checkout, worktree, branch)
    }

    #[tokio::test]
    async fn a_conversations_worktree_shows_its_checkout_and_merges_into_it() {
        let (_dir, checkout, worktree, branch) = repo_with_conversation_worktree();
        let touched = Touched {
            seen: vec![worktree.clone()],
            ..Touched::default()
        };
        let changes = changes_for(touched).await.unwrap();
        let repo = &changes.repos[0];
        let of = repo.worktree.clone().expect("a conversation's worktree");
        assert_eq!(of.checkout, checkout.to_string_lossy());
        assert_eq!(of.checkout_branch.as_deref(), Some("main"));
        assert!(!of.merged);

        // Left uncommitted by the agent: committed to the branch, then merged.
        std::fs::write(worktree.join("notes.md"), "left over\n").unwrap();
        merge_into_checkout(worktree.to_str().unwrap(), &branch, &of)
            .await
            .unwrap();
        assert!(checkout.join("form.rs").is_file());
        assert!(checkout.join("notes.md").is_file());
        let after = worktree_of(&worktree, Some(&branch)).await.unwrap();
        assert!(after.merged);
        let again = merge_into_checkout(worktree.to_str().unwrap(), &branch, &after)
            .await
            .unwrap_err();
        assert!(again.message.contains("already merged"), "{again:?}");
        assert!(!again.checkout_changes);
    }

    #[tokio::test]
    async fn a_merge_the_checkouts_own_changes_block_says_so() {
        let (_dir, checkout, worktree, branch) = repo_with_conversation_worktree();
        std::fs::write(worktree.join("README.md"), "from the conversation\n").unwrap();
        run(&worktree, &["commit", "-q", "-am", "Edit the readme"]);
        // Another conversation's edit, uncommitted in the shared checkout.
        std::fs::write(checkout.join("README.md"), "uncommitted elsewhere\n").unwrap();
        let of = worktree_of(&worktree, Some(&branch)).await.unwrap();
        let refused = merge_into_checkout(worktree.to_str().unwrap(), &branch, &of)
            .await
            .unwrap_err();
        assert!(refused.checkout_changes, "{refused:?}");
        assert_eq!(
            std::fs::read_to_string(checkout.join("README.md")).unwrap(),
            "uncommitted elsewhere\n",
            "the checkout's own change is left alone"
        );
    }

    #[tokio::test]
    async fn a_conflicting_merge_is_undone_and_names_the_files() {
        let (_dir, checkout, worktree, branch) = repo_with_conversation_worktree();
        std::fs::write(worktree.join("README.md"), "from the conversation\n").unwrap();
        run(&worktree, &["commit", "-q", "-am", "Edit the readme"]);
        std::fs::write(checkout.join("README.md"), "from the owner\n").unwrap();
        run(&checkout, &["commit", "-q", "-am", "Owner's edit"]);
        let of = worktree_of(&worktree, Some(&branch)).await.unwrap();
        let refused = merge_into_checkout(worktree.to_str().unwrap(), &branch, &of)
            .await
            .unwrap_err();
        assert!(refused.message.contains("README.md"), "{refused:?}");
        assert!(!refused.checkout_changes);
        assert_eq!(
            std::fs::read_to_string(checkout.join("README.md")).unwrap(),
            "from the owner\n",
            "the merge was undone"
        );
        assert!(
            git(&checkout, &["rev-parse", "-q", "--verify", "MERGE_HEAD"])
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn checking_out_moves_the_branch_into_the_checkout() {
        let (_dir, checkout, worktree, branch) = repo_with_conversation_worktree();
        let of = worktree_of(&worktree, Some(&branch)).await.unwrap();
        // Refused while the checkout has uncommitted changes.
        std::fs::write(checkout.join("README.md"), "unsaved\n").unwrap();
        assert!(
            check_out_into(worktree.to_str().unwrap(), &branch, &of)
                .await
                .unwrap_err()
                .contains("uncommitted")
        );
        run(&checkout, &["checkout", "--", "README.md"]);
        check_out_into(worktree.to_str().unwrap(), &branch, &of)
            .await
            .unwrap();
        assert!(!worktree.exists());
        assert!(checkout.join("form.rs").is_file());
        let on = git(&checkout, &["symbolic-ref", "--short", "HEAD"])
            .await
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&on).trim(), branch);
    }

    #[test]
    fn the_worktree_listing_names_the_folder_a_branch_is_out_in() {
        let listing = "worktree /w/acme\nHEAD a\nbranch refs/heads/main\n\n\
                       worktree /c/conv\nHEAD b\nbranch refs/heads/aidaemon/peer-conv-x-1\n";
        assert_eq!(
            worktree_for_branch(listing, |b| b.starts_with("aidaemon/peer-conv-x-")).as_deref(),
            Some("/c/conv")
        );
        assert_eq!(worktree_for_branch(listing, |b| b == "other"), None);
    }

    #[tokio::test]
    async fn a_deleted_conversations_worktree_goes_and_its_unmerged_branch_stays() {
        let (_dir, checkout, worktree, branch) = repo_with_conversation_worktree();
        let pool = sqlx::SqlitePool::connect("sqlite::memory:").await.unwrap();
        for sql in [
            "CREATE TABLE work_projects (id TEXT PRIMARY KEY, path TEXT)",
            "CREATE TABLE session_work_projects (session_id TEXT, project_id TEXT)",
        ] {
            sqlx::query(sql).execute(&pool).await.unwrap();
        }
        sqlx::query("INSERT INTO work_projects VALUES ('p1', ?)")
            .bind(checkout.to_string_lossy().into_owned())
            .execute(&pool)
            .await
            .unwrap();
        // The branch is named for this session (its id's last twelve).
        sqlx::query("INSERT INTO session_work_projects VALUES ('app:synthetic5a8e1c2b3d4f', 'p1')")
            .execute(&pool)
            .await
            .unwrap();
        std::fs::write(worktree.join("left.md"), "uncommitted\n").unwrap();
        let (found, of) = conversation_worktree_of(&pool, "app:synthetic5a8e1c2b3d4f")
            .await
            .expect("its worktree is found by its project");
        assert_eq!(found, worktree);
        release_worktree(&found, &of, "deleted").await;
        assert!(!worktree.exists());
        // Its commit and its left-over file are kept on the branch.
        let files = git(&checkout, &["ls-tree", "--name-only", &branch])
            .await
            .unwrap();
        let files = String::from_utf8_lossy(&files);
        assert!(
            files.contains("form.rs") && files.contains("left.md"),
            "{files}"
        );
    }

    #[tokio::test]
    async fn an_unfinished_agent_run_keeps_its_conversation_in_use() {
        let pool = sqlx::SqlitePool::connect("sqlite::memory:").await.unwrap();
        // No record to read: in use, so nothing is released under an agent.
        assert!(has_unfinished_agent_run(&pool, "app:synthetic-a").await);
        sqlx::query("CREATE TABLE cli_agent_invocations (session_id TEXT, completed_at TEXT)")
            .execute(&pool)
            .await
            .unwrap();
        assert!(!has_unfinished_agent_run(&pool, "app:synthetic-a").await);
        sqlx::query("INSERT INTO cli_agent_invocations VALUES ('app:synthetic-a', NULL)")
            .execute(&pool)
            .await
            .unwrap();
        assert!(has_unfinished_agent_run(&pool, "app:synthetic-a").await);
        sqlx::query("UPDATE cli_agent_invocations SET completed_at = 'done'")
            .execute(&pool)
            .await
            .unwrap();
        assert!(!has_unfinished_agent_run(&pool, "app:synthetic-a").await);
    }

    #[tokio::test]
    async fn an_archived_conversations_worktree_goes_once_its_run_ends() {
        let (_dir, checkout, worktree, branch) = repo_with_conversation_worktree();
        let session = "app:synthetic5a8e1c2b3d4f";
        let pool = sqlx::SqlitePool::connect("sqlite::memory:").await.unwrap();
        for sql in [
            "CREATE TABLE session_channels (session_id TEXT, archived INTEGER)",
            "CREATE TABLE work_projects (id TEXT, path TEXT)",
            "CREATE TABLE session_work_projects (session_id TEXT, project_id TEXT)",
            "CREATE TABLE cli_agent_invocations (session_id TEXT, completed_at TEXT)",
        ] {
            sqlx::query(sql).execute(&pool).await.unwrap();
        }
        sqlx::query("INSERT INTO session_channels VALUES (?, 1)")
            .bind(session)
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query("INSERT INTO work_projects VALUES ('p1', ?)")
            .bind(checkout.to_string_lossy().to_string())
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query("INSERT INTO session_work_projects VALUES (?, 'p1')")
            .bind(session)
            .execute(&pool)
            .await
            .unwrap();
        // Archived while its agent still works: kept.
        sqlx::query("INSERT INTO cli_agent_invocations VALUES (?, NULL)")
            .bind(session)
            .execute(&pool)
            .await
            .unwrap();
        assert_eq!(release_archived_worktrees(&pool).await, 0);
        assert!(worktree.is_dir());
        // The run ended (or was closed as stale): released, branch kept.
        sqlx::query("UPDATE cli_agent_invocations SET completed_at = 'done'")
            .execute(&pool)
            .await
            .unwrap();
        assert_eq!(release_archived_worktrees(&pool).await, 1);
        assert!(!worktree.exists());
        assert!(
            git(&checkout, &["rev-parse", "--verify", "-q", &branch])
                .await
                .is_some()
        );
        assert_eq!(release_archived_worktrees(&pool).await, 0);
    }
}
