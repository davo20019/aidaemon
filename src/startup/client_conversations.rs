//! What the other conversations of a project are doing, for a coding agent's
//! `list_conversations` call and the line a lead run starts with
//! ([`aidaemon_coding_agents::conversations`]).
//!
//! The answer comes from the daemon's own records, never from another
//! conversation's agent:
//! - which conversations: the owner's own app conversations placed in the
//!   project (not shared, not archived, not a sub-agent's session);
//! - whether each is working: a run kept as running (`client_runs`);
//! - what each changed, by where it works:
//!   - its own worktree: its branch since it left the checkout's history,
//!     plus what is uncommitted there (git);
//!   - the project's shared folder: the folder's uncommitted changes,
//!     each credited to the conversation whose runs changed that file (the
//!     run records' `edited`, taken from the agent's edits and a snapshot of
//!     the folder around each run). A change no run made is listed as
//!     unattributed: the owner's, a terminal's, or older.
//! - its label: the owner's name for it, else the start of the first message
//!   the owner typed to it.
//!
//! Git runs read-only (`GIT_OPTIONAL_LOCKS=0`, the gateway's guarded git):
//! other conversations may be working in these folders.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use aidaemon_coding_agents::conversations::{
    Changed, ConversationStatus, ConversationsQuery, OtherWork, Overlap, OverlapKind, OwnWork,
    ProjectConversations, ResourceKey, SiblingWork, Workspace,
};
use aidaemon_work::traits::DEFAULT_PROJECT_ID;
use async_trait::async_trait;
use serde_json::Value;

use super::client_changes::{canonical, conversation_worktree_dir, git, merged_into, repo_root};

/// Conversations listed in full at most; the rest are counted.
const SHOWN: usize = 8;
/// Changed files listed per conversation at most.
const FILES_SHOWN: usize = 20;
/// Overlaps listed per conversation at most.
const OVERLAPS_SHOWN: usize = 10;
/// Unattributed shared-folder changes listed at most.
const UNATTRIBUTED_SHOWN: usize = 20;
/// A label's length, as the app's own conversation titles.
const LABEL_CHARS: usize = 60;
/// The longer start of the owner's request shown where work overlaps.
const REQUEST_CHARS: usize = 120;
/// Run records read for the conversations asked about, newest first.
const RUNS_READ: i64 = 2000;

/// The daemon's answer to `list_conversations`, from its database and git.
pub(crate) struct ProjectConversationsPort {
    pool: sqlx::SqlitePool,
}

impl ProjectConversationsPort {
    pub(crate) fn new(pool: sqlx::SqlitePool) -> Self {
        Self { pool }
    }
}

#[async_trait]
impl ProjectConversations for ProjectConversationsPort {
    async fn other_work(
        &self,
        session_id: &str,
        query: &ConversationsQuery,
    ) -> Result<OtherWork, String> {
        other_work(&self.pool, session_id, query).await
    }

    async fn start_line(&self, session_id: &str) -> Option<String> {
        let work = other_work(&self.pool, session_id, &ConversationsQuery::default())
            .await
            .ok()?;
        start_line(&work)
    }
}

/// Who made the uncommitted changes in the project folder of conversation
/// `session_id` (one with its own worktree), for the owner when they are in
/// the way of a merge: each file with the conversation credited with it, or
/// none. `None` when nothing could be told.
pub(crate) async fn shared_folder_owners(
    pool: &sqlx::SqlitePool,
    session_id: &str,
) -> Option<String> {
    let work = other_work(pool, session_id, &ConversationsQuery::default())
        .await
        .ok()?;
    let mut lines = Vec::new();
    for conversation in &work.conversations {
        if !matches!(conversation.workspace, Workspace::SharedFolder { .. }) {
            continue;
        }
        let files: Vec<&str> = conversation
            .changed
            .iter()
            .filter(|c| c.uncommitted)
            .map(|c| c.path.as_str())
            .collect();
        if files.is_empty() {
            continue;
        }
        // Only "working now" is known here: whether an idle one waits on the
        // owner's answer is the runtime's (its team trees), so nothing more
        // is claimed.
        let state = match conversation.status {
            ConversationStatus::Running => ", working now",
            ConversationStatus::WaitingOnOwner | ConversationStatus::Idle => "",
        };
        lines.push(format!(
            "{} (conversation \"{}\"{state})",
            files.join(", "),
            conversation.label
        ));
    }
    if !work.unattributed.is_empty() {
        lines.push(format!(
            "{} (no conversation made these: yours, a terminal's, or older)",
            work.unattributed.join(", ")
        ));
    }
    (!lines.is_empty()).then(|| format!("The changes there: {}.", lines.join("; ")))
}

/// The line a lead run starts with when other conversations of its project
/// are working or hold changes not yet integrated; `None` when none do.
fn start_line(work: &OtherWork) -> Option<String> {
    let running = work
        .conversations
        .iter()
        .filter(|c| c.status == ConversationStatus::Running)
        .count();
    let holding = work
        .conversations
        .iter()
        .filter(|c| c.changed_total > 0)
        .count();
    if running == 0 && holding == 0 && work.unattributed.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    if running > 0 {
        parts.push(format!("{running} running"));
    }
    if holding > 0 {
        parts.push(format!("{holding} with changes not yet integrated"));
    }
    let mut line = if parts.is_empty() {
        "[AIDaemon: other conversations of the owner work in this project.".to_string()
    } else {
        format!(
            "[AIDaemon: other conversations of the owner work in this project ({}).",
            parts.join(", ")
        )
    };
    if !work.unattributed.is_empty() {
        line.push_str(&format!(
            " The project's folder also has {} uncommitted change(s) no conversation made.",
            work.unattributed.len()
        ));
    }
    line.push_str(
        " Call `list_conversations` to see what they changed before you integrate, push, \
         publish, deploy, or remove changes you did not make.]",
    );
    Some(line)
}

/// A project with a folder.
struct ProjectRow {
    id: String,
    name: String,
    folder: PathBuf,
}

/// What one conversation's run records say.
#[derive(Default)]
struct Runs {
    /// Files its runs changed, as full canonical paths.
    edited: BTreeSet<PathBuf>,
    running: bool,
    /// A run a restart cut off: its record may miss changes.
    cut_off: bool,
}

/// One conversation's work as git and its runs say.
struct Work {
    workspace: Workspace,
    /// Changed paths relative to the project, and whether uncommitted.
    changed: BTreeMap<String, bool>,
}

async fn other_work(
    pool: &sqlx::SqlitePool,
    session_id: &str,
    query: &ConversationsQuery,
) -> Result<OtherWork, String> {
    let project = project_of(pool, session_id).await?;
    let (mut listed, mut not_shown) = members(pool, &project.id, session_id).await;
    let latest = latest_activity(pool, &listed).await;
    if let Some(wanted) = &query.conversation_id {
        if !listed.iter().any(|(id, _)| id == wanted) {
            return Err(format!(
                "`{wanted}` is not one of the owner's other conversations in this project"
            ));
        }
        not_shown += listed.len() - 1;
        listed.retain(|(id, _)| id == wanted);
    }
    let mut sessions: Vec<String> = listed.iter().map(|(id, _)| id.clone()).collect();
    sessions.push(session_id.to_string());
    let runs = runs_of(pool, &sessions).await;
    let firsts = first_owner_messages(pool, &sessions).await;

    // The shared folder's uncommitted changes, by full path.
    let top = repo_root(&project.folder).await;
    let shared_dirty: BTreeSet<PathBuf> = match &top {
        Some(top) => uncommitted(top).await,
        None => BTreeSet::new(),
    };
    let mut attributed: BTreeSet<PathBuf> = BTreeSet::new();
    let mut works: HashMap<String, Work> = HashMap::new();
    for session in &sessions {
        let own_runs = runs.get(session);
        let work = work_of(
            &project,
            top.as_deref(),
            session,
            own_runs,
            &shared_dirty,
            &mut attributed,
        )
        .await;
        works.insert(session.clone(), work);
    }
    let unattributed: Vec<String> = shared_dirty
        .iter()
        .filter(|path| !attributed.contains(*path))
        .filter_map(|path| relative(&project.folder, path))
        .take(UNATTRIBUTED_SHOWN)
        .collect();

    let mine = works.remove(session_id).unwrap_or(Work {
        workspace: Workspace::SharedFolder {
            folder: project.folder.to_string_lossy().into_owned(),
        },
        changed: BTreeMap::new(),
    });
    let key = |path: &str| ResourceKey::project_path(&project.id, path);
    let mut asked: Vec<ResourceKey> = mine.changed.keys().filter_map(|p| key(p)).collect();
    let asked_paths: Vec<ResourceKey> = query
        .paths
        .iter()
        .filter_map(|path| {
            let path = Path::new(path);
            if path.is_absolute() {
                relative(&project.folder, &canonical(path))
            } else {
                Some(path.to_string_lossy().into_owned())
            }
        })
        .filter_map(|path| key(&path))
        .collect();
    asked.extend(asked_paths.iter().cloned());

    let mut conversations: Vec<SiblingWork> = listed
        .into_iter()
        .map(|(id, title)| {
            let work = works.remove(&id).unwrap_or(Work {
                workspace: Workspace::SharedFolder {
                    folder: project.folder.to_string_lossy().into_owned(),
                },
                changed: BTreeMap::new(),
            });
            let own_runs = runs.get(&id);
            let overlap = overlaps(&work, &asked, &key);
            let first = firsts.get(&id);
            let label = title
                .filter(|t| !t.trim().is_empty())
                .or_else(|| first.map(|text| preview(text, LABEL_CHARS)))
                .map(|label| one_line(&label))
                .unwrap_or_else(|| "(no message yet)".to_string());
            let request = (!overlap.is_empty())
                .then(|| first.map(|text| one_line(&preview(text, REQUEST_CHARS))))
                .flatten()
                .filter(|request| *request != label);
            SiblingWork {
                status: if own_runs.is_some_and(|r| r.running) {
                    ConversationStatus::Running
                } else {
                    ConversationStatus::Idle
                },
                // The runtime fills it from the conversation's setting.
                agent: None,
                workspace: work.workspace,
                changed_total: work.changed.len(),
                changed: work
                    .changed
                    .iter()
                    .take(FILES_SHOWN)
                    .map(|(path, uncommitted)| Changed {
                        path: path.clone(),
                        uncommitted: *uncommitted,
                    })
                    .collect(),
                overlap,
                incomplete: own_runs.is_some_and(|r| r.cut_off),
                request,
                label,
                conversation_id: id,
            }
        })
        .collect();
    // Only those whose name holds the one asked for, ignoring case (a
    // search the lead asked for by name, not a decision on the words).
    if let Some(name) = query
        .name
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        let name = name.to_lowercase();
        let before = conversations.len();
        conversations.retain(|c| c.label.to_lowercase().contains(&name));
        not_shown += before - conversations.len();
    }
    // Those whose work meets the caller's first, then the working ones,
    // then those holding changes, then the most recently active.
    conversations.sort_by_key(|c| {
        (
            c.overlap.is_empty(),
            c.status != ConversationStatus::Running,
            c.changed_total == 0,
            std::cmp::Reverse(latest.get(&c.conversation_id).copied().unwrap_or(0)),
        )
    });
    if conversations.len() > SHOWN {
        not_shown += conversations.len() - SHOWN;
        conversations.truncate(SHOWN);
    }
    Ok(OtherWork {
        project: project.name,
        you: OwnWork {
            workspace: mine.workspace,
            changed: mine
                .changed
                .iter()
                .take(FILES_SHOWN)
                .map(|(path, uncommitted)| Changed {
                    path: path.clone(),
                    uncommitted: *uncommitted,
                })
                .collect(),
        },
        conversations,
        not_shown,
        unattributed,
    })
}

/// Where `work`'s changes meet the caller's (`asked`: its changes and the
/// paths it named).
fn overlaps(
    work: &Work,
    asked: &[ResourceKey],
    key: &impl Fn(&str) -> Option<ResourceKey>,
) -> Vec<Overlap> {
    let mut found = Vec::new();
    for path in work.changed.keys() {
        let Some(theirs) = key(path) else { continue };
        let kind = if asked.contains(&theirs) {
            OverlapKind::SameFile
        } else if asked.iter().any(|mine| mine.overlaps(&theirs)) {
            OverlapKind::SameFolder
        } else {
            continue;
        };
        found.push(Overlap {
            path: path.clone(),
            kind,
        });
        if found.len() >= OVERLAPS_SHOWN {
            break;
        }
    }
    found
}

/// Conversation `session_id`'s project, when it has a folder.
async fn project_of(pool: &sqlx::SqlitePool, session_id: &str) -> Result<ProjectRow, String> {
    let row: Option<(String, String, Option<String>)> = sqlx::query_as(
        "SELECT p.id, p.name, p.path FROM session_work_projects s \
         JOIN work_projects p ON p.id = s.project_id WHERE s.session_id = ?",
    )
    .bind(session_id)
    .fetch_optional(pool)
    .await
    .map_err(|e| format!("Could not read this conversation's project: {e}"))?;
    match row {
        Some((id, name, Some(path))) if id != DEFAULT_PROJECT_ID => Ok(ProjectRow {
            id,
            name,
            folder: canonical(Path::new(&path)),
        }),
        _ => Err(
            "This conversation is not in a project with a folder, so there are no other \
             conversations of its project to compare with."
                .to_string(),
        ),
    }
}

/// A session placed in a project: its id, channel kind, whether shared,
/// whether archived, and the owner's name for it.
type MemberRow = (
    String,
    Option<String>,
    Option<i64>,
    Option<i64>,
    Option<String>,
);

/// The owner's own app conversations of project `project_id` other than
/// `caller` (id, the owner's name for it), and how many other sessions of
/// the project are left out.
async fn members(
    pool: &sqlx::SqlitePool,
    project_id: &str,
    caller: &str,
) -> (Vec<(String, Option<String>)>, usize) {
    let rows: Vec<MemberRow> = sqlx::query_as(
        "SELECT s.session_id, c.channel_name, c.shared, c.archived, c.title \
             FROM session_work_projects s \
             LEFT JOIN session_channels c ON c.session_id = s.session_id \
             WHERE s.project_id = ?",
    )
    .bind(project_id)
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    let mut listed = Vec::new();
    let mut left_out = 0;
    for (id, channel, shared, archived, title) in rows {
        if id == caller || archived.unwrap_or(0) != 0 {
            continue;
        }
        // `channel_name` is the stored kind of the session's channel;
        // `/sub/` marks a sub-agent's session id (machine format,
        // `aidaemon_agents`).
        let owners_app =
            channel.as_deref() == Some("app") && shared.unwrap_or(0) == 0 && !id.contains("/sub/");
        if owners_app {
            listed.push((id, title));
        } else {
            left_out += 1;
        }
    }
    (listed, left_out)
}

/// What the run records of `sessions` say, by session.
async fn runs_of(pool: &sqlx::SqlitePool, sessions: &[String]) -> HashMap<String, Runs> {
    let mut by_session: HashMap<String, Runs> = HashMap::new();
    if sessions.is_empty() {
        return by_session;
    }
    let marks = vec!["?"; sessions.len()].join(", ");
    let sql = format!(
        "SELECT session_id, data FROM client_runs WHERE session_id IN ({marks}) \
         ORDER BY ended_at_ms DESC LIMIT {RUNS_READ}"
    );
    let mut q = sqlx::query_as::<_, (String, String)>(sqlx::AssertSqlSafe(sql));
    for session in sessions {
        q = q.bind(session);
    }
    for (session, data) in q.fetch_all(pool).await.unwrap_or_default() {
        let Ok(run) = serde_json::from_str::<Value>(&data) else {
            continue;
        };
        let entry = by_session.entry(session).or_default();
        // The record's own fields (`RunSummary`), a format the daemon writes.
        if run.get("ended_at_ms").is_none_or(Value::is_null) {
            entry.running = true;
        }
        if run.get("reason").and_then(Value::as_str) == Some(super::client_runs::CUT_OFF_REASON) {
            entry.cut_off = true;
        }
        for path in run
            .get("edited")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            entry.edited.insert(canonical(Path::new(path)));
        }
    }
    by_session
}

/// The first message the owner typed in the app to each of `sessions`:
/// the owner's role, sent from the app, not a mandate's, not the daemon
/// going on after a run (an internal continuation). Fields and values of
/// the stored `user_message` (a format the daemon writes).
/// The latest event of each of `listed`, by event id (which only grows):
/// how recently each was active.
async fn latest_activity(
    pool: &sqlx::SqlitePool,
    listed: &[(String, Option<String>)],
) -> HashMap<String, i64> {
    if listed.is_empty() {
        return HashMap::new();
    }
    let marks = vec!["?"; listed.len()].join(", ");
    let sql = format!(
        "SELECT session_id, MAX(id) FROM events WHERE session_id IN ({marks}) GROUP BY session_id"
    );
    let mut q = sqlx::query_as::<_, (String, i64)>(sqlx::AssertSqlSafe(sql));
    for (session, _) in listed {
        q = q.bind(session);
    }
    q.fetch_all(pool)
        .await
        .unwrap_or_default()
        .into_iter()
        .collect()
}

async fn first_owner_messages(
    pool: &sqlx::SqlitePool,
    sessions: &[String],
) -> HashMap<String, String> {
    if sessions.is_empty() {
        return HashMap::new();
    }
    let marks = vec!["?"; sessions.len()].join(", ");
    let sql = format!(
        "SELECT e.session_id, json_extract(e.data, '$.content') FROM events e JOIN \
         (SELECT MIN(id) AS id FROM events \
          WHERE event_type = 'user_message' AND session_id IN ({marks}) \
            AND json_extract(data, '$.user_role') = 'owner' \
            AND json_extract(data, '$.platform') = 'app' \
            AND json_extract(data, '$.execution_origin') IS NULL \
            AND NOT EXISTS (SELECT 1 FROM json_each(data, '$.annotations') \
                            WHERE json_extract(value, '$.type') = 'internal_continuation') \
          GROUP BY session_id) m ON e.id = m.id"
    );
    let mut q = sqlx::query_as::<_, (String, Option<String>)>(sqlx::AssertSqlSafe(sql));
    for session in sessions {
        q = q.bind(session);
    }
    q.fetch_all(pool)
        .await
        .unwrap_or_default()
        .into_iter()
        .filter_map(|(id, text)| Some((id, text?)))
        .collect()
}

/// Conversation `session`'s work: in its own worktree, or its share of the
/// project folder's uncommitted changes (`shared_dirty`, those it is
/// credited with added to `attributed`).
async fn work_of(
    project: &ProjectRow,
    top: Option<&Path>,
    session: &str,
    runs: Option<&Runs>,
    shared_dirty: &BTreeSet<PathBuf>,
    attributed: &mut BTreeSet<PathBuf>,
) -> Work {
    let folder_text = project.folder.to_string_lossy().into_owned();
    let mut changed = BTreeMap::new();
    let Some(top) = top else {
        // No version control: what its runs changed in the folder.
        for path in runs.into_iter().flat_map(|r| r.edited.iter()) {
            if let Some(rel) = relative(&project.folder, path) {
                changed.insert(rel, true);
            }
        }
        return Work {
            workspace: Workspace::Untracked {
                folder: folder_text,
            },
            changed,
        };
    };
    if let Some(worktree) = conversation_worktree_dir(&project.folder, session).await {
        let branch = git(&worktree, &["symbolic-ref", "--short", "-q", "HEAD"])
            .await
            .map(|out| String::from_utf8_lossy(&out).trim().to_string())
            .unwrap_or_default();
        let integrated = !branch.is_empty() && merged_into(top, &branch).await;
        let ahead = git(top, &["rev-list", "--count", &format!("HEAD..{branch}")])
            .await
            .and_then(|out| String::from_utf8_lossy(&out).trim().parse().ok())
            .unwrap_or(0);
        if !integrated && !branch.is_empty() {
            // Three dots: from where it left the checkout's history.
            let names = git(
                top,
                &["diff", "--name-only", "-z", &format!("HEAD...{branch}")],
            )
            .await
            .unwrap_or_default();
            for name in names.split(|b| *b == 0).filter(|n| !n.is_empty()) {
                let path = top.join(String::from_utf8_lossy(name).as_ref());
                if let Some(rel) = relative(&project.folder, &path) {
                    changed.insert(rel, false);
                }
            }
        }
        // Uncommitted in the worktree, read as the same files of the
        // checkout.
        for path in uncommitted(&worktree).await {
            let in_checkout = path
                .strip_prefix(&worktree)
                .map(|rest| top.join(rest))
                .unwrap_or(path);
            if let Some(rel) = relative(&project.folder, &in_checkout) {
                changed.insert(rel, true);
            }
        }
        return Work {
            workspace: Workspace::OwnCopy {
                folder: worktree.to_string_lossy().into_owned(),
                branch,
                ahead,
                integrated,
            },
            changed,
        };
    }
    // The shared folder: its uncommitted changes this conversation's runs
    // made.
    if let Some(runs) = runs {
        for path in shared_dirty.intersection(&runs.edited) {
            attributed.insert(path.clone());
            if let Some(rel) = relative(&project.folder, path) {
                changed.insert(rel, true);
            }
        }
    }
    Work {
        workspace: Workspace::SharedFolder {
            folder: folder_text,
        },
        changed,
    }
}

/// The uncommitted changes (untracked files too) of the git work tree at
/// `dir`, as full canonical paths.
async fn uncommitted(dir: &Path) -> BTreeSet<PathBuf> {
    let Some(top) = repo_root(dir).await else {
        return BTreeSet::new();
    };
    let status = git(
        &top,
        &["status", "--porcelain=v1", "-z", "--untracked-files=all"],
    )
    .await
    .unwrap_or_default();
    aidaemon_client_gateway::git::parse_status(&status)
        .into_iter()
        .map(|(path, _)| top.join(path))
        .collect()
}

/// `path` relative to `root`, `/`-separated, when it is inside it.
fn relative(root: &Path, path: &Path) -> Option<String> {
    let path = canonical(path);
    let rest = path.strip_prefix(root).ok()?;
    let parts: Vec<String> = rest
        .components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect();
    (!parts.is_empty()).then(|| parts.join("/"))
}

/// The start of what the owner typed (not the note about a file sent with
/// it), at most `chars` long, as the app titles a conversation.
fn preview(text: &str, chars: usize) -> String {
    let words = aidaemon_channels::attachments::title_words(text);
    aidaemon_channels::presentation::word_preview(words.trim(), chars)
}

/// `text` on one line, with no control characters.
fn one_line(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sibling(status: ConversationStatus, changed_total: usize) -> SiblingWork {
        SiblingWork {
            conversation_id: "app:x".into(),
            label: "x".into(),
            status,
            agent: None,
            workspace: Workspace::SharedFolder {
                folder: "/w/p".into(),
            },
            changed: Vec::new(),
            changed_total,
            overlap: Vec::new(),
            incomplete: false,
            request: None,
        }
    }

    fn work(conversations: Vec<SiblingWork>, unattributed: Vec<String>) -> OtherWork {
        OtherWork {
            project: "p".into(),
            you: OwnWork {
                workspace: Workspace::SharedFolder {
                    folder: "/w/p".into(),
                },
                changed: Vec::new(),
            },
            conversations,
            not_shown: 0,
            unattributed,
        }
    }

    #[test]
    fn a_run_starts_with_a_line_only_when_others_have_work() {
        assert_eq!(
            start_line(&work(
                vec![sibling(ConversationStatus::Idle, 0)],
                Vec::new()
            )),
            None
        );
        let line = start_line(&work(
            vec![
                sibling(ConversationStatus::Running, 0),
                sibling(ConversationStatus::Idle, 2),
            ],
            Vec::new(),
        ))
        .unwrap();
        assert!(line.contains("1 running, 1 with changes not yet integrated"));
        assert!(line.contains("`list_conversations`"));
        let line = start_line(&work(Vec::new(), vec!["src/a.rs".into()])).unwrap();
        assert!(line.contains("1 uncommitted change(s) no conversation made"));
    }

    #[test]
    fn overlaps_name_the_same_file_and_files_in_a_named_folder() {
        let key = |path: &str| ResourceKey::project_path("p", path);
        let theirs = Work {
            workspace: Workspace::SharedFolder {
                folder: "/w/p".into(),
            },
            changed: BTreeMap::from([
                ("src/greet.py".to_string(), true),
                ("src/numbers.py".to_string(), true),
                ("README.md".to_string(), true),
            ]),
        };
        let asked = vec![key("src/greet.py").unwrap(), key("src").unwrap()];
        let found = overlaps(&theirs, &asked, &key);
        assert_eq!(
            found,
            vec![
                Overlap {
                    path: "src/greet.py".into(),
                    kind: OverlapKind::SameFile
                },
                Overlap {
                    path: "src/numbers.py".into(),
                    kind: OverlapKind::SameFolder
                },
            ]
        );
    }

    fn run_git(dir: &Path, args: &[&str]) {
        let ok = std::process::Command::new("git")
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
            ])
            .args(args)
            .current_dir(dir)
            .output()
            .unwrap()
            .status
            .success();
        assert!(ok, "git {args:?}");
    }

    #[tokio::test]
    async fn the_shared_folders_changes_are_credited_to_the_conversations_that_made_them() {
        use crate::traits::StateStore;
        use crate::traits::store_prelude::*;
        let harness = crate::testing::setup_test_agent(crate::testing::MockProvider::new())
            .await
            .unwrap();
        let (state, pool) = (harness.state.clone(), harness.state.pool());
        let repo = tempfile::tempdir().unwrap();
        let root = canonical(repo.path());
        std::fs::create_dir(root.join("src")).unwrap();
        std::fs::write(root.join("src/a.py"), "a = 1\n").unwrap();
        std::fs::write(root.join("src/b.py"), "b = 1\n").unwrap();
        run_git(&root, &["init", "-q", "-b", "main"]);
        run_git(&root, &["add", "-A"]);
        run_git(&root, &["commit", "-qm", "start"]);
        let project = super::super::client_projects::create(
            state.as_ref() as &dyn StateStore,
            "Acme coordtest",
            Some(&root.to_string_lossy()),
            false,
        )
        .await
        .unwrap();
        // Three of the owner's app conversations and a bot's chat, all in
        // the project.
        for (session, channel) in [
            ("app:synthetic-a", "app"),
            ("app:synthetic-b", "app"),
            ("app:synthetic-me", "app"),
            ("telegram:synthetic-user-1", "telegram:telegram_bot"),
        ] {
            state.save_session_channel(session, channel).await.unwrap();
            super::super::client_projects::place(
                state.as_ref() as &dyn StateStore,
                session,
                Some(&project.id),
            )
            .await
            .unwrap();
        }
        let said = |session: &str, text: &str, origin: Option<&str>| {
            let data = serde_json::json!({
                "content": text, "user_role": "owner", "platform": "app",
                "execution_origin": origin, "annotations": [],
            });
            (session.to_string(), data.to_string())
        };
        for (session, data) in [
            said("app:synthetic-a", "Add a greeting to a.py", None),
            // A mandate's prompt is not what the owner typed.
            said("app:synthetic-b", "Mandate check-in", Some("mandate")),
            said("app:synthetic-b", "Tidy b.py", None),
        ] {
            sqlx::query(
                "INSERT INTO events (session_id, event_type, data, created_at) \
                 VALUES (?, 'user_message', ?, datetime('now'))",
            )
            .bind(session)
            .bind(data)
            .execute(&pool)
            .await
            .unwrap();
        }
        // A is working on a.py; this conversation changed b.py; c.py is
        // nobody's.
        let a_py = root.join("src/a.py").to_string_lossy().into_owned();
        let b_py = root.join("src/b.py").to_string_lossy().into_owned();
        for (run, session, ended, edited) in [
            ("r1", "app:synthetic-a", None, a_py.clone()),
            ("r2", "app:synthetic-me", Some(5), b_py.clone()),
        ] {
            sqlx::query(
                "INSERT INTO client_runs (run_id, session_id, ended_at_ms, data) VALUES (?, ?, 0, ?)",
            )
            .bind(run)
            .bind(session)
            .bind(serde_json::json!({"ended_at_ms": ended, "edited": [edited]}).to_string())
            .execute(&pool)
            .await
            .unwrap();
        }
        std::fs::write(root.join("src/a.py"), "a = 2\n").unwrap();
        std::fs::write(root.join("src/b.py"), "b = 2\n").unwrap();
        std::fs::write(root.join("src/c.py"), "c = 1\n").unwrap();

        let work = other_work(
            &pool,
            "app:synthetic-me",
            &ConversationsQuery {
                conversation_id: None,
                paths: vec!["src/a.py".into()],
                name: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(work.project, "Acme coordtest");
        assert_eq!(
            work.you.changed,
            vec![Changed {
                path: "src/b.py".into(),
                uncommitted: true
            }]
        );
        // The bot's chat is counted, not shown.
        assert_eq!(work.not_shown, 1);
        assert_eq!(work.unattributed, vec!["src/c.py".to_string()]);
        let a = &work.conversations[0];
        assert_eq!(a.conversation_id, "app:synthetic-a");
        assert_eq!(a.label, "Add a greeting to a.py");
        assert_eq!(a.status, ConversationStatus::Running);
        assert_eq!(
            a.overlap,
            vec![Overlap {
                path: "src/a.py".into(),
                kind: OverlapKind::SameFile
            }]
        );
        let b = &work.conversations[1];
        assert_eq!(b.label, "Tidy b.py");
        assert_eq!(b.status, ConversationStatus::Idle);
        assert!(b.changed.is_empty());

        let line = ProjectConversationsPort::new(pool.clone())
            .start_line("app:synthetic-me")
            .await
            .unwrap();
        assert!(
            line.contains("1 running, 1 with changes not yet integrated"),
            "{line}"
        );
        assert!(
            line.contains("1 uncommitted change(s) no conversation made"),
            "{line}"
        );

        // Found by its name, ignoring case; the others are counted.
        let tidy = other_work(
            &pool,
            "app:synthetic-me",
            &ConversationsQuery {
                name: Some("TIDY".into()),
                ..ConversationsQuery::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(tidy.conversations.len(), 1);
        assert_eq!(tidy.conversations[0].conversation_id, "app:synthetic-b");
        assert_eq!(tidy.not_shown, 2);

        // A conversation outside any project gets no answer.
        assert!(
            other_work(
                &pool,
                "app:synthetic-elsewhere",
                &ConversationsQuery::default()
            )
            .await
            .is_err()
        );
    }

    #[test]
    fn a_label_is_one_line_without_control_characters() {
        assert_eq!(one_line("fix\nthe\u{7} build  now"), "fix the build now");
    }

    /// Past the bound, the most recently active idle conversations are the
    /// ones shown: a conversation just used is never the one left out.
    #[tokio::test]
    async fn the_most_recently_active_conversations_are_shown_first() {
        use crate::traits::StateStore;
        use crate::traits::store_prelude::*;
        let harness = crate::testing::setup_test_agent(crate::testing::MockProvider::new())
            .await
            .unwrap();
        let (state, pool) = (harness.state.clone(), harness.state.pool());
        let folder = tempfile::tempdir().unwrap();
        let project = super::super::client_projects::create(
            state.as_ref() as &dyn StateStore,
            "Acme recency",
            Some(&folder.path().to_string_lossy()),
            false,
        )
        .await
        .unwrap();
        let sessions: Vec<String> = (0..SHOWN + 3)
            .map(|n| format!("app:synthetic-old-{n}"))
            .chain([
                "app:synthetic-me".to_string(),
                "app:synthetic-newest".to_string(),
            ])
            .collect();
        for session in &sessions {
            state.save_session_channel(session, "app").await.unwrap();
            super::super::client_projects::place(
                state.as_ref() as &dyn StateStore,
                session,
                Some(&project.id),
            )
            .await
            .unwrap();
            let data = serde_json::json!({
                "content": format!("Work in {session}"), "user_role": "owner",
                "platform": "app", "annotations": [],
            });
            sqlx::query(
                "INSERT INTO events (session_id, event_type, data, created_at) \
                 VALUES (?, 'user_message', ?, datetime('now'))",
            )
            .bind(session)
            .bind(data.to_string())
            .execute(&pool)
            .await
            .unwrap();
        }
        let work = other_work(&pool, "app:synthetic-me", &ConversationsQuery::default())
            .await
            .unwrap();
        assert_eq!(work.conversations.len(), SHOWN);
        assert_eq!(
            work.conversations[0].conversation_id,
            "app:synthetic-newest"
        );
        assert!(
            !work
                .conversations
                .iter()
                .any(|c| c.conversation_id == "app:synthetic-old-0"),
            "the least recent is left out"
        );
    }
}
