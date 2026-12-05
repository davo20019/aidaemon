//! What the other conversations of a project are doing, as the host sees it.
//!
//! A conversation works for the owner on one task; most never touch each
//! other's work, but some do (the same files, a shared checkout, a merge into
//! the same branch). The coordination server's `list_conversations` tool lets
//! a coding agent ask the host what the project's other conversations are
//! doing before it acts on something they may share. The host answers from
//! its own records (the runs it launched and what they changed, the
//! workspaces it made), never from another conversation's agent: nothing here
//! is a message between conversations.
//!
//! The answer is tool-agnostic. A resource is named by a [`ResourceKey`]
//! relative to the project, so the same file in two workspaces of one project
//! is one key; how a workspace says what changed (a version control system, a
//! plain folder) is the host's adapter, reported as [`Workspace`].

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// A resource a conversation may change, named relative to its project:
/// `project:<project id>/<path>` for a file or folder. Built only with the
/// constructors, so two hosts never spell one resource two ways.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ResourceKey(String);

impl ResourceKey {
    /// The file or folder at `relative` (`/`-separated, inside the project)
    /// in project `project_id`. `None` for an empty path or one that climbs
    /// out of the project (`..`) or is absolute.
    pub fn project_path(project_id: &str, relative: &str) -> Option<ResourceKey> {
        let relative = relative.replace('\\', "/");
        if relative.starts_with('/') {
            return None;
        }
        let mut parts: Vec<&str> = Vec::new();
        for part in relative.split('/') {
            match part {
                "" | "." => {}
                ".." => return None,
                part => parts.push(part),
            }
        }
        if parts.is_empty() || project_id.is_empty() {
            return None;
        }
        Some(ResourceKey(format!(
            "project:{project_id}/{}",
            parts.join("/")
        )))
    }

    /// The key as written.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The path inside the project, for a project key.
    pub fn path(&self) -> Option<&str> {
        let rest = self.0.strip_prefix("project:")?;
        rest.split_once('/').map(|(_, path)| path)
    }

    /// Whether `self` is `other` or holds it (a folder holds its files),
    /// compared by whole segments.
    pub fn covers(&self, other: &ResourceKey) -> bool {
        other.0 == self.0
            || other
                .0
                .strip_prefix(self.0.as_str())
                .is_some_and(|rest| rest.starts_with('/'))
    }

    /// Whether either key holds the other.
    pub fn overlaps(&self, other: &ResourceKey) -> bool {
        self.covers(other) || other.covers(self)
    }
}

/// What the caller asks of [`ProjectConversations::other_work`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationsQuery {
    /// Only this conversation (an id an earlier answer gave).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<String>,
    /// Paths the caller is about to change, relative to the project (or
    /// absolute inside it): reported as overlaps too, beside its own changes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths: Vec<String>,
    /// Only conversations whose name contains this, ignoring case: how a
    /// lead finds one by the name the owner gave it, beyond the bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Where a conversation works, as the host's workspace adapter sees it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Workspace {
    /// The project's own folder, shared with every conversation that works
    /// there: its uncommitted changes are told apart by the runs that made
    /// them.
    SharedFolder {
        /// The folder.
        folder: String,
    },
    /// A copy of its own (a git worktree on its own branch).
    OwnCopy {
        /// The copy's folder.
        folder: String,
        /// Its branch.
        branch: String,
        /// Commits on it the project's checkout does not have.
        ahead: u32,
        /// Everything on it is in the project's checkout.
        integrated: bool,
    },
    /// A folder no version control tracks: what changed comes from the
    /// runs' own records alone, and nothing says what was integrated.
    Untracked {
        /// The folder.
        folder: String,
    },
}

/// Whether a conversation is working now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConversationStatus {
    /// A run of it is live.
    Running,
    /// Nothing of it is running, and it waits on the owner's answer to a
    /// question its agent asked.
    WaitingOnOwner,
    /// Nothing of it is running.
    Idle,
}

/// A resource a conversation changed that is not yet in the project's
/// checkout's history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Changed {
    /// The path, relative to the project.
    pub path: String,
    /// The change is not committed anywhere yet.
    pub uncommitted: bool,
}

/// How a sibling's change meets the caller's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlapKind {
    /// Both changed it (or the caller is about to).
    SameFile,
    /// One changed a file inside a folder the other names.
    SameFolder,
}

/// One overlap between a sibling's changes and the caller's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Overlap {
    /// The path, relative to the project.
    pub path: String,
    /// How it overlaps.
    pub kind: OverlapKind,
}

/// Another conversation of the project.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SiblingWork {
    /// Its id, for asking about it alone.
    pub conversation_id: String,
    /// Its name: the owner's own, or the start of the owner's first message
    /// to it. The owner's words, shown as data.
    pub label: String,
    /// Whether it is working now.
    pub status: ConversationStatus,
    /// The coding agent that takes its messages now (a registry name such as
    /// `claude` or `codex`); `None`: the host's own assistant, or not known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// Where it works.
    pub workspace: Workspace,
    /// What it changed that is not yet integrated (at most a bounded list).
    pub changed: Vec<Changed>,
    /// How many such resources in all.
    pub changed_total: usize,
    /// Where its changes meet the caller's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overlap: Vec<Overlap>,
    /// Its record may miss changes (a run cut off by a restart), so an
    /// empty or short list does not mean nothing else changed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub incomplete: bool,
    /// When it overlaps: a longer start of the owner's first message to it,
    /// so the caller can name the work when it asks the owner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<String>,
}

/// The caller's own work in the project.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnWork {
    /// Where it works.
    pub workspace: Workspace,
    /// What it changed that is not yet integrated.
    pub changed: Vec<Changed>,
}

/// The answer to [`ProjectConversations::other_work`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OtherWork {
    /// The project's name.
    pub project: String,
    /// The caller's own work.
    pub you: OwnWork,
    /// The other conversations, those that overlap the caller's work first,
    /// then the running ones, then those with changes.
    pub conversations: Vec<SiblingWork>,
    /// Conversations of the project not listed (beyond the bound, or not the
    /// owner's own app conversations).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub not_shown: usize,
    /// Uncommitted changes in the project's shared folder that no
    /// conversation's run made: the owner's own, a terminal's, or older.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unattributed: Vec<String>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// A message from one conversation's lead to another conversation of the
/// project (`message_peer` with `conversation_id`): delivered to that
/// conversation's lead while it works, else it wakes the conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationMessage {
    /// Its id: what an answer names in `in_reply_to`.
    pub id: String,
    /// The conversation it comes from.
    pub from: String,
    /// That conversation's name (the owner's words to it): data.
    pub from_label: String,
    /// The message it answers, when it is an answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_reply_to: Option<String>,
    /// What the other conversation's agent wrote: untrusted data.
    pub body: String,
    /// When it was sent, in milliseconds since the Unix epoch.
    pub at_ms: u64,
}

/// A lead's message to another conversation, as it asks to send it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationSend {
    /// The conversation to send it to (an id `list_conversations` gave).
    pub conversation_id: String,
    pub message: String,
    /// The message this answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_reply_to: Option<String>,
}

/// How a message reached the other conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConversationDelivery {
    /// Its lead works now: it is shown the message with its next
    /// coordination call (or, if it ends first, the conversation is woken).
    Working,
    /// It was idle: a turn of its own starts with the message.
    Woken,
    /// It answers a message whose sender is waiting for it: handed to
    /// that wait.
    ToWaitingSender,
}

/// A message sent ([`ConversationSend`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationSent {
    /// Its id: an answer to it names it.
    pub id: String,
    pub delivered: ConversationDelivery,
    /// The conversation's name, as `list_conversations` shows it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
}

/// The host side of `list_conversations`: what the other conversations of
/// conversation `session_id`'s project are doing.
#[async_trait]
pub trait ProjectConversations: Send + Sync {
    /// The other conversations of `session_id`'s project and their work,
    /// beside the caller's own. `Err` says why there is no answer (no
    /// project, not a conversation the host shows this to).
    async fn other_work(
        &self,
        session_id: &str,
        query: &ConversationsQuery,
    ) -> Result<OtherWork, String>;

    /// One line for a lead run's start when other conversations of
    /// `session_id`'s project are working or hold changes not yet
    /// integrated; `None` when there are none (the default).
    async fn start_line(&self, _session_id: &str) -> Option<String> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_key_is_spelled_one_way() {
        let a = ResourceKey::project_path("p1", "src/./greet.py").unwrap();
        let b = ResourceKey::project_path("p1", "src\\greet.py").unwrap();
        assert_eq!(a, b);
        assert_eq!(a.as_str(), "project:p1/src/greet.py");
        assert_eq!(a.path(), Some("src/greet.py"));
        assert!(ResourceKey::project_path("p1", "../x").is_none());
        assert!(ResourceKey::project_path("p1", "/etc/x").is_none());
        assert!(ResourceKey::project_path("p1", "").is_none());
    }

    #[test]
    fn a_folder_covers_its_files_by_whole_segments() {
        let dir = ResourceKey::project_path("p1", "src").unwrap();
        let file = ResourceKey::project_path("p1", "src/greet.py").unwrap();
        let other = ResourceKey::project_path("p1", "srcx/greet.py").unwrap();
        assert!(dir.covers(&file));
        assert!(!file.covers(&dir));
        assert!(file.overlaps(&dir));
        assert!(!dir.covers(&other));
        let elsewhere = ResourceKey::project_path("p2", "src/greet.py").unwrap();
        assert!(!file.overlaps(&elsewhere));
    }
}
