//! A coding-agent conversation that would change a folder another
//! conversation's run is changing works in a git worktree of its own instead
//! of waiting: a branch named for the conversation, checked out next to the
//! peers' worktrees (`peers::provision_peer_worktree`). Its later messages
//! keep working there until the branch is merged into the checkout it came
//! from; then the conversation is back in that checkout.

use super::*;
use aidaemon_tools::ExecutionBackend;
use std::path::Path;

/// The `tree_id` conversation worktrees are made under, beside the peers'.
const CONVERSATION_TREE: &str = "conv";

/// Where a conversation's run works when it is not the folder it asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ConversationWorktree {
    /// The worktree's folder: the run's working folder.
    pub(super) path: String,
    pub(super) branch: String,
    /// The checkout it was made from.
    pub(super) git_root: String,
}

impl ConversationWorktree {
    /// What the agent is told before the owner's message.
    pub(super) fn note(&self) -> String {
        format!(
            "[AIdaemon: another conversation is changing {root}, so you are working in a git \
             worktree of it at {path}, on branch `{branch}`. Make your changes there and commit \
             them to that branch; the owner merges it into {root}.]",
            root = self.git_root,
            path = self.path,
            branch = self.branch,
        )
    }
}

/// Where a conversation's run works now, from the folder it would use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ConversationPlace {
    /// The run's working folder: in its worktree, or in the checkout.
    pub(super) dir: String,
    /// The top of the checkout or worktree the folder it would use is in.
    pub(super) from_root: String,
    /// The top of where it works now.
    pub(super) to_root: String,
    /// Its own worktree, when it works in one.
    pub(super) worktree: Option<ConversationWorktree>,
}

impl ConversationPlace {
    /// `path` under the top it would have used, as the same place where
    /// it works now; any other path as it is.
    pub(super) fn rebase(&self, path: &str) -> String {
        rebase(path, &self.from_root, &self.to_root)
    }
}

/// `path` under `from` as the same place under `to`; any other as it is.
pub(super) fn rebase(path: &str, from: &str, to: &str) -> String {
    match Path::new(path).strip_prefix(from) {
        Ok(rest) if rest.as_os_str().is_empty() => to.to_string(),
        Ok(rest) => Path::new(to).join(rest).to_string_lossy().into_owned(),
        Err(_) => path.to_string(),
    }
}

/// The part of a session id that names its worktree: its letters and digits,
/// the last twelve (an app session id ends in a random hex id).
pub(super) fn conversation_tag(session_id: &str) -> String {
    let alnum: Vec<char> = session_id
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect();
    alnum[alnum.len().saturating_sub(12)..].iter().collect()
}

impl CliAgentTool {
    /// Where conversation `session_id`'s run that would change `dir` (in a
    /// checkout, or in the conversation's own worktree of it) works now:
    /// its own worktree while it has one whose branch is not yet merged, or
    /// when a run of another conversation holds the folder; else the
    /// checkout. `None` when `dir` is not in git.
    pub(super) async fn conversation_place(
        &self,
        session_id: &str,
        dir: &str,
    ) -> Option<ConversationPlace> {
        let backend = self.backend.as_ref();
        let canonical = |path: &str| {
            dunce::canonicalize(path)
                .map(|path| path.to_string_lossy().into_owned())
                .unwrap_or_else(|_| path.to_string())
        };
        let from_root = canonical(
            &peers::git_cmd(
                backend,
                dir,
                vec!["rev-parse".into(), "--show-toplevel".into()],
            )
            .await
            .ok()?,
        );
        // The checkout a worktree belongs to: where its shared git folder is.
        let common = peers::git_cmd(
            backend,
            dir,
            vec![
                "rev-parse".into(),
                "--path-format=absolute".into(),
                "--git-common-dir".into(),
            ],
        )
        .await
        .ok()?;
        let git_root = canonical(&Path::new(&common).parent()?.to_string_lossy());
        let in_checkout = rebase(&canonical(dir), &from_root, &git_root);
        let worktree = self
            .conversation_worktree(session_id, &git_root, &in_checkout)
            .await;
        let to_root = worktree
            .as_ref()
            .map_or_else(|| git_root.clone(), |worktree| worktree.path.clone());
        Some(ConversationPlace {
            dir: rebase(&in_checkout, &git_root, &to_root),
            from_root,
            to_root,
            worktree,
        })
    }

    /// The conversation's own worktree of checkout `git_root`, where it
    /// should work on `working_dir` (in that checkout) now, if anywhere.
    async fn conversation_worktree(
        &self,
        session_id: &str,
        git_root: &str,
        working_dir: &str,
    ) -> Option<ConversationWorktree> {
        let backend = self.backend.as_ref();
        let git_root = git_root.to_string();
        let tag = conversation_tag(session_id);
        if tag.is_empty() {
            return None;
        }
        // Machine format: the branch names `provision_peer_worktree` writes.
        let prefix = format!("aidaemon/peer-{CONVERSATION_TREE}-{tag}-");
        let kept = peers::git_cmd(
            backend,
            &git_root,
            vec![
                "for-each-ref".into(),
                "--format=%(refname:short)".into(),
                format!("refs/heads/{prefix}*"),
            ],
        )
        .await
        .ok()
        .and_then(|list| list.lines().next().map(str::to_string));
        if let Some(branch) = kept {
            if self.merged_and_done(&git_root, &branch).await {
                info!(%session_id, %branch, "A conversation's worktree branch was merged; it works in its checkout again");
            } else {
                return self.reopen(&git_root, &tag, &branch).await;
            }
        }
        if !self
            .held_by_another_conversation(session_id, working_dir)
            .await
        {
            return None;
        }
        match peers::provision_peer_worktree(backend, &git_root, CONVERSATION_TREE, &tag).await {
            Ok(worktree) => {
                info!(%session_id, branch = %worktree.branch, "Another conversation holds the folder; this one works in its own worktree");
                Some(ConversationWorktree {
                    path: worktree.path,
                    branch: worktree.branch,
                    git_root,
                })
            }
            Err(why) => {
                warn!(%session_id, %why, "Could not make a worktree for the conversation; it waits for the folder");
                None
            }
        }
    }

    /// The conversation's worktree on `branch`, where it is checked out now
    /// or checked out again.
    async fn reopen(
        &self,
        git_root: &str,
        tag: &str,
        branch: &str,
    ) -> Option<ConversationWorktree> {
        let backend = self.backend.as_ref();
        let listed = peers::git_cmd(
            backend,
            git_root,
            vec!["worktree".into(), "list".into(), "--porcelain".into()],
        )
        .await
        .unwrap_or_default();
        let open = checked_out_at(&listed, branch).filter(|path| Path::new(path).is_dir());
        let path = match open {
            Some(path) => path,
            None => {
                match peers::restore_peer_worktree(
                    backend,
                    git_root,
                    CONVERSATION_TREE,
                    tag,
                    branch,
                )
                .await
                {
                    Ok(worktree) => worktree.path,
                    Err(why) => {
                        warn!(%branch, %why, "Could not check out the conversation's worktree again");
                        return None;
                    }
                }
            }
        };
        Some(ConversationWorktree {
            path,
            branch: branch.to_string(),
            git_root: git_root.to_string(),
        })
    }

    /// Whether `branch` had work and all of it is in the checkout now
    /// (merged, fast-forwarded or squashed in), and its worktree (if any)
    /// has nothing uncommitted: then its worktree and branch go.
    async fn merged_and_done(&self, git_root: &str, branch: &str) -> bool {
        let backend = self.backend.as_ref();
        if !branch_had_work(backend, git_root, branch).await
            || !in_head(backend, git_root, branch).await
        {
            return false;
        }
        let listed = peers::git_cmd(
            backend,
            git_root,
            vec!["worktree".into(), "list".into(), "--porcelain".into()],
        )
        .await
        .unwrap_or_default();
        if let Some(path) = checked_out_at(&listed, branch) {
            if Path::new(&path).is_dir() {
                let dirty =
                    peers::git_cmd(backend, &path, vec!["status".into(), "--porcelain".into()])
                        .await
                        .map(|status| !status.is_empty())
                        .unwrap_or(true);
                if dirty {
                    return false;
                }
            }
            let _ = peers::git_cmd(
                backend,
                git_root,
                vec!["worktree".into(), "remove".into(), "--force".into(), path],
            )
            .await;
        }
        let _ = peers::git_cmd(
            backend,
            git_root,
            vec!["branch".into(), "-d".into(), branch.into()],
        )
        .await;
        true
    }

    /// Whether a live run of another conversation holds a claim on a folder
    /// a run changing `working_dir` would collide with.
    async fn held_by_another_conversation(&self, session_id: &str, working_dir: &str) -> bool {
        // Lock ordering: running -> working_dir_claims.
        let running = self.running.lock().await;
        let claims = lock_claims(&self.working_dir_claims);
        let dir = dunce::canonicalize(working_dir)
            .map(|dir| dir.to_string_lossy().into_owned())
            .unwrap_or_else(|_| working_dir.to_string());
        claims.iter().any(|(held, held_claims)| {
            held_claims.iter().any(|claim| {
                running.get(&claim.task_id).is_some_and(|agent| {
                    !agent.finished.load(Ordering::Acquire)
                        && agent.session_id != session_id
                        && claim.writes.collides(held, &WriteScope::Whole, &dir)
                })
            })
        })
    }
}

/// Whether `branch` moved since it was made (its reflog has more than its
/// creation): a branch with no commit is not "merged", it is unused.
async fn branch_had_work(backend: &dyn ExecutionBackend, git_root: &str, branch: &str) -> bool {
    peers::git_cmd(
        backend,
        git_root,
        vec![
            "reflog".into(),
            "show".into(),
            "--format=%H".into(),
            format!("refs/heads/{branch}"),
        ],
    )
    .await
    .is_ok_and(|log| log.lines().count() > 1)
}

/// Whether everything `branch` changed is in the checkout's `HEAD`: `HEAD`
/// contains it, or merging it into `HEAD` would change nothing (a squash
/// merge, or the same changes made there).
async fn in_head(backend: &dyn ExecutionBackend, git_root: &str, branch: &str) -> bool {
    let contained = peers::git_cmd(
        backend,
        git_root,
        vec![
            "merge-base".into(),
            "--is-ancestor".into(),
            branch.into(),
            "HEAD".into(),
        ],
    )
    .await
    .is_ok();
    if contained {
        return true;
    }
    let head_tree = peers::git_cmd(
        backend,
        git_root,
        vec!["rev-parse".into(), "HEAD^{tree}".into()],
    )
    .await;
    // `merge-tree --write-tree` prints the merged tree's id first (git 2.38+;
    // it fails on a conflict or an older git: then it is not merged).
    let merged_tree = peers::git_cmd(
        backend,
        git_root,
        vec![
            "merge-tree".into(),
            "--write-tree".into(),
            "HEAD".into(),
            branch.into(),
        ],
    )
    .await
    .map(|out| out.lines().next().unwrap_or_default().to_string());
    matches!((head_tree, merged_tree), (Ok(head), Ok(merged)) if !head.is_empty() && head == merged)
}

/// Where `branch` is checked out, from `git worktree list --porcelain`
/// (machine format: `worktree <path>` then `branch refs/heads/<name>`).
fn checked_out_at(listing: &str, branch: &str) -> Option<String> {
    let wanted = format!("refs/heads/{branch}");
    let mut path: Option<&str> = None;
    for line in listing.lines() {
        if let Some(found) = line.strip_prefix("worktree ") {
            path = Some(found);
        } else if line.strip_prefix("branch ") == Some(wanted.as_str()) {
            return path.map(str::to_string);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_names_its_worktree_by_its_own_id() {
        assert_eq!(
            conversation_tag("app:311ad34eb71f4337bb549ec7c35a5cbe"),
            "37bb549ec7c35a5cbe"[6..].to_string()
        );
        assert_eq!(conversation_tag("::"), "");
    }

    #[test]
    fn a_path_moves_to_the_same_place_under_another_top() {
        assert_eq!(
            rebase("/w/repo", "/w/repo", "/cache/conv/abc"),
            "/cache/conv/abc"
        );
        assert_eq!(
            rebase("/w/repo/src/lib.rs", "/w/repo", "/cache/conv/abc"),
            "/cache/conv/abc/src/lib.rs"
        );
        assert_eq!(
            rebase("/elsewhere", "/w/repo", "/cache/conv/abc"),
            "/elsewhere"
        );
        assert_eq!(rebase("/w/repo2", "/w/repo", "/cache/conv/abc"), "/w/repo2");
        let worktree = ConversationWorktree {
            path: "/cache/conv/abc".into(),
            branch: "aidaemon/peer-conv-abc-123456".into(),
            git_root: "/w/repo".into(),
        };
        assert!(worktree.note().contains("aidaemon/peer-conv-abc-123456"));
    }

    #[test]
    fn the_listing_says_where_a_branch_is_checked_out() {
        let listing = "worktree /w/repo\nHEAD abc\nbranch refs/heads/main\n\n\
                       worktree /cache/conv/x\nHEAD def\nbranch refs/heads/aidaemon/peer-conv-x-1\n";
        assert_eq!(
            checked_out_at(listing, "aidaemon/peer-conv-x-1").as_deref(),
            Some("/cache/conv/x")
        );
        assert_eq!(checked_out_at(listing, "other"), None);
    }
}
