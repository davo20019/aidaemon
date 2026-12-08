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
pub(super) const CONVERSATION_TREE: &str = "conv";

/// Where a conversation's run works when it is not the folder it asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ConversationWorktree {
    /// The worktree's folder: the run's working folder.
    pub(super) path: String,
    pub(super) branch: String,
    /// The checkout it was made from.
    pub(super) git_root: String,
    /// The port its servers use, so conversations' servers don't collide.
    pub(super) port: u16,
    /// What failed of the project's setup command, run as it was made.
    pub(super) setup_failed: Option<String>,
    /// Made because a run of another conversation was changing the folder
    /// this conversation asked for, not because it chose a worktree.
    pub(super) moved_off_busy_folder: bool,
}

/// What a fresh checkout of the repository at `git_root` lacks beyond its
/// ignored files, for the agent's note: initialized submodules (a
/// `.gitmodules`), and commit hooks a hook manager installs from untracked
/// files (a `.husky` folder). File names git and that tool define: a
/// machine format.
fn setup_needs(git_root: &str) -> Vec<&'static str> {
    let root = Path::new(git_root);
    let mut needs = Vec::new();
    if root.join(".gitmodules").is_file() {
        needs.push("its submodules are not checked out: run `git submodule update --init --recursive` first");
    }
    if root.join(".husky").is_dir() {
        needs.push("its commit hooks run only once its dependencies are installed (the install step sets them up)");
    }
    needs
}

impl ConversationWorktree {
    /// What the agent is told before the owner's message.
    pub(super) fn note(&self) -> String {
        format!(
            "[AIDaemon: this conversation works in its own git worktree of {root}, at {path}, \
             on branch `{branch}`. Make your changes there and commit them to that branch; the \
             owner reviews and merges it into {root}. It is a fresh checkout: files git ignores \
             (installed dependencies, build output) are not there unless copied in, so install \
             or build what the task needs. If you start a server, use port {port} (set \
             PORT={port}) so it does not collide with another conversation's.{moved}{needs}]",
            moved = if self.moved_off_busy_folder {
                " It works here because another conversation's coding agent was changing \
                 {root} when this run started: that conversation's changes, and any other \
                 uncommitted changes in {root}, are not in this worktree. Call \
                 `list_conversations` to see what the other conversations changed before you \
                 say the folder is free, merge, or touch the same files."
                    .replace("{root}", &self.git_root)
            } else {
                " Other conversations may have uncommitted changes in {root} that this \
                 worktree does not show: `list_conversations` lists them."
                    .replace("{root}", &self.git_root)
            },
            root = self.git_root,
            path = self.path,
            branch = self.branch,
            port = self.port,
            needs = self.needs(),
        )
    }

    /// What AIDaemon's own turns are told, under the workspace they work
    /// in: the same worktree and branch, for its own tools.
    pub(super) fn aidaemon_note(&self) -> String {
        format!(
            "This conversation works in its own git worktree of {root}, on branch `{branch}`, \
             as the owner chose. Make changes there and commit them to that branch; the owner \
             reviews and merges it into {root}. Leave {root} itself unchanged. It is a fresh \
             checkout: files git ignores (installed dependencies, build output) are not there \
             unless copied in, so install or build what the task needs. If you start a server, \
             use port {port} (set PORT={port}).{needs}",
            root = self.git_root,
            branch = self.branch,
            port = self.port,
            needs = self.needs(),
        )
    }

    /// What a fresh checkout of it still needs: the setup command's failure,
    /// else what this repository's checkouts lack.
    fn needs(&self) -> String {
        match &self.setup_failed {
            Some(failed) => format!(
                " The project's setup command failed as the worktree was made: {failed}. \
                 Set things up yourself before the task."
            ),
            None => setup_needs(&self.git_root)
                .iter()
                .map(|need| format!(" In this repository {need}."))
                .collect::<String>(),
        }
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

/// The start of the branch names of conversation `session_id`'s own
/// worktrees (`aidaemon/peer-conv-<tag>-`), for a reader of its changes;
/// `None` for an id with nothing to name one by.
pub fn conversation_branch_prefix(session_id: &str) -> Option<String> {
    let tag = conversation_tag(session_id);
    (!tag.is_empty()).then(|| format!("aidaemon/peer-{CONVERSATION_TREE}-{tag}-"))
}

/// Whether `branch` is one of a conversation's own worktrees (a name this
/// module writes: a machine format).
pub fn is_conversation_branch(branch: &str) -> bool {
    branch.starts_with(&format!("aidaemon/peer-{CONVERSATION_TREE}-"))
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
        on_contention: bool,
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
            .conversation_worktree(session_id, &git_root, &in_checkout, on_contention)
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
        on_contention: bool,
    ) -> Option<ConversationWorktree> {
        let backend = self.backend.as_ref();
        let git_root = git_root.to_string();
        let tag = conversation_tag(session_id);
        if tag.is_empty() {
            return None;
        }
        // Machine format: the branch names `provision_peer_worktree` writes.
        let prefix = conversation_branch_prefix(session_id)?;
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
            // Checked out into the checkout (`check_out_worktree`): the
            // conversation works there, on its branch.
            let checked_out = peers::git_cmd(
                backend,
                &git_root,
                vec![
                    "symbolic-ref".into(),
                    "--short".into(),
                    "-q".into(),
                    "HEAD".into(),
                ],
            )
            .await
            .is_ok_and(|current| current == branch);
            if checked_out {
                return None;
            }
            if self.merged_and_done(&git_root, &branch).await {
                info!(%session_id, %branch, "A conversation's worktree branch was merged; it works in its checkout again");
            } else {
                return self.reopen(&git_root, &tag, &branch).await;
            }
        }
        // The conversation's own choice, else the daemon's default.
        let wants = crate::session_model::get(self.state.as_ref(), session_id)
            .await
            .worktree
            .unwrap_or(self.conversation_worktrees);
        // Not its choice: it gets one only while another conversation's run
        // holds the folder, and is told so.
        let moved_off_busy_folder = !wants
            && on_contention
            && self
                .held_by_another_conversation(session_id, working_dir)
                .await;
        if !wants && !moved_off_busy_folder {
            return None;
        }
        // A conversation started to build on another's work starts from
        // that conversation's branch.
        let start_from = crate::session_model::get(self.state.as_ref(), session_id)
            .await
            .start_from;
        // Making one is when those beyond the kept number go.
        self.release_conversation_worktrees_beyond_limit().await;
        match peers::provision_peer_worktree_from(
            backend,
            &git_root,
            CONVERSATION_TREE,
            &tag,
            start_from.as_deref(),
        )
        .await
        {
            Ok(worktree) => {
                info!(%session_id, branch = %worktree.branch, "A conversation works in its own worktree");
                copy_included(backend, &git_root, &worktree.path).await;
                let port = conversation_port(&tag);
                let setup_failed = self
                    .run_worktree_setup(&git_root, &worktree.path, port)
                    .await;
                Some(ConversationWorktree {
                    path: worktree.path,
                    branch: worktree.branch,
                    git_root,
                    port,
                    setup_failed,
                    moved_off_busy_folder,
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
        let port = conversation_port(tag);
        let mut setup_failed = None;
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
                    Ok(worktree) => {
                        // A fresh folder again: set up as a new one is.
                        copy_included(backend, git_root, &worktree.path).await;
                        setup_failed = self
                            .run_worktree_setup(git_root, &worktree.path, port)
                            .await;
                        worktree.path
                    }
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
            port,
            setup_failed,
            moved_off_busy_folder: false,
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
        // The checkout's own folder is never a worktree to remove.
        if let Some(path) = checked_out_at(&listed, branch).filter(|path| {
            dunce::canonicalize(path).map_or(true, |path| path != Path::new(git_root))
        }) {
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
    pub(super) async fn held_by_another_conversation(
        &self,
        session_id: &str,
        working_dir: &str,
    ) -> bool {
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
                        // Lent to this conversation: its holder waits for
                        // this conversation's answer and writes nothing, so
                        // this conversation stays in its folder (and its
                        // agent's session) instead of moving to a worktree.
                        && !agent.lends_to(Some(session_id))
                        && claim.writes.collides(held, &WriteScope::Whole, &dir)
                })
            })
        })
    }
}

/// The port a conversation's servers use: one of 4100-4999, fixed by its tag.
pub(super) fn conversation_port(tag: &str) -> u16 {
    // FNV-1a: stable across builds, unlike the std hasher.
    let hash = tag.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    4100 + (hash % 900) as u16
}

/// The most files `.worktreeinclude` copies into one worktree.
const MAX_INCLUDED_FILES: usize = 500;

/// Copy into worktree `to` the files of checkout `from` that its
/// `.worktreeinclude` names (gitignore syntax; files git does not track,
/// such as `.env`): a worktree holds only tracked files. Nothing the
/// worktree already has is replaced; nothing runs.
async fn copy_included(backend: &dyn ExecutionBackend, from: &str, to: &str) {
    // The project's own instructions for agents when untracked (its local
    // override, which the daemon's loader reads first): a checkout lacks it
    // as it lacks any untracked file, and Codex copies it the same way.
    // A file name the instruction loader defines: a machine format.
    let local = Path::new(from).join("AGENTS.override.md");
    let target = Path::new(to).join("AGENTS.override.md");
    if local.is_file() && !target.exists() {
        let _ = std::fs::copy(&local, &target);
    }
    let list = Path::new(from).join(".worktreeinclude");
    if !list.is_file() {
        return;
    }
    // Machine format: `git ls-files` prints one path per line.
    let Ok(names) = peers::git_cmd(
        backend,
        from,
        vec![
            "ls-files".into(),
            "--others".into(),
            "--ignored".into(),
            "--exclude-from".into(),
            list.to_string_lossy().into_owned(),
        ],
    )
    .await
    else {
        return;
    };
    let (from_dir, to_dir) = (from.to_string(), to.to_string());
    let copied = tokio::task::spawn_blocking(move || {
        let mut copied = 0usize;
        for name in names.lines().take(MAX_INCLUDED_FILES) {
            let source = Path::new(&from_dir).join(name);
            let target = Path::new(&to_dir).join(name);
            if target.exists() || !source.is_file() || Path::new(name).is_absolute() {
                continue;
            }
            if let Some(parent) = target.parent()
                && std::fs::create_dir_all(parent).is_ok()
                && std::fs::copy(&source, &target).is_ok()
            {
                copied += 1;
            }
        }
        copied
    })
    .await
    .unwrap_or_default();
    info!(worktree = %to, copied, "Copied the files .worktreeinclude names into a conversation's worktree");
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

impl CliAgentTool {
    /// Release the conversations' worktrees beyond
    /// [`CliAgentsConfig::conversation_worktree_limit`], the least recently
    /// used first (nothing when the limit is 0).
    pub(super) async fn release_conversation_worktrees_beyond_limit(&self) {
        if self.conversation_worktree_limit > 0 {
            self.release_conversation_worktrees_beyond(self.conversation_worktree_limit, None)
                .await;
        }
    }

    /// Keep the `keep` most recently used conversation worktrees and release
    /// the others: what was left uncommitted committed to its branch, the
    /// folder removed, the branch kept, so the conversation's next message
    /// checks it out again. One a run of this daemon works in is never
    /// released (it counts as kept). Used: git activity in it (its index,
    /// its last commit). `only`: release that one alone, when it is beyond
    /// the limit (a test must never touch the owner's own).
    pub(super) async fn release_conversation_worktrees_beyond(
        &self,
        keep: usize,
        only: Option<&Path>,
    ) {
        let root = peers::peer_worktrees_root().join(CONVERSATION_TREE);
        let Ok(entries) = std::fs::read_dir(&root) else {
            return;
        };
        let busy: Vec<String> = self
            .running
            .lock()
            .await
            .values()
            .filter(|agent| !agent.finished.load(Ordering::Acquire))
            .filter_map(|agent| agent.claim_dir.clone())
            .collect();
        let backend = self.backend.as_ref();
        let mut found: Vec<(std::path::PathBuf, String, Option<std::time::SystemTime>)> =
            Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let path_text = path.to_string_lossy().into_owned();
            let Ok(git_dir) = peers::git_cmd(
                backend,
                &path_text,
                vec!["rev-parse".into(), "--absolute-git-dir".into()],
            )
            .await
            else {
                continue;
            };
            let index = std::fs::metadata(Path::new(&git_dir).join("index"))
                .and_then(|meta| meta.modified())
                .ok();
            let committed = peers::git_cmd(
                backend,
                &path_text,
                vec!["log".into(), "-1".into(), "--format=%ct".into()],
            )
            .await
            .ok()
            .and_then(|secs| secs.trim().parse::<u64>().ok())
            .map(|secs| std::time::UNIX_EPOCH + std::time::Duration::from_secs(secs));
            found.push((path, path_text, index.into_iter().chain(committed).max()));
        }
        // Most recently used first; never used, last.
        found.sort_by_key(|entry| std::cmp::Reverse(entry.2));
        let mut kept = 0usize;
        for (path, path_text, _) in found {
            let running = busy.iter().any(|dir| Path::new(dir).starts_with(&path));
            if running || kept < keep {
                kept += 1;
                continue;
            }
            if only.is_some_and(|only| {
                dunce::canonicalize(&path).ok().as_deref()
                    != dunce::canonicalize(only).ok().as_deref()
            }) {
                continue;
            }
            let (Ok(branch), Ok(common)) = (
                peers::git_cmd(
                    backend,
                    &path_text,
                    vec![
                        "symbolic-ref".into(),
                        "--short".into(),
                        "-q".into(),
                        "HEAD".into(),
                    ],
                )
                .await,
                peers::git_cmd(
                    backend,
                    &path_text,
                    vec![
                        "rev-parse".into(),
                        "--path-format=absolute".into(),
                        "--git-common-dir".into(),
                    ],
                )
                .await,
            ) else {
                continue;
            };
            let Some(git_root) = Path::new(&common)
                .parent()
                .map(|p| p.to_string_lossy().into_owned())
            else {
                continue;
            };
            let worktree = peers::PeerWorktree {
                git_root,
                path: path_text.clone(),
                branch: branch.clone(),
                // Unknown: the branch is always kept.
                base: None,
                peer_id: path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            };
            match peers::release_peer_worktree(backend, &worktree).await {
                Ok(released) => info!(
                    worktree = %path_text,
                    %branch,
                    committed = released.committed,
                    "Released a conversation worktree beyond the kept number; its branch stays"
                ),
                Err(why) => {
                    warn!(worktree = %path_text, %why, "Could not release a conversation worktree")
                }
            }
        }
    }

    /// Run the owner's setup command for the project at `git_root`
    /// ([`CliAgentsConfig::worktree_setup`]) in its new worktree `path`.
    /// `None`: none set, or it ran fine; else what failed, for the agent.
    async fn run_worktree_setup(&self, git_root: &str, path: &str, port: u16) -> Option<String> {
        let command = self.worktree_setup.get(git_root)?.clone();
        let mut request = aidaemon_tools::ExecutionRequest::shell(command.clone());
        request.cwd = Some(aidaemon_tools::backend::BackendPath::new(path));
        request
            .env
            .insert("AIDAEMON_WORKTREE_PATH".into(), path.to_string());
        request
            .env
            .insert("AIDAEMON_ROOT_PATH".into(), git_root.to_string());
        request.env.insert("AIDAEMON_PORT".into(), port.to_string());
        let started = std::time::Instant::now();
        let outcome = self.backend.execute(request, WORKTREE_SETUP_TIMEOUT).await;
        let failure = match outcome {
            Ok(output) if !output.timed_out && output.exit_code == 0 => None,
            Ok(output) => {
                let mut tail = output.stderr_lossy().trim().to_string();
                if tail.is_empty() {
                    tail = output.stdout_lossy().trim().to_string();
                }
                let tail: String = tail
                    .chars()
                    .rev()
                    .take(SETUP_TAIL_CHARS)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                Some(if output.timed_out {
                    format!("`{command}` did not finish in time. Its last output: {tail}")
                } else {
                    format!(
                        "`{command}` exited with {}. Its last output: {tail}",
                        output.exit_code
                    )
                })
            }
            Err(error) => Some(format!("`{command}` could not run: {error}")),
        };
        info!(
            worktree = %path,
            secs = started.elapsed().as_secs(),
            ok = failure.is_none(),
            "Ran the project's setup command in a conversation worktree"
        );
        failure
    }
}

/// The longest a project's worktree setup may take (dependency installs).
const WORKTREE_SETUP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15 * 60);
/// How much of a failed setup's output the agent is told.
const SETUP_TAIL_CHARS: usize = 1500;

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
            port: conversation_port("abc"),
            setup_failed: None,
            moved_off_busy_folder: false,
        };
        assert!(worktree.note().contains("aidaemon/peer-conv-abc-123456"));
        assert!(!worktree.note().contains("was changing"));
        let moved = ConversationWorktree {
            moved_off_busy_folder: true,
            ..worktree.clone()
        };
        assert!(
            moved
                .note()
                .contains("another conversation's coding agent was changing /w/repo")
        );
        assert!(moved.note().contains("`list_conversations`"));
        let port = conversation_port("abc");
        assert!((4100..5000).contains(&port));
        assert_eq!(
            port,
            conversation_port("abc"),
            "the same conversation, the same port"
        );
        assert!(worktree.note().contains(&format!("PORT={port}")));
        let repo = tempfile::tempdir().unwrap();
        assert!(setup_needs(&repo.path().to_string_lossy()).is_empty());
        std::fs::write(repo.path().join(".gitmodules"), "").unwrap();
        std::fs::create_dir(repo.path().join(".husky")).unwrap();
        assert_eq!(setup_needs(&repo.path().to_string_lossy()).len(), 2);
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

/// AIDaemon's own turns in a conversation work where its coding agents
/// would: its own worktree once the owner chose one (or it already has one
/// not yet merged). Unlike a coding agent's run, a turn of AIDaemon's is
/// never moved off a folder another conversation's run holds: a question
/// about the project should not cost a worktree.
#[async_trait::async_trait]
impl crate::host::ConversationWorkspaces for CliAgentTool {
    async fn place(
        &self,
        session_id: &str,
        folder: &str,
    ) -> Option<crate::host::ConversationWorkPlace> {
        let place = self.conversation_place(session_id, folder, false).await?;
        let worktree = place.worktree?;
        Some(crate::host::ConversationWorkPlace {
            dir: place.dir,
            note: worktree.aidaemon_note(),
        })
    }
}
