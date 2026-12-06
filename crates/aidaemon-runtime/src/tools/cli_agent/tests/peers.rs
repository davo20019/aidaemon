//! Tests for `CliAgentTool` peer coordination: worktree isolation, narrowed
//! subpath authority, permit parking without deadlock, and direct-agent peer
//! routing.

use super::*;
use crate::tools::cli_agent::peers as peer_mod;
use aidaemon_coding_agents::peer::{PeerLimits, PeerWorkspaceMode};

#[test]
fn subpath_validation_enforces_narrowing_and_blocks_escape() {
    let parent = vec!["/synthetic/repo/src".to_string()];

    // Inside parent scope: allowed.
    let ok = peer_mod::validate_narrowed_write_paths(
        &["/synthetic/repo/src/api.rs".to_string()],
        Some("/synthetic/repo"),
        &parent,
        true,
    )
    .unwrap();
    assert_eq!(ok, vec!["/synthetic/repo/src/api.rs"]);

    // Relative path resolving inside parent scope: allowed.
    let ok_rel = peer_mod::validate_narrowed_write_paths(
        &["src/ui/mod.rs".to_string()],
        Some("/synthetic/repo"),
        &parent,
        true,
    )
    .unwrap();
    assert_eq!(ok_rel, vec!["/synthetic/repo/src/ui/mod.rs"]);

    // Traversal escaping parent scope: refused.
    let escaped = peer_mod::validate_narrowed_write_paths(
        &["/synthetic/repo/src/../../etc/passwd".to_string()],
        Some("/synthetic/repo"),
        &parent,
        true,
    );
    assert!(escaped.is_err());

    // Sibling path outside parent scope: refused.
    let outside = peer_mod::validate_narrowed_write_paths(
        &["/synthetic/repo/Cargo.toml".to_string()],
        Some("/synthetic/repo"),
        &parent,
        true,
    );
    assert!(outside.is_err());
}

/// A symlink inside the lead's folder that points out of it does not widen
/// a peer's write root.
#[cfg(unix)]
#[test]
fn subpath_narrowing_follows_symlinks() {
    let lead = tempfile::tempdir().unwrap();
    let elsewhere = tempfile::tempdir().unwrap();
    std::os::unix::fs::symlink(elsewhere.path(), lead.path().join("link")).unwrap();
    let parent = vec![lead.path().to_string_lossy().into_owned()];
    let escaped = peer_mod::validate_narrowed_write_paths(
        &["link/inside".to_string()],
        Some(&parent[0]),
        &parent,
        true,
    );
    assert!(escaped.is_err(), "{escaped:?}");
    std::fs::create_dir(lead.path().join("real")).unwrap();
    let inside = peer_mod::validate_narrowed_write_paths(
        &["real/new-file".to_string()],
        Some(&parent[0]),
        &parent,
        true,
    )
    .unwrap();
    assert!(inside[0].ends_with("real/new-file"));
}

#[tokio::test]
async fn permit_slot_parks_and_restores_without_deadlock() {
    // Pool of size 1: if a waiting caller did not park its permit, the child
    // could never acquire a slot.
    let limiter = Arc::new(Semaphore::new(1));
    let finished = Arc::new(AtomicBool::new(false));
    let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let permit = limiter.clone().acquire_owned().await.unwrap();
    let slot =
        peer_mod::PermitSlot::new(permit, limiter.clone(), finished.clone(), in_flight.clone());

    assert_eq!(limiter.available_permits(), 0);
    let guard = slot.park();
    assert_eq!(limiter.available_permits(), 1);
    assert_eq!(in_flight.load(Ordering::Acquire), 1);

    // Child acquires and releases the freed slot while parent is parked.
    let child_permit = limiter
        .clone()
        .try_acquire_owned()
        .expect("child must get parked slot");
    drop(child_permit);

    // Dropping the guard restores the parent's permit and unpauses idle timer.
    drop(guard);
    assert_eq!(limiter.available_permits(), 0);
    assert_eq!(in_flight.load(Ordering::Acquire), 0);

    // Releasing on exit frees the slot cleanly.
    finished.store(true, Ordering::Release);
    slot.release();
    assert_eq!(limiter.available_permits(), 1);
}

#[tokio::test]
async fn worktree_provisioning_creates_isolated_branch_and_directory() {
    let repo = tempfile::tempdir().unwrap();
    let root = repo.path().to_string_lossy().into_owned();
    let backend = aidaemon_tools::testing::active_execution_backend();

    // Initialize a real temporary git repo with one commit.
    let git = |args: &[&str]| {
        let mut cmd = std::process::Command::new("git");
        cmd.arg("-C").arg(&root).args(args);
        cmd.env("GIT_AUTHOR_NAME", "Alice Rivera");
        cmd.env("GIT_AUTHOR_EMAIL", "alice@example.com");
        cmd.env("GIT_COMMITTER_NAME", "Alice Rivera");
        cmd.env("GIT_COMMITTER_EMAIL", "alice@example.com");
        let status = cmd.status().unwrap();
        assert!(status.success(), "git {:?} failed", args);
    };
    git(&["init"]);
    std::fs::write(repo.path().join("README.md"), "synthetic repo\n").unwrap();
    git(&["add", "README.md"]);
    git(&["commit", "-m", "initial"]);

    let tree_id = format!("t{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
    let worktree = peer_mod::provision_peer_worktree(backend.as_ref(), &root, &tree_id, "peer-1")
        .await
        .unwrap();
    let (wt_path, branch) = (worktree.path.clone(), worktree.branch.clone());

    assert!(std::path::Path::new(&wt_path).join("README.md").is_file());
    assert!(
        branch.starts_with(&format!("aidaemon/peer-{tree_id}-peer-1-")),
        "{branch}"
    );
    assert_ne!(wt_path, root);
    let tree_dir = std::path::Path::new(&wt_path)
        .parent()
        .unwrap()
        .to_path_buf();

    // A peer's uncommitted work is committed to its branch, which is kept.
    std::fs::write(
        std::path::Path::new(&wt_path).join("notes.md"),
        "peer work\n",
    )
    .unwrap();
    let released = peer_mod::release_peer_worktree(backend.as_ref(), &worktree)
        .await
        .unwrap();
    assert_eq!(released.kept_branch.as_deref(), Some(branch.as_str()));
    assert!(released.committed);
    assert!(!std::path::Path::new(&wt_path).exists());
    assert!(
        !tree_dir.exists(),
        "the tree's folder goes with its last worktree"
    );
    let shown = std::process::Command::new("git")
        .args(["-C", &root, "show", &format!("{branch}:notes.md")])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&shown.stdout), "peer work\n");

    // A worktree with no work: its branch goes too.
    let idle = peer_mod::provision_peer_worktree(backend.as_ref(), &root, &tree_id, "peer-2")
        .await
        .unwrap();
    let released = peer_mod::release_peer_worktree(backend.as_ref(), &idle)
        .await
        .unwrap();
    assert_eq!(
        released,
        peer_mod::ReleasedWorktree {
            kept_branch: None,
            committed: false,
            left_out: None,
            left_out_files: Vec::new(),
        }
    );
    let branches = std::process::Command::new("git")
        .args(["-C", &root, "branch", "--list", &idle.branch])
        .output()
        .unwrap();
    assert!(branches.stdout.is_empty());
}

/// A worktree peer resumed in a later exchange, after its lead's end
/// released its worktree, gets its kept branch checked out again, in the
/// same folder (its agent's own session resumes there); a branch
/// that held nothing (deleted) gives it a fresh worktree.
#[tokio::test]
async fn a_released_peer_worktree_is_restored_from_its_branch() {
    let repo = tempfile::tempdir().unwrap();
    let root = repo.path().to_string_lossy().into_owned();
    let backend = aidaemon_tools::testing::active_execution_backend();
    let git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Alice Rivera")
            .env("GIT_AUTHOR_EMAIL", "alice@example.com")
            .env("GIT_COMMITTER_NAME", "Alice Rivera")
            .env("GIT_COMMITTER_EMAIL", "alice@example.com")
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?} failed");
    };
    git(&["init"]);
    std::fs::write(repo.path().join("README.md"), "synthetic repo\n").unwrap();
    git(&["add", "README.md"]);
    git(&["commit", "-m", "initial"]);
    let tree_id = format!("t{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);

    let first = peer_mod::provision_peer_worktree(backend.as_ref(), &root, &tree_id, "peer-1")
        .await
        .unwrap();
    std::fs::write(
        std::path::Path::new(&first.path).join("notes.md"),
        "peer work\n",
    )
    .unwrap();
    peer_mod::release_peer_worktree(backend.as_ref(), &first)
        .await
        .unwrap();
    assert!(!std::path::Path::new(&first.path).exists());

    let restored =
        peer_mod::restore_peer_worktree(backend.as_ref(), &root, &tree_id, "peer-1", &first.branch)
            .await
            .unwrap();
    assert_eq!(restored.branch, first.branch);
    assert_eq!(
        restored.path, first.path,
        "back in the folder the agent's own resumed session recorded"
    );
    assert_eq!(
        std::fs::read_to_string(std::path::Path::new(&restored.path).join("notes.md")).unwrap(),
        "peer work\n",
        "the resumed peer finds its earlier work"
    );
    let released = peer_mod::release_peer_worktree(backend.as_ref(), &restored)
        .await
        .unwrap();
    assert_eq!(released.kept_branch.as_deref(), Some(first.branch.as_str()));

    // A branch that held nothing was deleted: a fresh worktree instead.
    let idle = peer_mod::provision_peer_worktree(backend.as_ref(), &root, &tree_id, "peer-2")
        .await
        .unwrap();
    peer_mod::release_peer_worktree(backend.as_ref(), &idle)
        .await
        .unwrap();
    let fresh =
        peer_mod::restore_peer_worktree(backend.as_ref(), &root, &tree_id, "peer-2", &idle.branch)
            .await
            .unwrap();
    assert_ne!(fresh.branch, idle.branch);
    assert!(
        std::path::Path::new(&fresh.path)
            .join("README.md")
            .is_file()
    );
    peer_mod::release_peer_worktree(backend.as_ref(), &fresh)
        .await
        .unwrap();
}

/// A released peer's branch takes its changes to tracked files and its new
/// files, however made, and links within its copy, but not a link to a path
/// outside it (an agent's `ln -s` to the main checkout's `node_modules`),
/// which would not resolve, or would clash, where the lead merges; those
/// are kept apart, and a resume brings them back.
#[cfg(unix)]
#[tokio::test]
async fn a_released_peer_branch_holds_no_link_out_of_its_copy() {
    use std::os::unix::fs::symlink;
    let elsewhere = tempfile::tempdir().unwrap();
    let repo = tempfile::tempdir().unwrap();
    let root = repo.path().to_string_lossy().into_owned();
    let backend = aidaemon_tools::testing::active_execution_backend();
    let git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Alice Rivera")
            .env("GIT_AUTHOR_EMAIL", "alice@example.com")
            .env("GIT_COMMITTER_NAME", "Alice Rivera")
            .env("GIT_COMMITTER_EMAIL", "alice@example.com")
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?} failed");
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    git(&["init"]);
    std::fs::write(repo.path().join("store.py"), "v1\n").unwrap();
    git(&["add", "store.py"]);
    git(&["commit", "-m", "initial"]);
    let tree_id = format!("t{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
    let worktree = peer_mod::provision_peer_worktree(backend.as_ref(), &root, &tree_id, "peer-1")
        .await
        .unwrap();
    let dir = std::path::Path::new(&worktree.path);
    std::fs::write(dir.join("store.py"), "v2\n").unwrap();
    std::fs::write(dir.join("report.py"), "new work\n").unwrap();
    std::fs::create_dir(dir.join("docs")).unwrap();
    symlink("../report.py", dir.join("docs/latest.py")).unwrap();
    symlink(elsewhere.path(), dir.join("node_modules")).unwrap();
    symlink("../../vendor", dir.join("vendor")).unwrap();

    let released = peer_mod::release_peer_worktree(backend.as_ref(), &worktree)
        .await
        .unwrap();
    assert!(released.committed);
    let branch = &worktree.branch;
    let files = git(&["ls-tree", "-r", "--name-only", branch]);
    assert_eq!(
        files.lines().collect::<Vec<_>>(),
        ["docs/latest.py", "report.py", "store.py"]
    );
    assert_eq!(git(&["show", &format!("{branch}:store.py")]), "v2");
    assert_eq!(released.left_out_files, ["node_modules", "vendor"]);
    let kept = released.left_out.expect("the links out are kept apart");
    assert_eq!(
        git(&["show", &format!("{kept}:node_modules")]),
        elsewhere.path().to_string_lossy()
    );

    let restored =
        peer_mod::restore_peer_worktree(backend.as_ref(), &root, &tree_id, "peer-1", branch)
            .await
            .unwrap();
    let back = std::path::Path::new(&restored.path).join("node_modules");
    assert_eq!(std::fs::read_link(back).unwrap(), elsewhere.path());
    let status = std::process::Command::new("git")
        .args(["-C", &restored.path, "status", "--porcelain"])
        .output()
        .unwrap();
    assert_eq!(
        String::from_utf8_lossy(&status.stdout).trim(),
        "?? node_modules\n?? vendor",
        "back untracked, as it was"
    );
    assert!(git(&["for-each-ref", &kept]).is_empty(), "its ref is gone");
    peer_mod::release_peer_worktree(backend.as_ref(), &restored)
        .await
        .unwrap();
}

/// What a release kept off a member's branch is told on its team's board,
/// with how to take a file, so the lead or the owner can if it was work.
#[test]
fn what_was_kept_off_a_branch_is_told_on_the_board() {
    use aidaemon_coding_agents::peer::{PeerTree, PeerWorkspaceMode, SYSTEM_PEER_ID};
    let tree = PeerTree::new("lead-agent", "Lead", None, PeerLimits::default());
    let (peer, _, _) = tree
        .reserve_child("peer-root", "helper", "Fix it", PeerWorkspaceMode::Worktree)
        .unwrap();
    let worktree = peer_mod::PeerWorktree {
        git_root: "/w/main".into(),
        path: "/w/copy".into(),
        branch: "aidaemon/peer-t-peer-1-abc".into(),
        base: None,
        peer_id: peer.clone(),
    };
    let mut released = peer_mod::ReleasedWorktree {
        kept_branch: Some(worktree.branch.clone()),
        committed: true,
        left_out: None,
        left_out_files: Vec::new(),
    };
    peer_mod::post_kept_apart(&tree, &worktree, &released);
    assert!(tree.read_messages("peer-root", 0, false).is_empty());
    released.left_out = Some("refs/aidaemon/left-out/aidaemon/peer-t-peer-1-abc".into());
    released.left_out_files = vec!["node_modules".into(), "vendor".into()];
    peer_mod::post_kept_apart(&tree, &worktree, &released);
    let board = tree.read_messages("peer-root", 0, false);
    assert_eq!(board.len(), 1);
    assert_eq!(board[0].from_peer, SYSTEM_PEER_ID);
    assert!(
        board[0].body.contains("node_modules, vendor"),
        "{}",
        board[0].body
    );
    assert!(
        board[0]
            .body
            .contains("git checkout refs/aidaemon/left-out/aidaemon/peer-t-peer-1-abc -- <file>"),
        "{}",
        board[0].body
    );
}

#[tokio::test]
async fn enable_peer_coordination_and_run_child_peer_in_direct_agent_session() {
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits(
        "echo",
        vec![],
        PeerLimits {
            max_depth: 2,
            max_peers: 4,
            max_messages: 16,
            max_board_wait_secs: 5,
        },
    )
    .await
    .unwrap();

    // Pin the session to a direct coding agent (AIDaemon LLM bypassed).
    crate::session_model::set(
        tool.state.as_ref(),
        "app:direct-peer-test",
        &crate::session_model::SessionModelSetting {
            pinned: None,
            effort: None,
            agent: Some("bash-agent".into()),
            start_from: None,
            worktree: None,
            took_over_from: None,
            cleared_at: None,
        },
    )
    .await
    .unwrap();

    let dir = tempfile::tempdir().unwrap();
    let dir_str = dir.path().to_string_lossy().into_owned();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let session = coord.start_root_tree(
        "bash-agent",
        "Lead task",
        peer_mod::PeerRootContext {
            lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
            session_id: "app:direct-peer-test".into(),
            grant_session: "app:direct-peer-test".into(),
            working_dir: Some(dir_str.clone()),
            read_paths: vec![dir_str.clone()],
            write_paths: vec![dir_str.clone()],
            enforce_native_access: false,
            project: None,
            detached_judge: None,
            spawn_family: None,
            status_tx: None,
            may_send_files: false,
            lead_task: None,
            owner_watches: false,
            turn: None,
        },
        &["bash-agent".into()],
        None,
    );

    // Launch a read-only child peer synchronously via the RuntimePeerLauncher.
    use aidaemon_coding_agents::peer::{PeerLaunchRequest, PeerLauncher};
    let (peer_id, depth, cancel) = session
        .tree
        .reserve_child(
            "peer-root",
            "bash-agent",
            "Inspect dir",
            PeerWorkspaceMode::ReadOnly,
        )
        .unwrap();
    let launched = session
        .launcher
        .launch(PeerLaunchRequest {
            tree_id: session.tree.id().to_string(),
            peer_id,
            parent_peer_id: "peer-root".into(),
            requested_by: "peer-root".into(),
            depth,
            agent: "bash-agent".into(),
            title: "Inspect dir".into(),
            prompt: "echo peer-hello".into(),
            workspace: PeerWorkspaceMode::ReadOnly,
            write_paths: Vec::new(),
            files: Vec::new(),
            continue_run: None,
            wait: true,
            mcp_endpoint: None,
            mcp_keep_alive: None,
            cancel,
        })
        .await
        .unwrap();

    assert!(launched.finished);
    assert_eq!(launched.success, Some(true));
    assert!(
        launched
            .output
            .as_deref()
            .unwrap_or_default()
            .contains("peer-hello"),
        "unexpected peer output: {:?}",
        launched.output
    );
}

/// A peer's `send_file` passes each check in turn: the owner's private
/// conversation, file delivery set up, the run's folders (secrets never),
/// then the conversation's channel.
#[tokio::test]
async fn a_peer_sends_files_only_to_a_private_owner_chat_from_its_folders() {
    use aidaemon_coding_agents::peer::PeerLauncher;
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits("echo", vec![], PeerLimits::default())
        .await
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let dir_str = std::fs::canonicalize(dir.path())
        .unwrap()
        .to_string_lossy()
        .into_owned();
    std::fs::write(dir.path().join("shot.png"), b"synthetic png").unwrap();
    std::fs::write(dir.path().join(".env"), b"SECRET=synthetic").unwrap();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let root = |may_send_files: bool| peer_mod::PeerRootContext {
        lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
        session_id: "app:send-file-test".into(),
        grant_session: "app:send-file-test".into(),
        working_dir: Some(dir_str.clone()),
        read_paths: vec![dir_str.clone()],
        write_paths: Vec::new(),
        enforce_native_access: false,
        project: None,
        detached_judge: None,
        spawn_family: None,
        status_tx: None,
        may_send_files,
        lead_task: None,
        owner_watches: false,
        turn: None,
    };

    let shared = coord.start_root_tree("bash-agent", "Lead", root(false), &[], None);
    let refused = shared
        .launcher
        .send_file("peer-root", "shot.png", None)
        .await
        .unwrap_err();
    assert!(refused.contains("private conversation"), "{refused}");

    let private = coord.start_root_tree("bash-agent", "Lead", root(true), &[], None);
    let unset = private
        .launcher
        .send_file("peer-root", "shot.png", None)
        .await
        .unwrap_err();
    assert!(unset.contains("no file delivery"), "{unset}");

    let inbox = tempfile::tempdir().unwrap();
    tool.enable_peer_file_delivery(inbox.path());
    let secret = private
        .launcher
        .send_file("peer-root", ".env", None)
        .await
        .unwrap_err();
    assert!(secret.contains("never sent"), "{secret}");
    let missing = private
        .launcher
        .send_file("peer-root", "nope.png", None)
        .await
        .unwrap_err();
    assert!(missing.contains("no file at"), "{missing}");
    // Every check passed: only the (unwired) channel is left.
    let channel = private
        .launcher
        .send_file("peer-root", "shot.png", Some("Synthetic shot"))
        .await
        .unwrap_err();
    assert!(channel.contains("not connected"), "{channel}");
}

/// A peer's `share_files` copies what its tree may read (and the owner's
/// uploads in the inbox) into each recipient's own folder, where a
/// confined recipient's sandbox reaches it; anything else is refused.
#[tokio::test]
async fn a_peer_shares_files_into_the_recipients_folder() {
    use aidaemon_coding_agents::peer::{PeerLauncher, PeerState, PeerUpdate};
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits("echo", vec![], PeerLimits::default())
        .await
        .unwrap();
    let lead = tempfile::tempdir().unwrap();
    let lead_dir = std::fs::canonicalize(lead.path()).unwrap();
    std::fs::write(lead_dir.join("review.md"), b"synthetic review").unwrap();
    let inbox = tempfile::tempdir().unwrap();
    std::fs::write(inbox.path().join("shot.png"), b"synthetic png").unwrap();
    tool.enable_peer_file_delivery(inbox.path());
    let lead_str = lead_dir.to_string_lossy().into_owned();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    // A file outside every folder the run may read, made before it started.
    let home = dirs::home_dir().unwrap();
    let outside = tempfile::Builder::new()
        .prefix("aidaemon-share-test")
        .tempfile_in(&home)
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let session = coord.start_root_tree(
        "bash-agent",
        "Lead",
        peer_mod::PeerRootContext {
            lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
            session_id: "app:share-files-test".into(),
            grant_session: "app:share-files-test".into(),
            working_dir: Some(lead_str.clone()),
            read_paths: vec![lead_str.clone()],
            write_paths: Vec::new(),
            enforce_native_access: false,
            project: None,
            detached_judge: None,
            spawn_family: None,
            status_tx: None,
            may_send_files: false,
            lead_task: None,
            owner_watches: false,
            turn: None,
        },
        &[],
        None,
    );
    // A peer working in its own folder, as a worktree peer does.
    let (peer_id, _, _) = session
        .tree
        .reserve_child(
            "peer-root",
            "bash-agent",
            "Review",
            PeerWorkspaceMode::ReadOnly,
        )
        .unwrap();
    let own = tempfile::tempdir().unwrap();
    session.tree.update_peer(
        &peer_id,
        PeerUpdate {
            state: PeerState::Running,
            run_id: None,
            working_dir: Some(own.path().to_string_lossy().into_owned()),
            branch: None,
            output: None,
            resumable: None,
        },
    );

    let inbox_shot = inbox.path().join("shot.png").to_string_lossy().into_owned();
    let note = session
        .launcher
        .share_files(
            "peer-root",
            &["review.md".to_string(), inbox_shot],
            std::slice::from_ref(&peer_id),
        )
        .await
        .unwrap();
    let copies: Vec<std::path::PathBuf> = note
        .lines()
        .skip(1)
        .map(|line| {
            line.trim_start_matches("- `")
                .trim_end_matches(['`', ']'])
                .into()
        })
        .collect();
    assert_eq!(copies.len(), 2, "{note}");
    assert!(
        copies.iter().all(|copy| copy.starts_with(own.path())),
        "{note}"
    );
    assert_eq!(std::fs::read(&copies[0]).unwrap(), b"synthetic review");
    assert_eq!(std::fs::read(&copies[1]).unwrap(), b"synthetic png");

    let unknown = session
        .launcher
        .share_files("peer-root", &["review.md".to_string()], &["peer-9".into()])
        .await
        .unwrap_err();
    assert!(unknown.contains("unknown peer"), "{unknown}");
    // Neither the tree's folders, the inbox nor a temp folder, and made
    // before the run started.
    let refused = session
        .launcher
        .share_files(
            "peer-root",
            &[outside.path().to_string_lossy().into_owned()],
            std::slice::from_ref(&peer_id),
        )
        .await
        .unwrap_err();
    assert!(refused.contains("outside your folders"), "{refused}");
}

/// An owner's conversation keeps one tree for its lead agent: the next run
/// continues it (board and finished peers), unless the owner asked for a
/// fresh session, the folder changed, or the earlier run still runs.
#[tokio::test]
async fn a_conversations_next_lead_run_continues_its_tree() {
    use aidaemon_coding_agents::peer::{PeerState, PeerUpdate};
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits("echo", vec![], PeerLimits::default())
        .await
        .unwrap();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let root = |dir: &str| peer_mod::PeerRootContext {
        lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
        session_id: "app:synthetic-continue".into(),
        grant_session: "app:synthetic-continue".into(),
        working_dir: Some(dir.to_string()),
        read_paths: vec![dir.to_string()],
        write_paths: Vec::new(),
        enforce_native_access: false,
        project: None,
        detached_judge: None,
        spawn_family: None,
        status_tx: None,
        may_send_files: false,
        lead_task: None,
        owner_watches: false,
        turn: None,
    };
    let continuity = |fresh: bool, run: &str| {
        Some(peer_mod::TreeContinuity {
            lead: peer_mod::ConversationLead {
                session_id: "app:synthetic-continue".into(),
                agent: "bash-agent".into(),
            },
            fresh,
            run_id: run.into(),
            took_over_from: None,
            took_over_run: None,
        })
    };
    let end = |tree: &aidaemon_coding_agents::peer::PeerTree| {
        tree.cancel_subtree("peer-root");
        tree.update_peer(
            "peer-root",
            PeerUpdate {
                state: PeerState::Completed,
                run_id: None,
                working_dir: None,
                branch: None,
                output: None,
                resumable: None,
            },
        );
    };

    let first = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root("/w/a"),
        &[],
        continuity(false, "run-1"),
    );
    first
        .tree
        .post_message("peer-root", None, "plan", "HERON note")
        .unwrap();
    // A follow-up queued while the first run still runs is prepared on a
    // stand-in tree, and the conversation keeps the running one.
    let queued = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root("/w/a"),
        &[],
        continuity(false, "run-2"),
    );
    assert_ne!(queued.tree.id(), first.tree.id());
    // Not the owner's message to the agent: the running lead hears nothing.
    assert!(first.tree.take_owner_messages().is_empty());
    // The owner's next message to the agent reaches the running lead now.
    let mut owners = root("/w/a");
    owners.owner_watches = true;
    owners.lead_task = Some("Also read design.md".into());
    let _ = coord.start_root_tree(
        "bash-agent",
        "Lead",
        owners,
        &[],
        continuity(false, "run-3"),
    );
    let shown = first.tree.take_owner_messages();
    assert_eq!(shown.len(), 1);
    assert_eq!(shown[0].body, "Also read design.md");
    let mut binding = peer_mod::ActivePeerBinding {
        tree: queued.tree.clone(),
        peer_id: "peer-root".into(),
        permit_slots: queued.permit_slots.clone(),
        is_root: true,
        launcher: Some(queued.launcher.clone()),
        branch: None,
        rebind: queued.rebind.clone(),
        conversation: None,
        coord: None,
    };
    // Still running at start: it stays on its own tree.
    let mut early = binding.clone();
    assert_eq!(
        early.adopt_conversation_tree(&queued.scoped),
        peer_mod::Adoption::Stayed
    );
    assert_eq!(early.tree.id(), queued.tree.id());
    // Once the first run ended, starting takes the conversation's tree,
    // and the endpoint the agent was given reaches it.
    end(&first.tree);
    assert_eq!(
        binding.adopt_conversation_tree(&queued.scoped),
        peer_mod::Adoption::Moved
    );
    assert_eq!(binding.tree.id(), first.tree.id());
    assert_eq!(
        binding.tree.peer("peer-root").unwrap().run_id.as_deref(),
        Some("run-2")
    );
    assert_eq!(
        binding.tree.read_messages("peer-root", 0, false)[0].body,
        "HERON note"
    );
    assert!(
        binding.adopt_conversation_tree(&queued.scoped) == peer_mod::Adoption::Stayed,
        "only once"
    );
    end(&binding.tree);

    // The real case: one run ends, the next continues its tree.
    let a = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root("/w/a"),
        &[],
        continuity(true, "run-3"),
    );
    a.tree
        .post_message("peer-root", None, "plan", "HERON first")
        .unwrap();
    end(&a.tree);
    let b = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root("/w/a"),
        &[],
        continuity(false, "run-4"),
    );
    assert_eq!(b.tree.id(), a.tree.id(), "the follow-up continues the tree");
    let board = b.tree.read_messages("peer-root", 0, false);
    assert_eq!(board.len(), 1);
    assert_eq!(board[0].body, "HERON first");
    assert_eq!(
        b.tree.peer("peer-root").unwrap().run_id.as_deref(),
        Some("run-4")
    );
    end(&b.tree);

    // A fresh session or another folder starts over.
    let fresh = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root("/w/a"),
        &[],
        continuity(true, "run-5"),
    );
    assert_ne!(fresh.tree.id(), b.tree.id());
    end(&fresh.tree);
    let moved = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root("/w/b"),
        &[],
        continuity(false, "run-6"),
    );
    assert_ne!(moved.tree.id(), fresh.tree.id());
    // Without continuity (a delegation from a regular chat) it is always new.
    end(&moved.tree);
    let other = coord.start_root_tree("bash-agent", "Lead", root("/w/b"), &[], None);
    assert_ne!(other.tree.id(), moved.tree.id());
    end(&other.tree);

    // A follow-up queued in another folder can't take the conversation's
    // tree; once that lead ended, its own tree is the conversation's.
    let in_a = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root("/w/d"),
        &[],
        continuity(true, "run-9"),
    );
    let elsewhere = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root("/w/e"),
        &[],
        continuity(false, "run-10"),
    );
    let mut elsewhere_binding = peer_mod::ActivePeerBinding {
        tree: elsewhere.tree.clone(),
        peer_id: "peer-root".into(),
        permit_slots: elsewhere.permit_slots.clone(),
        is_root: true,
        launcher: Some(elsewhere.launcher.clone()),
        branch: None,
        rebind: elsewhere.rebind.clone(),
        conversation: None,
        coord: None,
    };
    end(&in_a.tree);
    assert_eq!(
        elsewhere_binding.adopt_conversation_tree(&elsewhere.scoped),
        peer_mod::Adoption::Stayed
    );
    end(&elsewhere.tree);
    let next = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root("/w/e"),
        &[],
        continuity(false, "run-11"),
    );
    assert_eq!(
        next.tree.id(),
        elsewhere.tree.id(),
        "the next exchange continues the run that ran last"
    );
    end(&next.tree);

    // A run ends (root marked done), the queued follow-up takes the tree
    // before the ended run's cleanup: that late cleanup leaves the new
    // run's root alone.
    let ending = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root("/w/c"),
        &[],
        continuity(true, "run-7"),
    );
    ending.tree.set_peer_run_id("peer-root", "run-7");
    let ending_binding = peer_mod::ActivePeerBinding {
        tree: ending.tree.clone(),
        peer_id: "peer-root".into(),
        permit_slots: ending.permit_slots.clone(),
        is_root: true,
        launcher: Some(ending.launcher.clone()),
        branch: None,
        rebind: None,
        conversation: None,
        coord: None,
    };
    let follow = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root("/w/c"),
        &[],
        continuity(false, "run-8"),
    );
    let mut follow_binding = peer_mod::ActivePeerBinding {
        tree: follow.tree.clone(),
        peer_id: "peer-root".into(),
        permit_slots: follow.permit_slots.clone(),
        is_root: true,
        launcher: Some(follow.launcher.clone()),
        branch: None,
        rebind: follow.rebind.clone(),
        conversation: None,
        coord: None,
    };
    ending.tree.update_peer(
        "peer-root",
        PeerUpdate {
            state: PeerState::Completed,
            run_id: None,
            working_dir: None,
            branch: None,
            output: None,
            resumable: None,
        },
    );
    assert_eq!(
        follow_binding.adopt_conversation_tree(&follow.scoped),
        peer_mod::Adoption::Moved
    );
    ending_binding.cleanup_children("run-7").await;
    let root_now = follow_binding.tree.peer("peer-root").unwrap();
    assert_eq!(
        root_now.state,
        PeerState::Running,
        "the late cleanup left it alone"
    );
    assert_eq!(root_now.run_id.as_deref(), Some("run-8"));
    follow_binding.cleanup_children("run-8").await;
    assert_eq!(
        follow_binding.tree.peer("peer-root").unwrap().state,
        PeerState::Cancelled,
        "its own run's cleanup still ends it"
    );
}

/// A conversation's tree survives a daemon restart: saved when its lead
/// run ends, read back for the next exchange.
#[tokio::test]
async fn a_conversations_tree_survives_a_restart() {
    use aidaemon_coding_agents::peer::{PeerState, PeerUpdate};
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits("echo", vec![], PeerLimits::default())
        .await
        .unwrap();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let root = || peer_mod::PeerRootContext {
        lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
        session_id: "app:synthetic-restart".into(),
        grant_session: "app:synthetic-restart".into(),
        working_dir: Some("/w/r".into()),
        read_paths: vec!["/w/r".into()],
        write_paths: Vec::new(),
        enforce_native_access: false,
        project: None,
        detached_judge: None,
        spawn_family: None,
        status_tx: None,
        may_send_files: false,
        lead_task: None,
        owner_watches: false,
        turn: None,
    };
    let lead = peer_mod::ConversationLead {
        session_id: "app:synthetic-restart".into(),
        agent: "bash-agent".into(),
    };
    let continuity = |run: &str| {
        Some(peer_mod::TreeContinuity {
            lead: lead.clone(),
            fresh: false,
            run_id: run.into(),
            took_over_from: None,
            took_over_run: None,
        })
    };
    let first = coord.start_root_tree("bash-agent", "Lead", root(), &[], continuity("run-1"));
    first
        .tree
        .post_message("peer-root", None, "plan", "HERON before restart")
        .unwrap();
    let binding = peer_mod::ActivePeerBinding {
        tree: first.tree.clone(),
        peer_id: "peer-root".into(),
        permit_slots: first.permit_slots.clone(),
        is_root: true,
        launcher: Some(first.launcher.clone()),
        branch: None,
        rebind: None,
        conversation: first.conversation.clone(),
        coord: None,
    };
    first.tree.update_peer(
        "peer-root",
        PeerUpdate {
            state: PeerState::Completed,
            run_id: None,
            working_dir: None,
            branch: None,
            output: None,
            resumable: None,
        },
    );
    binding.cleanup_children("run-1").await;
    binding.save_conversation_tree().await;

    coord.forget_conversation_trees();
    coord.load_conversation_tree(&lead).await;
    let next = coord.start_root_tree("bash-agent", "Lead", root(), &[], continuity("run-2"));
    assert_eq!(next.tree.id(), first.tree.id());
    let board = next.tree.read_messages("peer-root", 0, false);
    assert_eq!(board.len(), 1);
    assert_eq!(board[0].body, "HERON before restart");
    assert_eq!(
        next.tree.peer("peer-root").unwrap().run_id.as_deref(),
        Some("run-2")
    );

    // Nothing saved for another conversation: a fresh tree.
    let other = peer_mod::ConversationLead {
        session_id: "app:synthetic-other".into(),
        agent: "bash-agent".into(),
    };
    coord.load_conversation_tree(&other).await;
    let fresh = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root(),
        &[],
        Some(peer_mod::TreeContinuity {
            lead: other,
            fresh: false,
            run_id: "run-3".into(),
            took_over_from: None,
            took_over_run: None,
        }),
    );
    assert_ne!(fresh.tree.id(), first.tree.id());

    // A wiped conversation: its lead ended and nothing is saved (the wipe
    // deleted it), so the tree kept in memory goes too.
    let wiped = peer_mod::ConversationLead {
        session_id: "app:synthetic-wiped".into(),
        agent: "bash-agent".into(),
    };
    let wiped_continuity = |run: &str| {
        Some(peer_mod::TreeContinuity {
            lead: wiped.clone(),
            fresh: false,
            run_id: run.into(),
            took_over_from: None,
            took_over_run: None,
        })
    };
    let before =
        coord.start_root_tree("bash-agent", "Lead", root(), &[], wiped_continuity("run-4"));
    before
        .tree
        .post_message("peer-root", None, "plan", "erased")
        .unwrap();
    before.tree.update_peer(
        "peer-root",
        PeerUpdate {
            state: PeerState::Completed,
            run_id: None,
            working_dir: None,
            branch: None,
            output: None,
            resumable: None,
        },
    );
    coord.load_conversation_tree(&wiped).await;
    let after = coord.start_root_tree("bash-agent", "Lead", root(), &[], wiped_continuity("run-5"));
    assert_ne!(after.tree.id(), before.tree.id());
    assert!(after.tree.read_messages("peer-root", 0, false).is_empty());
}

/// A new peer is told what its lead was asked, as background before its
/// own brief, so a thin brief is not all it knows.
#[test]
fn a_new_peer_is_told_what_its_lead_was_asked() {
    let prompt =
        peer_mod::lead_context_header("Add dark mode to the settings page", "Write the CSS tokens");
    let background = prompt.find("Add dark mode").unwrap();
    let task = prompt.find("## Your task\nWrite the CSS tokens").unwrap();
    assert!(background < task, "{prompt}");
    let long = "x".repeat(5_000);
    assert!(peer_mod::lead_context_header(&long, "brief").len() < 2_200);
    assert_eq!(peer_mod::lead_context_header("  ", "brief"), "brief");
}

/// A coding-agent conversation runs with no model, and its peers never put
/// a contested write to the coordinator: two peers of a direct-agent lead
/// that change the same file are recorded in the tree's ledger, and nothing
/// escalates (each escalation, answered or not, is logged) or is refused.
#[tokio::test]
async fn peers_of_a_direct_agent_lead_writing_one_file_never_escalate() {
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits(
        "echo",
        vec![],
        PeerLimits {
            max_depth: 2,
            max_peers: 4,
            max_messages: 16,
            max_board_wait_secs: 5,
        },
    )
    .await
    .unwrap();
    let session_id = "app:synthetic-no-model-lead";
    crate::session_model::set(
        tool.state.as_ref(),
        session_id,
        &crate::session_model::SessionModelSetting {
            pinned: None,
            effort: None,
            agent: Some("bash-agent".into()),
            start_from: None,
            worktree: None,
            took_over_from: None,
            cleared_at: None,
        },
    )
    .await
    .unwrap();

    let dir = tempfile::tempdir().unwrap();
    let dir_str = dir.path().to_string_lossy().into_owned();
    let shared = dir.path().join("shared.txt").to_string_lossy().into_owned();
    std::fs::write(&shared, "initial\n").unwrap();
    let family = crate::authority::SpawnFamily::new(Default::default());
    // The lead's turn is the tree's root, as a turn with no inherited
    // authority binds it.
    family
        .coordination()
        .bind_root(session_id, "Change the synthetic file", "turn-1");
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let session = coord.start_root_tree(
        "bash-agent",
        "Lead task",
        peer_mod::PeerRootContext {
            lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
            session_id: session_id.into(),
            grant_session: session_id.into(),
            working_dir: Some(dir_str.clone()),
            read_paths: vec![dir_str.clone()],
            write_paths: vec![dir_str.clone()],
            enforce_native_access: false,
            project: None,
            detached_judge: None,
            spawn_family: Some(family.clone()),
            status_tx: None,
            may_send_files: false,
            lead_task: None,
            owner_watches: false,
            turn: None,
        },
        &["bash-agent".into()],
        None,
    );

    use aidaemon_coding_agents::peer::{PeerLaunchRequest, PeerLauncher};
    for line in ["peer-one", "peer-two"] {
        let (peer_id, depth, cancel) = session
            .tree
            .reserve_child("peer-root", "bash-agent", line, PeerWorkspaceMode::Subpath)
            .unwrap();
        let launched = session
            .launcher
            .launch(PeerLaunchRequest {
                tree_id: session.tree.id().to_string(),
                peer_id,
                parent_peer_id: "peer-root".into(),
                requested_by: "peer-root".into(),
                depth,
                agent: "bash-agent".into(),
                title: line.into(),
                prompt: format!("printf '{line}\\n' > '{shared}'; echo wrote"),
                workspace: PeerWorkspaceMode::Subpath,
                write_paths: vec![shared.clone()],
                files: Vec::new(),
                continue_run: None,
                wait: true,
                mcp_endpoint: None,
                mcp_keep_alive: None,
                cancel,
            })
            .await
            .unwrap();
        assert_eq!(launched.success, Some(true), "{:?}", launched.output);
    }

    let ledger = family
        .active_coordination()
        .expect("a writing peer joins the tree's coordination");
    let tracked = ledger.tracked_paths();
    assert!(
        tracked
            .iter()
            .any(|path| std::path::Path::new(path).file_name() == Some("shared.txt".as_ref())),
        "{tracked:?}"
    );
    let entries = ledger.log_entries();
    assert!(
        !entries.iter().any(|entry| matches!(
            entry,
            crate::coordination::LogEntry::Escalated { .. }
                | crate::coordination::LogEntry::StaleWriteRefused { .. }
                | crate::coordination::LogEntry::ContestSettled { .. }
        )),
        "{entries:?}"
    );
}

/// The owner wrote to a running lead: the message reached it, and a run
/// was queued behind it in case it did not. When the lead was shown the
/// message and finished, the queued run is not needed; when it failed, or
/// never saw the message, the queued run goes on.
#[tokio::test]
async fn a_lead_that_took_the_owners_message_makes_its_queued_run_unneeded() {
    use aidaemon_coding_agents::peer::{PeerState, PeerUpdate};
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits("echo", vec![], PeerLimits::default())
        .await
        .unwrap();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let root = |session: &str, owner_message: Option<&str>| peer_mod::PeerRootContext {
        lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
        session_id: session.into(),
        grant_session: session.into(),
        working_dir: Some("/w/a".into()),
        read_paths: vec!["/w/a".into()],
        write_paths: Vec::new(),
        enforce_native_access: false,
        project: None,
        detached_judge: None,
        spawn_family: None,
        status_tx: None,
        may_send_files: false,
        lead_task: owner_message.map(str::to_string),
        owner_watches: owner_message.is_some(),
        turn: None,
    };
    let continuity = |session: &str, run: &str| {
        Some(peer_mod::TreeContinuity {
            lead: peer_mod::ConversationLead {
                session_id: session.into(),
                agent: "bash-agent".into(),
            },
            fresh: false,
            run_id: run.into(),
            took_over_from: None,
            took_over_run: None,
        })
    };
    let end = |tree: &aidaemon_coding_agents::peer::PeerTree, state: PeerState| {
        tree.update_peer(
            "peer-root",
            PeerUpdate {
                state,
                run_id: None,
                working_dir: None,
                branch: None,
                output: None,
                resumable: None,
            },
        );
    };
    let start = |session: &str, owner_message: Option<&str>, run: &str| {
        coord.start_root_tree(
            "bash-agent",
            "Lead",
            root(session, owner_message),
            &[],
            continuity(session, run),
        )
    };
    let binding = |session: &peer_mod::RootPeerSession| peer_mod::ActivePeerBinding {
        tree: session.tree.clone(),
        peer_id: "peer-root".into(),
        permit_slots: session.permit_slots.clone(),
        is_root: true,
        launcher: Some(session.launcher.clone()),
        branch: None,
        rebind: session.rebind.clone(),
        conversation: None,
        coord: None,
    };

    // Shown and finished: not needed.
    let lead = start("app:synthetic-took", None, "run-1");
    let follow = start("app:synthetic-took", Some("Also check the README"), "run-2");
    assert_eq!(lead.tree.take_owner_messages().len(), 1);
    end(&lead.tree, PeerState::Completed);
    assert_eq!(
        binding(&follow).adopt_conversation_tree(&follow.scoped),
        peer_mod::Adoption::LeadTookMessage
    );

    // Shown, but the lead failed: the queued run goes on.
    let lead = start("app:synthetic-failed", None, "run-1");
    let follow = start(
        "app:synthetic-failed",
        Some("Also check the README"),
        "run-2",
    );
    assert_eq!(lead.tree.take_owner_messages().len(), 1);
    end(&lead.tree, PeerState::Failed);
    assert_eq!(
        binding(&follow).adopt_conversation_tree(&follow.scoped),
        peer_mod::Adoption::Moved
    );

    // Never shown: the queued run goes on.
    let lead = start("app:synthetic-unseen", None, "run-1");
    let follow = start(
        "app:synthetic-unseen",
        Some("Also check the README"),
        "run-2",
    );
    end(&lead.tree, PeerState::Completed);
    assert_eq!(
        binding(&follow).adopt_conversation_tree(&follow.scoped),
        peer_mod::Adoption::Moved
    );
}

/// A file a run made outside its folders (an agent's own scratch space) may
/// be sent: it was created after the run started. One that already existed
/// is not, even next to it, and the root admits only that one file.
#[test]
fn only_files_created_since_the_run_started_count_as_its_own() {
    let scratch = tempfile::tempdir().unwrap();
    let old = scratch.path().join("old.txt");
    std::fs::write(&old, "before").unwrap();
    let before_new = std::time::SystemTime::now();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let made = scratch.path().join("shot.png");
    std::fs::write(&made, "png").unwrap();
    let paths = |names: &[&str]| -> Vec<String> {
        names
            .iter()
            .map(|name| scratch.path().join(name).to_string_lossy().into_owned())
            .collect()
    };

    let roots = peer_mod::created_since(&paths(&["shot.png", "old.txt"]), None, before_new);
    assert_eq!(roots, vec![dunce::canonicalize(&made).unwrap()]);
    // Relative to the caller's folder; a missing file is no root.
    let relative = peer_mod::created_since(
        &["shot.png".to_string(), "gone.png".to_string()],
        Some(scratch.path()),
        before_new,
    );
    assert_eq!(relative, vec![dunce::canonicalize(&made).unwrap()]);
    // Made before the run started: not the run's.
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
    assert!(peer_mod::created_since(&paths(&["shot.png"]), None, later).is_empty());
}

/// A team is kept as it changes, not only when its lead ends: a crash mid-run
/// loses none of its board or roster.
#[tokio::test]
async fn a_team_is_kept_while_its_lead_still_runs() {
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits("echo", vec![], PeerLimits::default())
        .await
        .unwrap();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let root = peer_mod::PeerRootContext {
        lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
        session_id: "app:synthetic-live-team".into(),
        grant_session: "app:synthetic-live-team".into(),
        working_dir: Some("/w/live".into()),
        read_paths: vec!["/w/live".into()],
        write_paths: Vec::new(),
        enforce_native_access: false,
        project: None,
        detached_judge: None,
        spawn_family: None,
        status_tx: None,
        may_send_files: false,
        lead_task: None,
        owner_watches: false,
        turn: None,
    };
    let lead = peer_mod::ConversationLead {
        session_id: "app:synthetic-live-team".into(),
        agent: "bash-agent".into(),
    };
    let session = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root,
        &[],
        Some(peer_mod::TreeContinuity {
            lead: lead.clone(),
            fresh: false,
            run_id: "run-live".into(),
            took_over_from: None,
            took_over_run: None,
        }),
    );
    session.tree.set_peer_run_id("peer-root", "run-live");
    // A lead alone is no team: nothing kept.
    coord.team.flushed().await;
    assert!(
        tool.state
            .conversation_team(&lead.session_id, &lead.agent, 64)
            .await
            .unwrap()
            .is_none()
    );
    session
        .tree
        .post_message("peer-root", None, "plan", "OSPREY mid-run")
        .unwrap();
    coord.team.flushed().await;
    let saved = tool
        .state
        .conversation_team(&lead.session_id, &lead.agent, 64)
        .await
        .unwrap()
        .expect("kept while the lead runs");
    assert_eq!(saved.team.tree_id, session.tree.id());
    assert_eq!(saved.posts.len(), 1);
    assert_eq!(saved.posts[0].lead_run.as_deref(), Some("run-live"));
    assert!(saved.posts[0].data.contains("OSPREY mid-run"));

    // A restart while it ran: the kept team comes back, its lead stopped.
    coord.forget_conversation_trees();
    coord.load_conversation_tree(&lead).await;
    let next = coord.start_root_tree(
        "bash-agent",
        "Lead",
        peer_mod::PeerRootContext {
            lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
            session_id: "app:synthetic-live-team".into(),
            grant_session: "app:synthetic-live-team".into(),
            working_dir: Some("/w/live".into()),
            read_paths: vec!["/w/live".into()],
            write_paths: Vec::new(),
            enforce_native_access: false,
            project: None,
            detached_judge: None,
            spawn_family: None,
            status_tx: None,
            may_send_files: false,
            lead_task: None,
            owner_watches: false,
            turn: None,
        },
        &[],
        Some(peer_mod::TreeContinuity {
            lead: lead.clone(),
            fresh: false,
            run_id: "run-after".into(),
            took_over_from: None,
            took_over_run: None,
        }),
    );
    assert_eq!(next.tree.id(), session.tree.id());
    assert_eq!(
        next.tree.read_messages("peer-root", 0, false)[0].body,
        "OSPREY mid-run"
    );
}

/// A tree saved the old way (one settings entry) moves into the team
/// records the first time it is read, and the old entry goes.
#[tokio::test]
async fn a_tree_saved_the_old_way_moves_into_the_team_records() {
    use aidaemon_coding_agents::peer::PeerTree;
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits("echo", vec![], PeerLimits::default())
        .await
        .unwrap();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let lead = peer_mod::ConversationLead {
        session_id: "app:synthetic-legacy".into(),
        agent: "bash-agent".into(),
    };
    let old = PeerTree::new(
        "bash-agent",
        "Lead",
        Some("/w/old".into()),
        PeerLimits::default(),
    );
    old.post_message("peer-root", None, "plan", "KESTREL kept the old way")
        .unwrap();
    old.post_owner_message("an owner note").unwrap();
    let mut snapshot = old.snapshot();
    snapshot.owner_seen = None;
    let key = crate::state::peer_tree_settings_key(&lead.session_id, &lead.agent);
    tool.state
        .set_setting(&key, &serde_json::to_string(&snapshot).unwrap())
        .await
        .unwrap();

    coord.load_conversation_tree(&lead).await;
    assert!(tool.state.get_setting(&key).await.unwrap().is_none());
    let saved = tool
        .state
        .conversation_team(&lead.session_id, &lead.agent, 64)
        .await
        .unwrap()
        .expect("moved");
    assert_eq!(saved.team.tree_id, old.id());
    assert_eq!(saved.posts.len(), 2);
    // The owner's note it carried was answered before: not shown again.
    coord.forget_conversation_trees();
    coord.load_conversation_tree(&lead).await;
    let restored = coord.start_root_tree(
        "bash-agent",
        "Lead",
        peer_mod::PeerRootContext {
            lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
            session_id: lead.session_id.clone(),
            grant_session: lead.session_id.clone(),
            working_dir: Some("/w/old".into()),
            read_paths: vec!["/w/old".into()],
            write_paths: Vec::new(),
            enforce_native_access: false,
            project: None,
            detached_judge: None,
            spawn_family: None,
            status_tx: None,
            may_send_files: false,
            lead_task: None,
            owner_watches: false,
            turn: None,
        },
        &[],
        Some(peer_mod::TreeContinuity {
            lead: lead.clone(),
            fresh: false,
            run_id: "run-next".into(),
            took_over_from: None,
            took_over_run: None,
        }),
    );
    assert_eq!(restored.tree.id(), old.id());
    assert!(restored.tree.take_owner_messages().is_empty());
}

/// Two members of one exchange writing the same file (each in its own
/// folder) is said on the board by the daemon, once their runs end.
#[tokio::test]
async fn members_writing_the_same_file_are_told_on_the_board() {
    use aidaemon_coding_agents::peer::{PeerTree, PeerWorkspaceMode, SYSTEM_PEER_ID};
    let (tool, _db) = setup_bash_tool().await;
    let runs = tool.run_handles().runs;
    let tree = PeerTree::new(
        "lead-agent",
        "Lead",
        Some("/w/main".into()),
        PeerLimits::default(),
    );
    let (peer, _, _) = tree
        .reserve_child("peer-root", "helper", "Fix it", PeerWorkspaceMode::Worktree)
        .unwrap();
    tree.set_peer_run_id("peer-root", "run-lead");
    tree.begin_run(&peer, "run-peer");
    tree.update_peer(
        &peer,
        aidaemon_coding_agents::peer::PeerUpdate {
            state: aidaemon_coding_agents::peer::PeerState::Running,
            run_id: Some("run-peer".into()),
            working_dir: Some("/w/copy".into()),
            branch: None,
            output: None,
            resumable: None,
        },
    );
    for (run, member, file) in [
        ("run-lead", "peer-root", "/w/main/src/parse.rs"),
        ("run-peer", peer.as_str(), "/w/copy/src/parse.rs"),
    ] {
        runs.begin(run, "app:synthetic-overlap", "work", None);
        runs.set_team(run, tree.id(), member, Some("run-lead"));
        runs.wrote(run, file);
    }
    // Each run ends in turn; the second sees the first's files.
    super::super::team::note_overlaps(&runs, &tree, "peer-root", "run-lead");
    super::super::team::note_overlaps(&runs, &tree, &peer, "run-peer");
    let board = tree.read_messages("peer-root", 0, false);
    assert_eq!(board.len(), 1, "{board:?}");
    assert_eq!(board[0].from_peer, SYSTEM_PEER_ID);
    assert!(board[0].body.contains("src/parse.rs"), "{}", board[0].body);
    assert!(!board[0].untrusted);
    // The typed record the owner's apps read, kept with the tree.
    let overlaps = tree.overlaps();
    assert_eq!(overlaps.len(), 1);
    assert_eq!(overlaps[0].files, vec!["src/parse.rs".to_string()]);
    assert_eq!(overlaps[0].lead_run.as_deref(), Some("run-lead"));
    // Once per set of members and files.
    super::super::team::note_overlaps(&runs, &tree, &peer, "run-peer");
    assert_eq!(tree.read_messages("peer-root", 0, false).len(), 1);
}

/// The same folder written two ways (a link, as macOS's `/tmp` is
/// `/private/tmp`) still compares alike.
#[tokio::test]
async fn an_overlap_is_seen_through_a_linked_folder() {
    use aidaemon_coding_agents::peer::{PeerTree, PeerWorkspaceMode};
    let real = tempfile::tempdir().unwrap();
    let links = tempfile::tempdir().unwrap();
    let linked = links.path().join("main");
    #[cfg(unix)]
    std::os::unix::fs::symlink(real.path(), &linked).unwrap();
    #[cfg(not(unix))]
    return;
    let copy = tempfile::tempdir().unwrap();
    for dir in [real.path(), copy.path()] {
        std::fs::write(dir.join("tokens.py"), "x").unwrap();
    }
    let (tool, _db) = setup_bash_tool().await;
    let runs = tool.run_handles().runs;
    let tree = PeerTree::new(
        "lead-agent",
        "Lead",
        Some(linked.to_string_lossy().into_owned()),
        PeerLimits::default(),
    );
    let (peer, _, _) = tree
        .reserve_child("peer-root", "helper", "Fix it", PeerWorkspaceMode::Worktree)
        .unwrap();
    tree.set_peer_run_id("peer-root", "run-lead");
    tree.begin_run(&peer, "run-peer");
    tree.update_peer(
        &peer,
        aidaemon_coding_agents::peer::PeerUpdate {
            state: aidaemon_coding_agents::peer::PeerState::Running,
            run_id: Some("run-peer".into()),
            working_dir: Some(copy.path().to_string_lossy().into_owned()),
            branch: None,
            output: None,
            resumable: None,
        },
    );
    let lead_file = real.path().join("tokens.py");
    let peer_file = copy.path().join("tokens.py");
    for (run, member, file) in [
        (
            "run-lead",
            "peer-root",
            lead_file.to_string_lossy().into_owned(),
        ),
        (
            "run-peer",
            peer.as_str(),
            peer_file.to_string_lossy().into_owned(),
        ),
    ] {
        runs.begin(run, "app:synthetic-linked", "work", None);
        runs.set_team(run, tree.id(), member, Some("run-lead"));
        runs.wrote(run, &file);
    }
    // The peer's run ends and its record goes before the lead's ends.
    super::super::team::note_overlaps(&runs, &tree, &peer, "run-peer");
    runs.forget("run-peer");
    super::super::team::note_overlaps(&runs, &tree, "peer-root", "run-lead");
    let overlaps = tree.overlaps();
    assert_eq!(overlaps.len(), 1, "{overlaps:?}");
    assert_eq!(overlaps[0].files, vec!["tokens.py".to_string()]);
}

/// With no folder on record for a member, its files compare from the top of
/// their repository (a copy of its own has its own top).
#[tokio::test]
async fn an_overlap_is_seen_from_each_repositorys_top() {
    use aidaemon_coding_agents::peer::{PeerTree, PeerWorkspaceMode};
    let main = tempfile::tempdir().unwrap();
    let copy = tempfile::tempdir().unwrap();
    for dir in [main.path(), copy.path()] {
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/tokens.py"), "x").unwrap();
    }
    let (tool, _db) = setup_bash_tool().await;
    let runs = tool.run_handles().runs;
    let tree = PeerTree::new("lead-agent", "Lead", None, PeerLimits::default());
    let (peer, _, _) = tree
        .reserve_child("peer-root", "helper", "Fix it", PeerWorkspaceMode::Worktree)
        .unwrap();
    tree.set_peer_run_id("peer-root", "run-lead");
    tree.begin_run(&peer, "run-peer");
    for (run, member, dir) in [
        ("run-lead", "peer-root", main.path()),
        ("run-peer", peer.as_str(), copy.path()),
    ] {
        runs.begin(run, "app:synthetic-tops", "work", None);
        runs.set_team(run, tree.id(), member, Some("run-lead"));
        runs.wrote(run, &dir.join("src/tokens.py").to_string_lossy());
    }
    super::super::team::note_overlaps(&runs, &tree, &peer, "run-peer");
    runs.forget("run-peer");
    super::super::team::note_overlaps(&runs, &tree, "peer-root", "run-lead");
    let overlaps = tree.overlaps();
    assert_eq!(overlaps.len(), 1, "{overlaps:?}");
    assert_eq!(overlaps[0].files, vec!["src/tokens.py".to_string()]);
}

/// After a restart, the owner's message to a member of a kept team finds
/// it from the team's records and brings its lead back (no lead run needed),
/// with the limits given now.
#[tokio::test]
async fn a_member_of_a_team_kept_across_a_restart_is_found_and_its_lead_brought_back() {
    use aidaemon_coding_agents::peer::{PeerState, PeerUpdate, PeerWorkspaceMode};
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits("echo", vec![], PeerLimits::default())
        .await
        .unwrap();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let root = || peer_mod::PeerRootContext {
        lead_mode: Some(aidaemon_coding_agents::PermissionMode::Checked),
        session_id: "app:synthetic-member".into(),
        grant_session: "app:synthetic-member".into(),
        working_dir: Some("/w/m".into()),
        read_paths: vec!["/w/m".into()],
        write_paths: Vec::new(),
        enforce_native_access: false,
        project: None,
        detached_judge: None,
        spawn_family: None,
        status_tx: None,
        may_send_files: false,
        lead_task: None,
        owner_watches: false,
        turn: None,
    };
    let lead = peer_mod::ConversationLead {
        session_id: "app:synthetic-member".into(),
        agent: "bash-agent".into(),
    };
    let first = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root(),
        &[],
        Some(peer_mod::TreeContinuity {
            lead: lead.clone(),
            fresh: false,
            run_id: "run-1".into(),
            took_over_from: None,
            took_over_run: None,
        }),
    );
    let (member, _, _) = first
        .tree
        .reserve_child(
            "peer-root",
            "bash-agent",
            "Fix it",
            PeerWorkspaceMode::ReadOnly,
        )
        .unwrap();
    let ended = |peer: &str, run: &str| PeerUpdate {
        state: PeerState::Completed,
        run_id: Some(run.into()),
        working_dir: None,
        branch: None,
        output: None,
        resumable: Some(peer != "peer-root"),
    };
    first
        .tree
        .update_peer(&member, ended(&member, "run-member"));
    first
        .tree
        .update_peer("peer-root", ended("peer-root", "run-1"));
    let binding = peer_mod::ActivePeerBinding {
        tree: first.tree.clone(),
        peer_id: "peer-root".into(),
        permit_slots: first.permit_slots.clone(),
        is_root: true,
        launcher: Some(first.launcher.clone()),
        branch: None,
        rebind: None,
        conversation: first.conversation.clone(),
        coord: None,
    };
    binding.cleanup_children("run-1").await;
    binding.save_conversation_tree().await;

    coord.forget_conversation_trees();
    let agents = vec!["bash-agent".to_string()];
    assert!(
        coord
            .member_in_conversation("app:synthetic-member", &agents, &["run-1"])
            .await
            .is_none(),
        "the lead is not a member"
    );
    let (tree, peer) = coord
        .member_in_conversation("app:synthetic-member", &agents, &["run-member"])
        .await
        .expect("the member is found from the team's records");
    assert_eq!(tree.id(), first.tree.id());
    assert_eq!(peer, member);
    let brought_back = coord.lead_of(&tree, root());
    // Kept: the next message finds the same lead.
    assert!(Arc::ptr_eq(&brought_back, &coord.lead_of(&tree, root())));

    // The conversation's next message to its agent goes on from the lead's
    // own session, never from the member's, though the member's run is the
    // agent's latest there that kept its session.
    for run in ["run-1", "run-member"] {
        let id = tool
            .state
            .log_cli_agent_start(
                Some(run),
                "app:synthetic-member",
                "bash-agent",
                "work",
                None,
            )
            .await
            .unwrap();
        tool.state.note_cli_agent_run(id, run, None).await.unwrap();
        tool.state
            .set_cli_agent_session(id, &format!("session-of-{run}"))
            .await
            .unwrap();
        tool.state
            .set_cli_agent_keeps_session(id, true)
            .await
            .unwrap();
    }
    assert_eq!(
        tool.state
            .latest_kept_cli_agent_run("app:synthetic-member", "bash-agent")
            .await
            .unwrap()
            .as_deref(),
        Some("run-member")
    );
    assert_eq!(
        tool.conversation_session_run("app:synthetic-member", "bash-agent")
            .await
            .unwrap()
            .as_deref(),
        Some("run-1")
    );
}

/// A conversation whose agent asked the owner something reads as waiting
/// on the owner to the other conversations (`list_conversations`) until the
/// owner writes to it.
#[tokio::test]
async fn a_conversation_with_an_open_question_waits_on_the_owner() {
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits("echo", vec![], PeerLimits::default())
        .await
        .unwrap();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let root = peer_mod::PeerRootContext {
        lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
        session_id: "app:synthetic-asking".into(),
        grant_session: "app:synthetic-asking".into(),
        working_dir: Some("/w/r".into()),
        read_paths: vec!["/w/r".into()],
        write_paths: Vec::new(),
        enforce_native_access: false,
        project: None,
        detached_judge: None,
        spawn_family: None,
        status_tx: None,
        may_send_files: false,
        lead_task: None,
        owner_watches: false,
        turn: None,
    };
    let lead = peer_mod::ConversationLead {
        session_id: "app:synthetic-asking".into(),
        agent: "bash-agent".into(),
    };
    let session = coord.start_root_tree(
        "bash-agent",
        "Lead",
        root,
        &[],
        Some(peer_mod::TreeContinuity {
            lead,
            fresh: false,
            run_id: "run-1".into(),
            took_over_from: None,
            took_over_run: None,
        }),
    );
    let waiting = |coord: &peer_mod::PeerCoordinator| -> Vec<String> {
        coord
            .leads_waiting_on_owner()
            .into_iter()
            .map(|lead| lead.session_id)
            .collect()
    };
    assert!(waiting(coord).is_empty());
    session
        .tree
        .ask_owner("peer-root", "Which port should the server use?", Vec::new())
        .unwrap();
    assert_eq!(waiting(coord), vec!["app:synthetic-asking".to_string()]);
    assert_eq!(coord.leads_waiting_on_owner()[0].agent, "bash-agent");
    session.tree.post_owner_message("Use 4100").unwrap();
    assert!(waiting(coord).is_empty());
}

/// After the owner switches a conversation from one agent to another, the
/// old agent's tree (and its unanswered question) no longer speaks for it.
#[test]
fn only_the_current_agents_tree_speaks_for_a_switched_conversation() {
    assert!(peer_mod::lead_is_current(Some("claude"), "claude"));
    assert!(!peer_mod::lead_is_current(Some("claude"), "codex"));
    assert!(peer_mod::lead_is_current(None, "codex"));
}

/// The owner switches a conversation to another agent: the team the earlier
/// lead built (members, their sessions, the board) becomes the new lead's
/// once the earlier lead's run has ended, and the earlier lead's own run is
/// still found for switching back.
#[tokio::test]
async fn a_switched_conversations_team_goes_to_its_new_lead() {
    use aidaemon_coding_agents::peer::{PeerState, PeerUpdate, PeerWorkspaceMode};
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits("echo", vec![], PeerLimits::default())
        .await
        .unwrap();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let session = "app:synthetic-switch-team";
    let root = || peer_mod::PeerRootContext {
        lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
        session_id: session.into(),
        grant_session: session.into(),
        working_dir: Some("/w/heron".into()),
        read_paths: vec!["/w/heron".into()],
        write_paths: Vec::new(),
        enforce_native_access: false,
        project: None,
        detached_judge: None,
        spawn_family: None,
        status_tx: None,
        may_send_files: false,
        lead_task: None,
        owner_watches: false,
        turn: None,
    };
    let continuity = |agent: &str, run: &str, from: Option<&str>| {
        Some(peer_mod::TreeContinuity {
            lead: peer_mod::ConversationLead {
                session_id: session.into(),
                agent: agent.into(),
            },
            fresh: false,
            run_id: run.into(),
            took_over_from: from.map(str::to_string),
            took_over_run: None,
        })
    };
    let end = |tree: &aidaemon_coding_agents::peer::PeerTree, peer: &str| {
        tree.update_peer(
            peer,
            PeerUpdate {
                state: PeerState::Completed,
                run_id: None,
                working_dir: None,
                branch: None,
                output: None,
                resumable: None,
            },
        );
    };

    let first = coord.start_root_tree(
        "codex",
        "Lead",
        root(),
        &[],
        continuity("codex", "run-codex-1", None),
    );
    first.tree.set_peer_run_id("peer-root", "run-codex-1");
    first
        .tree
        .post_message("peer-root", None, "plan", "OSPREY split")
        .unwrap();
    let (member, _, _) = first
        .tree
        .reserve_child(
            "peer-root",
            "agy",
            "Review the parser",
            PeerWorkspaceMode::ReadOnly,
        )
        .unwrap();
    end(&first.tree, &member);

    // The earlier lead still works: its team stays its own.
    let early = coord.start_root_tree(
        "claude",
        "Lead",
        root(),
        &[],
        continuity("claude", "run-claude-0", Some("codex")),
    );
    assert_ne!(early.tree.id(), first.tree.id());
    assert_eq!(first.tree.peer("peer-root").unwrap().agent, "codex");

    // Once it ended, the new lead's run continues that team; a run in
    // another folder (the conversation's worktree) cannot go on with it,
    // so the team stays its own agent's, nothing of it lost.
    first.tree.cancel_subtree("peer-root");
    end(&first.tree, "peer-root");
    let elsewhere = coord.start_root_tree(
        "claude",
        "Lead",
        peer_mod::PeerRootContext {
            working_dir: Some("/w/heron-worktree".into()),
            read_paths: vec!["/w/heron-worktree".into()],
            ..root()
        },
        &[],
        continuity("claude", "run-claude-0b", Some("codex")),
    );
    assert_ne!(elsewhere.tree.id(), first.tree.id());
    assert_eq!(first.tree.peer("peer-root").unwrap().agent, "codex");
    assert_eq!(first.tree.peer(&member).unwrap().agent, "agy");
    elsewhere.tree.cancel_subtree("peer-root");
    end(&elsewhere.tree, "peer-root");
    let switched = coord.start_root_tree(
        "claude",
        "Lead",
        root(),
        &[],
        continuity("claude", "run-claude-1", Some("codex")),
    );
    assert_eq!(switched.tree.id(), first.tree.id());
    let lead = switched.tree.peer("peer-root").unwrap();
    assert_eq!(lead.agent, "claude");
    assert_eq!(lead.run_id.as_deref(), Some("run-claude-1"));
    assert_eq!(switched.tree.peer(&member).unwrap().agent, "agy");
    // Codex stays in the group as a member, its session the one it led in.
    let codex_member = switched
        .tree
        .peers()
        .into_iter()
        .find(|peer| peer.agent == "codex")
        .expect("the lead before stays a member");
    assert_eq!(codex_member.run_id.as_deref(), Some("run-codex-1"));
    assert!(codex_member.resumable);
    assert_eq!(
        switched.tree.read_messages("peer-root", 0, false)[0].body,
        "OSPREY split"
    );
    // Switching back finds the earlier lead's own run on the team.
    let codex = peer_mod::ConversationLead {
        session_id: session.into(),
        agent: "codex".into(),
    };
    assert_eq!(coord.lead_run(&codex).await.as_deref(), Some("run-codex-1"));
    let team = coord
        .switched_team(session, "codex", "claude")
        .await
        .expect("the team the earlier lead built");
    assert_eq!(team.id(), first.tree.id());

    // The new lead is told how to reach it; the members' titles are data.
    let note = super::super::prompt::team_handover("Codex", &team);
    assert!(
        note.contains(&format!("`{member}` (agy, done): Review the parser")),
        "{note}"
    );
    assert!(note.contains("message_peer"), "{note}");
    assert!(note.contains(aidaemon_policies::UNTRUSTED_PREFIX), "{note}");
}

/// The agent that led before had no group of its own (it delegated to no
/// one): it joins the new lead's group as a member with its last run.
#[tokio::test]
async fn an_earlier_lead_with_no_group_joins_its_successors() {
    let (tool, _db) = setup_bash_tool().await;
    let tool = Arc::new(tool);
    tool.enable_peer_coordination_with_limits("echo", vec![], PeerLimits::default())
        .await
        .unwrap();
    let coord = tool.peer_coord.get().expect("peer_coord enabled");
    let session = "app:synthetic-switch-alone";
    let root = peer_mod::PeerRootContext {
        lead_mode: Some(aidaemon_coding_agents::PermissionMode::FullAccess),
        session_id: session.into(),
        grant_session: session.into(),
        working_dir: Some("/w/osprey".into()),
        read_paths: vec!["/w/osprey".into()],
        write_paths: Vec::new(),
        enforce_native_access: false,
        project: None,
        detached_judge: None,
        spawn_family: None,
        status_tx: None,
        may_send_files: false,
        lead_task: None,
        owner_watches: false,
        turn: None,
    };
    let started = coord.start_root_tree(
        "claude",
        "Lead",
        root,
        &[],
        Some(peer_mod::TreeContinuity {
            lead: peer_mod::ConversationLead {
                session_id: session.into(),
                agent: "claude".into(),
            },
            fresh: false,
            run_id: "run-claude-1".into(),
            took_over_from: Some("codex".into()),
            took_over_run: Some("run-codex-7".into()),
        }),
    );
    let codex = started
        .tree
        .peers()
        .into_iter()
        .find(|peer| peer.agent == "codex")
        .expect("joined as a member");
    assert_eq!(codex.run_id.as_deref(), Some("run-codex-7"));
    assert_eq!(codex.working_dir.as_deref(), Some("/w/osprey"));
    assert!(codex.resumable);
    let lead = peer_mod::ConversationLead {
        session_id: session.into(),
        agent: "codex".into(),
    };
    assert_eq!(coord.lead_run(&lead).await.as_deref(), Some("run-codex-7"));
}
