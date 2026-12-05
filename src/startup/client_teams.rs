//! A conversation's teams of coding agents and their boards for the
//! owner's apps (`get_board`), read from the records the runtime keeps as
//! each team changes (`team_boards`, `team_members`, `team_posts`).

use aidaemon_client_protocol::{
    BoardPost, TeamMember, TeamMemberState, TeamSummary, TeamWorkspace,
};
use aidaemon_coding_agents::peer::{BoardMessage, PeerRecord, PeerState, PeerWorkspaceMode};

/// The most posts one read brings, newest first kept.
const BOARD_POSTS: i64 = 300;

/// Conversation `session_id`'s teams, the one started first first, and the
/// newest [`BOARD_POSTS`] posts of their boards, oldest first. A record
/// this build cannot read is left out.
pub(crate) async fn board(
    pool: &sqlx::SqlitePool,
    session_id: &str,
) -> anyhow::Result<aidaemon_client_gateway::Board> {
    let boards: Vec<(String, String, String)> = sqlx::query_as(
        "SELECT tree_id, lead_agent, data FROM team_boards WHERE session_id = ?
         ORDER BY created_at_ms, rowid",
    )
    .bind(session_id)
    .fetch_all(pool)
    .await?;
    let mut teams = Vec::with_capacity(boards.len());
    for (tree, lead_agent, data) in &boards {
        // The team's own bookkeeping, as the runtime keeps it: what it saw
        // of members writing the same files.
        #[derive(serde::Deserialize, Default)]
        struct Kept {
            #[serde(default)]
            overlaps: Vec<aidaemon_coding_agents::peer::PeerOverlap>,
            #[serde(default)]
            questions: Vec<aidaemon_coding_agents::peer::OwnerQuestion>,
        }
        let kept: Kept = serde_json::from_str(data).unwrap_or_default();
        let members: Vec<(String,)> =
            sqlx::query_as("SELECT data FROM team_members WHERE tree_id = ? ORDER BY rowid")
                .bind(tree)
                .fetch_all(pool)
                .await?;
        let (posts,): (i64,) = sqlx::query_as("SELECT COUNT(*) FROM team_posts WHERE tree_id = ?")
            .bind(tree)
            .fetch_one(pool)
            .await?;
        teams.push(TeamSummary {
            tree: tree.clone(),
            session_id: session_id.to_string(),
            lead_agent: lead_agent.clone(),
            members: members
                .into_iter()
                .filter_map(|(data,)| serde_json::from_str::<PeerRecord>(&data).ok())
                .map(|peer| member(&peer))
                .collect(),
            posts: u64::try_from(posts).unwrap_or(0),
            overlaps: kept
                .overlaps
                .into_iter()
                .map(|o| aidaemon_client_protocol::TeamOverlap {
                    files: o.files,
                    peers: o.peers,
                    lead_run: o.lead_run,
                })
                .collect(),
            questions: kept
                .questions
                .into_iter()
                .map(|q| aidaemon_client_protocol::TeamQuestion {
                    seq: q.seq,
                    from: q.from,
                    question: q.question,
                    options: q.options,
                    lead_run: q.lead_run,
                    answered: q.answered,
                })
                .collect(),
        });
    }
    let rows: Vec<(String, i64, Option<String>, String)> = sqlx::query_as(
        "SELECT p.tree_id, p.seq, p.lead_run, p.data FROM team_posts p
         JOIN team_boards b ON b.tree_id = p.tree_id
         WHERE b.session_id = ?
         ORDER BY COALESCE(p.at_ms, 0) DESC, p.seq DESC LIMIT ?",
    )
    .bind(session_id)
    .bind(BOARD_POSTS + 1)
    .fetch_all(pool)
    .await?;
    let more = rows.len() as i64 > BOARD_POSTS;
    let mut posts: Vec<BoardPost> = rows
        .into_iter()
        .take(BOARD_POSTS as usize)
        .filter_map(|(tree, _, lead_run, data)| {
            let message: BoardMessage = serde_json::from_str(&data).ok()?;
            Some(post(session_id, &tree, lead_run, message))
        })
        .collect();
    posts.reverse();
    Ok(aidaemon_client_gateway::Board { teams, posts, more })
}

fn member(peer: &PeerRecord) -> TeamMember {
    TeamMember {
        peer: peer.peer_id.clone(),
        parent: peer.parent_peer_id.clone(),
        agent: peer.agent.clone(),
        title: peer.title.clone(),
        state: match peer.state {
            PeerState::Queued => TeamMemberState::Queued,
            PeerState::Running => TeamMemberState::Running,
            PeerState::Completed => TeamMemberState::Completed,
            PeerState::Failed => TeamMemberState::Failed,
            PeerState::Cancelled => TeamMemberState::Cancelled,
        },
        run: peer.run_id.clone(),
        workspace: match peer.workspace {
            PeerWorkspaceMode::ReadOnly => TeamWorkspace::ReadOnly,
            PeerWorkspaceMode::Worktree => TeamWorkspace::Isolated,
            PeerWorkspaceMode::Subpath => TeamWorkspace::Scoped,
        },
        branch: peer.branch.clone(),
        started_at_ms: peer.started_at_ms,
        ended_at_ms: peer.ended_at_ms,
        waiting_on: peer.waiting_on.as_ref().map(|on| match on {
            aidaemon_coding_agents::peer::PeerWait::Member { peer } => {
                aidaemon_client_protocol::TeamWait::Member { peer: peer.clone() }
            }
            aidaemon_coding_agents::peer::PeerWait::Board => {
                aidaemon_client_protocol::TeamWait::Board
            }
            aidaemon_coding_agents::peer::PeerWait::Conversation { label, .. } => {
                aidaemon_client_protocol::TeamWait::Conversation {
                    label: label.clone(),
                }
            }
        }),
    }
}

fn post(
    session_id: &str,
    tree: &str,
    lead_run: Option<String>,
    message: BoardMessage,
) -> BoardPost {
    BoardPost {
        tree: tree.to_string(),
        session_id: session_id.to_string(),
        seq: message.seq,
        from: message.from_peer,
        to: message.to_peer,
        topic: message.topic,
        body: message.body,
        untrusted: message.untrusted,
        at_ms: message.at_ms,
        lead_run,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A conversation's teams read back with their members in order, and
    /// its board's posts oldest first with the exchange each belongs to.
    #[tokio::test]
    async fn a_conversations_board_reads_back_its_teams_and_posts() {
        let pool = sqlx::SqlitePool::connect("sqlite::memory:").await.unwrap();
        for table in [
            "CREATE TABLE team_boards (tree_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
             lead_agent TEXT NOT NULL, created_at_ms INTEGER NOT NULL,
             updated_at_ms INTEGER NOT NULL, data TEXT NOT NULL)",
            "CREATE TABLE team_members (tree_id TEXT NOT NULL, peer_id TEXT NOT NULL,
             data TEXT NOT NULL, PRIMARY KEY (tree_id, peer_id))",
            "CREATE TABLE team_posts (tree_id TEXT NOT NULL, seq INTEGER NOT NULL,
             lead_run TEXT, at_ms INTEGER, data TEXT NOT NULL, PRIMARY KEY (tree_id, seq))",
        ] {
            sqlx::query(table).execute(&pool).await.unwrap();
        }
        sqlx::query(
            "INSERT INTO team_boards VALUES ('tree-1', 'app:synthetic', 'lead-agent', 1, 2, '{}')",
        )
        .execute(&pool)
        .await
        .unwrap();
        let members = [
            serde_json::json!({"peer_id": "peer-root", "parent_peer_id": null, "depth": 0,
                "agent": "lead-agent", "title": "Lead", "state": "running",
                "workspace": "subpath", "working_dir": null, "branch": null,
                "run_id": "run-lead", "resumable": false, "last_output": null,
                "untrusted": false, "started_at_ms": 10}),
            serde_json::json!({"peer_id": "peer-1", "parent_peer_id": "peer-root", "depth": 1,
                "agent": "reviewer", "title": "Review the notes", "state": "completed",
                "workspace": "read_only", "working_dir": null, "branch": null,
                "run_id": "run-1", "resumable": true, "last_output": null,
                "untrusted": true, "started_at_ms": 20, "ended_at_ms": 30}),
        ];
        for member in members {
            sqlx::query("INSERT INTO team_members VALUES ('tree-1', ?, ?)")
                .bind(member["peer_id"].as_str().unwrap())
                .bind(member.to_string())
                .execute(&pool)
                .await
                .unwrap();
        }
        for (seq, from, to) in [(1, "peer-1", Some("peer-root")), (2, "peer-root", None)] {
            let message = serde_json::json!({"seq": seq, "from_peer": from, "to_peer": to,
                "topic": "review", "body": format!("post {seq}"), "untrusted": from != "peer-root",
                "at_ms": 100 + seq});
            sqlx::query("INSERT INTO team_posts VALUES ('tree-1', ?, 'run-lead', ?, ?)")
                .bind(seq)
                .bind(100 + seq)
                .bind(message.to_string())
                .execute(&pool)
                .await
                .unwrap();
        }

        let board = board(&pool, "app:synthetic").await.unwrap();
        assert_eq!(board.teams.len(), 1);
        let team = &board.teams[0];
        assert_eq!(team.posts, 2);
        assert_eq!(team.members[0].peer, "peer-root");
        assert_eq!(team.members[1].parent.as_deref(), Some("peer-root"));
        assert_eq!(team.members[1].state, TeamMemberState::Completed);
        assert_eq!(team.members[1].workspace, TeamWorkspace::ReadOnly);
        let seqs: Vec<u64> = board.posts.iter().map(|post| post.seq).collect();
        assert_eq!(seqs, vec![1, 2]);
        assert!(board.posts[0].untrusted);
        assert_eq!(board.posts[0].lead_run.as_deref(), Some("run-lead"));
        assert!(!board.more);
        assert!(board_is_empty(&pool, "app:other").await);
    }

    async fn board_is_empty(pool: &sqlx::SqlitePool, session: &str) -> bool {
        let board = board(pool, session).await.unwrap();
        board.teams.is_empty() && board.posts.is_empty()
    }
}
