//! Scheduled run discovery must survive consumption of a one-shot schedule.
use super::*;
use crate::sqlite::{SqliteWorkStore, open_for_tests};
use crate::traits::*;

impl aidaemon_tools::services::SettingsStore for SqliteWorkStore {}

struct Presenter;
impl WorkPresenter for Presenter {
    fn goal_label(&self, description: &str) -> String {
        description.into()
    }
    fn user_facing(&self, text: &str) -> String {
        text.into()
    }
    fn notification(&self, _: &str, text: &str) -> String {
        text.into()
    }
    fn goal_task_results(&self, _: &[Task], _: Option<&str>, fallback: &str) -> String {
        fallback.into()
    }
}

async fn fixture(
    state: &SqliteWorkStore,
    trigger: &str,
    run_status: &str,
    task_status: &str,
    consumed: bool,
) -> (Goal, GoalRun, GoalSchedule) {
    let goal = Goal::new_continuous(
        "Synthetic scheduled objective",
        "synthetic-session",
        None,
        None,
    );
    state.create_goal(&goal).await.unwrap();
    let now = Utc::now().to_rfc3339();
    let schedule = GoalSchedule {
        id: uuid::Uuid::new_v4().to_string(),
        goal_id: goal.id.clone(),
        cron_expr: "0 6 * * *".into(),
        tz: "UTC".into(),
        original_schedule: None,
        fire_policy: "coalesce".into(),
        is_one_shot: consumed,
        is_paused: false,
        last_run_at: Some(now.clone()),
        next_run_at: (Utc::now() + chrono::Duration::days(1)).to_rfc3339(),
        created_at: now.clone(),
        updated_at: now.clone(),
    };
    state.create_goal_schedule(&schedule).await.unwrap();
    let task = Task {
        id: uuid::Uuid::new_v4().to_string(),
        goal_id: goal.id.clone(),
        description: "Synthetic root task".into(),
        status: task_status.into(),
        priority: "normal".into(),
        task_order: 0,
        parallel_group: None,
        depends_on: None,
        agent_id: None,
        context: None,
        result: (task_status == "completed").then(|| "Synthetic result".into()),
        error: (task_status == "failed").then(|| "Synthetic failure".into()),
        blocker: None,
        idempotent: true,
        retry_count: 0,
        max_retries: 1,
        created_at: now.clone(),
        started_at: Some(now.clone()),
        completed_at: Some(now),
    };
    let run = state
        .start_goal_run(&goal.id, trigger, Some(&schedule.id), Some(&task.id))
        .await
        .unwrap();
    state.create_task(&task).await.unwrap();
    // Model an interrupted worker's persisted run status without acquiring a
    // live lease: live workers deliberately retain ownership of reconciliation.
    sqlx::query("UPDATE goal_runs SET status = ? WHERE id = ?")
        .bind(run_status)
        .bind(&run.id)
        .execute(&state.pool())
        .await
        .unwrap();
    if consumed {
        assert!(state.delete_goal_schedule(&schedule.id).await.unwrap());
    }
    (goal, run, schedule)
}

#[tokio::test]
async fn consumed_one_shot_reconciliation_closes_completed_and_failed_roots() {
    for trigger in ["scheduled", "manual", "recovery"] {
        for run_status in ["pending", "running"] {
            for outcome in ["completed", "failed"] {
                let db = tempfile::NamedTempFile::new().unwrap();
                let state = Arc::new(open_for_tests(db.path().to_str().unwrap()).await);
                let cycle = GoalCycle::new(state.clone(), Arc::new(Presenter), None);
                let (goal, run, _) = fixture(&state, trigger, run_status, outcome, true).await;
                assert!(state.get_scheduled_goals().await.unwrap().is_empty());
                let candidates = state.get_goals_with_open_scheduled_runs().await.unwrap();
                assert_eq!(candidates.len(), 1);
                assert_eq!(candidates[0].id, goal.id);
                cycle.reconcile_open_scheduled_runs().await;
                let runs = state.get_goal_runs(&goal.id).await.unwrap();
                assert_eq!(runs.len(), 1);
                assert_eq!(runs[0].id, run.id);
                assert_eq!(runs[0].status, outcome, "{trigger}/{run_status}");
                assert!(runs[0].completed_at.is_some());
                assert!(
                    state
                        .get_goals_with_open_scheduled_runs()
                        .await
                        .unwrap()
                        .is_empty()
                );
            }
        }
    }
}

#[tokio::test]
async fn consumed_one_shot_reconciliation_excludes_other_lifecycles() {
    let db = tempfile::NamedTempFile::new().unwrap();
    let state = Arc::new(open_for_tests(db.path().to_str().unwrap()).await);
    let cycle = GoalCycle::new(state.clone(), Arc::new(Presenter), None);
    for (trigger, status) in [
        ("mandate", "pending"),
        ("mandate", "running"),
        ("finite", "pending"),
        ("legacy", "running"),
        ("scheduled", "blocked"),
        ("scheduled", "completed"),
        ("scheduled", "failed"),
        ("scheduled", "cancelled"),
    ] {
        let (goal, _, _) = fixture(&state, trigger, status, "completed", true).await;
        assert!(
            state
                .get_goals_with_open_scheduled_runs()
                .await
                .unwrap()
                .is_empty()
        );
        cycle.reconcile_open_scheduled_runs().await;
        assert_eq!(
            state.get_goal_runs(&goal.id).await.unwrap()[0].status,
            status
        );
    }
}

#[tokio::test]
async fn scheduled_reconciliation_preserves_recurring_schedule_and_closes_run_once() {
    let db = tempfile::NamedTempFile::new().unwrap();
    let state = Arc::new(open_for_tests(db.path().to_str().unwrap()).await);
    let (goal, _, schedule) = fixture(&state, "scheduled", "running", "completed", false).await;
    assert_eq!(state.get_scheduled_goals().await.unwrap().len(), 1);
    assert_eq!(
        state
            .get_goals_with_open_scheduled_runs()
            .await
            .unwrap()
            .len(),
        1
    );
    sqlx::query("CREATE TABLE reconciliation_updates (run_id TEXT)")
        .execute(&state.pool())
        .await
        .unwrap();
    sqlx::query(
        "CREATE TRIGGER count_reconciliation AFTER UPDATE OF status ON goal_runs
        BEGIN INSERT INTO reconciliation_updates VALUES (NEW.id); END",
    )
    .execute(&state.pool())
    .await
    .unwrap();
    let cycle = GoalCycle::new(state.clone(), Arc::new(Presenter), None);
    cycle.reconcile_open_scheduled_runs().await;
    cycle.reconcile_open_scheduled_runs().await;
    let updates: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM reconciliation_updates")
        .fetch_one(&state.pool())
        .await
        .unwrap();
    assert_eq!(updates, 1);
    assert_eq!(
        state.get_goal_runs(&goal.id).await.unwrap()[0].status,
        "completed"
    );
    let kept = state
        .get_goal_schedule(&schedule.id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(kept.next_run_at, schedule.next_run_at);
    assert!(!kept.is_one_shot);
    assert_eq!(state.get_scheduled_goals().await.unwrap().len(), 1);
}
