//! GoalTokenRegistry — cancellation token hierarchy for goal orchestration.
//!
//! Each active goal gets a `CancellationToken`. Task leads and executors
//! derive child tokens so cancelling a goal cascades to all its agents.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

use serde::{Deserialize, Serialize};

use crate::traits::{Goal, ScheduledRunHealth};
use aidaemon_tools::services::SettingsStore;

/// Recurring runs may spend one additional envelope when their durable health
/// snapshot shows concrete progress. This is intentionally small: autonomy
/// means adapting inside a bounded policy, not silently turning a runaway run
/// into unbounded spend.
pub const SCHEDULED_AUTONOMOUS_BUDGET_EXTENSIONS: usize = 1;
/// The most a scheduled autonomous run may spend, extensions included.
pub const SCHEDULED_AUTONOMOUS_HARD_TOKEN_CAP: i64 = 2_000_000;

const DAILY_BUDGET_OVERRIDE_PREFIX: &str = "goal_daily_budget_override:";

/// Same-day adaptive capacity earned by useful work or an explicit owner run.
/// It is durable across daemon restarts but expires by UTC day, so it does not
/// permanently ratchet the configured goal budget upward.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct GoalDailyBudgetOverride {
    pub budget_daily: i64,
    pub day_anchor: String,
    pub extensions_count: usize,
}

fn daily_budget_override_key(goal_id: &str) -> String {
    format!("{DAILY_BUDGET_OVERRIDE_PREFIX}{goal_id}")
}

pub async fn load_goal_daily_budget_override(
    state: &dyn SettingsStore,
    goal_id: &str,
    configured_budget: i64,
    hard_token_cap: i64,
) -> Option<GoalDailyBudgetOverride> {
    let raw = state
        .get_setting(&daily_budget_override_key(goal_id))
        .await
        .ok()
        .flatten()?;
    let value: GoalDailyBudgetOverride = serde_json::from_str(&raw).ok()?;
    let today = chrono::Utc::now().date_naive().to_string();
    (value.day_anchor == today
        && value.budget_daily >= configured_budget
        && value.budget_daily <= hard_token_cap
        && value.extensions_count > 0)
        .then_some(value)
}

pub async fn persist_goal_daily_budget_override(
    state: &dyn SettingsStore,
    goal_id: &str,
    budget_daily: i64,
    extensions_count: usize,
) -> anyhow::Result<GoalDailyBudgetOverride> {
    let value = GoalDailyBudgetOverride {
        budget_daily,
        day_anchor: chrono::Utc::now().date_naive().to_string(),
        extensions_count,
    };
    state
        .set_setting(
            &daily_budget_override_key(goal_id),
            &serde_json::to_string(&value)?,
        )
        .await?;
    Ok(value)
}

pub async fn clear_goal_daily_budget_override(
    state: &dyn SettingsStore,
    goal_id: &str,
) -> anyhow::Result<()> {
    // StateStore intentionally exposes an upsert-only settings interface.
    // An empty value is fail-closed for the typed loader and avoids adding a
    // second deletion contract solely for an expiring runtime override.
    state
        .set_setting(&daily_budget_override_key(goal_id), "")
        .await
}

pub fn next_goal_daily_budget(
    current_budget: i64,
    tokens_used_today: i64,
    hard_token_cap: i64,
) -> Option<i64> {
    let next = current_budget
        .saturating_mul(2)
        .max(tokens_used_today.saturating_add(current_budget / 2))
        .min(hard_token_cap);
    (current_budget > 0 && current_budget < hard_token_cap && next > tokens_used_today)
        .then_some(next)
}

/// Registry of cancellation tokens keyed by goal ID.
///
/// Clone is cheap (Arc-based). Created once in `core.rs`, shared with
/// `HeartbeatCoordinator` and `Agent`.
#[derive(Clone)]
pub struct GoalTokenRegistry {
    tokens: Arc<RwLock<HashMap<String, CancellationToken>>>,
    budget_overrides: Arc<RwLock<HashMap<String, GoalBudgetOverride>>>,
    run_budgets: Arc<RwLock<HashMap<String, GoalRunBudgetState>>>,
    // Best-effort in-memory guard to avoid spawning duplicate task leads/heartbeats
    // for the same goal_id within a single daemon process.
    active_runs: Arc<Mutex<HashSet<String>>>,
    /// The process is shutting down on request: no new task lead starts,
    /// and a lead whose run is cancelled leaves its run as it was for the
    /// next boot instead of closing it as failed.
    shutting_down: Arc<AtomicBool>,
    /// The background task leads this process started, joined at shutdown
    /// (each runs to the end of its own teardown, past its run guard).
    leads: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>>,
}

#[derive(Clone)]
struct GoalBudgetOverride {
    budget_daily: i64,
    day_anchor: String,
}

#[derive(Clone)]
struct GoalRunBudgetState {
    effective_budget_per_check: i64,
    tokens_used: i64,
    budget_extensions_count: usize,
    health: ScheduledRunHealth,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalRunBudgetStatus {
    pub effective_budget_per_check: i64,
    pub tokens_used: i64,
    pub budget_extensions_count: usize,
    pub health: ScheduledRunHealth,
}

/// Guard object returned by `GoalTokenRegistry::try_acquire_run`.
/// Releases the run lock when dropped.
pub struct GoalRunGuard {
    registry: GoalTokenRegistry,
    goal_id: String,
}

impl Drop for GoalRunGuard {
    fn drop(&mut self) {
        if let Ok(mut runs) = self.registry.active_runs.lock() {
            runs.remove(&self.goal_id);
        }
    }
}

impl Default for GoalTokenRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl GoalTokenRegistry {
    fn run_budget_status_from_state(state: &GoalRunBudgetState) -> GoalRunBudgetStatus {
        GoalRunBudgetStatus {
            effective_budget_per_check: state.effective_budget_per_check,
            tokens_used: state.tokens_used,
            budget_extensions_count: state.budget_extensions_count,
            health: state.health.clone(),
        }
    }

    pub fn new() -> Self {
        Self {
            tokens: Arc::new(RwLock::new(HashMap::new())),
            budget_overrides: Arc::new(RwLock::new(HashMap::new())),
            run_budgets: Arc::new(RwLock::new(HashMap::new())),
            active_runs: Arc::new(Mutex::new(HashSet::new())),
            shutting_down: Arc::new(AtomicBool::new(false)),
            leads: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Start a background task lead, tracked so shutdown can join it.
    /// Refused (returns false, nothing runs) once shutdown has begun.
    pub fn spawn_lead<F>(&self, lead: F) -> bool
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let Ok(mut leads) = self.leads.lock() else {
            return false;
        };
        // Checked under the lock `stop_leads_for_shutdown` takes, so a lead
        // either is joined or never starts.
        if self.is_shutting_down() {
            return false;
        }
        leads.retain(|lead| !lead.is_finished());
        leads.push(tokio::spawn(lead));
        true
    }

    /// Whether the process is shutting down on request
    /// ([`Self::begin_shutdown`]).
    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Acquire)
    }

    /// Close admission: from now on no task lead starts.
    pub fn begin_shutdown(&self) {
        let _leads = self.leads.lock();
        self.shutting_down.store(true, Ordering::Release);
    }

    /// Cancel every goal's runs for a requested shutdown and wait for each
    /// tracked task lead to finish its teardown. A lead that sees
    /// [`Self::is_shutting_down`] leaves its run, attempt and lease for the
    /// next boot's recovery: it neither fails the run nor notifies. The
    /// caller bounds the wait (the service manager's kill grace).
    pub async fn stop_leads_for_shutdown(&self) {
        self.begin_shutdown();
        for token in self.tokens.read().await.values() {
            token.cancel();
        }
        let leads = self
            .leads
            .lock()
            .map(|mut leads| std::mem::take(&mut *leads))
            .unwrap_or_default();
        for lead in leads {
            let _ = lead.await;
        }
    }

    /// Try to acquire an in-process "run lock" for a goal. Returns None if another
    /// run is already active for this goal_id.
    pub fn try_acquire_run(&self, goal_id: &str) -> Option<GoalRunGuard> {
        let mut runs = self.active_runs.lock().ok()?;
        if runs.contains(goal_id) {
            return None;
        }
        runs.insert(goal_id.to_string());
        Some(GoalRunGuard {
            registry: self.clone(),
            goal_id: goal_id.to_string(),
        })
    }

    /// Return whether this process already has a task lead running for the
    /// goal. Heartbeat recovery uses this as an admission check so it cannot
    /// retry or claim work out from under the active lead.
    pub fn is_run_active(&self, goal_id: &str) -> bool {
        self.active_runs
            .lock()
            .map(|runs| runs.contains(goal_id))
            .unwrap_or(true)
    }

    /// Register a new cancellation token for a goal. Returns the token.
    pub async fn register(&self, goal_id: &str) -> CancellationToken {
        let token = CancellationToken::new();
        self.tokens
            .write()
            .await
            .insert(goal_id.to_string(), token.clone());
        token
    }

    /// Cancel a goal's token (cascades to all child tokens). Returns true if found.
    pub async fn cancel(&self, goal_id: &str) -> bool {
        let tokens = self.tokens.read().await;
        if let Some(token) = tokens.get(goal_id) {
            token.cancel();
            true
        } else {
            false
        }
    }

    /// Get a child token for a goal (for task leads / executors).
    /// Returns None if the goal has no registered token.
    pub async fn child_token(&self, goal_id: &str) -> Option<CancellationToken> {
        let tokens = self.tokens.read().await;
        tokens.get(goal_id).map(|t| t.child_token())
    }

    /// Remove a goal's token (after goal completes/fails).
    pub async fn remove(&self, goal_id: &str) {
        self.tokens.write().await.remove(goal_id);
        self.budget_overrides.write().await.remove(goal_id);
        self.run_budgets.write().await.remove(goal_id);
    }

    /// Rebuild registry from a list of active goals (for startup recovery).
    pub async fn rebuild_from_goals(&self, goals: &[Goal]) {
        let mut tokens = self.tokens.write().await;
        for goal in goals {
            if !tokens.contains_key(&goal.id) {
                tokens.insert(goal.id.clone(), CancellationToken::new());
            }
        }
    }

    /// Persist a runtime-only daily budget override for the current UTC day.
    ///
    /// This is shared across task-leads/executors for the same goal, but never
    /// written to SQLite, so manual budgets do not ratchet upward permanently.
    pub async fn set_effective_daily_budget(&self, goal_id: &str, budget_daily: i64) {
        let day_anchor = chrono::Utc::now().date_naive().to_string();
        self.budget_overrides.write().await.insert(
            goal_id.to_string(),
            GoalBudgetOverride {
                budget_daily,
                day_anchor,
            },
        );
    }

    /// Get the runtime-only daily budget override for the current UTC day.
    pub async fn get_effective_daily_budget(&self, goal_id: &str) -> Option<i64> {
        let day_anchor = chrono::Utc::now().date_naive().to_string();
        let overrides = self.budget_overrides.read().await;
        overrides.get(goal_id).and_then(|entry| {
            if entry.day_anchor == day_anchor {
                Some(entry.budget_daily)
            } else {
                None
            }
        })
    }

    /// Initialize the runtime-only per-run budget for an active scheduled run.
    pub async fn start_run_budget(&self, goal_id: &str, budget_per_check: Option<i64>) {
        let mut budgets = self.run_budgets.write().await;
        if let Some(budget_per_check) = budget_per_check.filter(|b| *b > 0) {
            budgets.insert(
                goal_id.to_string(),
                GoalRunBudgetState {
                    effective_budget_per_check: budget_per_check,
                    tokens_used: 0,
                    budget_extensions_count: 0,
                    health: ScheduledRunHealth::default(),
                },
            );
        } else {
            budgets.remove(goal_id);
        }
    }

    pub async fn restore_run_budget(
        &self,
        goal_id: &str,
        effective_budget_per_check: i64,
        tokens_used: i64,
        budget_extensions_count: usize,
        health: ScheduledRunHealth,
    ) -> Option<GoalRunBudgetStatus> {
        if effective_budget_per_check <= 0 {
            self.run_budgets.write().await.remove(goal_id);
            return None;
        }

        self.run_budgets.write().await.insert(
            goal_id.to_string(),
            GoalRunBudgetState {
                effective_budget_per_check,
                tokens_used: tokens_used.max(0),
                budget_extensions_count,
                health,
            },
        );

        self.get_run_budget(goal_id).await
    }

    pub async fn get_run_budget(&self, goal_id: &str) -> Option<GoalRunBudgetStatus> {
        let budgets = self.run_budgets.read().await;
        budgets.get(goal_id).map(Self::run_budget_status_from_state)
    }

    pub async fn add_run_tokens(
        &self,
        goal_id: &str,
        delta_tokens: i64,
    ) -> Option<GoalRunBudgetStatus> {
        let mut budgets = self.run_budgets.write().await;
        let state = budgets.get_mut(goal_id)?;
        state.tokens_used = state.tokens_used.saturating_add(delta_tokens).max(0);
        Some(Self::run_budget_status_from_state(state))
    }

    pub async fn auto_extend_run_budget(
        &self,
        goal_id: &str,
        new_budget: i64,
    ) -> Option<GoalRunBudgetStatus> {
        let mut budgets = self.run_budgets.write().await;
        let state = budgets.get_mut(goal_id)?;
        state.effective_budget_per_check = new_budget;
        state.budget_extensions_count = state.budget_extensions_count.saturating_add(1);
        Some(Self::run_budget_status_from_state(state))
    }

    pub async fn set_run_budget(
        &self,
        goal_id: &str,
        new_budget: i64,
    ) -> Option<GoalRunBudgetStatus> {
        let mut budgets = self.run_budgets.write().await;
        let state = budgets.get_mut(goal_id)?;
        state.effective_budget_per_check = new_budget;
        Some(Self::run_budget_status_from_state(state))
    }

    pub async fn clear_run_budget(&self, goal_id: &str) {
        self.run_budgets.write().await.remove(goal_id);
    }

    pub async fn update_run_health(
        &self,
        goal_id: &str,
        health: ScheduledRunHealth,
    ) -> Option<GoalRunBudgetStatus> {
        let mut budgets = self.run_budgets.write().await;
        let state = budgets.get_mut(goal_id)?;
        state.health.evidence_gain_count = state
            .health
            .evidence_gain_count
            .max(health.evidence_gain_count);
        state.health.total_successful_tool_calls = state
            .health
            .total_successful_tool_calls
            .max(health.total_successful_tool_calls);
        state.health.stall_count = health.stall_count;
        state.health.consecutive_same_tool_count = health.consecutive_same_tool_count;
        state.health.consecutive_same_tool_unique_args = health.consecutive_same_tool_unique_args;
        state.health.unrecovered_error_count = health.unrecovered_error_count;
        Some(Self::run_budget_status_from_state(state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shutdown cancels every goal's runs and waits for each tracked lead's
    /// teardown; a lead asked to start after it began never runs.
    #[tokio::test]
    async fn shutdown_cancels_and_joins_tracked_leads_and_admits_none() {
        let registry = GoalTokenRegistry::new();
        let token = {
            registry.register("synthetic-goal").await;
            registry.child_token("synthetic-goal").await.unwrap()
        };
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        assert!(registry.spawn_lead(async move {
            token.cancelled().await;
            // The teardown still runs after the cancel.
            tokio::task::yield_now().await;
            let _ = done_tx.send(());
        }));
        registry.stop_leads_for_shutdown().await;
        assert!(registry.is_shutting_down());
        // Joined: its teardown finished before the stop returned.
        assert!(done_rx.await.is_ok());
        let started = Arc::new(AtomicBool::new(false));
        let flag = started.clone();
        assert!(!registry.spawn_lead(async move {
            flag.store(true, Ordering::SeqCst);
        }));
        tokio::task::yield_now().await;
        assert!(!started.load(Ordering::SeqCst));
    }

    #[test]
    fn daily_budget_extension_is_bounded_and_requires_remaining_capacity() {
        assert_eq!(
            next_goal_daily_budget(1_000_000, 1_253_197, 2_000_000),
            Some(2_000_000)
        );
        assert_eq!(
            next_goal_daily_budget(1_000_000, 2_000_000, 2_000_000),
            None
        );
        assert_eq!(
            next_goal_daily_budget(2_000_000, 2_000_000, 2_000_000),
            None
        );
    }

    #[tokio::test]
    async fn test_register_and_cancel() {
        let registry = GoalTokenRegistry::new();
        let token = registry.register("goal-1").await;
        assert!(!token.is_cancelled());

        let cancelled = registry.cancel("goal-1").await;
        assert!(cancelled);
        assert!(token.is_cancelled());
    }

    #[tokio::test]
    async fn test_cancel_nonexistent() {
        let registry = GoalTokenRegistry::new();
        let cancelled = registry.cancel("nope").await;
        assert!(!cancelled);
    }

    #[tokio::test]
    async fn test_child_token_cascades() {
        let registry = GoalTokenRegistry::new();
        let _parent = registry.register("goal-2").await;

        let child = registry.child_token("goal-2").await.unwrap();
        assert!(!child.is_cancelled());

        registry.cancel("goal-2").await;
        assert!(child.is_cancelled());
    }

    #[tokio::test]
    async fn test_child_token_nonexistent() {
        let registry = GoalTokenRegistry::new();
        assert!(registry.child_token("nope").await.is_none());
    }

    #[tokio::test]
    async fn test_remove() {
        let registry = GoalTokenRegistry::new();
        registry.register("goal-3").await;
        registry.set_effective_daily_budget("goal-3", 123_456).await;
        registry.remove("goal-3").await;
        assert!(registry.child_token("goal-3").await.is_none());
        assert!(
            registry
                .get_effective_daily_budget("goal-3")
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_clear_run_budget() {
        let registry = GoalTokenRegistry::new();
        registry.start_run_budget("goal-4", Some(50)).await;
        assert!(registry.get_run_budget("goal-4").await.is_some());

        registry.clear_run_budget("goal-4").await;
        assert!(registry.get_run_budget("goal-4").await.is_none());
    }

    #[tokio::test]
    async fn test_rebuild_from_goals() {
        let registry = GoalTokenRegistry::new();
        let goals = vec![
            Goal::new_finite("Goal A", "session-1"),
            Goal::new_finite("Goal B", "session-2"),
        ];
        registry.rebuild_from_goals(&goals).await;

        // Both should have tokens
        assert!(registry.child_token(&goals[0].id).await.is_some());
        assert!(registry.child_token(&goals[1].id).await.is_some());

        // Rebuild again shouldn't duplicate
        registry.rebuild_from_goals(&goals).await;
        assert!(registry.child_token(&goals[0].id).await.is_some());
    }

    #[test]
    fn test_try_acquire_run_is_exclusive_and_released_on_drop() {
        let registry = GoalTokenRegistry::new();

        let g1 = registry
            .try_acquire_run("goal-1")
            .expect("first acquire should succeed");
        assert!(registry.is_run_active("goal-1"));
        assert!(
            registry.try_acquire_run("goal-1").is_none(),
            "second acquire should fail while guard is held"
        );

        drop(g1);
        assert!(!registry.is_run_active("goal-1"));
        assert!(
            registry.try_acquire_run("goal-1").is_some(),
            "acquire should succeed again after guard drop"
        );
    }

    #[tokio::test]
    async fn test_runtime_daily_budget_override_round_trips() {
        let registry = GoalTokenRegistry::new();
        assert!(
            registry
                .get_effective_daily_budget("goal-4")
                .await
                .is_none()
        );

        registry.set_effective_daily_budget("goal-4", 400_000).await;

        assert_eq!(
            registry.get_effective_daily_budget("goal-4").await,
            Some(400_000)
        );
    }

    #[tokio::test]
    async fn test_run_budget_round_trips_and_extends() {
        let registry = GoalTokenRegistry::new();
        assert!(registry.get_run_budget("goal-5").await.is_none());

        registry.start_run_budget("goal-5", Some(100_000)).await;
        assert_eq!(
            registry.get_run_budget("goal-5").await,
            Some(GoalRunBudgetStatus {
                effective_budget_per_check: 100_000,
                tokens_used: 0,
                budget_extensions_count: 0,
                health: ScheduledRunHealth::default(),
            })
        );

        let after_tokens = registry.add_run_tokens("goal-5", 12_345).await.unwrap();
        assert_eq!(after_tokens.tokens_used, 12_345);

        let after_health = registry
            .update_run_health(
                "goal-5",
                ScheduledRunHealth {
                    evidence_gain_count: 1,
                    total_successful_tool_calls: 3,
                    stall_count: 0,
                    consecutive_same_tool_count: 1,
                    consecutive_same_tool_unique_args: 1,
                    unrecovered_error_count: 0,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(after_health.health.evidence_gain_count, 1);
        assert_eq!(after_health.health.total_successful_tool_calls, 3);

        let after_extend = registry
            .auto_extend_run_budget("goal-5", 180_000)
            .await
            .unwrap();
        assert_eq!(after_extend.effective_budget_per_check, 180_000);
        assert_eq!(after_extend.budget_extensions_count, 1);

        let after_manual = registry.set_run_budget("goal-5", 220_000).await.unwrap();
        assert_eq!(after_manual.effective_budget_per_check, 220_000);
        assert_eq!(after_manual.budget_extensions_count, 1);

        registry.start_run_budget("goal-5", Some(90_000)).await;
        assert_eq!(
            registry.get_run_budget("goal-5").await,
            Some(GoalRunBudgetStatus {
                effective_budget_per_check: 90_000,
                tokens_used: 0,
                budget_extensions_count: 0,
                health: ScheduledRunHealth::default(),
            })
        );

        let restored = registry
            .restore_run_budget(
                "goal-5",
                180_000,
                77_000,
                2,
                ScheduledRunHealth {
                    evidence_gain_count: 2,
                    total_successful_tool_calls: 4,
                    stall_count: 0,
                    consecutive_same_tool_count: 1,
                    consecutive_same_tool_unique_args: 1,
                    unrecovered_error_count: 0,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(restored.effective_budget_per_check, 180_000);
        assert_eq!(restored.tokens_used, 77_000);
        assert_eq!(restored.budget_extensions_count, 2);
        assert_eq!(restored.health.total_successful_tool_calls, 4);
    }
}
