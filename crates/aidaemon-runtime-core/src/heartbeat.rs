//! The agent's background work: its periodic jobs and services, and the
//! goal cycle from `aidaemon_work::scheduler`, run on one [`ServiceHost`].
//! The host gives the cycle its agent (any `TurnHost`), its channels and
//! its presentation.
//!
//! The job telemetry, its observer and the database health gate are
//! `aidaemon_work::heartbeat`'s; this registers the jobs and adapts the
//! agent, hub and wording to the cycle's host traits.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Weak};
use std::time::Duration;

use aidaemon_core::{CancellationToken, FnService, Schedule, Service, ServiceError, ServiceHost};
use async_trait::async_trait;

use tokio::sync::mpsc;

use aidaemon_channels::context::ChannelContext;
use aidaemon_channels::ports::OutboundRouter;
use aidaemon_tools::semantics::UserRole;
use aidaemon_work::goal_tokens::GoalTokenRegistry;
use aidaemon_work::heartbeat::{DbHealthGate, HeartbeatTelemetry, JobObserver};
use aidaemon_work::scheduler::{
    GoalCycle, GoalCycleService, NoticeDelivery, TaskLeadHost, WorkPresenter,
};
use aidaemon_work::traits::{Goal, Task};

use crate::stores::StateStore;
use crate::turn::notes::TurnNotes;

/// Type alias for the async closure that heartbeat jobs execute.
type HeartbeatRunFn =
    Box<dyn Fn() -> Pin<Box<dyn Future<Output = anyhow::Result<()>> + Send>> + Send + Sync>;

/// A registered periodic job.
pub struct HeartbeatJob {
    pub name: String,
    pub interval: Duration,
    /// The async function to call.
    pub run: HeartbeatRunFn,
}

/// The agent's background work: its periodic jobs, and the goal cycle
/// (schedules, mandates, stuck tasks, notifications), run on a
/// [`ServiceHost`].
pub struct HeartbeatCoordinator {
    jobs: Vec<HeartbeatJob>,
    services: Vec<Arc<dyn Service>>,
    cycle: GoalCycle,
    state: Arc<dyn StateStore>,
    max_concurrent: usize,
    tick_interval: Duration,
    wake_rx: Option<mpsc::Receiver<()>>,
    hub: Option<Weak<dyn OutboundRouter>>,
    agent: Option<Weak<dyn crate::engine::engine_host::EngineHost>>,
    goal_token_registry: Option<GoalTokenRegistry>,
    telemetry: Option<Arc<HeartbeatTelemetry>>,
}

impl std::ops::Deref for HeartbeatCoordinator {
    type Target = GoalCycle;

    fn deref(&self) -> &GoalCycle {
        &self.cycle
    }
}

impl std::ops::DerefMut for HeartbeatCoordinator {
    fn deref_mut(&mut self) -> &mut GoalCycle {
        &mut self.cycle
    }
}

/// The agent, as the goal cycle hands it task leads.
struct AgentTaskLeads {
    agent: Weak<dyn crate::engine::engine_host::EngineHost>,
    state: Arc<dyn StateStore>,
    hub: Option<Weak<dyn OutboundRouter>>,
    goal_token_registry: Option<GoalTokenRegistry>,
}

#[async_trait]
impl TaskLeadHost for AgentTaskLeads {
    fn available(&self) -> bool {
        self.agent.strong_count() > 0
    }

    fn has_model(&self) -> bool {
        self.agent
            .upgrade()
            .is_none_or(|agent| agent.llm_runtime().has_model())
    }

    async fn task_tree_is_effect_free(
        &self,
        task_ids: &[String],
        run_sessions: &[String],
    ) -> anyhow::Result<bool> {
        let Some(agent) = self.agent.upgrade() else {
            return Ok(false);
        };
        agent
            .events()
            .task_tree_is_effect_free(task_ids, run_sessions)
            .await
    }

    async fn task_tree_changes_settled(
        &self,
        task_ids: &[String],
        run_sessions: &[String],
    ) -> anyhow::Result<bool> {
        let Some(agent) = self.agent.upgrade() else {
            return Ok(false);
        };
        agent
            .events()
            .task_tree_changes_settled(task_ids, run_sessions)
            .await
    }

    async fn restart_resume_summary(
        &self,
        task_ids: &[String],
        run_sessions: &[String],
    ) -> anyhow::Result<Option<String>> {
        let Some(agent) = self.agent.upgrade() else {
            return Ok(None);
        };
        crate::background_task_lead::restart_resume_summary(agent.events(), task_ids, run_sessions)
            .await
    }

    fn spawn_task_lead(
        &self,
        goal: Goal,
        task_text: String,
        task_id: String,
        running_surface_id: Option<String>,
    ) {
        let Some(agent) = self.agent.upgrade() else {
            return;
        };
        let session_id = goal.session_id.clone();
        crate::background_task_lead::spawn_background_task_lead(
            agent,
            goal,
            task_text,
            session_id,
            ChannelContext::internal(),
            UserRole::Owner,
            self.state.clone(),
            self.hub.clone(),
            self.goal_token_registry.clone(),
            Some(task_id),
            running_surface_id,
        );
    }

    fn next_model_answer_at(&self) -> Option<std::time::SystemTime> {
        self.agent
            .upgrade()?
            .llm_runtime()
            .snapshot()
            .next_answer_at()
    }

    async fn retry_deferred_provider_requests(&self) -> usize {
        match self.agent.upgrade() {
            Some(agent) => {
                crate::engine::turn_engine::TurnEngine::new(&*agent)
                    .retry_deferred_provider_requests()
                    .await
            }
            None => 0,
        }
    }

    async fn tainted_note_turn(&self, session_id: &str) -> anyhow::Result<String> {
        self.live()?.tainted_note_turn(session_id).await
    }

    async fn record_parent_visible_result_note_in_turn(
        &self,
        session_id: &str,
        prefix: &str,
        text: &str,
        turn_id: Option<&str>,
    ) -> anyhow::Result<()> {
        self.live()?
            .record_parent_visible_result_note_in_turn(session_id, prefix, text, turn_id)
            .await
    }

    async fn record_mandate_owner_input_context(
        &self,
        session_id: &str,
        mandate_id: &str,
        mandate_version: i64,
        action_token: &str,
    ) -> anyhow::Result<()> {
        self.live()?
            .record_mandate_owner_input_context(
                session_id,
                mandate_id,
                mandate_version,
                action_token,
            )
            .await
    }
}

impl AgentTaskLeads {
    fn live(&self) -> anyhow::Result<Arc<dyn crate::engine::engine_host::EngineHost>> {
        self.agent
            .upgrade()
            .ok_or_else(|| anyhow::anyhow!("the agent runtime has stopped"))
    }
}

/// The channel hub, as the goal cycle sends notices, and the agent whose
/// history says when the owner last wrote in a chat.
struct HubDelivery {
    hub: Weak<dyn OutboundRouter>,
    agent: Option<Weak<dyn crate::engine::engine_host::EngineHost>>,
}

impl HubDelivery {
    fn hub(&self) -> anyhow::Result<Arc<dyn OutboundRouter>> {
        self.hub
            .upgrade()
            .ok_or_else(|| anyhow::anyhow!("the channel hub has stopped"))
    }
}

#[async_trait]
impl NoticeDelivery for HubDelivery {
    async fn send_text(&self, session_id: &str, text: &str) -> anyhow::Result<()> {
        self.hub()?.send_text(session_id, text).await
    }

    async fn send_text_tracked(
        &self,
        session_id: &str,
        text: &str,
    ) -> anyhow::Result<Option<String>> {
        self.hub()?.send_text_tracked(session_id, text).await
    }

    async fn owner_active_since(
        &self,
        session_id: &str,
        since: chrono::DateTime<chrono::Utc>,
    ) -> bool {
        let Some(agent) = self.agent.as_ref().and_then(Weak::upgrade) else {
            return false;
        };
        match agent.event_log().last_owner_message_at(session_id).await {
            Ok(Some(at)) => at >= since,
            Ok(None) => false,
            Err(error) => {
                tracing::warn!(session_id, %error, "Could not read the owner's last message time");
                false
            }
        }
    }
}

/// How work is shown to the owner.
struct OwnerPresenter;

impl WorkPresenter for OwnerPresenter {
    fn goal_label(&self, description: &str) -> String {
        aidaemon_tools::sanitize::short_goal_label(description)
    }

    fn user_facing(&self, text: &str) -> String {
        aidaemon_tools::sanitize::sanitize_user_facing_reply(text)
    }

    fn notification(&self, notification_type: &str, text: &str) -> String {
        aidaemon_channels::presentation::present_notification(notification_type, text)
    }

    fn goal_task_results(
        &self,
        tasks: &[Task],
        root_task_id: Option<&str>,
        fallback: &str,
    ) -> String {
        crate::goal_dispatch::build_goal_task_results_summary(tasks, root_task_id, fallback)
    }
}

impl HeartbeatCoordinator {
    pub fn new(
        state: Arc<dyn StateStore>,
        tick_interval_secs: u64,
        max_concurrent: usize,
        wake_rx: mpsc::Receiver<()>,
        hub: Option<Weak<dyn OutboundRouter>>,
        goal_token_registry: Option<GoalTokenRegistry>,
        telemetry: Option<Arc<HeartbeatTelemetry>>,
    ) -> Self {
        let mut coordinator = Self {
            jobs: Vec::new(),
            services: Vec::new(),
            cycle: GoalCycle::new(
                state.clone(),
                Arc::new(OwnerPresenter),
                goal_token_registry.clone(),
            ),
            state,
            max_concurrent,
            tick_interval: Duration::from_secs(tick_interval_secs),
            wake_rx: Some(wake_rx),
            hub: None,
            agent: None,
            goal_token_registry,
            telemetry,
        };
        if let Some(hub) = hub {
            coordinator.set_hub(hub);
        }
        coordinator
    }

    /// Set the hub reference (deferred, since hub is created after heartbeat).
    pub fn set_hub(&mut self, hub: Weak<dyn OutboundRouter>) {
        self.hub = Some(hub);
        self.wire_agent();
    }

    /// Set the agent reference (deferred, since agent is created before heartbeat starts).
    /// Used for dispatching orphaned pending tasks.
    pub fn set_agent(&mut self, agent: Weak<dyn crate::engine::engine_host::EngineHost>) {
        self.agent = Some(agent);
        self.wire_agent();
    }

    fn wire_agent(&mut self) {
        if let Some(hub) = self.hub.clone() {
            self.cycle.set_delivery(Some(Arc::new(HubDelivery {
                hub,
                agent: self.agent.clone(),
            })));
        }
        let host = self.agent.clone().map(|agent| {
            Arc::new(AgentTaskLeads {
                agent,
                state: self.state.clone(),
                hub: self.hub.clone(),
                goal_token_registry: self.goal_token_registry.clone(),
            }) as Arc<dyn TaskLeadHost>
        });
        self.cycle.set_agent(host);
    }

    /// Register a periodic job with the heartbeat coordinator.
    pub fn register_job<F, Fut>(&mut self, name: &str, interval: Duration, f: F)
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = anyhow::Result<()>> + Send + 'static,
    {
        self.jobs.push(HeartbeatJob {
            name: name.to_string(),
            interval,
            run: Box::new(move || Box::pin(f())),
        });
        if let Some(telemetry) = &self.telemetry {
            telemetry.register_job(name, interval);
        }
    }

    /// The names of the registered jobs and services, in order.
    pub fn scheduled_names(&self) -> Vec<String> {
        self.jobs
            .iter()
            .map(|job| job.name.clone())
            .chain(self.services.iter().map(|s| s.name().to_string()))
            .collect()
    }

    /// Run `service` alongside the jobs, under the same gate and telemetry.
    pub fn add_service(&mut self, service: Arc<dyn Service>) {
        if let (Some(telemetry), Schedule::Every(interval)) = (&self.telemetry, service.schedule())
        {
            telemetry.register_job(service.name(), interval);
        }
        self.services.push(service);
    }

    /// The host that runs this coordinator's jobs and goal cycle.
    pub fn into_host(mut self) -> ServiceHost {
        let mut host = ServiceHost::new(self.tick_interval)
            .max_concurrent(self.max_concurrent)
            .gate(Arc::new(DbHealthGate::new(self.state.clone())))
            .observer(Arc::new(JobObserver::new(self.telemetry.clone())));
        for job in std::mem::take(&mut self.jobs) {
            let HeartbeatJob {
                name,
                interval,
                run,
            } = job;
            let service = FnService::new(name, Schedule::Every(interval), move || {
                let run = run();
                async move { run.await.map_err(|e| ServiceError::new(e.to_string())) }
            });
            host = host.service(Arc::new(service));
        }
        for service in std::mem::take(&mut self.services) {
            host = host.service(service);
        }
        // A user message wakes the cycle at once.
        if let Some(mut wake_rx) = self.wake_rx.take() {
            let waker = host.waker();
            tokio::spawn(async move {
                while wake_rx.recv().await.is_some() {
                    waker.wake();
                }
            });
        }
        host.service(Arc::new(GoalCycleService::new(self.cycle)))
    }

    /// Run in the background until `shutdown` is cancelled.
    pub fn start(self, shutdown: CancellationToken) -> tokio::task::JoinHandle<()> {
        tokio::spawn(self.into_host().run(shutdown))
    }
}
