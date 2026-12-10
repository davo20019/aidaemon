//! The turn runtime's own state: what one agent (and each child it spawns)
//! keeps for its turns, apart from the host's stores, tools and channels.
//!
//! The settings come from the host's configuration; the caches live as long
//! as the agent and are lost on restart (one re-prefill per restart).

use std::collections::HashMap;
use std::sync::Arc;

use tokio::sync::RwLock;

use crate::eval::{HarnessEvalAccumulator, HarnessEvalConfig};
use crate::policy::trust_tier::{ModelTrustTier, TrustTierSetting, classify_model_trust};
use crate::prompt::core::CachedCore;
use crate::render::RenderOptions;
use crate::render::cache::CachedRender;
use crate::settings::{AudioConfig, ContextWindowConfig, PolicyConfig, SttConfig, VisionConfig};

/// Per-session core-prompt cache: `session_id` -> last rendered
/// [`CachedCore`]. On a hit the cached bytes are reused verbatim; on a miss
/// the changed component is logged and the entry replaced.
pub type CorePromptCache = Arc<RwLock<HashMap<String, CachedCore>>>;

/// Per-session, per-turn render cache: `session_id` -> (`turn_id` ->
/// [`CachedRender`]). Rendered turn bytes are reused verbatim while the
/// content fingerprint, renderer version and mode match.
pub type TurnRenderCache = Arc<RwLock<HashMap<String, HashMap<String, CachedRender>>>>;

/// Per-session anchor: `session_id` -> the `turn_seq` the archived region
/// carried into each payload starts at. Eviction advances it.
pub type TurnAnchorMemory = Arc<RwLock<HashMap<String, i64>>>;

/// Per-session conversation turn ids: set at the start of each turn so every
/// message written during it carries the same `turn_id`, which message
/// building reads to find the current task's boundary.
pub type CurrentTurnIds = Arc<RwLock<HashMap<String, String>>>;

/// How many sessions' rendered prompts, rendered turns and anchors are kept.
/// A session that falls out renders again from the store on its next turn
/// (one re-prefill), as after a restart.
pub const MAX_CACHED_SESSIONS: usize = 64;

/// The turn runtime's settings and caches for one agent.
pub struct TurnRuntime {
    /// Context window management.
    pub context_window_config: ContextWindowConfig,
    /// Policy rollout and enforcement.
    pub policy_config: PolicyConfig,
    /// What a model may be shown of received images.
    pub vision_config: VisionConfig,
    /// What a model may be shown of received audio.
    pub audio_config: AudioConfig,
    /// The speech-to-text fallback for audio a model cannot hear.
    pub stt_config: SttConfig,
    /// Record structured decision points in the event store.
    pub record_decision_points: bool,
    /// See [`CorePromptCache`].
    pub core_prompts: CorePromptCache,
    /// See [`TurnRenderCache`].
    pub turn_renders: TurnRenderCache,
    /// See [`TurnAnchorMemory`].
    pub turn_anchors: TurnAnchorMemory,
    /// See [`CurrentTurnIds`].
    pub current_turn_ids: CurrentTurnIds,
    /// The running task's harness effectiveness accumulator (taken at
    /// task end).
    pub harness_eval: Arc<RwLock<Option<HarnessEvalAccumulator>>>,
    /// Harness eval scoring settings.
    pub harness_eval_config: HarnessEvalConfig,
    /// Which sessions the per-session caches above still keep.
    cached_sessions: std::sync::Mutex<crate::session_lru::SessionLru>,
}

impl TurnRuntime {
    /// A runtime with these settings and empty caches.
    pub fn new(
        context_window_config: ContextWindowConfig,
        policy_config: PolicyConfig,
        vision_config: VisionConfig,
        audio_config: AudioConfig,
        stt_config: SttConfig,
        record_decision_points: bool,
        harness_eval_config: HarnessEvalConfig,
    ) -> Self {
        Self {
            context_window_config,
            policy_config,
            vision_config,
            audio_config,
            stt_config,
            record_decision_points,
            core_prompts: Arc::default(),
            turn_renders: Arc::default(),
            turn_anchors: Arc::default(),
            current_turn_ids: Arc::default(),
            harness_eval: Arc::default(),
            harness_eval_config,
            cached_sessions: std::sync::Mutex::new(crate::session_lru::SessionLru::new(
                MAX_CACHED_SESSIONS,
            )),
        }
    }

    /// Mark `session_id`'s caches as in use at the start of its turn, and
    /// drop the rendered prompt, rendered turns and anchor of the sessions
    /// that fell out of [`MAX_CACHED_SESSIONS`]. Their current turn ids stay:
    /// a background run of an old session may still be writing its turn.
    pub async fn touch_session(&self, session_id: &str) {
        let evicted = self
            .cached_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .touch(session_id);
        if evicted.is_empty() {
            return;
        }
        {
            let mut prompts = self.core_prompts.write().await;
            for session in &evicted {
                prompts.remove(session);
            }
        }
        {
            let mut renders = self.turn_renders.write().await;
            for session in &evicted {
                renders.remove(session);
            }
        }
        let mut anchors = self.turn_anchors.write().await;
        for session in &evicted {
            anchors.remove(session);
        }
    }

    /// Drop everything kept for `session_id` (its conversation was erased).
    pub async fn forget_session(&self, session_id: &str) {
        self.cached_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .forget(session_id);
        self.core_prompts.write().await.remove(session_id);
        self.turn_renders.write().await.remove(session_id);
        self.turn_anchors.write().await.remove(session_id);
        self.current_turn_ids.write().await.remove(session_id);
    }

    /// Start evaluating the running task with `accumulator`.
    pub async fn install_harness_eval(&self, accumulator: HarnessEvalAccumulator) {
        *self.harness_eval.write().await = Some(accumulator);
    }

    /// Apply `f` to the running task's accumulator, if one is installed.
    pub async fn with_harness_eval<R>(
        &self,
        f: impl FnOnce(&mut HarnessEvalAccumulator) -> R,
    ) -> Option<R> {
        self.harness_eval.write().await.as_mut().map(f)
    }

    /// Whether tasks are evaluated.
    pub fn harness_eval_enabled(&self) -> bool {
        self.harness_eval_config.enabled
    }

    /// How turns render for `model`.
    pub fn render_options(&self, model: &str) -> RenderOptions {
        RenderOptions {
            vision: self.vision_config.clone(),
            audio: self.audio_config.clone(),
            stt: self.stt_config.clone(),
            model: model.to_string(),
        }
    }

    /// Trust tier for the model handling the current call, combining the
    /// `[policy] trust_tier` override with the model-id heuristic.
    pub fn trust_tier_for_model(&self, model: &str) -> ModelTrustTier {
        classify_model_trust(
            model,
            TrustTierSetting::parse(&self.policy_config.trust_tier),
        )
    }
}

/// Immutable execution identity for one worker inside one autonomous mandate
/// decision cycle. The lease token is Rust-side control state and must never be
/// serialized, logged, or exposed to the model.
#[derive(Clone)]
pub struct MandateExecutionFence {
    pub mandate_id: String,
    pub mandate_version: i64,
    pub authority: aidaemon_work::mandates::MandateAuthority,
    pub goal_id: String,
    pub goal_run_id: String,
    pub root_task_id: String,
    pub root_task_attempt_id: String,
    pub worker_task_id: String,
    pub attempt_id: String,
    pub lease_token: String,
}

/// An agent's limits, fixed when it is built and handed on to its children.
pub struct AgentLimits {
    pub max_depth: usize,
    pub iteration_config: crate::settings::IterationLimitConfig,
    pub max_iterations: usize,
    pub max_iterations_cap: usize,
    pub max_response_chars: usize,
    pub timeout_secs: u64,
    pub max_facts: usize,
    pub llm_call_timeout: Option<std::time::Duration>,
    pub task_token_budget: Option<u64>,
    pub spawn_family: crate::authority::SpawnFamilyLimits,
}

impl AgentLimits {
    /// Absolute timeout ceiling (seconds) a spawned specialist may request.
    ///
    /// `timeout_secs` defaults to 300, but a configured `0` means "no parent
    /// timeout"; in that case we still impose a 1-hour implicit cap so a
    /// specialist cannot request an unbounded timeout. Encapsulating this here
    /// keeps the `> 0` guard in one place instead of inline at each call site.
    pub fn timeout_cap(&self) -> u64 {
        if self.timeout_secs > 0 {
            self.timeout_secs
        } else {
            3600
        }
    }
}
