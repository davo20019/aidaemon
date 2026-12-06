//! Messages a previous run of the daemon accepted to wait for their turn,
//! run after a restart.
//!
//! The task registry journals its queues ([`crate::tasks::QueueSnapshot`])
//! and the daemon restores them at boot; nothing is running then to drain
//! them, so each restored session's waiting messages start a turn of their
//! own here, in order, on the chat's surface as the hub reaches it.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::ports::OutboundRouter;
use crate::turns::{Turn, TurnRunner, TurnSurface};

/// A chat as the hub reaches it: what a restored message's turn says goes
/// through the hub to the chat's bot, with no typing indicator (the turn's
/// own status updates still show where the chat shows them).
pub struct RouterSurface {
    router: Arc<dyn OutboundRouter>,
    session_id: String,
    platform: &'static str,
}

impl RouterSurface {
    /// The surface of `session_id`, a chat on `platform` (the waiting
    /// message's `ChannelContext::platform`).
    pub fn new(router: Arc<dyn OutboundRouter>, session_id: String, platform: &str) -> Self {
        // The platform names the bots record on their receipts: a machine
        // format the daemon itself writes into the context.
        let platform = match platform {
            "app" => "app",
            "telegram" => "telegram",
            "slack" => "slack",
            "discord" => "discord",
            _ => "internal",
        };
        Self {
            router,
            session_id,
            platform,
        }
    }
}

#[async_trait]
impl TurnSurface for RouterSurface {
    fn platform(&self) -> &'static str {
        self.platform
    }

    async fn say(&self, text: &str) -> anyhow::Result<Vec<String>> {
        Ok(self
            .router
            .send_text_tracked(&self.session_id, text)
            .await?
            .into_iter()
            .collect())
    }

    async fn edit(&self, message_id: &str, text: &str) -> anyhow::Result<bool> {
        self.router
            .edit_text(&self.session_id, message_id, text)
            .await
    }

    fn show_working(&self, _stop: CancellationToken, _heartbeat: Arc<AtomicU64>, _stale: u64) {}
}

impl TurnRunner {
    /// Run `session_id`'s waiting messages, restored after a restart: the
    /// first starts a turn, and each after it runs when the one before
    /// ends, as messages queued behind any turn do. Nothing when a turn is
    /// running there (it hands them on when it ends) or they were already
    /// taken.
    pub async fn run_restored(self, surface: Arc<dyn TurnSurface>, session_id: &str) {
        let registry = self.deps.task_registry.clone();
        let Some((first, claim)) = registry.claim_waiting(session_id).await else {
            return;
        };
        tracing::info!(session_id, "Running a message a restart left waiting");
        self.run_claimed(surface, waiting_turn(session_id, first), Some(claim))
            .await;
    }

    /// Have the registry run, through `router`, a message left waiting
    /// behind a turn that is not a channel's (a background follow-up, a
    /// conversation woken by another's message, a deferred retry): such a
    /// turn has no runner to take its session's queue on when it ends.
    pub fn run_waiting_through(&self, router: std::sync::Weak<dyn OutboundRouter>) {
        let runner = self.clone();
        self.deps
            .task_registry
            .run_waiting_with(Arc::new(move |session_id, message, claim| {
                let Some(router) = router.upgrade() else {
                    // Shutting down: the claim is reaped once its turn
                    // shows no life.
                    tracing::warn!(%session_id, "No router left to run a waiting message");
                    return;
                };
                let surface = Arc::new(RouterSurface::new(
                    router,
                    session_id.clone(),
                    &message.channel_ctx.platform,
                ));
                let runner = runner.clone();
                tokio::spawn(async move {
                    tracing::info!(%session_id, "Running a message that waited behind a follow-up");
                    runner
                        .run_claimed(surface, waiting_turn(&session_id, message), Some(claim))
                        .await;
                });
            }));
    }
}

/// A waiting message as the turn it runs as.
fn waiting_turn(session_id: &str, message: crate::tasks::QueuedMessage) -> Turn {
    Turn {
        session_id: session_id.to_string(),
        text: message.text,
        attachments: message.attachments,
        user_role: message.user_role,
        channel_ctx: message.channel_ctx,
        dedup_key: None,
        ingress_timing: message.ingress_timing,
    }
}
