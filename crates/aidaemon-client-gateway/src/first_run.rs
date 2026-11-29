//! First-run pairing codes: on a daemon that has just started with no
//! device paired, a one-time code (and its link) is printed on the
//! daemon's console, and the device that redeems it is confirmed as the
//! owner's without a chat to confirm in: the code was shown only there.
//!
//! That is bounded, since codes land in logs: it stops (and so does the
//! confirming) once any device is paired, a client has signed in with the
//! local token (the owner is at this computer), first-run setup is done, or
//! [`FirstRunCodes::max_age`] has passed since the first code. After that,
//! a device pairs the usual way, confirmed by the owner.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use aidaemon_client_protocol::{EnrollmentState, PairingOffer};
use tracing::{info, warn};

use crate::ClientGateway;

/// Shows a code and the web app's link to it.
pub type ShowCode = Arc<dyn Fn(&PairingOffer, &str) + Send + Sync>;

/// How the first-run codes are offered and when they stop.
pub struct FirstRunCodes {
    /// How often a fresh code is shown (each lasts ten minutes).
    pub every: Duration,
    /// How long after the first code nothing more is shown or confirmed.
    pub max_age: Duration,
    /// How often a redeemed code is looked for.
    pub poll: Duration,
    /// Whether first-run setup is done.
    pub setup_done: Arc<dyn Fn() -> bool + Send + Sync>,
    /// Show `offer`, with the web app's link to it.
    pub show: ShowCode,
}

impl FirstRunCodes {
    /// The daemon's: a code every nine minutes, for an hour at most.
    pub fn daemon(setup_done: Arc<dyn Fn() -> bool + Send + Sync>, show: ShowCode) -> Self {
        Self {
            every: Duration::from_secs(9 * 60),
            max_age: Duration::from_secs(60 * 60),
            poll: Duration::from_secs(1),
            setup_done,
            show,
        }
    }
}

/// Why the first-run codes stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstRunEnd {
    /// The device that redeemed a printed code was confirmed.
    Paired,
    /// A device is paired.
    DevicePaired,
    /// A client signed in with the local token.
    LocalOwner,
    /// First-run setup is done.
    SetupDone,
    /// [`FirstRunCodes::max_age`] passed.
    Expired,
    /// No code could be made.
    Failed,
}

impl ClientGateway {
    /// Whether a client has signed in with the local token since start.
    pub fn local_token_used(&self) -> bool {
        self.local_token_used.load(Ordering::SeqCst)
    }

    async fn any_device(&self) -> bool {
        self.pairing
            .devices()
            .await
            .map(|devices| devices.iter().any(|d| !d.revoked))
            .unwrap_or(false)
    }

    /// Why the first-run codes must stop now, if they must.
    async fn first_run_over(
        &self,
        codes: &FirstRunCodes,
        started: tokio::time::Instant,
    ) -> Option<FirstRunEnd> {
        if self.local_token_used() {
            return Some(FirstRunEnd::LocalOwner);
        }
        if (codes.setup_done)() {
            return Some(FirstRunEnd::SetupDone);
        }
        if started.elapsed() >= codes.max_age {
            return Some(FirstRunEnd::Expired);
        }
        if self.any_device().await {
            return Some(FirstRunEnd::DevicePaired);
        }
        None
    }

    /// Show first-run codes and confirm the device that redeems one, until
    /// one of the stop conditions ([`FirstRunEnd`]) holds.
    pub async fn first_run_codes(self: Arc<Self>, codes: FirstRunCodes) -> FirstRunEnd {
        let started = tokio::time::Instant::now();
        loop {
            if let Some(end) = self.first_run_over(&codes, started).await {
                info!(?end, "First-run pairing codes stopped");
                return end;
            }
            let offer = match self.pairing.offer(None).await {
                Ok(offer) => offer,
                Err(error) => {
                    warn!(error = %error.message, "Could not make a first-run pairing code");
                    return FirstRunEnd::Failed;
                }
            };
            let link = offer.web_link(&self.public_url(), self.web_app_path());
            (codes.show)(&offer, &link);
            let until = tokio::time::Instant::now() + codes.every;
            while tokio::time::Instant::now() < until {
                tokio::time::sleep(codes.poll).await;
                if let Some(end) = self.first_run_over(&codes, started).await {
                    info!(?end, "First-run pairing codes stopped");
                    return end;
                }
                let Ok(enrollment) = self.pairing.enrollment(&offer.offer_id).await else {
                    break;
                };
                match enrollment.state {
                    EnrollmentState::Open => {}
                    EnrollmentState::Pending => {
                        match self.pairing.decide(&offer.offer_id, true).await {
                            Ok(_) => {
                                info!("Paired the owner device with the first-run code");
                                return FirstRunEnd::Paired;
                            }
                            Err(error) => {
                                warn!(error = %error.message, "Could not confirm the first-run pairing");
                                break;
                            }
                        }
                    }
                    _ => break,
                }
            }
        }
    }
}
