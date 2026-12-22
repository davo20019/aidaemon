//! The request compiler beside the run it describes: the turn's first model
//! call does not wait for the owner's units of work. They join the run when
//! they arrive (its next model call, or its stop), by the same typed
//! contract and note an earlier answer gets. Units are a planning hint, so
//! nothing a run does before they arrive needed them; the stop is where
//! they are judged, and it waits for them within the bound the turn's
//! start used to.

use crate::llm::gateway::SideCallGateway;
use aidaemon_events::traits::RequestWorkUnit;
use std::time::{Duration, Instant};

/// An answer this close is taken before the first model call, so a fast
/// backend's units are in the run's first prompt.
const IMMINENT: Duration = Duration::from_millis(100);

/// How long after it started a compile may still hold a stop. Its p50 was
/// 2.2 s and its p90 9.7 s on 2026-12-09 (112 calls), with 8 at its 20 s
/// deadline.
const STOP_WAIT: Duration = Duration::from_secs(5);

/// A compile still running. Dropping it (the turn ended, or was cancelled)
/// stops the call.
pub struct PendingOwnerUnits {
    task: tokio::task::JoinHandle<Option<Vec<RequestWorkUnit>>>,
    started: Instant,
    /// The turn digest said the message asks for at most one change.
    one_change: bool,
}

impl PendingOwnerUnits {
    pub fn start(side_calls: &SideCallGateway, user_text: &str, context: Option<&str>) -> Self {
        let side_calls = side_calls.clone();
        let user_text = user_text.to_string();
        let context = context.map(str::to_string);
        Self {
            task: tokio::spawn(async move {
                super::task_planning::compile_owner_units(
                    &side_calls,
                    &user_text,
                    context.as_deref(),
                )
                .await
            }),
            started: Instant::now(),
            one_change: false,
        }
    }

    /// Note that the turn digest found at most one change asked for.
    pub fn for_one_change(mut self, one_change: bool) -> Self {
        self.one_change = one_change;
        self
    }

    pub fn one_change(&self) -> bool {
        self.one_change
    }

    /// The answer, if it is here or about to be; else the compile, still
    /// running.
    pub async fn before_first_call(self) -> Result<Option<Vec<RequestWorkUnit>>, Self> {
        self.within(IMMINENT).await
    }

    /// The answer if it has arrived; else the compile, still running.
    pub async fn if_ready(self) -> Result<Option<Vec<RequestWorkUnit>>, Self> {
        if !self.task.is_finished() {
            return Err(self);
        }
        self.within(IMMINENT).await
    }

    /// The answer for a stop: waited for only while the compile is within
    /// its usual time, then given up.
    pub async fn for_stop(self) -> Option<Vec<RequestWorkUnit>> {
        let left = STOP_WAIT.saturating_sub(self.started.elapsed());
        self.within(left).await.unwrap_or_else(|late| {
            tracing::info!(
                elapsed_ms = late.elapsed_ms(),
                "Request compiler gave no answer in time for the stop"
            );
            None
        })
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    async fn within(mut self, wait: Duration) -> Result<Option<Vec<RequestWorkUnit>>, Self> {
        match tokio::time::timeout(wait, &mut self.task).await {
            Ok(answer) => Ok(answer.ok().flatten()),
            Err(_) => Err(self),
        }
    }
}

impl Drop for PendingOwnerUnits {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// What a run already under way reads of units that ask for change. Units
/// that only ask to look or report get no note: the owner's message is in
/// the run, and closeout demands nothing for them.
pub fn late_note(units: &[RequestWorkUnit]) -> Option<String> {
    if !units.iter().any(|unit| unit.asks_change) {
        return None;
    }
    let note = super::task_planning::owner_units_note(units)?;
    Some(format!(
        "{note}\n\
         This reading arrived after you began (it replaces any earlier numbered one): carry on from where you are and redo nothing for it. \
         If you keep a checklist, link its items at its next update; do not make or update one only for this."
    ))
}
