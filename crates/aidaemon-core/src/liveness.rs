//! Whether a model call in flight is still producing. A reply's text is the
//! only output a [`crate::StreamEvent`] shows as it is made; a tool call
//! arrives whole, in `Done`. So a limit that waits for the first event cuts
//! off a model that spends minutes writing a file. A caller scopes the call
//! with [`CallLiveness::scope`], the provider under it reports what its
//! connection shows, and the limits read [`CallLiveness::last_activity`].
//!
//! Reports reach the scope only when the provider is polled in the caller's
//! own task (failover, retry and quota wrappers do).

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use tokio::time::Instant;

tokio::task_local! {
    static LIVENESS: CallLiveness;
}

/// When the call in flight last showed that it is producing.
#[derive(Debug, Clone)]
pub struct CallLiveness {
    started: Instant,
    last_ms: Arc<AtomicU64>,
    active: Arc<AtomicBool>,
    /// The attempt in flight has begun its output (reasoning, text or a
    /// tool call).
    generating: Arc<AtomicBool>,
}

impl Default for CallLiveness {
    fn default() -> Self {
        Self::new()
    }
}

impl CallLiveness {
    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            last_ms: Arc::default(),
            active: Arc::default(),
            generating: Arc::default(),
        }
    }

    /// The scope this task is in, or a new one.
    pub(crate) fn current() -> Self {
        LIVENESS.try_with(Clone::clone).unwrap_or_default()
    }

    /// Run `call` with this record receiving the reports made under it.
    pub async fn scope<F: Future>(&self, call: F) -> F::Output {
        LIVENESS.scope(self.clone(), call).await
    }

    /// When the call last showed it is producing; its start if it never has.
    pub fn last_activity(&self) -> Instant {
        self.started + Duration::from_millis(self.last_ms.load(Ordering::Relaxed))
    }

    /// Whether the call has shown anything since it started.
    pub fn has_activity(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    fn note(&self) {
        let elapsed = self.started.elapsed().as_millis() as u64;
        self.last_ms.fetch_max(elapsed, Ordering::Relaxed);
        self.active.store(true, Ordering::Relaxed);
    }

    /// Run `call` under this record, giving up (`None`) once `limit` passes
    /// with no activity, counted from now.
    pub(crate) async fn within_silence<F: Future>(
        &self,
        limit: Duration,
        call: F,
    ) -> Option<F::Output> {
        let from = Instant::now();
        let call = self.scope(call);
        tokio::pin!(call);
        loop {
            let until = self.last_activity().max(from) + limit;
            tokio::select! {
                biased;
                output = &mut call => return Some(output),
                () = tokio::time::sleep_until(until) => {
                    if self.last_activity().max(from) + limit <= Instant::now() {
                        return None;
                    }
                }
            }
        }
    }
}

fn with(report: impl FnOnce(&CallLiveness)) {
    let _ = LIVENESS.try_with(report);
}

/// A provider is about to send a request: it has produced nothing yet.
pub fn note_attempt() {
    with(|call| call.generating.store(false, Ordering::Relaxed));
}

/// The model is producing: reasoning (hidden or not), text or a tool call.
pub fn note_output() {
    with(|call| {
        call.generating.store(true, Ordering::Relaxed);
        call.note();
    });
}

/// Bytes arrived on the reply's connection. They count once the attempt has
/// begun its output: some servers hold a tool call back until it is whole
/// and send only keep-alives meanwhile. Before that a keep-alive says no
/// more than that the request is queued, which a limit must still end.
pub fn note_bytes() {
    with(|call| {
        if call.generating.load(Ordering::Relaxed) {
            call.note();
        }
    });
}

/// The call moved on in a way the caller saw (a streamed event, a switch to
/// another provider).
pub fn note_event() {
    with(CallLiveness::note);
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: Duration = Duration::from_secs(10);

    async fn wait(secs: u64) {
        tokio::time::sleep(Duration::from_secs(secs)).await;
    }

    #[tokio::test(start_paused = true)]
    async fn output_and_the_bytes_after_it_extend_the_limit() {
        let call = CallLiveness::new();
        let done = call.within_silence(LIMIT, async {
            note_attempt();
            wait(8).await;
            note_output();
            for _ in 0..5 {
                wait(8).await;
                note_bytes();
            }
            "done"
        });
        assert_eq!(done.await, Some("done"));
        assert!(call.has_activity());
    }

    #[tokio::test(start_paused = true)]
    async fn bytes_before_any_output_do_not() {
        let call = CallLiveness::new();
        let queued = call.within_silence(LIMIT, async {
            note_output();
            // A new attempt starts over.
            note_attempt();
            loop {
                wait(4).await;
                note_bytes();
            }
        });
        let started = Instant::now();
        assert_eq!(queued.await, None::<()>);
        assert_eq!(started.elapsed(), LIMIT);
    }

    #[tokio::test(start_paused = true)]
    async fn output_that_stops_is_given_up_on_after_the_limit() {
        let started = Instant::now();
        let call = CallLiveness::new();
        let stalled = call.within_silence(LIMIT, async {
            wait(6).await;
            note_output();
            std::future::pending::<()>().await;
        });
        assert_eq!(stalled.await, None);
        assert_eq!(started.elapsed(), Duration::from_secs(16));
    }

    #[test]
    fn a_report_outside_a_scope_is_dropped() {
        note_attempt();
        note_output();
        note_bytes();
        note_event();
    }
}
