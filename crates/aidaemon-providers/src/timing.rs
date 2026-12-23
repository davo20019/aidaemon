//! Where one streamed model call spent its time, as this side saw it: hosted
//! APIs report token counts but not how long queueing, reasoning and writing
//! took. A caller wraps its call in [`observed`]; the streaming providers of
//! this crate note each stage as it happens. Kept beside the reply instead of
//! in [`aidaemon_core::Usage`], which is part of the public contract.
//! The same notes tell [`aidaemon_core::liveness`] that the call is alive.
//!
//! Notes reach the caller only when the provider's stream is polled in the
//! caller's own task (retry, failover and quota wrappers do); anywhere else
//! they are dropped. Providers that answer without a stream note nothing.

use std::cell::Cell;
use std::future::Future;
use std::time::Instant;

use aidaemon_core::liveness;

/// The stages of the last attempt of a call. Every time counts from that
/// attempt's start, so a retry's wait is the call's latency minus `total_ms`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CallTiming {
    /// The provider accepted the request and answered with headers.
    pub headers_ms: Option<u64>,
    /// First sign of generation: reasoning, text or a tool call.
    pub first_output_ms: Option<u64>,
    /// First text or tool-call output. The gap from `first_output_ms` is
    /// reasoning, for a provider that streams a sign of it.
    pub first_visible_ms: Option<u64>,
    /// The reply was complete.
    pub total_ms: Option<u64>,
    /// Output tokens spent on reasoning, when the provider counts them
    /// apart. They are included in the usage's output tokens.
    pub reasoning_tokens: Option<u64>,
}

#[derive(Clone, Copy)]
struct Attempt {
    started: Instant,
    timing: CallTiming,
}

tokio::task_local! {
    static ATTEMPT: Cell<Option<Attempt>>;
}

/// Runs `call` and returns what the streaming provider under it noted;
/// `None` when no streamed request was made.
pub async fn observed<F: Future>(call: F) -> (F::Output, Option<CallTiming>) {
    ATTEMPT
        .scope(Cell::new(None), async move {
            let output = call.await;
            (output, ATTEMPT.with(Cell::get).map(|a| a.timing))
        })
        .await
}

/// A request is about to be sent: forget any earlier attempt.
pub(crate) fn attempt_started() {
    liveness::note_attempt();
    let _ = ATTEMPT.try_with(|slot| {
        slot.set(Some(Attempt {
            started: Instant::now(),
            timing: CallTiming::default(),
        }));
    });
}

fn note(update: impl FnOnce(&mut CallTiming, u64)) {
    let _ = ATTEMPT.try_with(|slot| {
        if let Some(mut attempt) = slot.get() {
            let at = attempt.started.elapsed().as_millis() as u64;
            update(&mut attempt.timing, at);
            slot.set(Some(attempt));
        }
    });
}

pub(crate) fn headers() {
    note(|timing, at| timing.headers_ms = Some(at));
}

/// Reasoning is being generated (its text may be hidden).
pub(crate) fn reasoning() {
    liveness::note_output();
    note(|timing, at| {
        timing.first_output_ms.get_or_insert(at);
    });
}

/// Text or a tool call is being generated.
pub(crate) fn visible() {
    liveness::note_output();
    note(|timing, at| {
        timing.first_output_ms.get_or_insert(at);
        timing.first_visible_ms.get_or_insert(at);
    });
}

pub(crate) fn finished() {
    note(|timing, at| timing.total_ms = Some(at));
}

pub(crate) fn reasoning_tokens(count: Option<u64>) {
    if count.is_some() {
        note(|timing, _| timing.reasoning_tokens = count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn the_last_attempt_is_the_one_reported() {
        let ((), timing) = observed(async {
            attempt_started();
            visible();
            attempt_started();
            headers();
            reasoning();
            reasoning_tokens(Some(7));
            finished();
        })
        .await;
        let timing = timing.unwrap();
        assert!(timing.headers_ms.is_some() && timing.first_output_ms.is_some());
        assert_eq!(timing.first_visible_ms, None);
        assert_eq!(timing.reasoning_tokens, Some(7));
        assert!(timing.total_ms.is_some());
    }

    #[tokio::test]
    async fn nothing_is_noted_without_a_streamed_request_or_an_observer() {
        visible();
        assert_eq!(observed(async { visible() }).await.1, None);
    }
}
