//! Pacing an MCP server that refuses requests for now, whatever the
//! transport: after a refusal no request reaches the server until the wait
//! is over, so a model (or several parallel calls) cannot hammer a server
//! that is out of quota.
//!
//! A refusal is read only from structured signals: an HTTP status (429,
//! 503), or a JSON-RPC error whose code is one of those statuses or whose
//! `status` is a canonical "resource exhausted"/"unavailable" code. How long
//! to wait comes from the server (`Retry-After`, a `retry_after` field, a
//! `RetryInfo` delay) or, when it says nothing, from a doubling backoff.

use std::future::Future;
use std::time::{Duration, Instant};

use aidaemon_core::CancellationToken;
use serde_json::Value;

/// How a client paces a server that refused requests for now.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ThrottlePolicy {
    /// The wait after a first refusal that names none; it doubles with each
    /// refusal in a row.
    pub(crate) base_backoff: Duration,
    /// The longest wait the client picks itself. A server's own wait is
    /// honored whatever its length.
    pub(crate) max_backoff: Duration,
    /// The longest cooldown a request waits out before it is sent; a longer
    /// one refuses the request at once, without sending it.
    pub(crate) max_wait: Duration,
    /// How many times one request is sent before its refusal is returned.
    pub(crate) max_attempts: u32,
}

impl Default for ThrottlePolicy {
    fn default() -> Self {
        Self {
            base_backoff: Duration::from_secs(2),
            max_backoff: Duration::from_secs(300),
            max_wait: Duration::from_secs(20),
            max_attempts: 3,
        }
    }
}

/// A server's refusal of one request for now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Refused {
    /// The HTTP status it amounts to: 429 (rate limited, out of quota) or
    /// 503 (temporarily unavailable).
    pub(crate) status: u16,
    /// The wait the server asked for, in seconds, when it named one.
    pub(crate) retry_after_secs: Option<u64>,
    /// What the server said.
    pub(crate) detail: String,
}

/// How one transport's errors read as refusals, and how a refusal is
/// reported.
pub(crate) trait Pacing {
    type Error;
    /// The refusal `error` is, if it is one.
    fn refusal(&self, error: &Self::Error) -> Option<Refused>;
    /// The refusal returned to the caller after the client chose to wait
    /// `wait_secs` before the next request.
    fn settled(&self, error: Self::Error, refused: &Refused, wait_secs: u64) -> Self::Error;
    /// A request refused without being sent, `wait_secs` before the
    /// cooldown ends; `last` is the refusal that started it.
    fn refused_locally(&self, last: &Refused, wait_secs: u64) -> Self::Error;
    /// The caller cancelled the request while it waited.
    fn cancelled(&self) -> Self::Error;
}

#[derive(Debug, Default)]
struct ThrottleState {
    /// Requests are not sent before this instant.
    until: Option<Instant>,
    /// Refusals in a row since the last answered request.
    streak: u32,
    /// The refusal that started the cooldown.
    last: Option<Refused>,
}

/// One server's cooldown, shared by every tool of the server.
#[derive(Debug, Default)]
pub(crate) struct Throttle {
    policy: ThrottlePolicy,
    state: std::sync::Mutex<ThrottleState>,
}

impl Throttle {
    #[cfg(test)]
    pub(crate) fn with_policy(policy: ThrottlePolicy) -> Self {
        Self {
            policy,
            state: Default::default(),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, ThrottleState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The cooldown left at `now`, if any.
    fn remaining(&self, now: Instant) -> Option<Duration> {
        self.state()
            .until
            .and_then(|until| until.checked_duration_since(now))
            .filter(|left| !left.is_zero())
    }

    /// Record `refused` at `now` and return how long to wait: the server's
    /// own wait, or a doubling backoff when it named none.
    fn refused(&self, now: Instant, refused: &Refused) -> Duration {
        let mut state = self.state();
        state.streak = state.streak.saturating_add(1);
        let wait = match refused.retry_after_secs {
            Some(secs) => Duration::from_secs(secs),
            None => {
                let doublings = state.streak.saturating_sub(1).min(16);
                self.policy
                    .base_backoff
                    .saturating_mul(1u32 << doublings)
                    .min(self.policy.max_backoff)
            }
        };
        let until = now + wait;
        state.until = Some(state.until.map_or(until, |current| current.max(until)));
        state.last = Some(refused.clone());
        wait
    }

    /// The server answered: the cooldown and backoff start over.
    fn answered(&self) {
        let mut state = self.state();
        state.until = None;
        state.streak = 0;
    }

    /// Send a request through `send`, pacing the server: the request waits
    /// out a short cooldown left by an earlier refusal and is refused
    /// without being sent during a long one, and a refused request is sent
    /// again after its wait, up to [`ThrottlePolicy::max_attempts`] times.
    /// A refused request ran nothing on the server, so sending it again is
    /// safe for any method. A result ends the cooldown; another error
    /// leaves it as it is.
    pub(crate) async fn run<P, T, F, Fut>(
        &self,
        server: &str,
        pacing: &P,
        cancel: Option<&CancellationToken>,
        mut send: F,
    ) -> Result<T, P::Error>
    where
        P: Pacing,
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T, P::Error>>,
    {
        #[cfg(not(any(feature = "http", feature = "registry")))]
        let _ = server;
        let mut attempts = 0;
        loop {
            if let Some(left) = self.remaining(Instant::now()) {
                if left > self.policy.max_wait {
                    let last = self.state().last.clone().unwrap_or(Refused {
                        status: 429,
                        retry_after_secs: None,
                        detail: String::new(),
                    });
                    return Err(pacing.refused_locally(&last, whole_secs(left)));
                }
                match cancel {
                    Some(cancel) => tokio::select! {
                        () = tokio::time::sleep(left) => {}
                        () = cancel.cancelled() => return Err(pacing.cancelled()),
                    },
                    None => tokio::time::sleep(left).await,
                }
            }
            attempts += 1;
            match send().await {
                Err(error) => {
                    let Some(refused) = pacing.refusal(&error) else {
                        return Err(error);
                    };
                    let wait = self.refused(Instant::now(), &refused);
                    #[cfg(any(feature = "http", feature = "registry"))]
                    tracing::warn!(
                        server,
                        status = refused.status,
                        wait_secs = whole_secs(wait),
                        attempts,
                        "MCP server refused a request for now; backing off"
                    );
                    if attempts >= self.policy.max_attempts || wait > self.policy.max_wait {
                        return Err(pacing.settled(error, &refused, whole_secs(wait)));
                    }
                }
                Ok(answer) => {
                    self.answered();
                    return Ok(answer);
                }
            }
        }
    }
}

/// `duration` in whole seconds, rounded up so a wait is never cut short.
pub(crate) fn whole_secs(duration: Duration) -> u64 {
    duration.as_secs() + u64::from(duration.subsec_nanos() > 0)
}

/// The refusal a JSON-RPC error is, read from its structured fields only:
/// a `code` that is HTTP 429 or 503, or a `status` (on the error or in its
/// `data`) that is the canonical "RESOURCE_EXHAUSTED" or "UNAVAILABLE"
/// code. The wait comes from `data`'s `retry_after_secs`, `retry_after` or
/// `retryAfter` (seconds), or a `RetryInfo` entry's `retryDelay` in
/// `data.details`.
pub(crate) fn rpc_refusal(
    code: i64,
    status: Option<&str>,
    message: &str,
    data: Option<&Value>,
) -> Option<Refused> {
    // Machine format: canonical status codes (google.rpc.Code names).
    let status_code = |name: &str| match name {
        "RESOURCE_EXHAUSTED" => Some(429u16),
        "UNAVAILABLE" => Some(503),
        _ => None,
    };
    let status = match code {
        429 => Some(429),
        503 => Some(503),
        _ => None,
    }
    .or_else(|| status.and_then(status_code))
    .or_else(|| {
        data.and_then(|data| data.get("status"))
            .and_then(Value::as_str)
            .and_then(status_code)
    })?;
    Some(Refused {
        status,
        retry_after_secs: data.and_then(retry_after_in),
        detail: message.to_string(),
    })
}

/// A wait named in a JSON-RPC error's `data`, in whole seconds.
fn retry_after_in(data: &Value) -> Option<u64> {
    let seconds = |value: &Value| {
        value
            .as_u64()
            .or_else(|| {
                value
                    .as_f64()
                    .filter(|secs| *secs >= 0.0)
                    .map(|secs| secs.ceil() as u64)
            })
            .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
    };
    for key in ["retry_after_secs", "retry_after", "retryAfter"] {
        if let Some(secs) = data.get(key).and_then(seconds) {
            return Some(secs);
        }
    }
    // Machine format: a google.rpc.RetryInfo detail, `retryDelay` in the
    // protobuf JSON duration form ("30s", "1.5s").
    data.get("details")?
        .as_array()?
        .iter()
        .filter_map(|detail| detail.get("retryDelay")?.as_str())
        .find_map(|delay| {
            let secs: f64 = delay.strip_suffix('s')?.parse().ok()?;
            (secs >= 0.0).then(|| secs.ceil() as u64)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn refusal(retry_after_secs: Option<u64>) -> Refused {
        Refused {
            status: 429,
            retry_after_secs,
            detail: String::new(),
        }
    }

    /// Without a named wait the backoff doubles with each refusal in a row,
    /// up to the cap; a server's own wait is honored whatever its length;
    /// an answered request starts the backoff over.
    #[test]
    fn the_backoff_doubles_honors_the_servers_wait_and_resets() {
        let throttle = Throttle::default();
        let now = Instant::now();
        let waits: Vec<u64> = (0..10)
            .map(|_| throttle.refused(now, &refusal(None)).as_secs())
            .collect();
        assert_eq!(waits, [2, 4, 8, 16, 32, 64, 128, 256, 300, 300]);
        assert_eq!(
            throttle.refused(now, &refusal(Some(3600))).as_secs(),
            3600,
            "the server's own wait is not capped"
        );
        assert_eq!(
            throttle.remaining(now).map(|left| left.as_secs()),
            Some(3600)
        );
        throttle.answered();
        assert_eq!(throttle.remaining(now), None);
        assert_eq!(throttle.refused(now, &refusal(None)).as_secs(), 2);
    }

    /// Refusals are read from codes and canonical statuses, never from the
    /// message; other errors are not refusals.
    #[test]
    fn json_rpc_refusals_are_read_from_structured_fields() {
        let read = |code, status, data: Value| {
            rpc_refusal(code, status, "slow down", Some(&data)).map(|r| r.status)
        };
        assert_eq!(read(429, None, json!({})), Some(429));
        assert_eq!(read(503, None, json!({})), Some(503));
        assert_eq!(
            read(-32000, Some("RESOURCE_EXHAUSTED"), json!({})),
            Some(429)
        );
        assert_eq!(
            read(-32000, None, json!({"status": "UNAVAILABLE"})),
            Some(503)
        );
        assert_eq!(read(-32602, None, json!({})), None);
        assert_eq!(
            rpc_refusal(-32000, None, "rate limit exceeded, quota exhausted", None),
            None,
            "the message's words are never read"
        );
    }

    /// The server's wait is read from its common machine forms.
    #[test]
    fn the_servers_wait_is_read_from_its_machine_forms() {
        let wait = |data: Value| rpc_refusal(429, None, "", Some(&data))?.retry_after_secs;
        assert_eq!(wait(json!({"retry_after_secs": 30})), Some(30));
        assert_eq!(wait(json!({"retry_after": "12"})), Some(12));
        assert_eq!(wait(json!({"retryAfter": 1.5})), Some(2));
        assert_eq!(
            wait(json!({"details": [
                {"@type": "type.googleapis.com/google.rpc.ErrorInfo"},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "41.2s"}
            ]})),
            Some(42)
        );
        assert_eq!(wait(json!({})), None);
    }
}
