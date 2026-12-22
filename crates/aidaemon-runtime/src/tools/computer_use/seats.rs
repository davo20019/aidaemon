//! Several agents on one desktop. Each session has a seat of its own: the
//! states it read, the app it is in and the action under way, so one agent
//! never goes on in another's app. Two agents take turns only in one app,
//! and what one saw there is old once the other has acted.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};

use tokio::sync::{Mutex, OwnedMutexGuard};

use super::PendingActionMeta;
use super::cache::SnapshotCache;

/// Seats kept when no action runs in them.
const SEATS_MAX: usize = 64;

#[derive(Default)]
pub(super) struct Seat {
    pub session: String,
    pub cache: Mutex<SnapshotCache>,
    pub pending: Mutex<PendingActionMeta>,
    /// The app last resolved here. An action that omits `app` goes on in it
    /// instead of ending in a validation error.
    pub last_app: Mutex<Option<String>>,
    /// Input may have been sent since the turn began.
    pub acted: AtomicBool,
}

tokio::task_local! {
    /// The seat whose call is running.
    static SEAT: Arc<Seat>;
}

/// The seat of the running call.
pub(super) fn current() -> Option<Arc<Seat>> {
    SEAT.try_with(Arc::clone).ok()
}

/// Run `call` in `seat`.
pub(super) async fn within<T>(seat: Arc<Seat>, call: impl Future<Output = T>) -> T {
    SEAT.scope(seat, Box::pin(call)).await
}

#[derive(Default)]
struct App {
    turn: Arc<Mutex<()>>,
    /// Who last sent it input, and when by the snapshots' own count.
    last: Arc<StdMutex<Option<(String, u64)>>>,
}

/// One agent's turn in one app; the next one's begins when it drops.
pub(super) struct Turn {
    seat: Arc<Seat>,
    clock: Arc<AtomicU64>,
    last: Arc<StdMutex<Option<(String, u64)>>>,
    _turn: OwnedMutexGuard<()>,
}

impl Drop for Turn {
    fn drop(&mut self) {
        if self.seat.acted.swap(false, Ordering::SeqCst) {
            let at = self.clock.fetch_add(1, Ordering::SeqCst) + 1;
            *lock(&self.last) = Some((self.seat.session.clone(), at));
        }
    }
}

fn lock<T>(value: &StdMutex<T>) -> std::sync::MutexGuard<'_, T> {
    value
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Default)]
pub(super) struct Seats {
    seats: StdMutex<HashMap<String, Arc<Seat>>>,
    apps: StdMutex<HashMap<String, App>>,
    /// Numbers every snapshot of every seat, so a number names one state.
    clock: Arc<AtomicU64>,
}

impl Seats {
    pub fn of(&self, session: &str) -> Arc<Seat> {
        let mut seats = lock(&self.seats);
        if let Some(seat) = seats.get(session) {
            return seat.clone();
        }
        if seats.len() >= SEATS_MAX {
            seats.retain(|_, seat| Arc::strong_count(seat) > 1);
        }
        let seat = Arc::new(Seat {
            session: session.to_string(),
            cache: Mutex::new(SnapshotCache::counting_with(self.clock.clone())),
            ..Default::default()
        });
        seats.insert(session.to_string(), seat.clone());
        seat
    }

    /// The seat a call described without its session belongs to: the one
    /// that read the state it names, or the only one. Never a guess.
    pub async fn described(&self, bundle_id: Option<&str>, generation: Option<u64>) -> Arc<Seat> {
        if let Some(seat) = current() {
            return seat;
        }
        let seats: Vec<_> = lock(&self.seats).values().cloned().collect();
        if let [seat] = &seats[..] {
            return seat.clone();
        }
        if let Some(generation) = generation {
            for seat in seats {
                if seat.cache.lock().await.saw(bundle_id, generation) {
                    return seat;
                }
            }
        }
        Arc::new(Seat::default())
    }

    /// Wait for `bundle_id` to be free of other agents. `seen` is the state
    /// this one acts on: refused when another has acted there since.
    pub async fn turn(
        &self,
        seat: &Arc<Seat>,
        bundle_id: &str,
        seen: Option<u64>,
    ) -> Result<Turn, String> {
        let (turn, last) = {
            let mut apps = lock(&self.apps);
            let app = apps.entry(bundle_id.to_string()).or_default();
            (app.turn.clone(), app.last.clone())
        };
        let held = turn.lock_owned().await;
        if let Some(seen) = seen
            && lock(&last)
                .as_ref()
                .is_some_and(|(session, at)| *session != seat.session && *at > seen)
        {
            return Err(
                "Nothing was sent: another task has acted in this app since you looked. Call \
                 get_app_state again, and work in a window or app of your own if you can."
                    .into(),
            );
        }
        seat.acted.store(false, Ordering::SeqCst);
        Ok(Turn {
            seat: seat.clone(),
            clock: self.clock.clone(),
            last,
            _turn: held,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn agents_share_an_app_in_turns_and_other_apps_freely() {
        let seats = Seats::default();
        let (one, two) = (seats.of("synthetic-1"), seats.of("synthetic-2"));
        *one.last_app.lock().await = Some("Notes".into());
        assert_eq!(*two.last_app.lock().await, None);

        let seen = seats.clock.fetch_add(1, Ordering::SeqCst) + 1;
        let first = seats.turn(&one, "app.a", Some(seen)).await.unwrap();
        // Another app is free meanwhile; the same one is not.
        let other = seats.turn(&two, "app.b", Some(seen)).await.unwrap();
        drop(other);
        let wait = std::time::Duration::from_millis(20);
        assert!(
            tokio::time::timeout(wait, seats.turn(&two, "app.a", Some(seen)))
                .await
                .is_err()
        );
        // Nothing was sent, so what the other saw still holds.
        drop(first);
        drop(seats.turn(&two, "app.a", Some(seen)).await.unwrap());

        let first = seats.turn(&one, "app.a", Some(seen)).await.unwrap();
        one.acted.store(true, Ordering::SeqCst);
        drop(first);
        assert!(seats.turn(&two, "app.a", Some(seen)).await.is_err());
        assert!(seats.turn(&one, "app.a", Some(seen)).await.is_ok());
        let again = seats.clock.fetch_add(1, Ordering::SeqCst) + 1;
        assert!(seats.turn(&two, "app.a", Some(again)).await.is_ok());
    }

    #[tokio::test]
    async fn a_call_without_its_session_is_never_put_in_a_guessed_seat() {
        let seats = Seats::default();
        *seats.of("synthetic-1").last_app.lock().await = Some("Notes".into());
        let only = seats.described(None, None).await;
        assert_eq!(only.session, "synthetic-1");
        seats.of("synthetic-2");
        assert_eq!(seats.described(None, None).await.session, "");
    }
}
