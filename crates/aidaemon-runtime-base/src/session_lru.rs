//! Which sessions an in-memory per-session cache still keeps.
//!
//! The daemon serves an unbounded number of sessions over its life (every
//! app conversation, chat, specialist spawn and automation run), and the
//! caches keyed by session id (rendered prompts, rendered turns, working
//! memory windows) are rebuilt from the store on a miss. A [`SessionLru`]
//! bounds them by count: touching a session makes it the most recent, and
//! once more than `cap` sessions are held the least recently touched ones
//! are handed back for their entries to be dropped. Recency is an ordinal,
//! never a clock, so an idle period alone evicts nothing.

use std::collections::{BTreeMap, HashMap};

/// Least-recently-touched session tracking with a count cap.
#[derive(Debug)]
pub struct SessionLru {
    cap: usize,
    clock: u64,
    last_touch: HashMap<String, u64>,
    by_touch: BTreeMap<u64, String>,
}

impl SessionLru {
    /// Tracking that keeps at most `cap` sessions (at least one).
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            clock: 0,
            last_touch: HashMap::new(),
            by_touch: BTreeMap::new(),
        }
    }

    /// Mark `session_id` the most recently used; return the sessions that
    /// fell out of the cap (never `session_id` itself).
    pub fn touch(&mut self, session_id: &str) -> Vec<String> {
        self.clock += 1;
        if let Some(previous) = self.last_touch.insert(session_id.to_string(), self.clock) {
            self.by_touch.remove(&previous);
        }
        self.by_touch.insert(self.clock, session_id.to_string());
        let mut evicted = Vec::new();
        while self.last_touch.len() > self.cap {
            let Some((_, oldest)) = self.by_touch.pop_first() else {
                break;
            };
            self.last_touch.remove(&oldest);
            evicted.push(oldest);
        }
        evicted
    }

    /// Stop tracking `session_id` (its entries were dropped elsewhere).
    pub fn forget(&mut self, session_id: &str) {
        if let Some(touch) = self.last_touch.remove(session_id) {
            self.by_touch.remove(&touch);
        }
    }

    /// How many sessions are tracked.
    pub fn len(&self) -> usize {
        self.last_touch.len()
    }

    /// Whether no session is tracked.
    pub fn is_empty(&self) -> bool {
        self.last_touch.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_least_recently_touched_session_leaves_first() {
        let mut lru = SessionLru::new(2);
        assert!(lru.touch("a").is_empty());
        assert!(lru.touch("b").is_empty());
        // Touching `a` again makes `b` the oldest.
        assert!(lru.touch("a").is_empty());
        assert_eq!(lru.touch("c"), vec!["b".to_string()]);
        assert_eq!(lru.len(), 2);
        assert_eq!(lru.touch("d"), vec!["a".to_string()]);
    }

    #[test]
    fn a_forgotten_session_frees_its_place() {
        let mut lru = SessionLru::new(2);
        lru.touch("a");
        lru.touch("b");
        lru.forget("a");
        assert!(lru.touch("c").is_empty());
        assert_eq!(lru.len(), 2);
    }
}
