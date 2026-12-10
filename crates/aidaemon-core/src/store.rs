use std::collections::HashMap;
use std::sync::Mutex;

use async_trait::async_trait;

use crate::event::Event;
use crate::message::Message;
use crate::state::{RunId, RunState};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("run store error: {0}")]
pub struct StoreError(pub String);

/// Durable home for runs: an append-only event journal plus the latest state
/// snapshot. The loop saves state after every turn and at every exit, so a
/// crash loses at most the turn in flight.
///
/// This is the whole persistence contract the kernel needs. Domain data
/// (memory, goals, people) belongs to the plugin crates that own it.
#[async_trait]
pub trait RunStore: Send + Sync {
    async fn append_event(&self, run_id: RunId, event: &Event) -> Result<(), StoreError>;
    async fn save_state(&self, state: &RunState) -> Result<(), StoreError>;
    async fn load_state(&self, run_id: RunId) -> Result<Option<RunState>, StoreError>;

    /// Save a checkpoint given in two parts: `state` with an empty
    /// transcript, and the run's `messages`, whose first `unchanged` are
    /// exactly what this store last saved for the run (the kernel counts
    /// them; 0 when it cannot tell). The kernel checkpoints several times a
    /// step, so a store that keeps the transcript apart writes only what
    /// changed instead of the whole history each time. By default the parts
    /// are joined and saved whole.
    async fn save_checkpoint(
        &self,
        state: &RunState,
        messages: &[Message],
        unchanged: usize,
    ) -> Result<(), StoreError> {
        let _ = unchanged;
        let mut whole = state.clone();
        whole.messages = messages.to_vec();
        self.save_state(&whole).await
    }
}

/// In-process store for tests and short-lived agents.
#[derive(Default)]
pub struct MemoryStore {
    events: Mutex<HashMap<RunId, Vec<Event>>>,
    states: Mutex<HashMap<RunId, RunState>>,
}

impl MemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn events(&self, run_id: RunId) -> Vec<Event> {
        self.events
            .lock()
            .expect("memory store poisoned")
            .get(&run_id)
            .cloned()
            .unwrap_or_default()
    }
}

#[async_trait]
impl RunStore for MemoryStore {
    async fn append_event(&self, run_id: RunId, event: &Event) -> Result<(), StoreError> {
        self.events
            .lock()
            .map_err(|e| StoreError(e.to_string()))?
            .entry(run_id)
            .or_default()
            .push(event.clone());
        Ok(())
    }

    async fn save_state(&self, state: &RunState) -> Result<(), StoreError> {
        self.states
            .lock()
            .map_err(|e| StoreError(e.to_string()))?
            .insert(state.run_id, state.clone());
        Ok(())
    }

    async fn load_state(&self, run_id: RunId) -> Result<Option<RunState>, StoreError> {
        Ok(self
            .states
            .lock()
            .map_err(|e| StoreError(e.to_string()))?
            .get(&run_id)
            .cloned())
    }
}
