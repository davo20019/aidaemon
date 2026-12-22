//! Unlocking this Mac from the owner's phone (`macos/locked-use`).

use std::sync::Arc;

use aidaemon_client_gateway::unlock::{SocketGuard, UnlockGuard};

use crate::config::AppConfig;

/// The guard on this Mac, when `[computer_use] locked_use` is on. The tool
/// asks it and the gateway answers it; it keeps what they share.
pub(crate) fn guard(config: &AppConfig) -> Option<Arc<dyn UnlockGuard>> {
    let on = config.computer_use.enabled && config.computer_use.locked_use;
    on.then(SocketGuard::installed)
        .flatten()
        .map(|guard| Arc::new(guard) as Arc<dyn UnlockGuard>)
}
