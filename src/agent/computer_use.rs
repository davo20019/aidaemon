//! Agent-loop integration for per-task `computer_use` model pinning.

#[cfg(feature = "computer_use")]
use crate::tools::computer_use::pin_registry::ComputerUsePinRegistry;

#[cfg(feature = "computer_use")]
pub(in crate::agent) async fn pinned_model_for_task(task_id: &str) -> Option<String> {
    ComputerUsePinRegistry::shared().get(task_id).await
}

/// The computer-use pin registry as the turn engine's computer-use state.
#[cfg(feature = "computer_use")]
pub(in crate::agent) struct ComputerUsePins;

#[cfg(feature = "computer_use")]
#[async_trait::async_trait]
impl aidaemon_runtime::host::ComputerUseState for ComputerUsePins {
    async fn take_frame(
        &self,
        task_id: &str,
        session_id: &str,
        resource_id: &str,
    ) -> Option<Vec<u8>> {
        ComputerUsePinRegistry::shared()
            .take_frame(task_id, session_id, resource_id)
            .await
    }

    async fn pinned_model(&self, task_id: &str) -> Option<String> {
        pinned_model_for_task(task_id).await
    }

    async fn has_unverified_coordinate_click(&self, task_id: &str) -> bool {
        ComputerUsePinRegistry::shared()
            .has_unverified_coordinate_click(task_id)
            .await
    }

    fn screen_unlocked(&self) -> bool {
        crate::tools::unlocked_screen::UnlockedScreen::of_this_mac().is_unlocked()
    }
}
