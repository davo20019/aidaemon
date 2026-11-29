//! The stand-in a daemon holds while no model is connected.

use aidaemon_core::{ModelRequest, ModelResponse, Provider, ProviderError};
use async_trait::async_trait;

/// A provider for "no model connected": every call fails at once with
/// [`ProviderError::NotConfigured`]. It opens no socket, resolves no name
/// and wraps nothing, so a daemon with no model makes no provider call.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoModel;

impl NoModel {
    /// The name it reports as a provider.
    pub const NAME: &'static str = "no-model";
}

#[async_trait]
impl Provider for NoModel {
    fn name(&self) -> &str {
        Self::NAME
    }

    async fn complete(&self, _request: &ModelRequest) -> Result<ModelResponse, ProviderError> {
        Err(ProviderError::NotConfigured)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    #[tokio::test]
    async fn every_call_is_not_configured() {
        let request = ModelRequest::default();
        assert_eq!(
            NoModel.complete(&request).await.unwrap_err(),
            ProviderError::NotConfigured
        );
        let mut events = NoModel.stream(&request);
        assert_eq!(
            events.next().await.unwrap().unwrap_err(),
            ProviderError::NotConfigured
        );
        assert!(!ProviderError::NotConfigured.is_retryable());
        assert!(ProviderError::NotConfigured.proves_nothing_spent());
    }
}
