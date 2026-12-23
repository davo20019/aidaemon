//! Stream progress for the model-call watchdog: a provider call reports each
//! stream event, so a slow but live stream is not mistaken for a hang.

use std::future::Future;

/// Liveness of the model call in flight, for a caller that bounds it by
/// idleness rather than wall-clock time.
pub use aidaemon_core::liveness::CallLiveness as StreamProgress;

/// Run `call` with `progress` receiving what any streaming provider it
/// reaches on this task shows of its work (retries and fallbacks included).
pub async fn with_stream_progress<F: Future>(progress: StreamProgress, call: F) -> F::Output {
    progress.scope(call).await
}

/// A streamed event reached the caller. No-op outside a progress scope.
pub fn note_stream_progress() {
    aidaemon_core::liveness::note_event();
}

tokio::task_local! {
    static STREAM_TEXT: tokio::sync::mpsc::UnboundedSender<String>;
}

/// Run `call` with `text` receiving the reply text the model streams on
/// this task, piece by piece as it arrives. Only the step a failover chain
/// committed to streams text, so a piece is never taken back by a switch.
pub async fn with_stream_text<F: Future>(
    text: tokio::sync::mpsc::UnboundedSender<String>,
    call: F,
) -> F::Output {
    STREAM_TEXT.scope(text, call).await
}

/// The model streamed a piece of its reply. No-op outside a text scope.
pub fn note_stream_text(piece: String) {
    let _ = STREAM_TEXT.try_with(|text| text.send(piece));
}

#[cfg(test)]
mod progress_tests {
    use super::*;

    #[tokio::test]
    async fn chunk_reports_reach_the_scoped_progress_only() {
        // Outside a scope a report is a no-op, not a panic.
        note_stream_progress();
        let progress = StreamProgress::new();
        let before = progress.last_activity();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        with_stream_progress(progress.clone(), async { note_stream_progress() }).await;
        assert!(progress.last_activity() > before);
    }

    #[tokio::test]
    async fn text_pieces_reach_the_scoped_sink_only() {
        note_stream_text("outside".into());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        with_stream_text(tx, async {
            note_stream_text("Hel".into());
            note_stream_text("lo".into());
        })
        .await;
        assert_eq!(rx.recv().await.as_deref(), Some("Hel"));
        assert_eq!(rx.recv().await.as_deref(), Some("lo"));
        assert_eq!(rx.recv().await, None);
    }
}
