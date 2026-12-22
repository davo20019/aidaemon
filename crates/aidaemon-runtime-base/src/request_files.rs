//! What a request's work made, remembered past a restart.
//!
//! The files and folders a request's own runs made live on its tree
//! (`authority::SpawnFamily`), in memory. The turn that continues the request after a stop, or once a
//! background run of it ended, is a new tree: it starts with what the
//! request had already made, found by the task it continues, so its own
//! work is not judged as someone else's.
//!
//! Matched by task only. A later message of the owner's is a new request
//! and starts with nothing.

use aidaemon_tools::semantics::{OwnedFolders, ProducedFile, ProducedFiles};
use aidaemon_tools::services::SettingsStore;
use serde::{Deserialize, Serialize};

/// The settings key prefix of a chat's requests' records.
const REQUEST_FILES_KEY: &str = "runtime.request_files";
/// Requests a chat remembers; the oldest are forgotten first.
const REQUESTS_KEPT: usize = 6;
/// Files kept for one request. One that made more is remembered by its
/// folders only.
const FILES_KEPT: usize = 400;
static REQUEST_FILES: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Debug, Serialize, Deserialize)]
struct RequestFiles {
    task: String,
    #[serde(default)]
    files: Vec<(String, ProducedFile)>,
    #[serde(default)]
    folders: Vec<String>,
}

/// What one request's work made, shared by every run of its tree, and the
/// request whose record it is once its root turn began.
#[derive(Debug, Default)]
pub struct Made {
    pub files: ProducedFiles,
    pub folders: OwnedFolders,
    request: tokio::sync::Mutex<Option<Request>>,
}

/// The request a tree works for, and how much of its record is stored.
#[derive(Debug)]
struct Request {
    session: String,
    task: String,
    stored: (usize, usize),
}

fn key(session: &str) -> String {
    format!("{REQUEST_FILES_KEY}:{session}")
}

async fn read(settings: &dyn SettingsStore, session: &str) -> Vec<RequestFiles> {
    settings
        .get_setting(&key(session))
        .await
        .ok()
        .flatten()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

/// `own` is what is made for the request `task` of chat `session`, which goes on
/// from `continues` when it is a continuation: what that request had made
/// and is still there is this one's too.
pub async fn begin(
    settings: &dyn SettingsStore,
    own: &Made,
    session: &str,
    task: &str,
    continues: Option<&str>,
) {
    *own.request.lock().await = Some(Request {
        session: session.to_string(),
        task: task.to_string(),
        stored: (0, 0),
    });
    let Some(continues) = continues else {
        return;
    };
    let Some(made) = read(settings, session)
        .await
        .into_iter()
        .rev()
        .find(|request| request.task == continues)
    else {
        return;
    };
    for (handle, file) in made.files {
        // A resource id has no file of its own to look for.
        let path = std::path::Path::new(&handle);
        if !path.is_absolute() || path.is_file() {
            own.files.restore(&handle, file);
        }
    }
    let folders: Vec<String> = made
        .folders
        .into_iter()
        .filter(|folder| std::path::Path::new(folder).is_dir())
        .collect();
    own.folders.claim(&folders);
    save(settings, own).await;
}

/// Store what the request has made, when that changed since it was
/// last stored.
pub async fn save(settings: &dyn SettingsStore, own: &Made) {
    let mut request = own.request.lock().await;
    let Some(request) = request.as_mut() else {
        return;
    };
    let mut files = own.files.entries();
    let folders = own.folders.list();
    let made = (files.len(), folders.len());
    if made == request.stored {
        return;
    }
    if files.len() > FILES_KEPT {
        files.clear();
    }
    let _held = REQUEST_FILES.lock().await;
    let mut requests = read(settings, &request.session).await;
    requests.retain(|known| known.task != request.task);
    requests.push(RequestFiles {
        task: request.task.clone(),
        files,
        folders,
    });
    let over = requests.len().saturating_sub(REQUESTS_KEPT);
    requests.drain(..over);
    let Ok(raw) = serde_json::to_string(&requests) else {
        return;
    };
    match settings.set_setting(&key(&request.session), &raw).await {
        Ok(()) => request.stored = made,
        Err(error) => tracing::warn!(%error, "Could not record what a request made"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_tools::semantics::DeliverableKind;
    use std::collections::HashMap;

    #[derive(Default)]
    struct Settings(std::sync::Mutex<HashMap<String, String>>);

    #[async_trait::async_trait]
    impl SettingsStore for Settings {
        async fn get_setting(&self, key: &str) -> anyhow::Result<Option<String>> {
            Ok(self.0.lock().unwrap().get(key).cloned())
        }
        async fn set_setting(&self, key: &str, value: &str) -> anyhow::Result<()> {
            self.0
                .lock()
                .unwrap()
                .insert(key.to_string(), value.to_string());
            Ok(())
        }
    }

    /// A restart ends the tree. The turn that continues its request knows
    /// what the request made and still has; another request does not.
    #[tokio::test]
    async fn a_continued_request_still_knows_its_own_files() {
        let settings = Settings::default();
        let chat = "app:synthetic-1";
        let base = tempfile::tempdir().unwrap();
        let at = |name: &str| base.path().join(name).display().to_string();
        for name in ["render.png", "shot.png", "gone.png"] {
            std::fs::write(at(name), "png").unwrap();
        }
        std::fs::create_dir(at("site")).unwrap();
        let page = DeliverableKind::Screenshot {
            page: "demo.example.com".to_string(),
        };

        let first = Made::default();
        begin(&settings, &first, chat, "task-1", None).await;
        first
            .files
            .note_appeared(&[at("render.png").into(), at("gone.png").into()]);
        first
            .files
            .note_capture(&at("shot.png"), Some("res_shot"), &page);
        first.folders.claim(&[at("site")]);
        save(&settings, &first).await;
        std::fs::remove_file(at("gone.png")).unwrap();

        let resumed = Made::default();
        begin(&settings, &resumed, chat, "task-2", Some("task-1")).await;
        let made = &resumed.files;
        assert_eq!(made.get(&at("render.png")), Some(ProducedFile::Appeared));
        assert_eq!(made.capture_kind("res_shot"), Some(page));
        assert_eq!(made.get(&at("gone.png")), None);
        assert_eq!(resumed.folders.list(), vec![at("site")]);

        // Continued again before it made anything itself.
        let again = Made::default();
        begin(&settings, &again, chat, "task-3", Some("task-2")).await;
        assert!(again.files.get(&at("render.png")).is_some());

        for (chat, continues) in [
            (chat, None),
            (chat, Some("task-other")),
            ("app:synthetic-2", Some("task-1")),
        ] {
            let other = Made::default();
            begin(&settings, &other, chat, "task-9", continues).await;
            assert!(other.files.entries().is_empty());
            assert!(other.folders.list().is_empty());
        }
    }
}
