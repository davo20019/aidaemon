#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::types::{AppSnapshot, IndexedElement};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SnapshotKey {
    pub task_id: String,
    pub session_id: String,
    pub bundle_id: String,
}

#[derive(Debug, Clone)]
struct CachedSnapshot {
    snapshot: AppSnapshot,
    state_hash: u64,
}

#[derive(Debug, Default)]
pub struct SnapshotCache {
    generation_counter: Arc<AtomicU64>,
    current: HashMap<SnapshotKey, CachedSnapshot>,
}

impl SnapshotCache {
    /// A cache whose generations are numbered by `counter`, shared with
    /// others so that no number names two states.
    pub(super) fn counting_with(counter: Arc<AtomicU64>) -> Self {
        Self {
            generation_counter: counter,
            ..Default::default()
        }
    }

    /// Whether `generation` is a state held here, of `bundle_id` if given.
    pub(super) fn saw(&self, bundle_id: Option<&str>, generation: u64) -> bool {
        self.current.iter().any(|(key, seen)| {
            seen.snapshot.generation == generation
                && bundle_id.is_none_or(|bundle_id| key.bundle_id == bundle_id)
        })
    }

    pub fn next_generation(&mut self) -> u64 {
        self.generation_counter.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn store(&mut self, key: SnapshotKey, mut snapshot: AppSnapshot) -> AppSnapshot {
        let generation = self.next_generation();
        snapshot.generation = generation;
        let state_hash = hash_snapshot(&snapshot);
        // Element resolution never reads pixels. Keep one copy only, owned by
        // the observation until it has been delivered.
        let png = std::mem::take(&mut snapshot.png);
        let cached = CachedSnapshot {
            snapshot: snapshot.clone(),
            state_hash,
        };
        snapshot.png = png;
        self.current.insert(key, cached);
        snapshot
    }

    pub fn current_generation(&self, key: &SnapshotKey) -> Option<u64> {
        self.current.get(key).map(|c| c.snapshot.generation)
    }

    pub fn validate_generation(
        &self,
        key: &SnapshotKey,
        generation: u64,
    ) -> Result<&AppSnapshot, String> {
        let Some(cached) = self.current.get(key) else {
            return Err(
                "No snapshot for this app in the current task — call get_app_state first".into(),
            );
        };
        // Only reject generations that are *behind* the current snapshot — those
        // are genuinely stale (the UI may have changed since, so an element index
        // could now point at a different control). A generation that matches or
        // is *ahead* of current is bound to the freshest snapshot: a weaker model
        // that loses track of the monotonic counter and guesses a future number
        // would otherwise loop forever (reject → re-inspect → guess ahead again).
        // The current snapshot is the newest available, so validating against it
        // preserves the staleness guarantee (the index is checked against the
        // live tree) without the off-by-one livelock.
        if generation < cached.snapshot.generation {
            return Err(format!(
                "Stale snapshot_generation {generation} (current is {}). Call get_app_state again.",
                cached.snapshot.generation
            ));
        }
        Ok(&cached.snapshot)
    }

    /// Resolve an interactive element by descriptor against the current
    /// snapshot, returning its index. The title must equal the element's
    /// title exactly as it is seen: ignoring case, spacing and invisible marks;
    /// the role must name the element's AX role (`button` or `AXButton` for
    /// `AXButton`). Nothing is matched by substring or synonym: a request for
    /// "share" never lands on "Repost". `occurrence` (1-based) picks among
    /// repeated exact matches; several matches without it, or none, is an
    /// error that lists the candidates so the model chooses by
    /// `element_index`.
    pub fn resolve_descriptor(
        &self,
        key: &SnapshotKey,
        generation: u64,
        role: Option<&str>,
        title: Option<&str>,
        occurrence: Option<usize>,
    ) -> Result<u32, String> {
        let snapshot = self.validate_generation(key, generation)?;
        let wanted_title = title.map(normalize_title);
        let role_matches =
            |element: &IndexedElement| role.is_none_or(|r| role_equals(&element.role, r));
        let matches: Vec<&IndexedElement> = snapshot
            .elements
            .iter()
            .filter(|e| e.interactive && role_matches(e))
            .filter(|e| {
                wanted_title
                    .as_deref()
                    .is_none_or(|t| normalize_title(&e.title) == t)
            })
            .collect();
        let describe = || {
            format!(
                "{}{}",
                role.map(|r| format!("role='{r}' ")).unwrap_or_default(),
                title.map(|t| format!("title='{t}' ")).unwrap_or_default(),
            )
        };
        match (matches.len(), occurrence) {
            (0, _) => {
                // Shown to the model to choose from, never matched on.
                let near: Vec<String> = wanted_title
                    .as_deref()
                    .map(|t| {
                        snapshot
                            .elements
                            .iter()
                            .filter(|e| e.interactive && normalize_title(&e.title).contains(t))
                            .take(8)
                            .map(|e| format!("[{}] {} '{}'", e.index, e.role, e.title))
                            .collect()
                    })
                    .unwrap_or_default();
                let near = if near.is_empty() {
                    String::new()
                } else {
                    format!(" Elements whose title contains it: {}.", near.join(", "))
                };
                Err(format!(
                    "No interactive element matching {}exactly in snapshot generation {}.{near} \
                     Call get_app_state and target an element_index from the listed elements, \
                     or pass the exact title shown there.",
                    describe(),
                    snapshot.generation,
                ))
            }
            (1, None) => Ok(matches[0].index),
            (count, None) => Err(format!(
                "{count} interactive elements match {}in snapshot generation {}: {}. Pass \
                 occurrence (1-based) or an element_index to choose one.",
                describe(),
                snapshot.generation,
                matches
                    .iter()
                    .map(|e| format!("[{}]", e.index))
                    .collect::<Vec<_>>()
                    .join(", "),
            )),
            (count, Some(occurrence)) => matches
                .get(occurrence.max(1) - 1)
                .map(|e| e.index)
                .ok_or_else(|| {
                    format!(
                        "occurrence {occurrence} is out of range: {count} interactive element(s) \
                         match {}in snapshot generation {}.",
                        describe(),
                        snapshot.generation,
                    )
                }),
        }
    }

    /// Whether a control of the latest state has a name that contains `title`
    /// or lies in it: the window is there, and names the control another way.
    /// Nothing is ever clicked by this.
    pub(super) fn names_nearly(&self, key: &SnapshotKey, title: &str) -> bool {
        let wanted = normalize_title(title);
        !wanted.is_empty()
            && self.current.get(key).is_some_and(|seen| {
                seen.snapshot.elements.iter().any(|e| {
                    let name = normalize_title(&e.title);
                    e.interactive
                        && !name.is_empty()
                        && (name.contains(&wanted) || wanted.contains(&name))
                })
            })
    }

    pub fn element_by_index(
        &self,
        key: &SnapshotKey,
        generation: u64,
        index: u32,
    ) -> Result<&IndexedElement, String> {
        let snapshot = self.validate_generation(key, generation)?;
        snapshot
            .elements
            .iter()
            .find(|e| e.interactive && e.index == index)
            .ok_or_else(|| {
                format!(
                    "element_index {index} not found in snapshot generation {}",
                    snapshot.generation
                )
            })
    }

    /// The state of `bundle_id` with exactly this number, whoever read it.
    pub(super) fn with_generation(&self, bundle_id: &str, generation: u64) -> Option<&AppSnapshot> {
        self.current
            .iter()
            .find(|(key, seen)| {
                key.bundle_id == bundle_id && seen.snapshot.generation == generation
            })
            .map(|(_, seen)| &seen.snapshot)
    }

    pub(super) fn invalidate(&mut self, key: &SnapshotKey) -> Option<AppSnapshot> {
        self.current.remove(key).map(|entry| entry.snapshot)
    }

    pub fn clear_task(&mut self, task_id: &str) {
        self.current.retain(|k, _| k.task_id != task_id);
    }

    pub fn state_hash(&self, key: &SnapshotKey) -> Option<u64> {
        self.current.get(key).map(|c| c.state_hash)
    }
}

/// A title compared for equality: case-folded, whitespace collapsed.
fn normalize_title(title: &str) -> String {
    super::types::display_text(title).to_lowercase()
}

/// Whether `query` names AX role `role` (`button` or `AXButton` for
/// `AXButton`), compared case-insensitively. Roles are a machine format.
fn role_equals(role: &str, query: &str) -> bool {
    let bare = |value: &str| {
        let lower = value.trim().to_ascii_lowercase();
        lower
            .strip_prefix("ax")
            .map(str::to_string)
            .unwrap_or(lower)
    };
    bare(role) == bare(query)
}

fn hash_snapshot(snapshot: &AppSnapshot) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    snapshot.bundle_id.hash(&mut hasher);
    snapshot.pid.hash(&mut hasher);
    snapshot.window_id.hash(&mut hasher);
    snapshot.window_title.hash(&mut hasher);
    snapshot.elements.len().hash(&mut hasher);
    for el in &snapshot.elements {
        el.index.hash(&mut hasher);
        el.role.hash(&mut hasher);
        el.title.hash(&mut hasher);
        el.value.hash(&mut hasher);
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::computer_use::types::IndexedElement;

    fn key() -> SnapshotKey {
        SnapshotKey {
            task_id: "t1".into(),
            session_id: "s1".into(),
            bundle_id: "com.apple.calculator".into(),
        }
    }

    fn sample_snapshot() -> AppSnapshot {
        AppSnapshot {
            generation: 0,
            bundle_id: "com.apple.calculator".into(),
            app_name: "Calculator".into(),
            pid: 10,
            window_id: 1,
            window_title: "Calculator".into(),
            document: None,
            page: None,
            elements: vec![IndexedElement {
                index: 1,
                role: "AXButton".into(),
                title: "7".into(),
                enabled: true,
                bounds: None,
                subrole: None,
                interactive: true,
                ..Default::default()
            }],
            truncated: false,
            png: vec![1, 2, 3],
        }
    }

    /// A web page wraps part of a label in direction marks (live 2026-12-22).
    #[test]
    fn a_title_matches_as_it_is_seen() {
        let shown = "Send \u{202a}(\u{2318}Enter)\u{202c}";
        assert_eq!(
            normalize_title(shown),
            normalize_title("send (\u{2318}Enter)")
        );
        assert_ne!(normalize_title(shown), normalize_title("Send"));
    }

    #[test]
    fn stale_generation_is_rejected() {
        let mut cache = SnapshotCache::default();
        let snap = cache.store(key(), sample_snapshot());
        assert!(cache.validate_generation(&key(), snap.generation).is_ok());
        assert!(
            cache
                .validate_generation(&key(), snap.generation - 1)
                .is_err()
        );
    }

    #[test]
    fn generations_monotonically_increase() {
        let mut cache = SnapshotCache::default();
        let a = cache.store(key(), sample_snapshot());
        let b = cache.store(key(), sample_snapshot());
        assert!(b.generation > a.generation);
    }

    fn elem(index: u32, role: &str, title: &str) -> IndexedElement {
        IndexedElement {
            index,
            role: role.into(),
            title: title.into(),
            enabled: true,
            bounds: None,
            subrole: None,
            interactive: true,
            ..Default::default()
        }
    }

    #[test]
    fn resolve_descriptor_by_exact_title_role_and_occurrence() {
        let mut cache = SnapshotCache::default();
        let mut snap = sample_snapshot();
        snap.elements = vec![
            elem(1, "AXButton", "Like"),
            elem(2, "AXTextField", "Address and search bar"),
            elem(3, "AXButton", "Like"),
        ];
        let g = cache.store(key(), snap).generation;

        // Exact title, case-insensitive and whitespace-normalized.
        assert_eq!(
            cache
                .resolve_descriptor(&key(), g, None, Some("  address AND search bar "), None)
                .unwrap(),
            2
        );
        // Role names the AX role, with or without the prefix.
        assert_eq!(
            cache
                .resolve_descriptor(&key(), g, Some("textfield"), None, None)
                .unwrap(),
            2
        );
        assert_eq!(
            cache
                .resolve_descriptor(&key(), g, Some("AXTextField"), None, None)
                .unwrap(),
            2
        );
        // Occurrence selects the 2nd "Like"; 0 is treated as 1.
        assert_eq!(
            cache
                .resolve_descriptor(&key(), g, None, Some("like"), Some(2))
                .unwrap(),
            3
        );
        assert_eq!(
            cache
                .resolve_descriptor(&key(), g, None, Some("like"), Some(0))
                .unwrap(),
            1
        );
        // Several matches without an occurrence: the model chooses.
        let err = cache
            .resolve_descriptor(&key(), g, None, Some("like"), None)
            .unwrap_err();
        assert!(err.contains("[1], [3]"), "{err}");
        // It only says that waiting for the exact name is of no use.
        assert!(cache.names_nearly(&key(), "Address"));
        assert!(cache.names_nearly(&key(), "Like this"));
        assert!(!cache.names_nearly(&key(), "Send"));
        // A substring is not a match, but is listed to choose from.
        let err = cache
            .resolve_descriptor(&key(), g, None, Some("address"), None)
            .unwrap_err();
        assert!(err.contains("No interactive element matching"), "{err}");
        assert!(err.contains("[2]"), "{err}");
    }

    /// A requested verb never resolves to a different one.
    #[test]
    fn descriptor_never_maps_to_a_different_verb() {
        let mut cache = SnapshotCache::default();
        let mut snap = sample_snapshot();
        snap.elements = vec![
            elem(1, "AXButton", "Repost"),
            elem(2, "AXButton", "Reaction button state: no reaction"),
            elem(3, "AXButton", "Reply"),
        ];
        let g = cache.store(key(), snap).generation;
        for query in ["share", "like", "comment"] {
            let err = cache
                .resolve_descriptor(&key(), g, None, Some(query), None)
                .unwrap_err();
            assert!(err.contains("No interactive element matching"), "{err}");
        }
        assert_eq!(
            cache
                .resolve_descriptor(&key(), g, None, Some("Repost"), None)
                .unwrap(),
            1
        );
    }
}
