//! Session-scoped browser tab state.
//!
//! Before this module, every browser action grabbed the FIRST page in the
//! shared `Browser` (`pages().into_iter().next()`), so all sessions (different
//! users/chats) implicitly shared one tab — session A's navigation moved the
//! page out from under session B's next action.
//!
//! [`BrowserSessionRegistry`] gives each session (the call's typed
//! `ToolCallContext::session_id`, never an argument) its own
//! set of [`PageHandle`]s (tabs) plus a per-session action lock. The action lock
//! serializes a single session's own actions (so its calls don't race each
//! other) while letting DIFFERENT sessions run concurrently — the registry never
//! holds the global `Mutex<Option<Browser>>` for the duration of an action.
//!
//! ## Tab model
//!
//! A session owns one or more [`TabEntry`] tabs and tracks one ACTIVE tab. The
//! session's "current page" — the page existing single-tab actions operate on —
//! is always the active tab's page. `tab_id` is the chromiumoxide target-id
//! string, used as an OPAQUE, stable identifier: callers never see or rely on
//! positional ordering, only on this id. (Choosing the target id as the public
//! id keeps a single source of truth — it is already unique and stable for the
//! tab's lifetime — and lets the backend resolve it directly without a
//! translation table.)

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{Mutex, OwnedMutexGuard};
use tokio::time::Instant;

use super::backend::{BrowserBackend, PageHandle};

/// One tab owned by a session.
///
/// `tab_id` and `target_id` are the same chromiumoxide target-id string today
/// (the opaque public id IS the target id), kept as separate fields so the
/// public/opaque identity and the backend-facing identity can diverge later
/// without touching call sites. `last_url` caches the URL last observed for the
/// tab (used to render a redacted origin in `list_tabs` without a round-trip).
#[derive(Clone)]
pub struct TabEntry {
    pub tab_id: String,
    pub target_id: String,
    pub page: Arc<dyn PageHandle>,
    pub last_url: Option<String>,
    pub title: Option<String>,
    /// The CDP browser-context id this tab's page was created in, when the
    /// backend is in `browser_context` isolation mode; `None` in `page` mode (the
    /// shared default context, which is never disposed). Stored so eviction/close
    /// can dispose the per-session context via the backend.
    pub context_id: Option<String>,
    /// The page the last click that changed something ran on, while the tab
    /// still shows what that click led to.
    pub acted_on: Option<String>,
}

/// Per-session browser state: the tabs the session owns, which one is active,
/// plus the lock that serializes that session's own actions.
pub struct BrowserSessionState {
    pub tabs: Vec<TabEntry>,
    /// The `target_id` of the active tab. Always references one of `tabs` while
    /// the session has at least one tab.
    pub active_target_id: String,
    pub last_used_at: Instant,
    pub action_lock: Arc<Mutex<()>>,
}

impl BrowserSessionState {
    /// The active tab, if any. A session always has at least one tab while it
    /// exists, but `close_tab` on the last tab can leave it empty.
    fn active_tab(&self) -> Option<&TabEntry> {
        self.tabs
            .iter()
            .find(|t| t.target_id == self.active_target_id)
    }
}

/// A registry of per-session browser tabs, keyed by the call's typed
/// `ToolCallContext::session_id`. The map is guarded by a `tokio::sync::Mutex` that is held only
/// briefly to read or insert a session entry — never across the running action.
#[derive(Default)]
pub struct BrowserSessionRegistry {
    sessions: Mutex<HashMap<String, BrowserSessionState>>,
    /// Per-session sites (origins) the owner granted session-level approval
    /// (AllowSession/AllowAlways) for ordinary mutation on, so later ordinary
    /// actions on that site in that session skip the prompt; another site
    /// asks again. Point-of-action approvals (execute_js, consequential
    /// click/fill) NEVER set this — they are re-prompted every call. Kept in
    /// its own map so it survives even when a session's last tab is closed.
    approvals: Mutex<HashMap<String, std::collections::HashSet<String>>>,
    /// Sites on this computer the owner let each session open, by
    /// `policy::local_site_key`; `None` lasts until the session is evicted.
    local_sites: Mutex<HashMap<String, HashMap<String, Option<Instant>>>>,
    /// Sites (origins, `policy::site_origin`) on which the owner let each
    /// session click buttons without asking, until the session is evicted.
    button_sites: Mutex<HashMap<String, std::collections::HashSet<String>>>,
    /// The chat whose grants a session's approvals are (a sub-agent's
    /// session maps to its parent chat), set on every call from the
    /// dispatcher's typed `grant_session`.
    grant_sessions: aidaemon_tools::owner_answers::GrantSessions,
}

/// A tab as surfaced to the tool/LLM: opaque id, title, raw URL (the tool
/// redacts the URL to an origin before display), and whether it is active.
#[derive(Debug, Clone)]
pub struct TabView {
    pub tab_id: String,
    pub title: Option<String>,
    pub url: Option<String>,
    pub active: bool,
}

/// The browser-side resources of a session that idle-eviction removed, returned
/// so the caller can dispose them via the backend (close the tab targets, then
/// dispose the per-session browser context(s)). Deduplicated: each context id
/// appears once even if the session had several tabs sharing it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EvictedSession {
    /// The session id that was evicted (for logging).
    pub session_id: String,
    /// Backend target ids of every tab the session held — to `close_target`.
    pub tab_target_ids: Vec<String>,
    /// Distinct CDP browser-context ids the session held — to dispose.
    pub context_ids: Vec<String>,
}

/// Default idle threshold after which a session's tabs + browser context are
/// evicted. Used for opportunistic eviction (and any future periodic task). 30
/// minutes balances reclaiming resources on a quiet 24/7 daemon against not
/// tearing a session down mid-workflow.
pub const DEFAULT_SESSION_IDLE_TIMEOUT: Duration = Duration::from_secs(30 * 60);

impl BrowserSessionRegistry {
    pub fn new() -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
            approvals: Mutex::new(HashMap::new()),
            local_sites: Mutex::new(HashMap::new()),
            button_sites: Mutex::new(HashMap::new()),
            grant_sessions: Default::default(),
        }
    }

    /// Whether this session has been granted session-level approval for ordinary
    /// navigation/mutation. Point-of-action actions ignore this and always
    /// prompt.
    /// Record that `session_id`'s approvals are those of `grant_session`.
    pub fn bind_grant_session(&self, session_id: &str, grant_session: &str) {
        self.grant_sessions.bind(session_id, grant_session);
    }

    /// The key approvals for `session_id` are kept under: the chat whose
    /// approvals cover it.
    pub fn grant_key(&self, session_id: &str) -> String {
        self.grant_sessions.key(session_id)
    }

    /// Whether the owner approved ordinary mutation on `site` (an origin)
    /// for this session.
    pub async fn is_session_approved(&self, session_id: &str, site: &str) -> bool {
        let key = self.grant_key(session_id);
        self.approvals
            .lock()
            .await
            .get(&key)
            .is_some_and(|sites| sites.contains(site))
    }

    /// Mark this session approved for ordinary mutation on `site` (an
    /// origin), so later ordinary actions on that site don't re-prompt.
    pub async fn mark_session_approved(&self, session_id: &str, site: &str) {
        self.approvals
            .lock()
            .await
            .entry(self.grant_key(session_id))
            .or_default()
            .insert(site.to_string());
    }

    /// Whether this session holds any ordinary-mutation approval.
    #[cfg(test)]
    pub async fn has_session_approval_for_test(&self, session_id: &str) -> bool {
        let key = self.grant_key(session_id);
        self.approvals
            .lock()
            .await
            .get(&key)
            .is_some_and(|sites| !sites.is_empty())
    }

    /// Whether the owner has let this session open the local site `key`.
    pub async fn is_local_site_approved(&self, session_id: &str, key: &str) -> bool {
        let grant = self.grant_key(session_id);
        self.local_sites
            .lock()
            .await
            .get(&grant)
            .and_then(|sites| sites.get(key))
            .is_some_and(|expires| expires.is_none_or(|at| Instant::now() < at))
    }

    /// Let this session open the local site `key`, until `expires_at` if set.
    pub async fn approve_local_site(
        &self,
        session_id: &str,
        key: String,
        expires_at: Option<Instant>,
    ) {
        let grant = self.grant_key(session_id);
        self.local_sites
            .lock()
            .await
            .entry(grant)
            .or_default()
            .insert(key, expires_at);
    }

    /// Whether the owner let this session click buttons on the site
    /// `origin` without asking.
    pub async fn is_button_site_approved(&self, session_id: &str, origin: &str) -> bool {
        let grant = self.grant_key(session_id);
        self.button_sites
            .lock()
            .await
            .get(&grant)
            .is_some_and(|sites| sites.contains(origin))
    }

    /// Let this session click buttons on the site `origin` without asking.
    pub async fn approve_button_site(&self, session_id: &str, origin: String) {
        let grant = self.grant_key(session_id);
        self.button_sites
            .lock()
            .await
            .entry(grant)
            .or_default()
            .insert(origin);
    }

    /// Every tab of every session: `(session_id, tab, is_active)`, for the
    /// live surfaces list.
    pub async fn all_tabs(&self) -> Vec<(String, TabEntry, bool)> {
        let sessions = self.sessions.lock().await;
        let mut out = Vec::new();
        for (session_id, state) in sessions.iter() {
            for tab in &state.tabs {
                out.push((
                    session_id.clone(),
                    tab.clone(),
                    tab.target_id == state.active_target_id,
                ));
            }
        }
        out
    }

    /// One tab of a session.
    pub async fn tab(&self, session_id: &str, target_id: &str) -> Option<TabEntry> {
        let sessions = self.sessions.lock().await;
        sessions
            .get(session_id)?
            .tabs
            .iter()
            .find(|tab| tab.target_id == target_id)
            .cloned()
    }

    /// The lock that serializes a session's actions.
    pub async fn action_lock(&self, session_id: &str) -> Option<Arc<Mutex<()>>> {
        let sessions = self.sessions.lock().await;
        sessions
            .get(session_id)
            .map(|state| state.action_lock.clone())
    }

    /// Every session's action lock, taken only when no action runs and none
    /// was used since `idle_since`: the browser may then close without
    /// pulling a page out from under an action. Actions that start while the
    /// guards are held wait for them. `None` when the browser is in use.
    pub async fn quiet_since(&self, idle_since: Instant) -> Option<Vec<OwnedMutexGuard<()>>> {
        let sessions = self.sessions.lock().await;
        if sessions
            .values()
            .any(|state| state.last_used_at > idle_since)
        {
            return None;
        }
        sessions
            .values()
            .map(|state| state.action_lock.clone().try_lock_owned().ok())
            .collect()
    }

    /// Count the owner's use of a session as activity, so idle eviction does
    /// not close a tab the owner is working in.
    pub async fn touch(&self, session_id: &str) {
        if let Some(state) = self.sessions.lock().await.get_mut(session_id) {
            state.last_used_at = Instant::now();
        }
    }

    /// Update the cached URL for this session's active tab after an action has
    /// observed the live committed page URL. Approval prompts and `list_tabs`
    /// use this cache so they can show a secret-safe origin without touching the
    /// browser before the user approves the next action.
    pub async fn update_active_tab_url(&self, session_id: &str, url: String) -> bool {
        let mut sessions = self.sessions.lock().await;
        let Some(state) = sessions.get_mut(session_id) else {
            return false;
        };
        let active_target_id = state.active_target_id.clone();
        let Some(tab) = state
            .tabs
            .iter_mut()
            .find(|tab| tab.target_id == active_target_id)
        else {
            return false;
        };
        tab.last_url = Some(url);
        true
    }

    /// Set or clear the page whose outcome the active tab shows
    /// (`TabEntry::acted_on`).
    pub async fn set_acted_on(&self, session_id: &str, url: Option<String>) {
        if let Some(state) = self.sessions.lock().await.get_mut(session_id)
            && let Some(tab) = state
                .tabs
                .iter_mut()
                .find(|tab| tab.target_id == state.active_target_id)
        {
            tab.acted_on = url;
        }
    }

    /// The page whose outcome the active tab shows, if a click led here.
    pub async fn acted_on(&self, session_id: &str) -> Option<String> {
        self.sessions
            .lock()
            .await
            .get(session_id)?
            .active_tab()?
            .acted_on
            .clone()
    }

    /// Resolve the ACTIVE tab's page + the session action lock, creating a fresh
    /// first tab on the backend the first time a session is seen.
    ///
    /// Rejects an empty `session_id` BEFORE touching the backend, so a missing
    /// session id never launches a browser. Returns owned `Arc`s so the caller
    /// runs the action without holding the registry lock (or any global browser
    /// lock) for the action's duration.
    pub async fn get_or_create_page(
        &self,
        session_id: &str,
        backend: &dyn BrowserBackend,
    ) -> Result<(Arc<dyn PageHandle>, Arc<Mutex<()>>), String> {
        if session_id.is_empty() {
            return Err("browser actions require a session id".to_string());
        }

        // Fast path: existing session — refresh recency and hand back its active
        // tab's page.
        {
            let mut sessions = self.sessions.lock().await;
            if let Some(state) = sessions.get_mut(session_id) {
                state.last_used_at = Instant::now();
                if let Some(tab) = state.active_tab() {
                    return Ok((Arc::clone(&tab.page), Arc::clone(&state.action_lock)));
                }
                // Session exists but has no tabs (last tab was closed). Fall
                // through to create a fresh one below.
            }
        }

        // Opportunistic idle eviction: before minting a brand-new session, sweep
        // idle siblings so a daemon with session churn can't grow the registry
        // (and leak CDP browser contexts) without bound. `Instant::now()` is
        // captured HERE and passed into the deterministic `evict_idle`, so the
        // sweep itself stays clock-injectable for tests. Disposal of the evicted
        // resources runs WITHOUT holding the registry lock.
        let evicted = self
            .evict_idle(Instant::now(), DEFAULT_SESSION_IDLE_TIMEOUT)
            .await;
        for ev in &evicted {
            backend
                .dispose_session(&ev.tab_target_ids, &ev.context_ids)
                .await;
        }

        // Slow path: create a new page on the backend WITHOUT holding the
        // registry lock (page creation may launch/await the browser).
        let (page_id, context_id, page) = backend.create_page().await?;

        // Re-lock to insert. A concurrent caller for the same session could have
        // raced us; if so, prefer the already-stored active tab and drop ours.
        let mut sessions = self.sessions.lock().await;
        if let Some(state) = sessions.get_mut(session_id) {
            state.last_used_at = Instant::now();
            if let Some(tab) = state.active_tab() {
                return Ok((Arc::clone(&tab.page), Arc::clone(&state.action_lock)));
            }
            // Session existed but had no active tab: adopt the one we just made.
            let tab = TabEntry {
                tab_id: page_id.clone(),
                target_id: page_id.clone(),
                page: Arc::clone(&page),
                last_url: None,
                title: None,
                context_id,
                acted_on: None,
            };
            state.active_target_id = page_id;
            state.tabs.push(tab);
            return Ok((page, Arc::clone(&state.action_lock)));
        }

        let action_lock = Arc::new(Mutex::new(()));
        let tab = TabEntry {
            tab_id: page_id.clone(),
            target_id: page_id.clone(),
            page: Arc::clone(&page),
            last_url: None,
            title: None,
            context_id,
            acted_on: None,
        };
        let state = BrowserSessionState {
            tabs: vec![tab],
            active_target_id: page_id,
            last_used_at: Instant::now(),
            action_lock: Arc::clone(&action_lock),
        };
        sessions.insert(session_id.to_string(), state);

        Ok((page, action_lock))
    }

    /// Add a tab to a session (e.g. a popup discovered after a click, or an
    /// explicit `new_tab`). When `make_active` is true the new tab becomes the
    /// session's active tab. Returns the opaque `tab_id`.
    ///
    /// If the session is unknown, this is a no-op returning `None` — callers
    /// only register tabs for sessions that already exist (a page must have been
    /// created for the click/new_tab to run).
    #[allow(clippy::too_many_arguments)]
    pub async fn add_tab(
        &self,
        session_id: &str,
        target_id: &str,
        page: Arc<dyn PageHandle>,
        url: Option<String>,
        title: Option<String>,
        context_id: Option<String>,
        make_active: bool,
    ) -> Option<String> {
        let mut sessions = self.sessions.lock().await;
        let state = sessions.get_mut(session_id)?;
        // Idempotent: don't double-register a target.
        if let Some(existing) = state.tabs.iter().find(|t| t.target_id == target_id) {
            let id = existing.tab_id.clone();
            if make_active {
                state.active_target_id = target_id.to_string();
            }
            return Some(id);
        }
        let tab = TabEntry {
            tab_id: target_id.to_string(),
            target_id: target_id.to_string(),
            page,
            last_url: url,
            title,
            context_id,
            acted_on: None,
        };
        let id = tab.tab_id.clone();
        state.tabs.push(tab);
        if make_active {
            state.active_target_id = target_id.to_string();
        }
        Some(id)
    }

    /// Switch the session's active tab to `tab_id`. Validates that the tab
    /// belongs to THIS session (cross-session safety): a `tab_id` minted for a
    /// different session is rejected, never silently honored. Returns the new
    /// active tab as a [`TabView`].
    pub async fn switch_tab(&self, session_id: &str, tab_id: &str) -> Result<TabView, String> {
        let mut sessions = self.sessions.lock().await;
        let state = sessions
            .get_mut(session_id)
            .ok_or_else(|| "no browser tabs for this session".to_string())?;
        let owned = state.tabs.iter().any(|t| t.tab_id == tab_id);
        if !owned {
            return Err(format!(
                "Unknown tab '{}'. It does not belong to this session. Use list_tabs to see open tabs.",
                tab_id
            ));
        }
        state.active_target_id = tab_id.to_string();
        let tab = state
            .tabs
            .iter()
            .find(|t| t.tab_id == tab_id)
            .expect("ownership just validated");
        Ok(TabView {
            tab_id: tab.tab_id.clone(),
            title: tab.title.clone(),
            url: tab.last_url.clone(),
            active: true,
        })
    }

    /// Close `tab_id` for `session_id`. Validates session ownership first
    /// (cross-session safety). Returns the `target_id` to close at the backend
    /// plus the new active `tab_id` (if any remains). If the closed tab was
    /// active, the most-recently-added remaining tab becomes active.
    pub async fn close_tab(
        &self,
        session_id: &str,
        tab_id: &str,
    ) -> Result<(String, Option<String>), String> {
        let mut sessions = self.sessions.lock().await;
        let state = sessions
            .get_mut(session_id)
            .ok_or_else(|| "no browser tabs for this session".to_string())?;
        let pos = state.tabs.iter().position(|t| t.tab_id == tab_id);
        let Some(pos) = pos else {
            return Err(format!(
                "Unknown tab '{}'. It does not belong to this session. Use list_tabs to see open tabs.",
                tab_id
            ));
        };
        let removed = state.tabs.remove(pos);
        let was_active = state.active_target_id == removed.target_id;
        let new_active = if was_active {
            // Pick the last remaining tab as the new active one.
            if let Some(last) = state.tabs.last() {
                state.active_target_id = last.target_id.clone();
                Some(last.tab_id.clone())
            } else {
                state.active_target_id.clear();
                None
            }
        } else {
            state
                .tabs
                .iter()
                .find(|t| t.target_id == state.active_target_id)
                .map(|t| t.tab_id.clone())
        };
        Ok((removed.target_id, new_active))
    }

    /// The `target_id` of this session's ACTIVE tab, if the session exists and
    /// currently has an active tab. Used by popup detection to attribute a
    /// net-new target only when its CDP `openerId` matches the clicking
    /// session's active page (cross-session safety).
    pub async fn active_target_id(&self, session_id: &str) -> Option<String> {
        let sessions = self.sessions.lock().await;
        let state = sessions.get(session_id)?;
        let active = &state.active_target_id;
        if active.is_empty() {
            return None;
        }
        // Only report it when it actually references one of the session's tabs.
        state
            .tabs
            .iter()
            .find(|t| &t.target_id == active)
            .map(|t| t.target_id.clone())
    }

    /// Drop ALL cached tabs for EVERY session. Called after a browser-level
    /// reconnect: a dead browser kills every session's pages at once (they are
    /// handles into a CDP connection that no longer exists), so per-session
    /// invalidation would be wrong — a sibling session reusing its stale handle
    /// would hit the dead connection. Clearing all sessions forces
    /// `get_or_create_page` to mint fresh pages against the new connection on the
    /// next action. Per-session approval flags are preserved (they are not tied
    /// to the connection), so a recovered session does not re-prompt.
    ///
    /// The session entries themselves are kept (so `last_used_at`/`action_lock`
    /// survive) but emptied of tabs; the next `get_or_create_page` adopts a fresh
    /// first tab into the existing entry.
    pub async fn invalidate_all_pages(&self) {
        let mut sessions = self.sessions.lock().await;
        for state in sessions.values_mut() {
            state.tabs.clear();
            state.active_target_id.clear();
        }
    }

    /// Remove every session whose `last_used_at` is older than `max_idle`
    /// relative to `now`, returning each removed session's backend resources so
    /// the caller can dispose them (close tab targets, then dispose the
    /// per-session browser context(s)).
    ///
    /// `now` is INJECTED (never read from the clock inside) so eviction is fully
    /// deterministic and testable with a synthetic clock.
    ///
    /// An evicted session's per-session APPROVAL flag is also dropped: an idle
    /// session that later returns is a fresh start and re-approves on its next
    /// consequential action — the safe default (we never silently carry a stale
    /// approval across a teardown the user never saw). The session entry itself
    /// is removed entirely (unlike `invalidate_all_pages`, which keeps the entry
    /// after a reconnect), since idle eviction reclaims the session wholesale.
    ///
    /// INVARIANT: a session with a HELD action lock is never evicted. A session
    /// whose action runs longer than `max_idle` (unreachable today — the 30-min
    /// threshold dwarfs any single action — but enforced structurally) is in
    /// active use: its page handle is live under that action, so disposing its
    /// tab targets / browser context would be a use-after-dispose. Before
    /// evicting an idle session we `try_lock()` its per-session `action_lock`; if
    /// that would block (lock held), the session is mid-action and we SKIP it,
    /// leaving it for the next sweep. The `try_lock` is non-blocking, so holding
    /// the registry `sessions` mutex across it cannot deadlock (we never `.await`
    /// on the per-session lock here); the temporary guard is dropped immediately.
    pub async fn evict_idle(&self, now: Instant, max_idle: Duration) -> Vec<EvictedSession> {
        let mut sessions = self.sessions.lock().await;
        let idle_ids: Vec<String> = sessions
            .iter()
            .filter(|(_, state)| now.duration_since(state.last_used_at) >= max_idle)
            // Skip any idle session whose action lock is currently held: it is
            // mid-action and must NOT be torn down under the running action.
            // `try_lock` is non-blocking (no `.await`), so this is safe to do
            // while holding the `sessions` mutex — no deadlock with the
            // per-session lock. The temporary guard drops at the end of the
            // closure.
            .filter(|(_, state)| state.action_lock.try_lock().is_ok())
            .map(|(id, _)| id.clone())
            .collect();

        let mut evicted = Vec::with_capacity(idle_ids.len());
        for id in idle_ids {
            let Some(state) = sessions.remove(&id) else {
                continue;
            };
            let tab_target_ids: Vec<String> =
                state.tabs.iter().map(|t| t.target_id.clone()).collect();
            // Distinct context ids (several tabs can share one context).
            let mut context_ids: Vec<String> = Vec::new();
            for ctx in state.tabs.iter().filter_map(|t| t.context_id.clone()) {
                if !context_ids.contains(&ctx) {
                    context_ids.push(ctx);
                }
            }
            evicted.push(EvictedSession {
                session_id: id,
                tab_target_ids,
                context_ids,
            });
        }
        drop(sessions);

        // Drop approval state for every evicted session (safe-default re-approve).
        if !evicted.is_empty() {
            let mut approvals = self.approvals.lock().await;
            for ev in &evicted {
                approvals.remove(&ev.session_id);
            }
            drop(approvals);
            let mut local_sites = self.local_sites.lock().await;
            for ev in &evicted {
                local_sites.remove(&ev.session_id);
            }
            drop(local_sites);
            let mut button_sites = self.button_sites.lock().await;
            for ev in &evicted {
                button_sites.remove(&ev.session_id);
            }
        }

        evicted
    }

    /// Test-only: directly seed a session with a controlled `last_used_at` and a
    /// fixed set of `(target_id, context_id)` tabs (all sharing `page` as their
    /// handle), optionally pre-approved. Lets eviction tests drive a synthetic
    /// clock without touching the backend or `Instant::now()`.
    #[cfg(test)]
    pub async fn seed_session_for_test(
        &self,
        session_id: &str,
        last_used_at: Instant,
        tabs: Vec<(String, Option<String>)>,
        page: Arc<dyn PageHandle>,
        approved: bool,
    ) {
        let tab_entries: Vec<TabEntry> = tabs
            .into_iter()
            .map(|(target_id, context_id)| TabEntry {
                tab_id: target_id.clone(),
                target_id,
                page: Arc::clone(&page),
                last_url: None,
                title: None,
                context_id,
                acted_on: None,
            })
            .collect();
        let active_target_id = tab_entries
            .first()
            .map(|t| t.target_id.clone())
            .unwrap_or_default();
        let state = BrowserSessionState {
            tabs: tab_entries,
            active_target_id,
            last_used_at,
            action_lock: Arc::new(Mutex::new(())),
        };
        self.sessions
            .lock()
            .await
            .insert(session_id.to_string(), state);
        if approved {
            self.approvals
                .lock()
                .await
                .entry(session_id.to_string())
                .or_default()
                .insert(Self::TEST_APPROVED_SITE.to_string());
        }
    }

    /// Test-only: the site a seeded approval covers.
    #[cfg(test)]
    pub const TEST_APPROVED_SITE: &'static str = "https://mock.example";

    /// Test-only: whether a session entry currently exists in the registry.
    #[cfg(test)]
    pub async fn has_session_for_test(&self, session_id: &str) -> bool {
        self.sessions.lock().await.contains_key(session_id)
    }

    /// Test-only: clone the per-session `action_lock` `Arc`, so a test can
    /// acquire an OWNED guard on it and model a session that is mid-action while
    /// `evict_idle` runs. Returns `None` if the session does not exist.
    #[cfg(test)]
    pub async fn action_lock_for_test(&self, session_id: &str) -> Option<Arc<Mutex<()>>> {
        self.sessions
            .lock()
            .await
            .get(session_id)
            .map(|state| Arc::clone(&state.action_lock))
    }

    /// Snapshot of this session's tabs for `list_tabs`. Empty if the session is
    /// unknown or has no tabs.
    pub async fn list_tabs(&self, session_id: &str) -> Vec<TabView> {
        let sessions = self.sessions.lock().await;
        let Some(state) = sessions.get(session_id) else {
            return Vec::new();
        };
        state
            .tabs
            .iter()
            .map(|t| TabView {
                tab_id: t.tab_id.clone(),
                title: t.title.clone(),
                url: t.last_url.clone(),
                active: t.target_id == state.active_target_id,
            })
            .collect()
    }
}

#[cfg(test)]
mod grant_session_tests {
    use super::*;

    /// A sub-agent's browser session shares its parent chat's session and
    /// local-site approvals, both ways; an unrelated session does not.
    #[tokio::test]
    async fn a_sub_agent_inherits_its_chats_browser_approvals() {
        let registry = BrowserSessionRegistry::new();
        registry
            .mark_session_approved("telegram:synthetic-user-1", "https://app.test")
            .await;
        registry.bind_grant_session("specialist:child", "telegram:synthetic-user-1");
        assert!(
            registry
                .is_session_approved("specialist:child", "https://app.test")
                .await
        );
        assert!(
            !registry
                .is_session_approved("specialist:child", "https://other.test")
                .await,
            "an approval on one site never covers another"
        );
        assert!(
            !registry
                .is_session_approved("specialist:other", "https://app.test")
                .await
        );

        registry
            .approve_local_site("specialist:child", "https://app.test".to_string(), None)
            .await;
        assert!(
            registry
                .is_local_site_approved("telegram:synthetic-user-1", "https://app.test")
                .await
        );
        assert!(
            !registry
                .is_local_site_approved("specialist:other", "https://app.test")
                .await
        );
    }
}
