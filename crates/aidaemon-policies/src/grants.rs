//! Standing approvals the owner gave during a session.
//!
//! Two kinds sit side by side. [`SessionGrants`] keys an approval on the
//! exact request (its subject and effects): approving one call covers that
//! identical call again. [`ScopedGrants`] keys it on a typed
//! [`GrantScope`] a tool offered with its card ([`GrantOffer`]): approving
//! "this MCP server's `create_issue` for the session" covers the next call
//! of that tool whatever its arguments, and nothing else.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Instant;

use aidaemon_core::{EffectKey, OwnerApprovalRequest};
use async_trait::async_trait;

use crate::approval::ApprovalGrants;

/// Approvals the owner granted for the rest of a session, kept in memory.
///
/// A grant is keyed by each of the request's effects together with its
/// `subject` (the exact action string), so approving `POST
/// https://h.example.invalid/x` once does not approve another URL or
/// another host. A request without declared effects is keyed by its
/// subject alone. Persisted grants are the application's business: it
/// implements [`ApprovalGrants`] over its own store.
#[derive(Debug, Default)]
pub struct SessionGrants {
    granted: Mutex<HashSet<(Option<EffectKey>, String)>>,
    /// Calls ([`one_call`]) the owner allowed once on another card, each
    /// good for the later approval check of that same call.
    once: Mutex<HashSet<String>>,
}

impl SessionGrants {
    pub fn new() -> Self {
        Self::default()
    }

    /// The owner allowed `call` ([`one_call`]) once on another card (the
    /// safety check's): an approval rule asking about that same call takes
    /// it as answered, once.
    pub fn allow_call_once(&self, call: &str) {
        if call.trim().is_empty() {
            return;
        }
        self.once
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(call.to_string());
    }

    /// Remember that the owner approved `request`.
    pub fn grant(&self, request: &OwnerApprovalRequest) {
        let mut granted = self.granted.lock().unwrap_or_else(|e| e.into_inner());
        granted.extend(keys(request));
    }
}

/// One call of one run, with the arguments it was judged with: the key of an
/// allowance that no other call, however alike, may use.
pub fn one_call(run: aidaemon_core::RunId, call: &aidaemon_core::ToolCall) -> String {
    serde_json::json!([run, call.id, call.name, call.arguments]).to_string()
}

/// The grant keys a request needs: one per effect, or the subject alone.
fn keys(request: &OwnerApprovalRequest) -> Vec<(Option<EffectKey>, String)> {
    if request.effects.is_empty() {
        return vec![(None, request.subject.clone())];
    }
    request
        .effects
        .iter()
        .map(|effect| (Some(effect.clone()), request.subject.clone()))
        .collect()
}

#[async_trait]
impl ApprovalGrants for SessionGrants {
    async fn covers(&self, request: &OwnerApprovalRequest) -> bool {
        let granted = self.granted.lock().unwrap_or_else(|e| e.into_inner());
        keys(request).iter().all(|key| granted.contains(key))
    }

    async fn take_call_allowed_once(&self, call: &str) -> bool {
        self.once
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(call)
    }
}

/// How long an owner's answer to a card may last.
///
/// Ordered: `Once < Session < Persistent`, so an answer is capped at what a
/// tool offered with `min`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GrantLifetime {
    /// This one call only.
    Once,
    /// The rest of the grant session (the chat, shared by its sub-agents).
    Session,
    /// Beyond the session: kept in the application's own store. A tool
    /// offers it only when something persists it; [`ScopedGrants`] itself
    /// is in memory and keeps such an answer for the session.
    Persistent,
}

/// What one owner approval covers, as the tool that asked declares it:
/// typed, so a later call is matched by what it targets, never by its
/// arguments' text.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GrantScope {
    /// The exact call the card showed (the kernel's [`SessionGrants`] key
    /// it by subject and effects); [`ScopedGrants`] keeps nothing for it.
    ExactCall,
    /// Every call of one tool on one server (an MCP server's tool), with
    /// any arguments.
    ToolOnServer { server: String, tool: String },
    /// Acting on one site (`origin`) at one tier of action (the tool's own
    /// name for it, such as `act` or `submit`).
    SiteActs { origin: String, tier: String },
    /// Operating one application (by its stable identifier, such as a
    /// bundle id).
    AppTarget { app: String },
    /// Anything else a tool can name: a class of action and its target,
    /// both in the tool's own vocabulary.
    Custom { class: String, target: String },
}

impl GrantScope {
    /// Whether an approval of this scope can cover a later, different call.
    pub fn is_reusable(&self) -> bool {
        !matches!(self, GrantScope::ExactCall)
    }
}

/// What a tool lets the owner grant on a card: the scope an approval
/// covers and the longest it may last. The card offers no button beyond
/// `max`, and an answer beyond it is capped to it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GrantOffer {
    pub scope: GrantScope,
    pub max: GrantLifetime,
}

impl GrantOffer {
    pub fn new(scope: GrantScope, max: GrantLifetime) -> Self {
        Self { scope, max }
    }

    /// This one call, once: the card offers Allow once only.
    pub fn exact_call_once() -> Self {
        Self::new(GrantScope::ExactCall, GrantLifetime::Once)
    }

    /// `scope` for at most this call.
    pub fn once(scope: GrantScope) -> Self {
        Self::new(scope, GrantLifetime::Once)
    }

    /// `scope` for at most the rest of the session.
    pub fn session(scope: GrantScope) -> Self {
        Self::new(scope, GrantLifetime::Session)
    }

    /// The lifetime an answer of `asked` gets under this offer.
    pub fn cap(&self, asked: GrantLifetime) -> GrantLifetime {
        asked.min(self.max)
    }
}

/// Approvals of typed scopes ([`GrantScope`]) the owner gave for a grant
/// session, kept in memory.
///
/// A chat's handle is shared with every sub-agent working for it (they
/// share its grant session: [`ScopedGrants::for_session`]), so "allow for
/// session" in a chat covers the same scope in its children. An
/// [`GrantScope::ExactCall`] scope or a [`GrantLifetime::Once`] answer
/// records nothing here.
#[derive(Debug, Default)]
pub struct ScopedGrants {
    granted: Mutex<HashMap<GrantScope, GrantLifetime>>,
}

/// How many grant sessions the process keeps handles for (the least
/// recently used go first).
const MAX_SCOPED_SESSIONS: usize = 1024;

/// One grant session's handle and when it was last used.
type SessionHandle = (Arc<ScopedGrants>, Instant);

/// The process's handles by grant session.
static SCOPED: LazyLock<Mutex<HashMap<String, SessionHandle>>> = LazyLock::new(Mutex::default);

impl ScopedGrants {
    pub fn new() -> Self {
        Self::default()
    }

    /// The grants of `grant_session` (the chat whose approvals cover the
    /// work), shared process-wide by everything working for it. A blank
    /// session gets a fresh handle no other call shares.
    pub fn for_session(grant_session: &str) -> Arc<ScopedGrants> {
        let key = grant_session.trim();
        if key.is_empty() {
            return Arc::new(Self::new());
        }
        let mut sessions = SCOPED.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if let Some((grants, used)) = sessions.get_mut(key) {
            *used = now;
            return grants.clone();
        }
        if sessions.len() >= MAX_SCOPED_SESSIONS
            && let Some(oldest) = sessions
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(key, _)| key.clone())
        {
            sessions.remove(&oldest);
        }
        let grants = Arc::new(Self::new());
        sessions.insert(key.to_string(), (grants.clone(), now));
        grants
    }

    /// Record the owner's answer `asked` to a card that offered `offer`,
    /// capped at the offer's `max`. Returns the lifetime kept, or `None`
    /// when nothing lasting was granted (a one-time answer, or an exact-call
    /// scope, which the kernel's [`SessionGrants`] keep).
    pub fn grant(&self, offer: &GrantOffer, asked: GrantLifetime) -> Option<GrantLifetime> {
        let lifetime = offer.cap(asked);
        if lifetime == GrantLifetime::Once || !offer.scope.is_reusable() {
            return None;
        }
        let mut granted = self.granted.lock().unwrap_or_else(|e| e.into_inner());
        let kept = granted.entry(offer.scope.clone()).or_insert(lifetime);
        *kept = (*kept).max(lifetime);
        Some(*kept)
    }

    /// Whether the owner granted `scope` (for the session or longer).
    pub fn covers(&self, scope: &GrantScope) -> bool {
        scope.is_reusable()
            && self
                .granted
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(scope)
    }

    /// Forget the grant of `scope`, if any.
    pub fn revoke(&self, scope: &GrantScope) {
        self.granted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(scope);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approval::ApprovalGrants;
    use aidaemon_core::{ApprovalRisk, EffectClass, EffectKey, OwnerApprovalRequest};

    fn req(subject: &str, effects: Vec<EffectKey>) -> OwnerApprovalRequest {
        OwnerApprovalRequest {
            card: None,
            effects,
            summary: format!("Run {subject} for Jordan Lee"),
            subject: subject.to_string(),
            risk: ApprovalRisk::High,
            warnings: Vec::new(),
        }
    }

    fn host(name: &str) -> EffectKey {
        EffectKey::egress("https", name, None)
    }

    #[tokio::test]
    async fn a_grant_covers_its_subject_and_effects() {
        let grants = SessionGrants::new();
        let post = req(
            "POST https://h.example.invalid/x",
            vec![host("h.example.invalid")],
        );
        assert!(!grants.covers(&post).await);
        grants.grant(&post);
        assert!(grants.covers(&post).await);

        // Another subject, or an effect not granted, is not covered.
        let other_subject = req(
            "POST https://h.example.invalid/y",
            vec![host("h.example.invalid")],
        );
        assert!(!grants.covers(&other_subject).await);
        let wider = req(
            "POST https://h.example.invalid/x",
            vec![host("h.example.invalid"), host("other.example.invalid")],
        );
        assert!(!grants.covers(&wider).await);
    }

    #[tokio::test]
    async fn a_request_without_effects_is_keyed_by_subject() {
        let grants = SessionGrants::new();
        let opaque = req("python3 /tmp/aidaemon-test/run.py", Vec::new());
        assert!(!grants.covers(&opaque).await);
        grants.grant(&opaque);
        assert!(grants.covers(&opaque).await);
        // A grant with effects does not cover the same subject without them.
        let keyed = req(
            "git push",
            vec![EffectKey::named(EffectClass::Process, "git")],
        );
        grants.grant(&keyed);
        assert!(!grants.covers(&req("git push", Vec::new())).await);
    }

    fn mcp(tool: &str) -> GrantScope {
        GrantScope::ToolOnServer {
            server: "tracker".to_string(),
            tool: tool.to_string(),
        }
    }

    #[test]
    fn a_session_grant_covers_its_scope_and_nothing_else() {
        let grants = ScopedGrants::new();
        let offer = GrantOffer::session(mcp("create_issue"));
        assert!(!grants.covers(&offer.scope));
        assert_eq!(
            grants.grant(&offer, GrantLifetime::Session),
            Some(GrantLifetime::Session)
        );
        assert!(grants.covers(&mcp("create_issue")));
        assert!(!grants.covers(&mcp("delete_issue")));
        assert!(!grants.covers(&GrantScope::ToolOnServer {
            server: "other".to_string(),
            tool: "create_issue".to_string(),
        }));
        grants.revoke(&offer.scope);
        assert!(!grants.covers(&offer.scope));
    }

    #[test]
    fn an_answer_is_capped_at_the_offer() {
        let grants = ScopedGrants::new();
        // Always on a session offer keeps the session only.
        let session = GrantOffer::session(GrantScope::AppTarget {
            app: "com.example.notes".to_string(),
        });
        assert_eq!(
            grants.grant(&session, GrantLifetime::Persistent),
            Some(GrantLifetime::Session)
        );
        // Any lasting answer on a once offer keeps nothing.
        let once = GrantOffer::once(mcp("send"));
        assert_eq!(grants.grant(&once, GrantLifetime::Persistent), None);
        assert!(!grants.covers(&once.scope));
        // An exact call is the kernel's session grants' to keep.
        let exact = GrantOffer::new(GrantScope::ExactCall, GrantLifetime::Persistent);
        assert_eq!(grants.grant(&exact, GrantLifetime::Session), None);
        assert!(!grants.covers(&GrantScope::ExactCall));
        // Allow once records nothing either.
        assert_eq!(grants.grant(&session, GrantLifetime::Once), None);
    }

    #[test]
    fn a_chat_and_its_sub_agents_share_one_handle() {
        let chat = ScopedGrants::for_session("app:synthetic-chat-scoped-1");
        let child = ScopedGrants::for_session(" app:synthetic-chat-scoped-1 ");
        chat.grant(&GrantOffer::session(mcp("list")), GrantLifetime::Session);
        assert!(child.covers(&mcp("list")));
        let other = ScopedGrants::for_session("app:synthetic-chat-scoped-2");
        assert!(!other.covers(&mcp("list")));
        // A blank session shares nothing.
        let blank = ScopedGrants::for_session("");
        blank.grant(&GrantOffer::session(mcp("x")), GrantLifetime::Session);
        assert!(!ScopedGrants::for_session("").covers(&mcp("x")));
    }
}
