//! Normalized connector-origin tagging and TTL retention for derived memory.
//!
//! External connectors (e.g., Google Workspace, Slack, Notion) can derive facts,
//! episodes, user-profile entries, people facts, and history messages from
//! remote user data. Tagging those derived records with a normalized `origin`
//! (such as `"google:personal"` or `"google:work"`) and an optional expiration
//! timestamp enables:
//!
//! - **TTL enforcement** (e.g. a 30-day cap on derived Google Technical
//!   Information via [`GOOGLE_DERIVED_TTL_DAYS`] and
//!   [`OriginStore::sweep_expired_origins`]).
//! - **Account-scoped purge** on connector disconnect via
//!   [`OriginStore::purge_origin`], deleting every derived row for that origin
//!   (and any nested `origin:*` sub-origins) without touching unrelated accounts
//!   or local memory.

use std::fmt;
use std::str::FromStr;

use async_trait::async_trait;
use chrono::{DateTime, Duration, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};

/// Maximum retention window (in days) for derived Google Technical Information
/// (episodes, facts, embeddings, user profiles, and people facts).
pub const GOOGLE_DERIVED_TTL_DAYS: i64 = 30;

/// Replacement content written when a conversation history message tagged with
/// a disconnected external connector is redacted in place.
pub const REDACTED_EXTERNAL_CONNECTOR_PLACEHOLDER: &str =
    "[Redacted: external connector disconnected]";

/// Kind of stored record referenced by an [`OriginTag`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OriginRecordKind {
    Fact,
    Episode,
    Profile,
    PeopleFact,
    HistoryMessage,
}

impl OriginRecordKind {
    /// Canonical storage label for this record kind.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fact => "fact",
            Self::Episode => "episode",
            Self::Profile => "profile",
            Self::PeopleFact => "people_fact",
            Self::HistoryMessage => "history_message",
        }
    }

    /// Parse a canonical storage label into an [`OriginRecordKind`].
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fact" => Some(Self::Fact),
            "episode" => Some(Self::Episode),
            "profile" => Some(Self::Profile),
            "people_fact" => Some(Self::PeopleFact),
            "history_message" => Some(Self::HistoryMessage),
            _ => None,
        }
    }
}

impl fmt::Display for OriginRecordKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OriginRecordKind {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::from_str(s).ok_or_else(|| format!("unknown origin record kind: {s}"))
    }
}

/// Normalized origin provenance and optional TTL for a derived memory record.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OriginTag {
    pub record_kind: OriginRecordKind,
    pub record_id: String,
    pub origin: String,
    pub created_at: String,
    pub expires_at: Option<String>,
}

impl OriginTag {
    /// Construct a new [`OriginTag`].
    pub fn new(
        record_kind: OriginRecordKind,
        record_id: impl Into<String>,
        origin: impl Into<String>,
        created_at: impl Into<String>,
        expires_at: Option<String>,
    ) -> Self {
        Self {
            record_kind,
            record_id: record_id.into(),
            origin: origin.into(),
            created_at: created_at.into(),
            expires_at,
        }
    }
}

/// Summary of records and tags removed by an origin purge or expiration sweep.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OriginPurgeReport {
    pub origin: String,
    pub facts_deleted: u64,
    pub episodes_deleted: u64,
    pub people_facts_deleted: u64,
    pub history_redacted: u64,
    pub tags_deleted: u64,
}

impl OriginPurgeReport {
    /// Construct an empty report for `origin`.
    pub fn new(origin: impl Into<String>) -> Self {
        Self {
            origin: origin.into(),
            ..Self::default()
        }
    }
}

/// Persistence contract for connector-origin tagging, account-scoped purges,
/// and TTL-based expiration sweeps.
#[async_trait]
pub trait OriginStore: Send + Sync {
    /// Record or update an origin tag for a derived memory record.
    async fn tag_origin(&self, tag: OriginTag) -> std::result::Result<(), String>;

    /// Delete every derived record (facts, episodes, people facts, profiles,
    /// and tags) matching `origin` or any nested `origin:*` sub-origin.
    async fn purge_origin(&self, origin: &str) -> std::result::Result<OriginPurgeReport, String>;

    /// Delete every derived record whose `expires_at` is at or before
    /// `now_rfc3339`.
    async fn sweep_expired_origins(
        &self,
        now_rfc3339: &str,
    ) -> std::result::Result<OriginPurgeReport, String>;

    /// List every distinct origin currently tagged in the store, sorted
    /// lexicographically.
    async fn list_origins(&self) -> std::result::Result<Vec<String>, String>;
}

/// Build an [`OriginTag`] for a record derived from a Google account profile
/// with the default [`GOOGLE_DERIVED_TTL_DAYS`]-day expiration cap.
///
/// If `account_profile` already starts with `"google:"`, it is kept as-is;
/// otherwise it is normalized to `"google:<account_profile>"` (or `"google"`
/// when empty).
pub fn origin_tag_for_google_derived(
    kind: OriginRecordKind,
    record_id: impl Into<String>,
    account_profile: &str,
    now: DateTime<Utc>,
) -> OriginTag {
    let profile = account_profile.trim();
    let origin = if profile.is_empty() {
        "google".to_string()
    } else if profile.starts_with("google:") {
        profile.to_string()
    } else {
        format!("google:{profile}")
    };
    let created_at = now.to_rfc3339_opts(SecondsFormat::Secs, true);
    let expires_at =
        (now + Duration::days(GOOGLE_DERIVED_TTL_DAYS)).to_rfc3339_opts(SecondsFormat::Secs, true);
    OriginTag::new(kind, record_id, origin, created_at, Some(expires_at))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn record_kind_round_trips() {
        for kind in [
            OriginRecordKind::Fact,
            OriginRecordKind::Episode,
            OriginRecordKind::Profile,
            OriginRecordKind::PeopleFact,
            OriginRecordKind::HistoryMessage,
        ] {
            let label = kind.as_str();
            assert_eq!(OriginRecordKind::from_str(label), Some(kind));
            assert_eq!(label.parse::<OriginRecordKind>().unwrap(), kind);
            assert_eq!(kind.to_string(), label);
        }
        assert_eq!(OriginRecordKind::from_str("unknown"), None);
    }

    #[test]
    fn google_derived_tag_sets_30_day_ttl_and_normalizes_profile() {
        let now = Utc.with_ymd_and_hms(2026, 5, 1, 12, 0, 0).unwrap();
        let tag = origin_tag_for_google_derived(OriginRecordKind::Fact, "fact-1", "personal", now);
        assert_eq!(tag.record_kind, OriginRecordKind::Fact);
        assert_eq!(tag.record_id, "fact-1");
        assert_eq!(tag.origin, "google:personal");
        assert_eq!(tag.created_at, "2026-05-01T12:00:00Z");
        assert_eq!(tag.expires_at.as_deref(), Some("2026-05-31T12:00:00Z"));

        let prefixed =
            origin_tag_for_google_derived(OriginRecordKind::Episode, "ep-1", "google:work", now);
        assert_eq!(prefixed.origin, "google:work");

        let bare = origin_tag_for_google_derived(OriginRecordKind::Profile, "1", "  ", now);
        assert_eq!(bare.origin, "google");
    }
}
