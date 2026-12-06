use super::{OAuthProvider, OAuthType};

/// Get a built-in OAuth provider definition by name.
pub fn get_builtin_provider(name: &str) -> Option<OAuthProvider> {
    match name {
        "twitter" | "x" => Some(OAuthProvider {
            name: "twitter".to_string(),
            display_name: "Twitter/X".to_string(),
            auth_type: OAuthType::OAuth2Pkce,
            authorize_url: "https://twitter.com/i/oauth2/authorize".to_string(),
            token_url: "https://api.twitter.com/2/oauth2/token".to_string(),
            scopes: vec![
                "tweet.read".to_string(),
                "tweet.write".to_string(),
                "users.read".to_string(),
                "offline.access".to_string(),
            ],
            allowed_domains: vec!["api.twitter.com".to_string(), "api.x.com".to_string()],
        }),
        "github" => Some(OAuthProvider {
            name: "github".to_string(),
            display_name: "GitHub".to_string(),
            auth_type: OAuthType::OAuth2Pkce,
            authorize_url: "https://github.com/login/oauth/authorize".to_string(),
            token_url: "https://github.com/login/oauth/access_token".to_string(),
            scopes: vec!["read:user".to_string(), "repo".to_string()],
            allowed_domains: vec!["api.github.com".to_string()],
        }),
        "google" => Some(OAuthProvider {
            name: "google".to_string(),
            display_name: "Google (Gmail, Calendar, Tasks)".to_string(),
            auth_type: OAuthType::OAuth2Pkce,
            authorize_url: "https://accounts.google.com/o/oauth2/v2/auth".to_string(),
            token_url: "https://oauth2.googleapis.com/token".to_string(),
            scopes: vec![
                "https://www.googleapis.com/auth/gmail.modify".to_string(),
                "https://www.googleapis.com/auth/calendar".to_string(),
                "https://www.googleapis.com/auth/tasks".to_string(),
            ],
            allowed_domains: vec!["googleapis.com".to_string()],
        }),
        _ => None,
    }
}

/// List all built-in provider names.
pub fn builtin_provider_names() -> Vec<&'static str> {
    vec!["twitter", "github", "google"]
}

/// The prefix of every Google OAuth scope.
pub const GOOGLE_SCOPE_PREFIX: &str = "https://www.googleapis.com/auth/";

/// A named set of Google Workspace OAuth scopes an account profile can ask
/// for, so a connection grants only what its work needs.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GoogleScopeBundle {
    /// The name a caller selects it by (`readonly`, `gmail_write`).
    pub name: &'static str,
    /// What the bundle lets the agent do.
    pub description: &'static str,
    /// Scope names after [`GOOGLE_SCOPE_PREFIX`] (`gmail.readonly`).
    pub scopes: &'static [&'static str],
}

impl GoogleScopeBundle {
    /// The bundle's full scope URLs.
    pub fn scope_urls(&self) -> Vec<String> {
        self.scopes
            .iter()
            .map(|scope| format!("{GOOGLE_SCOPE_PREFIX}{scope}"))
            .collect()
    }
}

/// The bundle a Google account profile gets when none is chosen: read-only
/// access, the least privilege.
pub const GOOGLE_DEFAULT_SCOPE_BUNDLE: &str = "readonly";

const GOOGLE_WORKSPACE_SCOPE_BUNDLES: &[GoogleScopeBundle] = &[
    GoogleScopeBundle {
        name: "readonly",
        description: "Read Gmail, Drive, Calendar, Tasks and Contacts",
        scopes: &[
            "gmail.readonly",
            "drive.readonly",
            "calendar.readonly",
            "tasks.readonly",
            "contacts.readonly",
        ],
    },
    GoogleScopeBundle {
        name: "gmail_write",
        description: "Label, archive, draft and send Gmail messages",
        scopes: &["gmail.modify", "gmail.compose", "gmail.send"],
    },
    GoogleScopeBundle {
        name: "drive_write",
        description: "Create, edit and delete Drive files",
        scopes: &["drive"],
    },
    GoogleScopeBundle {
        name: "calendar_write",
        description: "Create, edit and delete Calendar events",
        scopes: &["calendar"],
    },
    GoogleScopeBundle {
        name: "tasks_write",
        description: "Create, edit and complete Google Tasks",
        scopes: &["tasks"],
    },
    GoogleScopeBundle {
        name: "docs_sheets_slides",
        description: "Read and edit Docs, Sheets and Slides",
        scopes: &["documents", "spreadsheets", "presentations"],
    },
    GoogleScopeBundle {
        name: "chat",
        description: "Read Chat spaces; read and send Chat messages",
        scopes: &["chat.messages", "chat.spaces.readonly"],
    },
];

/// Every Google Workspace scope bundle, [`GOOGLE_DEFAULT_SCOPE_BUNDLE`]
/// first.
pub fn google_workspace_scope_bundles() -> &'static [GoogleScopeBundle] {
    GOOGLE_WORKSPACE_SCOPE_BUNDLES
}

/// The Google scope bundle named `name`, if there is one.
pub fn google_scope_bundle(name: &str) -> Option<&'static GoogleScopeBundle> {
    GOOGLE_WORKSPACE_SCOPE_BUNDLES
        .iter()
        .find(|bundle| bundle.name == name.trim())
}

/// The full scope URLs for `entries`, in order and without repeats: a
/// bundle name expands to its scopes, a full scope URL is kept, and a bare
/// Google scope name (`gmail.readonly`) gets [`GOOGLE_SCOPE_PREFIX`].
pub fn expand_google_scopes(entries: &[String]) -> Vec<String> {
    let mut scopes: Vec<String> = Vec::new();
    let mut push = |scope: String| {
        if !scopes.contains(&scope) {
            scopes.push(scope);
        }
    };
    for entry in entries.iter().map(|entry| entry.trim()) {
        if entry.is_empty() {
            continue;
        }
        if let Some(bundle) = google_scope_bundle(entry) {
            bundle.scope_urls().into_iter().for_each(&mut push);
        } else if entry.contains("://")
            || entry == "openid"
            || entry == "email"
            || entry == "profile"
        {
            push(entry.to_string());
        } else {
            push(format!("{GOOGLE_SCOPE_PREFIX}{entry}"));
        }
    }
    scopes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builtin_twitter_provider() {
        let p = get_builtin_provider("twitter").unwrap();
        assert_eq!(p.name, "twitter");
        assert_eq!(p.auth_type, OAuthType::OAuth2Pkce);
        assert!(!p.authorize_url.is_empty());
        assert!(!p.token_url.is_empty());
        assert!(!p.scopes.is_empty());
        assert!(!p.allowed_domains.is_empty());
    }

    #[test]
    fn test_builtin_x_alias() {
        let p = get_builtin_provider("x").unwrap();
        assert_eq!(p.name, "twitter");
    }

    #[test]
    fn test_builtin_github_provider() {
        let p = get_builtin_provider("github").unwrap();
        assert_eq!(p.name, "github");
        assert!(p.allowed_domains.contains(&"api.github.com".to_string()));
    }

    #[test]
    fn test_unknown_provider_returns_none() {
        assert!(get_builtin_provider("unknown_service").is_none());
    }

    #[test]
    fn test_builtin_google_provider() {
        let p = get_builtin_provider("google").unwrap();
        assert_eq!(p.name, "google");
        assert_eq!(p.auth_type, OAuthType::OAuth2Pkce);
        assert!(p.scopes.iter().any(|s| s.contains("gmail")));
        assert!(p.scopes.iter().any(|s| s.contains("calendar")));
        assert!(p.scopes.iter().any(|s| s.contains("tasks")));
        assert!(p.allowed_domains.contains(&"googleapis.com".to_string()));
    }

    #[test]
    fn google_provider_domains_cover_workspace_and_mcp_hosts() {
        let p = get_builtin_provider("google").unwrap();
        for host in [
            "gmail.googleapis.com",
            "people.googleapis.com",
            "gmailmcp.googleapis.com",
            "drive.mcp.googleapis.com",
            "googleapis.com",
        ] {
            assert!(
                p.allowed_domains.iter().any(|allowed| {
                    crate::http_request::HttpRequestTool::domain_matches(host, allowed)
                }),
                "{host} must be reachable with the Google bearer"
            );
        }
        for host in ["evilgoogleapis.com", "googleapis.com.example.test"] {
            assert!(
                !p.allowed_domains.iter().any(|allowed| {
                    crate::http_request::HttpRequestTool::domain_matches(host, allowed)
                }),
                "{host} must not receive the Google bearer"
            );
        }
    }

    #[test]
    fn google_scope_bundles_default_to_read_only() {
        let bundles = google_workspace_scope_bundles();
        assert_eq!(bundles[0].name, GOOGLE_DEFAULT_SCOPE_BUNDLE);
        let readonly = google_scope_bundle("readonly").unwrap();
        assert!(
            readonly
                .scopes
                .iter()
                .all(|scope| scope.ends_with(".readonly"))
        );
        for name in [
            "readonly",
            "gmail_write",
            "drive_write",
            "calendar_write",
            "tasks_write",
            "docs_sheets_slides",
            "chat",
        ] {
            assert!(google_scope_bundle(name).is_some(), "{name}");
        }
        assert!(google_scope_bundle("everything").is_none());
    }

    #[test]
    fn expand_google_scopes_resolves_bundles_names_and_urls_without_repeats() {
        let scopes = expand_google_scopes(&[
            "readonly".to_string(),
            "gmail.readonly".to_string(),
            "https://www.googleapis.com/auth/calendar".to_string(),
            "calendar_write".to_string(),
            "openid".to_string(),
        ]);
        assert_eq!(
            scopes,
            vec![
                "https://www.googleapis.com/auth/gmail.readonly",
                "https://www.googleapis.com/auth/drive.readonly",
                "https://www.googleapis.com/auth/calendar.readonly",
                "https://www.googleapis.com/auth/tasks.readonly",
                "https://www.googleapis.com/auth/contacts.readonly",
                "https://www.googleapis.com/auth/calendar",
                "openid",
            ]
        );
    }

    #[test]
    fn test_builtin_provider_names() {
        let names = builtin_provider_names();
        assert!(names.contains(&"twitter"));
        assert!(names.contains(&"github"));
        assert!(names.contains(&"google"));
    }
}
