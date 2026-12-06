//! Declarative catalog of verified remote MCP servers.
//!
//! The catalog is data only: it says which servers exist, which of their tools
//! are read-only, which downloads should be spilled to disk, and which servers
//! handle human-in-the-loop approval themselves. It never opens a connection.
//! A client can list the catalog, offer it in setup, and then build an
//! [`crate::http::HttpMcpConfig`] (when the `http` feature is on) for the entry
//! the owner picks.

pub mod google_workspace;

pub use google_workspace::{
    GOOGLE_WORKSPACE_PRESET, google_workspace_personal_mode_desktop_url,
    google_workspace_personal_mode_web_url, google_workspace_preset,
};

/// One remote MCP server inside a preset.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RemoteMcpServerEntry {
    /// Stable short id (`gmail`, `drive`, ...).
    pub id: &'static str,
    /// Human-readable name.
    pub display_name: &'static str,
    /// Default (multi-user/gateway) MCP endpoint.
    pub url: &'static str,
    /// Personal Mode endpoint, when the server offers a separate one.
    pub self_mode_url: Option<&'static str>,
    /// Tools that never mutate the owner's data.
    pub read_only_tools: &'static [&'static str],
    /// Tools whose result may carry a large inline Base64 payload that should
    /// be spilled to disk before it reaches a model.
    pub binary_spill_tools: &'static [&'static str],
    /// True when the server drives human-in-the-loop approval itself (the
    /// client only relays the form).
    pub delegates_hitl_elicitation: bool,
    /// OAuth scopes needed to use the tools in this entry.
    pub required_scopes: &'static [&'static str],
}

impl RemoteMcpServerEntry {
    /// True when `tool` is in the curated read-only list.
    pub fn is_read_only_tool(&self, tool: &str) -> bool {
        self.read_only_tools.contains(&tool)
    }

    /// True when a tool's result should be spilled to disk.
    pub fn spills_binary(&self, tool: &str) -> bool {
        self.binary_spill_tools.contains(&tool)
    }
}

/// A vendor preset: a bundle of related remote MCP servers plus the links to
/// enable them.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RemoteMcpPreset {
    /// Stable preset id (`google-workspace`).
    pub id: &'static str,
    /// Human-readable name.
    pub display_name: &'static str,
    /// One-line description for setup UI.
    pub description: &'static str,
    /// The servers in the preset.
    pub servers: &'static [RemoteMcpServerEntry],
    /// Personal Mode setup link for a desktop OAuth client.
    pub personal_mode_desktop_url: &'static str,
    /// Personal Mode setup link for a web OAuth client.
    pub personal_mode_web_url: &'static str,
}

impl RemoteMcpPreset {
    /// Find a server entry by id.
    pub fn server(&self, id: &str) -> Option<&'static RemoteMcpServerEntry> {
        self.servers.iter().find(|entry| entry.id == id)
    }
}

/// Every preset this build knows.
pub fn all_presets() -> &'static [RemoteMcpPreset] {
    static ALL: &[RemoteMcpPreset] = &[GOOGLE_WORKSPACE_PRESET];
    ALL
}

/// Find a preset by its id.
pub fn find_preset(id: &str) -> Option<&'static RemoteMcpPreset> {
    all_presets().iter().find(|preset| preset.id == id)
}

/// True when `url` points at a host known to handle form elicitation itself.
///
/// Only the verified Google Workspace MCP hosts are recognized for now.
pub fn is_verified_elicitation_host(url: &str) -> bool {
    const HOSTS: &[&str] = &[
        "gmailmcp.googleapis.com",
        "drivemcp.googleapis.com",
        "docsmcp.googleapis.com",
        "sheetsmcp.googleapis.com",
        "slidesmcp.googleapis.com",
        "calendarmcp.googleapis.com",
        "chatmcp.googleapis.com",
        "tasksmcp.googleapis.com",
        "people.googleapis.com",
    ];
    host_of(url).is_some_and(|host| HOSTS.contains(&host.as_str()))
}

fn host_of(url: &str) -> Option<String> {
    let rest = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let authority = rest.split(['/', '?', '#']).next()?;
    let host = authority.rsplit('@').next()?;
    let host = host.split(':').next()?;
    if host.is_empty() {
        None
    } else {
        Some(host.to_ascii_lowercase())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_extraction_handles_ports_and_userinfo() {
        assert_eq!(
            host_of("https://user@GmailMCP.googleapis.com:443/mcp/v1").as_deref(),
            Some("gmailmcp.googleapis.com")
        );
        assert_eq!(
            host_of("gmailmcp.googleapis.com/mcp").as_deref(),
            Some("gmailmcp.googleapis.com")
        );
    }

    #[test]
    fn only_verified_hosts_are_elicitation_hosts() {
        assert!(is_verified_elicitation_host(
            "https://gmailmcp.googleapis.com/mcp/v1"
        ));
        assert!(!is_verified_elicitation_host(
            "https://example.invalid/mcp/v1"
        ));
    }
}
