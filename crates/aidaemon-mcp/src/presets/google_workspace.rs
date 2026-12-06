//! Google Workspace remote MCP preset.
//!
//! Google publishes nine generally available remote MCP servers. Each has a
//! default multi-user endpoint and (except People) a Personal Mode endpoint for
//! a single owner's own OAuth client. The read-only tool lists below are
//! curated from Google's `mcp-server-tools` documentation so a client can show
//! a safe subset without asking the server first.

use super::RemoteMcpPreset;
use super::RemoteMcpServerEntry;

/// Personal Mode setup link for a desktop OAuth client.
pub const GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL: &str = "https://console.cloud.google.com/auth/overview/personal?apis=ws,wsmcp,tasksmcp&clientType=desktop&isAgent=true";
/// Personal Mode setup link for a web OAuth client.
pub const GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL: &str = "https://console.cloud.google.com/auth/overview/personal?apis=ws,wsmcp,tasksmcp&clientType=web&isAgent=true";

const GMAIL_READ_ONLY: &[&str] = &[
    "get_draft",
    "get_message",
    "get_thread",
    "list_drafts",
    "list_filters",
    "list_labels",
    "search_threads",
];
const DRIVE_READ_ONLY: &[&str] = &[
    "download_file_content",
    "get_file_metadata",
    "get_file_permissions",
    "get_shared_drive_metadata",
    "list_file_revisions",
    "list_recent_files",
    "list_shared_drives",
    "read_file_content",
    "search_files",
];
const DOCS_READ_ONLY: &[&str] = &["read_doc"];
const SHEETS_READ_ONLY: &[&str] = &["get_spreadsheet", "get_values"];
const SLIDES_READ_ONLY: &[&str] = &[
    "read_presentation",
    "read_slide_page",
    "read_slide_page_thumbnail",
];
const CALENDAR_READ_ONLY: &[&str] = &[
    "list_calendars",
    "list_events",
    "search_events",
    "get_event",
    "find_free_time",
];
const CHAT_READ_ONLY: &[&str] = &["list_spaces", "list_messages", "search_messages"];
const TASKS_READ_ONLY: &[&str] = &["list_task_lists", "list_tasks", "get_task"];
const PEOPLE_READ_ONLY: &[&str] = &["get_profile", "search_contacts", "search_directory"];

const DRIVE_BINARY_SPILL: &[&str] = &["download_file_content"];
const NO_TOOLS: &[&str] = &[];

const GMAIL_SCOPES: &[&str] = &["https://www.googleapis.com/auth/gmail.readonly"];
const DRIVE_SCOPES: &[&str] = &["https://www.googleapis.com/auth/drive.readonly"];
const DOCS_SCOPES: &[&str] = &["https://www.googleapis.com/auth/documents.readonly"];
const SHEETS_SCOPES: &[&str] = &["https://www.googleapis.com/auth/spreadsheets.readonly"];
const SLIDES_SCOPES: &[&str] = &["https://www.googleapis.com/auth/presentations.readonly"];
const CALENDAR_SCOPES: &[&str] = &["https://www.googleapis.com/auth/calendar.readonly"];
const CHAT_SCOPES: &[&str] = &[
    "https://www.googleapis.com/auth/chat.messages.readonly",
    "https://www.googleapis.com/auth/chat.spaces.readonly",
];
const TASKS_SCOPES: &[&str] = &["https://www.googleapis.com/auth/tasks.readonly"];
const PEOPLE_SCOPES: &[&str] = &[
    "https://www.googleapis.com/auth/contacts.readonly",
    "https://www.googleapis.com/auth/directory.readonly",
];

/// The nine GA Google Workspace remote MCP servers.
pub const GOOGLE_WORKSPACE_SERVERS: &[RemoteMcpServerEntry] = &[
    RemoteMcpServerEntry {
        id: "gmail",
        display_name: "Gmail",
        url: "https://gmailmcp.googleapis.com/mcp/v1",
        self_mode_url: Some("https://gmailmcp.googleapis.com/mcp/v1self"),
        read_only_tools: GMAIL_READ_ONLY,
        binary_spill_tools: NO_TOOLS,
        delegates_hitl_elicitation: true,
        required_scopes: GMAIL_SCOPES,
    },
    RemoteMcpServerEntry {
        id: "drive",
        display_name: "Google Drive",
        url: "https://drivemcp.googleapis.com/mcp/v1",
        self_mode_url: Some("https://drivemcp.googleapis.com/mcp/v1self"),
        read_only_tools: DRIVE_READ_ONLY,
        binary_spill_tools: DRIVE_BINARY_SPILL,
        delegates_hitl_elicitation: true,
        required_scopes: DRIVE_SCOPES,
    },
    RemoteMcpServerEntry {
        id: "docs",
        display_name: "Google Docs",
        url: "https://docsmcp.googleapis.com/mcp/v1",
        self_mode_url: Some("https://docsmcp.googleapis.com/mcp/v1self"),
        read_only_tools: DOCS_READ_ONLY,
        binary_spill_tools: NO_TOOLS,
        delegates_hitl_elicitation: true,
        required_scopes: DOCS_SCOPES,
    },
    RemoteMcpServerEntry {
        id: "sheets",
        display_name: "Google Sheets",
        url: "https://sheetsmcp.googleapis.com/mcp/v1",
        self_mode_url: Some("https://sheetsmcp.googleapis.com/mcp/v1self"),
        read_only_tools: SHEETS_READ_ONLY,
        binary_spill_tools: NO_TOOLS,
        delegates_hitl_elicitation: true,
        required_scopes: SHEETS_SCOPES,
    },
    RemoteMcpServerEntry {
        id: "slides",
        display_name: "Google Slides",
        url: "https://slidesmcp.googleapis.com/mcp/v1",
        self_mode_url: Some("https://slidesmcp.googleapis.com/mcp/v1self"),
        read_only_tools: SLIDES_READ_ONLY,
        binary_spill_tools: NO_TOOLS,
        delegates_hitl_elicitation: true,
        required_scopes: SLIDES_SCOPES,
    },
    RemoteMcpServerEntry {
        id: "calendar",
        display_name: "Google Calendar",
        url: "https://calendarmcp.googleapis.com/mcp/v1",
        self_mode_url: Some("https://calendarmcp.googleapis.com/mcp/v1self"),
        read_only_tools: CALENDAR_READ_ONLY,
        binary_spill_tools: NO_TOOLS,
        delegates_hitl_elicitation: true,
        required_scopes: CALENDAR_SCOPES,
    },
    RemoteMcpServerEntry {
        id: "chat",
        display_name: "Google Chat",
        url: "https://chatmcp.googleapis.com/mcp/v1",
        self_mode_url: Some("https://chatmcp.googleapis.com/mcp/v1self"),
        read_only_tools: CHAT_READ_ONLY,
        binary_spill_tools: NO_TOOLS,
        delegates_hitl_elicitation: true,
        required_scopes: CHAT_SCOPES,
    },
    RemoteMcpServerEntry {
        id: "tasks",
        display_name: "Google Tasks",
        url: "https://tasksmcp.googleapis.com/mcp/v1",
        self_mode_url: Some("https://tasksmcp.googleapis.com/mcp/v1self"),
        read_only_tools: TASKS_READ_ONLY,
        binary_spill_tools: NO_TOOLS,
        delegates_hitl_elicitation: true,
        required_scopes: TASKS_SCOPES,
    },
    RemoteMcpServerEntry {
        id: "people",
        display_name: "Google People",
        url: "https://people.googleapis.com/mcp/v1",
        self_mode_url: None,
        read_only_tools: PEOPLE_READ_ONLY,
        binary_spill_tools: NO_TOOLS,
        delegates_hitl_elicitation: true,
        required_scopes: PEOPLE_SCOPES,
    },
];

/// The Google Workspace preset.
pub const GOOGLE_WORKSPACE_PRESET: RemoteMcpPreset = RemoteMcpPreset {
    id: "google-workspace",
    display_name: "Google Workspace",
    description: "Gmail, Drive, Docs, Sheets, Slides, Calendar, Chat, Tasks and People over Google's remote MCP servers",
    servers: GOOGLE_WORKSPACE_SERVERS,
    personal_mode_desktop_url: GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL,
    personal_mode_web_url: GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL,
};

/// The Google Workspace preset.
pub fn google_workspace_preset() -> &'static RemoteMcpPreset {
    &GOOGLE_WORKSPACE_PRESET
}

/// Personal Mode setup link for a desktop OAuth client.
pub fn google_workspace_personal_mode_desktop_url() -> &'static str {
    GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL
}

/// Personal Mode setup link for a web OAuth client.
pub fn google_workspace_personal_mode_web_url() -> &'static str {
    GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets::{all_presets, find_preset, is_verified_elicitation_host};

    #[test]
    fn preset_has_all_nine_servers() {
        let preset = google_workspace_preset();
        assert_eq!(preset.id, "google-workspace");
        assert_eq!(preset.servers.len(), 9);
        let ids: Vec<&str> = preset.servers.iter().map(|entry| entry.id).collect();
        assert_eq!(
            ids,
            vec![
                "gmail", "drive", "docs", "sheets", "slides", "calendar", "chat", "tasks",
                "people",
            ]
        );
    }

    #[test]
    fn server_endpoints_are_exact() {
        let expected = [
            ("gmail", "https://gmailmcp.googleapis.com/mcp/v1"),
            ("drive", "https://drivemcp.googleapis.com/mcp/v1"),
            ("docs", "https://docsmcp.googleapis.com/mcp/v1"),
            ("sheets", "https://sheetsmcp.googleapis.com/mcp/v1"),
            ("slides", "https://slidesmcp.googleapis.com/mcp/v1"),
            ("calendar", "https://calendarmcp.googleapis.com/mcp/v1"),
            ("chat", "https://chatmcp.googleapis.com/mcp/v1"),
            ("tasks", "https://tasksmcp.googleapis.com/mcp/v1"),
            ("people", "https://people.googleapis.com/mcp/v1"),
        ];
        for (id, url) in expected {
            let entry = google_workspace_preset().server(id).expect("server");
            assert_eq!(entry.url, url, "{id}");
            assert!(is_verified_elicitation_host(entry.url), "{id}");
        }
        assert_eq!(
            google_workspace_preset()
                .server("people")
                .unwrap()
                .self_mode_url,
            None
        );
        for entry in google_workspace_preset()
            .servers
            .iter()
            .filter(|entry| entry.id != "people")
        {
            let self_url = entry.self_mode_url.expect("self mode");
            assert!(self_url.ends_with("/mcp/v1self"), "{}", entry.id);
            assert!(
                self_url.starts_with(entry.url.trim_end_matches("v1")),
                "{}",
                entry.id
            );
        }
    }

    #[test]
    fn read_only_tools_match_the_curated_lists() {
        let preset = google_workspace_preset();
        assert_eq!(
            preset.server("gmail").unwrap().read_only_tools,
            GMAIL_READ_ONLY
        );
        assert_eq!(
            preset.server("drive").unwrap().read_only_tools,
            DRIVE_READ_ONLY
        );
        assert_eq!(
            preset.server("docs").unwrap().read_only_tools,
            DOCS_READ_ONLY
        );
        assert_eq!(
            preset.server("sheets").unwrap().read_only_tools,
            SHEETS_READ_ONLY
        );
        assert_eq!(
            preset.server("slides").unwrap().read_only_tools,
            SLIDES_READ_ONLY
        );
        assert_eq!(
            preset.server("calendar").unwrap().read_only_tools,
            CALENDAR_READ_ONLY
        );
        assert_eq!(
            preset.server("chat").unwrap().read_only_tools,
            CHAT_READ_ONLY
        );
        assert_eq!(
            preset.server("tasks").unwrap().read_only_tools,
            TASKS_READ_ONLY
        );
        assert_eq!(
            preset.server("people").unwrap().read_only_tools,
            PEOPLE_READ_ONLY
        );
    }

    #[test]
    fn only_drive_spills_binary_downloads() {
        for entry in google_workspace_preset().servers {
            if entry.id == "drive" {
                assert!(entry.spills_binary("download_file_content"));
                assert!(!entry.spills_binary("search_files"));
            } else {
                assert!(entry.binary_spill_tools.is_empty(), "{}", entry.id);
            }
        }
    }

    #[test]
    fn every_server_has_scopes_and_read_only_tools() {
        for entry in google_workspace_preset().servers {
            assert!(!entry.required_scopes.is_empty(), "{}", entry.id);
            assert!(!entry.read_only_tools.is_empty(), "{}", entry.id);
            assert!(entry.delegates_hitl_elicitation, "{}", entry.id);
        }
    }

    #[test]
    fn catalog_lookup_works() {
        assert_eq!(all_presets().len(), 1);
        assert_eq!(
            find_preset("google-workspace").map(|preset| preset.display_name),
            Some("Google Workspace")
        );
        assert!(find_preset("does-not-exist").is_none());
    }

    #[test]
    fn personal_mode_links_are_exact() {
        assert_eq!(
            google_workspace_personal_mode_desktop_url(),
            "https://console.cloud.google.com/auth/overview/personal?apis=ws,wsmcp,tasksmcp&clientType=desktop&isAgent=true"
        );
        assert_eq!(
            google_workspace_personal_mode_web_url(),
            "https://console.cloud.google.com/auth/overview/personal?apis=ws,wsmcp,tasksmcp&clientType=web&isAgent=true"
        );
    }
}
