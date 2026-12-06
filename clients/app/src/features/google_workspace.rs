//! Guided Personal Mode setup card for Google Workspace remote MCP servers,
//! shown collapsed under Settings → Connections → MCP servers so non-Google
//! users see zero noise until they expand it.

use aidaemon_client_protocol::{
    ConnectorScopeBundle, ConnectorSetupInfo, GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL,
};
use nsh_core::prelude::*;

use crate::store::Store;
use crate::ui::{self, Tone};

const DEFAULT_CALLBACK_URL: &str = "http://localhost:8080/oauth/callback";
const PROFILE_PRESETS: [&str; 3] = ["google:personal", "google:work", "Custom"];

#[derive(Debug, Clone, PartialEq, Eq)]
struct EffectiveSetup {
    callback_url: String,
    is_loopback: bool,
    personal_mode_url: String,
    scope_bundles: Vec<ConnectorScopeBundle>,
    connected_profiles: Vec<String>,
}

fn default_scope_bundles() -> Vec<ConnectorScopeBundle> {
    vec![
        ConnectorScopeBundle {
            name: "readonly".into(),
            description: "Read Gmail, Drive, Calendar, Tasks and Contacts".into(),
            default_selected: true,
        },
        ConnectorScopeBundle {
            name: "gmail_write".into(),
            description: "Label, archive, draft and send Gmail messages".into(),
            default_selected: false,
        },
        ConnectorScopeBundle {
            name: "drive_write".into(),
            description: "Create, edit and delete Drive files".into(),
            default_selected: false,
        },
        ConnectorScopeBundle {
            name: "calendar_write".into(),
            description: "Create, edit and delete Calendar events".into(),
            default_selected: false,
        },
        ConnectorScopeBundle {
            name: "tasks_write".into(),
            description: "Create, edit and complete Google Tasks".into(),
            default_selected: false,
        },
        ConnectorScopeBundle {
            name: "docs_sheets_slides".into(),
            description: "Read and edit Docs, Sheets and Slides".into(),
            default_selected: false,
        },
        ConnectorScopeBundle {
            name: "chat".into(),
            description: "Read Chat spaces; read and send Chat messages".into(),
            default_selected: false,
        },
    ]
}

fn effective_setup(info: Option<&ConnectorSetupInfo>) -> EffectiveSetup {
    match info {
        Some(info) => {
            let callback_url = if info.oauth_callback_url.trim().is_empty() {
                DEFAULT_CALLBACK_URL.to_string()
            } else {
                info.oauth_callback_url.clone()
            };
            let personal_mode_url = if info.google_personal_mode_url.trim().is_empty() {
                GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL.to_string()
            } else {
                info.google_personal_mode_url.clone()
            };
            let scope_bundles = if info.google_scope_bundles.is_empty() {
                default_scope_bundles()
            } else {
                info.google_scope_bundles.clone()
            };
            EffectiveSetup {
                callback_url,
                is_loopback: info.oauth_callback_is_loopback,
                personal_mode_url,
                scope_bundles,
                connected_profiles: info.google_profiles.clone(),
            }
        }
        None => EffectiveSetup {
            callback_url: DEFAULT_CALLBACK_URL.to_string(),
            is_loopback: true,
            personal_mode_url: GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL.to_string(),
            scope_bundles: default_scope_bundles(),
            connected_profiles: Vec::new(),
        },
    }
}

/// Normalize the chosen profile into `google:<name>`.
fn normalized_profile_name(mode: usize, custom: &str) -> String {
    match mode {
        0 => "google:personal".to_string(),
        1 => "google:work".to_string(),
        _ => {
            let trimmed = custom.trim();
            let raw = trimmed.strip_prefix("google:").unwrap_or(trimmed).trim();
            let suffix: String = raw
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                .collect::<String>()
                .to_ascii_lowercase();
            if suffix.is_empty() {
                "google:personal".to_string()
            } else {
                format!("google:{suffix}")
            }
        }
    }
}

/// Exact keychain CLI commands for storing a Google profile's Personal Mode
/// OAuth client credentials.
fn keychain_commands(profile: &str) -> String {
    format!(
        "aidaemon keychain set oauth_{profile}_client_id\n\
         aidaemon keychain set oauth_{profile}_client_secret"
    )
}

/// Exact prompt the user can send in chat to connect once across all 9 Google
/// Workspace services using the selected profile and scope bundles.
fn connect_prompt(profile: &str, bundles: &[String]) -> String {
    let scope_list = if bundles.is_empty() {
        "readonly".to_string()
    } else {
        bundles.join(", ")
    };
    format!(
        "Connect {profile} with scopes [{scope_list}] and enable the Google Workspace preset \
         (one sign-in covers Gmail, Drive, Docs, Sheets, Slides, Calendar, Chat, Tasks and Contacts)."
    )
}

/// Non-intrusive, collapsed-by-default guided setup disclosure for Google
/// Workspace Personal Mode in Settings → Connections.
pub fn panel(store: Store, open: Signal<bool>, info: Option<&ConnectorSetupInfo>) -> View {
    let setup = effective_setup(info);
    let profile_mode = signal(0_usize);
    let custom_profile = signal(String::new());
    let mut initial_flags: Vec<bool> = setup
        .scope_bundles
        .iter()
        .map(|b| b.default_selected)
        .collect();
    if !initial_flags.iter().any(|&on| on)
        && let Some(first) = initial_flags.first_mut()
    {
        *first = true;
    }
    let selected_flags = signal(initial_flags);

    view()
        .gap_2()
        .child(ui::disclosure("Connect Google Workspace", open))
        .child(ui::unfold(open, move || {
            expanded_card(
                store,
                setup.clone(),
                profile_mode,
                custom_profile,
                selected_flags,
            )
        }))
}

fn expanded_card(
    store: Store,
    setup: EffectiveSetup,
    profile_mode: Signal<usize>,
    custom_profile: Signal<String>,
    selected_flags: Signal<Vec<bool>>,
) -> View {
    let topology_badge = if setup.is_loopback {
        "Local daemon · Desktop app"
    } else {
        "Remote daemon · Web app"
    };
    let open_console_label = if setup.is_loopback {
        "Open Google Cloud Personal Mode (Desktop app)"
    } else {
        "Open Google Cloud Personal Mode (Web app)"
    };
    let callback_note = if setup.is_loopback {
        "This daemon uses a local loopback callback. Choose Desktop app in Google Cloud Console \
         and finish sign-in in a browser on the same computer."
    } else {
        "This daemon uses a remote callback URL. Choose Web app in Google Cloud Console and add \
         the callback URL below as an authorized redirect URI."
    };

    let callback_copy = setup.callback_url.clone();
    let mut card = ui::surface()
        .p_4()
        .gap_3()
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(ui::card_title("Connect Google Workspace"))
                .child(ui::badge(topology_badge, Tone::Info)),
        )
        // Honest scope & limits overview.
        .child(ui::note(
            "Covers Google Workspace: Gmail, Drive, Docs, Sheets, Slides, Calendar, Chat, Tasks \
             and Contacts (People). Does not include Google Photos library, consumer Keep, \
             YouTube, Maps or Chrome.",
        ))
        .child(ui::note(
            "Uses Google's official Personal Mode (free Standard Tier: 5,000 requests/day per \
             product, no credit card, no OAuth verification, no 7-day token expiry). No-CASA, \
             not no-friction: 1 Google Account per client, and Workspace organization admins \
             may restrict work accounts.",
        ))
        .child(ui::banner(
            "Derived memory from Workspace connectors expires automatically after 30 days and is \
             purged immediately when you disconnect.",
            Tone::Neutral,
        ))
        .child(ui::separator())
        // Step 1: Personal Mode deep-link & copyable callback URL.
        .child(ui::caption("1. Create a Personal Mode OAuth client"))
        .child(ui::note(callback_note))
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(ui::web_link(
                    open_console_label,
                    setup.personal_mode_url.clone(),
                )),
        )
        .child(
            ui::inset()
                .p_3()
                .gap_2()
                .child(ui::meta("OAuth callback URL"))
                .child(
                    view()
                        .flex_row()
                        .flex_wrap()
                        .items_center()
                        .gap_2()
                        .child(ui::code(setup.callback_url.clone()).selectable(true))
                        .child(ui::action("Copy callback URL", move || {
                            drop(set_clipboard(callback_copy.clone()));
                            store.say("Copied callback URL");
                        })),
                ),
        )
        .child(ui::separator())
        // Step 2: Profile selector + scope bundles.
        .child(ui::caption("2. Choose profile and permissions"));

    if !setup.connected_profiles.is_empty() {
        let existing = setup.connected_profiles.join(", ");
        card = card.child(ui::meta(format!("Existing profiles: {existing}")));
    }

    card = card
        .child(view().flex_row().child(ui::segmented(
            "Google Workspace profile",
            &PROFILE_PRESETS,
            move || profile_mode.get(),
            move |next| profile_mode.set(next),
        )))
        .child(when(
            move || profile_mode.get() == 2,
            move || {
                ui::labeled(
                    "Profile name (stored as google:<name>)",
                    ui::field("e.g. family", custom_profile)
                        .auto_correct(false)
                        .label("Google profile name"),
                )
            },
        ));

    // Scope bundle toggles (`readonly` on by default, optional write bundles).
    let bundle_names: Vec<String> = setup.scope_bundles.iter().map(|b| b.name.clone()).collect();
    let mut bundle_list = view().gap_2();
    for (idx, bundle) in setup.scope_bundles.into_iter().enumerate() {
        let label = format!("{} — {}", bundle.name, bundle.description);
        bundle_list = bundle_list.child(ui::toggle(
            label,
            move || selected_flags.with(|flags| flags.get(idx).copied().unwrap_or(false)),
            move |on| {
                selected_flags.update(|flags| {
                    if let Some(slot) = flags.get_mut(idx) {
                        *slot = on;
                    }
                });
            },
        ));
    }
    let prompt_names = bundle_names.clone();
    let copy_names = bundle_names;
    card = card
        .child(bundle_list)
        .child(ui::separator())
        // Step 3: Exact keychain commands + one-sign-in next step.
        .child(ui::caption(
            "3. Save credentials and sign in once across all 9 services",
        ))
        .child(ui::note(
            "Store your Client ID and Client Secret in the daemon keychain, then connect the \
             profile once to authorize Gmail, Drive, Docs, Sheets, Slides, Calendar, Chat, Tasks \
             and Contacts together.",
        ))
        .child(
            ui::inset()
                .p_3()
                .gap_2()
                .child(ui::meta("Keychain commands"))
                .child(
                    ui::code(move || {
                        let profile =
                            normalized_profile_name(profile_mode.get(), &custom_profile.get());
                        keychain_commands(&profile)
                    })
                    .selectable(true),
                )
                .child(
                    view()
                        .flex_row()
                        .child(ui::action("Copy commands", move || {
                            let profile = normalized_profile_name(
                                profile_mode.get_untracked(),
                                &custom_profile.get_untracked(),
                            );
                            drop(set_clipboard(keychain_commands(&profile)));
                            store.say("Copied keychain commands");
                        })),
                ),
        )
        .child(
            ui::inset()
                .p_3()
                .gap_2()
                .child(ui::meta(
                    "Next step in chat (one sign-in across all 9 services)",
                ))
                .child(
                    ui::code(move || {
                        let profile =
                            normalized_profile_name(profile_mode.get(), &custom_profile.get());
                        let bundles = selected_flags.with(|flags| {
                            prompt_names
                                .iter()
                                .zip(flags.iter())
                                .filter(|&(_, on)| *on)
                                .map(|(name, _)| name.clone())
                                .collect::<Vec<_>>()
                        });
                        connect_prompt(&profile, &bundles)
                    })
                    .selectable(true),
                )
                .child(
                    view()
                        .flex_row()
                        .child(ui::action("Copy connect prompt", move || {
                            let profile = normalized_profile_name(
                                profile_mode.get_untracked(),
                                &custom_profile.get_untracked(),
                            );
                            let bundles = selected_flags.with_untracked(|flags| {
                                copy_names
                                    .iter()
                                    .zip(flags.iter())
                                    .filter(|&(_, on)| *on)
                                    .map(|(name, _)| name.clone())
                                    .collect::<Vec<_>>()
                            });
                            drop(set_clipboard(connect_prompt(&profile, &bundles)));
                            store.say("Copied connect prompt");
                        })),
                ),
        );

    card
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_client_protocol::GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL;

    #[test]
    fn profile_names_normalize_cleanly() {
        assert_eq!(normalized_profile_name(0, ""), "google:personal");
        assert_eq!(normalized_profile_name(1, ""), "google:work");
        assert_eq!(normalized_profile_name(2, "Family"), "google:family");
        assert_eq!(
            normalized_profile_name(2, "google:side-project"),
            "google:side-project"
        );
        assert_eq!(normalized_profile_name(2, "   "), "google:personal");
    }

    #[test]
    fn keychain_commands_and_connect_prompt_reflect_profile_and_bundles() {
        let cmds = keychain_commands("google:work");
        assert!(cmds.contains("aidaemon keychain set oauth_google:work_client_id"));
        assert!(cmds.contains("aidaemon keychain set oauth_google:work_client_secret"));

        let prompt = connect_prompt(
            "google:work",
            &["readonly".to_string(), "gmail_write".to_string()],
        );
        assert!(prompt.contains("google:work"));
        assert!(prompt.contains("readonly, gmail_write"));
        assert!(
            prompt
                .contains("Gmail, Drive, Docs, Sheets, Slides, Calendar, Chat, Tasks and Contacts")
        );
    }

    #[test]
    fn effective_setup_preserves_remote_topology_and_falls_back_to_loopback() {
        let fallback = effective_setup(None);
        assert!(fallback.is_loopback);
        assert_eq!(fallback.callback_url, DEFAULT_CALLBACK_URL);
        assert_eq!(
            fallback.personal_mode_url,
            GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL
        );
        assert_eq!(fallback.scope_bundles.len(), 7);
        assert!(fallback.scope_bundles[0].default_selected);

        let remote_info = ConnectorSetupInfo {
            oauth_callback_url: "https://agent.example.invalid/oauth/callback".into(),
            oauth_callback_is_loopback: false,
            google_personal_mode_url: GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL.into(),
            google_scope_bundles: vec![ConnectorScopeBundle {
                name: "readonly".into(),
                description: "Read Workspace".into(),
                default_selected: true,
            }],
            google_profiles: vec!["google:work".into()],
        };
        let remote = effective_setup(Some(&remote_info));
        assert!(!remote.is_loopback);
        assert_eq!(
            remote.personal_mode_url,
            GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL
        );
        assert_eq!(remote.connected_profiles, vec!["google:work"]);
    }
}
