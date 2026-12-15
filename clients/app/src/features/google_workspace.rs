//! Guided Personal Mode setup card for Google Workspace remote MCP servers,
//! shown collapsed under Settings → Connections → MCP servers so non-Google
//! users see zero noise until they expand it.
//!
//! Written for owners who are not developers: plain words, no terminal and no
//! chat prompt. They paste the Client ID and Client Secret Google shows them
//! and press **Sign in with Google**; the daemon keeps the keys in its
//! keychain and turns the services on once sign-in finishes.

use aidaemon_client_protocol::{
    ConnectorScopeBundle, ConnectorSetupInfo, GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL,
    GoogleWorkspaceSignIn,
};
use nsh_core::prelude::*;

use crate::store::{SettingsRead, Store};
use crate::ui::{self, Glyph, Size, Tone, Variant};

const DEFAULT_CALLBACK_URL: &str = "http://localhost:8080/oauth/callback";
const PROFILE_PRESETS: [&str; 3] = ["Personal", "Work", "Other"];

/// Form state for the Google Workspace card, held by Settings across refreshes
/// so typed credentials, chosen profile/scopes and pending browser launches
/// survive `get_settings` reloads.
#[derive(Clone, Copy)]
pub struct GoogleWorkspaceForm {
    pub open: Signal<bool>,
    profile_mode: Signal<usize>,
    custom_profile: Signal<String>,
    selected_bundles: Signal<Vec<String>>,
    client_id: Signal<String>,
    client_secret: Signal<String>,
    /// The owner chose to replace the keys already saved for this account, so
    /// the key fields show again.
    replace_keys: Signal<bool>,
    /// The address Google's last page opened, pasted on a device where that
    /// page could not load (it carries a one-time code; cleared once sent).
    pasted_address: Signal<String>,
    /// This device pressed "Sign in with Google": once the daemon returns the
    /// Google authorization URL, open it in the browser automatically and
    /// clear the pasted credential fields.
    open_sign_in: Signal<bool>,
}

impl Default for GoogleWorkspaceForm {
    fn default() -> Self {
        Self::new()
    }
}

impl GoogleWorkspaceForm {
    pub fn new() -> Self {
        Self {
            open: signal(false),
            profile_mode: signal(0_usize),
            custom_profile: signal(String::new()),
            selected_bundles: signal(vec!["readonly".to_string()]),
            client_id: signal(String::new()),
            client_secret: signal(String::new()),
            replace_keys: signal(false),
            pasted_address: signal(String::new()),
            open_sign_in: signal(false),
        }
    }

    /// Open Google's authorization page automatically on the device that
    /// clicked "Sign in with Google" as soon as the daemon announces the
    /// pending sign-in URL, and wipe the in-memory credential inputs.
    pub fn follow(self, store: Store) {
        effect(move || {
            if !self.open_sign_in.get() || store.settings_busy() || store.settings_waiting() > 0 {
                return;
            }
            if store.settings_error().is_some() {
                self.open_sign_in.set(false);
            } else if let Some(url) = google_sign_in_url(store) {
                self.open_sign_in.set(false);
                self.client_id.set(String::new());
                self.client_secret.set(String::new());
                self.replace_keys.set(false);
                crate::features::links::open_https(url);
            }
        });
    }

    fn current_profile(self) -> String {
        normalized_profile_name(self.profile_mode.get(), &self.custom_profile.get())
    }

    fn current_profile_untracked(self) -> String {
        normalized_profile_name(
            self.profile_mode.get_untracked(),
            &self.custom_profile.get_untracked(),
        )
    }

    fn ordered_selected_bundles(self, all_names: &[String], tracked: bool) -> Vec<String> {
        let pick = |selected: &Vec<String>| {
            all_names
                .iter()
                .filter(|name| selected.iter().any(|s| s == *name))
                .cloned()
                .collect::<Vec<_>>()
        };
        if tracked {
            self.selected_bundles.with(pick)
        } else {
            self.selected_bundles.with_untracked(pick)
        }
    }
}

fn google_sign_in_url(store: Store) -> Option<String> {
    match store.settings() {
        SettingsRead::Ready(settings) => settings
            .connector_setup
            .as_ref()
            .and_then(|setup| setup.google_sign_in.as_ref())
            .map(|sign_in| sign_in.url.clone()),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EffectiveSetup {
    callback_url: String,
    is_loopback: bool,
    personal_mode_url: String,
    scope_bundles: Vec<ConnectorScopeBundle>,
    connected_profiles: Vec<String>,
    credentials_saved: Vec<String>,
    active_sign_in: Option<GoogleWorkspaceSignIn>,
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
                credentials_saved: info.google_credentials_saved.clone(),
                active_sign_in: info.google_sign_in.clone(),
            }
        }
        None => EffectiveSetup {
            callback_url: DEFAULT_CALLBACK_URL.to_string(),
            is_loopback: true,
            personal_mode_url: GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL.to_string(),
            scope_bundles: default_scope_bundles(),
            connected_profiles: Vec::new(),
            credentials_saved: Vec::new(),
            active_sign_in: None,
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

/// Fallback keychain CLI commands, shown only when connected to a daemon older
/// than protocol 1.86.
fn legacy_keychain_commands(profile: &str) -> String {
    format!(
        "aidaemon keychain set oauth_{profile}_client_id\n\
         aidaemon keychain set oauth_{profile}_client_secret"
    )
}

/// Fallback chat prompt, shown only when connected to a daemon older than
/// protocol 1.86.
fn legacy_connect_prompt(profile: &str, bundles: &[String]) -> String {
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
pub fn panel(store: Store, form: GoogleWorkspaceForm, info: Option<&ConnectorSetupInfo>) -> View {
    let setup = effective_setup(info);
    view()
        .gap_2()
        .child(ui::disclosure("Connect Google Workspace", form.open))
        .child(ui::unfold(form.open, move || {
            expanded_card(store, form, setup.clone())
        }))
}

/// What Disconnect asks before it disconnects `profile`: its title and
/// what follows. Settings' MCP servers ask the same for the profile's
/// servers.
pub fn disconnect_ask(profile: &str) -> (String, String) {
    (
        format!("Disconnect {profile}?"),
        format!(
            "AIDaemon loses access to {profile} at once and forgets what it learned from \
             it. Your Client ID and Client Secret stay saved, so you can sign in again later."
        ),
    )
}

fn connected_profiles_section(store: Store, profiles: &[String]) -> View {
    let mut list = ui::inset()
        .p_3()
        .gap_2()
        .child(ui::meta("Connected accounts"));
    for profile in profiles {
        let label = profile.clone();
        let (confirm_title, confirm_body) = disconnect_ask(profile);
        let profile_for_action = profile.clone();
        list = list.child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(ui::code(label))
                        .child(ui::badge("Connected", Tone::Success)),
                )
                .child(
                    ui::destructive(
                        "Disconnect",
                        move || confirm_title.clone(),
                        move || confirm_body.clone(),
                        "Disconnect",
                        move || store.disconnect_google_workspace(profile_for_action.clone()),
                    )
                    .disabled(move || store.settings_busy()),
                ),
        );
    }
    list
}

fn active_sign_in_card(
    store: Store,
    form: GoogleWorkspaceForm,
    sign_in: GoogleWorkspaceSignIn,
    is_loopback: bool,
) -> View {
    let open_url = sign_in.url.clone();
    let copy_url = sign_in.url.clone();
    let scope_summary = if sign_in.scopes.is_empty() {
        "readonly".to_string()
    } else {
        sign_in.scopes.join(", ")
    };
    ui::inset()
        .p_3()
        .gap_3()
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(ui::caption(format!("Signing in to {}", sign_in.profile)))
                .child(ui::badge(scope_summary, Tone::Info)),
        )
        .child(ui::note(
            "Finish in the browser tab that opened: choose your Google account and allow \
             access. AIDaemon turns on Gmail, Drive, Calendar and the rest as soon as you do. \
             No tab? Press Open sign-in page.",
        ))
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(ui::btn_icon(
                    Glyph::External,
                    "Open sign-in page",
                    Variant::Primary,
                    Size::Sm,
                    move || {
                        crate::features::links::open_https(open_url.clone());
                    },
                ))
                .child(ui::action("Copy sign-in link", move || {
                    drop(set_clipboard_text(copy_url.clone()));
                    store.say("Copied sign-in link");
                }))
                .child(
                    ui::row_action("Cancel", move || {
                        store.cancel_google_workspace_sign_in();
                    })
                    .disabled(move || store.settings_busy()),
                ),
        )
        .child(when(
            move || is_loopback && store.can_finish_google_sign_in_from_address(),
            move || paste_address_step(store, form),
        ))
        .child(ui::working("Waiting for you to finish in the browser"))
}

/// A sign-in approved on another device (a phone) ends on this computer's
/// address, which does not load there: the owner pastes it here instead.
fn paste_address_step(store: Store, form: GoogleWorkspaceForm) -> View {
    let finish = move || {
        let address = form.pasted_address.get_untracked();
        form.pasted_address.set(String::new());
        store.finish_google_workspace_sign_in(address);
    };
    view()
        .gap_2()
        .child(ui::separator())
        .child(ui::caption("Signing in on your phone or another device?"))
        .child(ui::note(
            "After you allow access, Google opens a page starting with http://localhost that \
             will not load there. That is expected: copy that page's whole address from the \
             address bar and paste it here.",
        ))
        .child(ui::labeled(
            "Address of the page that did not load",
            ui::field(
                "http://localhost:8080/oauth/callback?…",
                form.pasted_address,
            )
            .auto_correct(false)
            .label("Sign-in page address")
            .w_full(),
        ))
        .child(
            view()
                .flex_row()
                .child(ui::submit("Finish sign-in", finish).disabled(move || {
                    store.settings_busy() || form.pasted_address.with(|v| v.trim().is_empty())
                })),
        )
}

fn in_app_credentials_step(
    store: Store,
    form: GoogleWorkspaceForm,
    bundle_names: Vec<String>,
    keys_saved: Memo<bool>,
) -> View {
    let names_for_disable = bundle_names.clone();
    let names_for_submit = bundle_names;
    // The saved keys are used unless the owner chose to replace them.
    let use_saved = move || keys_saved.get() && !form.replace_keys.get();

    let connect = move || {
        let profile = form.current_profile_untracked();
        let bundles = form.ordered_selected_bundles(&names_for_submit, false);
        let (id_opt, secret_opt) =
            if keys_saved.get_untracked() && !form.replace_keys.get_untracked() {
                (None, None)
            } else {
                let client_id = form.client_id.get_untracked();
                let client_secret = form.client_secret.get_untracked();
                (
                    (!client_id.trim().is_empty()).then_some(client_id),
                    (!client_secret.trim().is_empty()).then_some(client_secret),
                )
            };
        form.open_sign_in.set(true);
        store.connect_google_workspace(profile, bundles, id_opt, secret_opt);
    };

    view()
        .gap_3()
        .child(when(use_saved, move || saved_keys_row(form)))
        .child(when(
            move || !use_saved(),
            move || key_fields(form, keys_saved),
        ))
        .child(view().flex_row().flex_wrap().items_center().gap_2().child(
            ui::submit("Sign in with Google", connect).disabled(move || {
                if store.settings_busy() {
                    return true;
                }
                if form
                    .ordered_selected_bundles(&names_for_disable, true)
                    .is_empty()
                {
                    return true;
                }
                if use_saved() {
                    return false;
                }
                let id_empty = form.client_id.with(|v| v.trim().is_empty());
                let secret_empty = form.client_secret.with(|v| v.trim().is_empty());
                id_empty || secret_empty
            }),
        ))
}

/// The keys this account already has: said plainly, so the owner does not
/// look for them in empty fields (saved secrets never come back to the app).
fn saved_keys_row(form: GoogleWorkspaceForm) -> View {
    ui::inset()
        .p_3()
        .gap_2()
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(ui::badge("Keys saved", Tone::Success))
                        .child(ui::caption(move || {
                            format!("Client ID and Client Secret for {}", form.current_profile())
                        })),
                )
                .child(ui::row_action("Replace keys", move || {
                    form.replace_keys.set(true);
                })),
        )
        .child(ui::note(
            "They are kept in the keychain of the computer running AIDaemon, and the app \
             never shows them again. Press Sign in with Google; you do not need to paste them.",
        ))
}

fn key_fields(form: GoogleWorkspaceForm, keys_saved: Memo<bool>) -> View {
    view()
        .gap_3()
        .child(ui::note(move || {
            if keys_saved.get() {
                "Paste both new keys to replace the saved ones.".to_string()
            } else {
                "Paste the Client ID and Client Secret Google showed you in step 1. They are \
                 kept in the keychain of the computer running AIDaemon, never in a chat. Then \
                 Google asks you to sign in and allow access, once for every service."
                    .to_string()
            }
        }))
        .child(ui::labeled(
            "Client ID",
            ui::field("Ends in .apps.googleusercontent.com", form.client_id)
                .auto_correct(false)
                .label("Google OAuth Client ID")
                .w_full(),
        ))
        .child(ui::labeled(
            "Client Secret",
            ui::secret_field("Paste Client Secret", form.client_secret)
                .label("Google OAuth Client Secret")
                .w_full(),
        ))
        .child(when(
            move || keys_saved.get(),
            move || {
                view()
                    .flex_row()
                    .child(ui::row_action("Keep saved keys", move || {
                        form.client_id.set(String::new());
                        form.client_secret.set(String::new());
                        form.replace_keys.set(false);
                    }))
            },
        ))
}

fn legacy_cli_fallback(store: Store, form: GoogleWorkspaceForm, bundle_names: Vec<String>) -> View {
    let prompt_names = bundle_names.clone();
    let copy_names = bundle_names;
    view()
        .gap_2()
        .child(ui::note(
            "This daemon does not support in-app Google Workspace sign-in yet. Update \
             aidaemon for zero-terminal setup, or save credentials via the CLI below.",
        ))
        .child(
            ui::inset()
                .p_3()
                .gap_2()
                .child(ui::meta("Keychain commands"))
                .child(
                    ui::code(move || legacy_keychain_commands(&form.current_profile()))
                        .selectable(true),
                )
                .child(
                    view()
                        .flex_row()
                        .child(ui::action("Copy commands", move || {
                            let profile = form.current_profile_untracked();
                            drop(set_clipboard_text(legacy_keychain_commands(&profile)));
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
                        let profile = form.current_profile();
                        let bundles = form.ordered_selected_bundles(&prompt_names, true);
                        legacy_connect_prompt(&profile, &bundles)
                    })
                    .selectable(true),
                )
                .child(
                    view()
                        .flex_row()
                        .child(ui::action("Copy connect prompt", move || {
                            let profile = form.current_profile_untracked();
                            let bundles = form.ordered_selected_bundles(&copy_names, false);
                            drop(set_clipboard_text(legacy_connect_prompt(
                                &profile, &bundles,
                            )));
                            store.say("Copied connect prompt");
                        })),
                ),
        )
}

fn expanded_card(store: Store, form: GoogleWorkspaceForm, setup: EffectiveSetup) -> View {
    let where_badge = if setup.is_loopback {
        "AIDaemon runs on this computer"
    } else {
        "AIDaemon runs on a server"
    };
    let step_one_note = if setup.is_loopback {
        "Opens Google's free Personal Mode page, set up for this computer. Sign in with the \
         Google account you want to connect and follow its steps. At the end Google shows a \
         Client ID and a Client Secret: keep that page open, you paste both in step 3."
    } else {
        "Opens Google's free Personal Mode page, set up for a server. Sign in with the Google \
         account you want to connect and follow its steps; when it asks for an authorized \
         redirect URI, paste the address below. At the end Google shows a Client ID and a \
         Client Secret: keep that page open, you paste both in step 3."
    };

    let saved_profiles = setup.credentials_saved.clone();
    let keys_saved = computed(move || {
        let profile = form.current_profile();
        saved_profiles.iter().any(|p| p == &profile)
    });

    let mut card = ui::surface().p_4().gap_3().child(
        view()
            .flex_row()
            .flex_wrap()
            .items_center()
            .gap_2()
            .child(ui::card_title("Connect Google Workspace"))
            .child(ui::badge(where_badge, Tone::Info)),
    );

    if !setup.connected_profiles.is_empty() {
        card = card.child(connected_profiles_section(store, &setup.connected_profiles));
    }

    card = card
        .child(ui::note(
            "Lets AIDaemon work with your Gmail, Drive, Docs, Sheets, Slides, Calendar, Chat, \
             Tasks and Contacts. Not Google Photos, Keep, YouTube or Maps.",
        ))
        .child(ui::note(
            "Free: no billing and no credit card. One Google account per setup; a work \
             account's administrator may block it.",
        ))
        .child(ui::banner(
            "What AIDaemon learns from your Google account is forgotten after 30 days, and at \
             once when you disconnect.",
            Tone::Neutral,
        ))
        .child(ui::separator())
        // Step 1: Personal Mode deep-link (and, for a server, its callback address).
        .child(ui::caption("1. Create your Google connection"))
        .child(ui::note(move || {
            if keys_saved.get() {
                "Done for this account: its Client ID and Client Secret are saved. Open it \
                 again only to make a new connection."
                    .to_string()
            } else {
                step_one_note.to_string()
            }
        }))
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(ui::web_link(
                    "Open Google Cloud",
                    setup.personal_mode_url.clone(),
                )),
        );

    // A desktop (loopback) client needs no redirect address; only a server's does.
    if !setup.is_loopback {
        let callback_copy = setup.callback_url.clone();
        card = card.child(
            ui::inset()
                .p_3()
                .gap_2()
                .child(ui::meta("Authorized redirect URI"))
                .child(
                    view()
                        .flex_row()
                        .flex_wrap()
                        .items_center()
                        .gap_2()
                        .child(ui::code(setup.callback_url.clone()).selectable(true))
                        .child(ui::action("Copy address", move || {
                            drop(set_clipboard_text(callback_copy.clone()));
                            store.say("Copied address");
                        })),
                ),
        );
    }

    card = card
        .child(ui::separator())
        // Step 2: which account and what AIDaemon may do.
        .child(ui::caption(
            "2. Choose the account and what AIDaemon may do",
        ))
        .child(view().flex_row().child(ui::segmented(
            "Which Google account",
            &PROFILE_PRESETS,
            move || form.profile_mode.get(),
            move |next| form.profile_mode.set(next),
        )))
        .child(when(
            move || form.profile_mode.get() == 2,
            move || {
                ui::labeled(
                    "Name for this account",
                    ui::field("e.g. family", form.custom_profile)
                        .auto_correct(false)
                        .label("Google account name"),
                )
            },
        ));

    // Scope bundle toggles, named by what they allow (`readonly` on by default).
    let bundle_names: Vec<String> = setup.scope_bundles.iter().map(|b| b.name.clone()).collect();
    let mut bundle_list = view().gap_2().child(ui::note(
        "Reading is on. Turn on more only if you want AIDaemon to make changes.",
    ));
    for bundle in setup.scope_bundles {
        let name_for_read = bundle.name.clone();
        let name_for_write = bundle.name;
        let on = computed(move || {
            form.selected_bundles
                .with(|selected| selected.iter().any(|s| s == &name_for_read))
        });
        bundle_list = bundle_list.child(ui::toggle(
            bundle.description,
            move || on.get(),
            move |turn_on| {
                form.selected_bundles.update(|selected| {
                    if turn_on {
                        if !selected.iter().any(|s| s == &name_for_write) {
                            selected.push(name_for_write.clone());
                        }
                    } else {
                        selected.retain(|s| s != &name_for_write);
                    }
                });
            },
        ));
    }

    card = card
        .child(bundle_list)
        .child(ui::separator())
        // Step 3: in-app credentials and one browser sign-in (no terminal, no chat).
        .child(ui::caption(move || {
            if keys_saved.get() {
                "3. Sign in"
            } else {
                "3. Paste your keys and sign in"
            }
        }));

    if let Some(sign_in) = setup.active_sign_in {
        card = card.child(active_sign_in_card(store, form, sign_in, setup.is_loopback));
    } else if store.can_connect_google_workspace() {
        card = card.child(in_app_credentials_step(
            store,
            form,
            bundle_names,
            keys_saved,
        ));
    } else {
        card = card.child(legacy_cli_fallback(store, form, bundle_names));
    }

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
    fn legacy_fallback_commands_and_prompt_reflect_profile_and_bundles() {
        let cmds = legacy_keychain_commands("google:work");
        assert!(cmds.contains("aidaemon keychain set oauth_google:work_client_id"));
        assert!(cmds.contains("aidaemon keychain set oauth_google:work_client_secret"));

        let prompt = legacy_connect_prompt(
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
    fn effective_setup_preserves_remote_topology_saved_creds_and_sign_in() {
        let fallback = effective_setup(None);
        assert!(fallback.is_loopback);
        assert_eq!(fallback.callback_url, DEFAULT_CALLBACK_URL);
        assert_eq!(
            fallback.personal_mode_url,
            GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL
        );
        assert_eq!(fallback.scope_bundles.len(), 7);
        assert!(fallback.scope_bundles[0].default_selected);
        assert!(fallback.credentials_saved.is_empty());
        assert!(fallback.active_sign_in.is_none());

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
            google_credentials_saved: vec!["google:work".into()],
            google_sign_in: Some(GoogleWorkspaceSignIn {
                profile: "google:work".into(),
                url: "https://accounts.google.com/o/oauth2/v2/auth?state=synthetic".into(),
                scopes: vec!["readonly".into()],
            }),
        };
        let remote = effective_setup(Some(&remote_info));
        assert!(!remote.is_loopback);
        assert_eq!(
            remote.personal_mode_url,
            GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL
        );
        assert_eq!(remote.connected_profiles, vec!["google:work"]);
        assert_eq!(remote.credentials_saved, vec!["google:work"]);
        assert_eq!(
            remote.active_sign_in.as_ref().map(|s| s.profile.as_str()),
            Some("google:work")
        );
    }
}
