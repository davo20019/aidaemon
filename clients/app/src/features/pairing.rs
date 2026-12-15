//! Pairing a device: the code from `/pair_device` (or `aidaemon pair`), a
//! name the owner will recognise, and a wait while they confirm in the chat
//! they asked from.

use nsh_core::prelude::*;

use crate::link;
use crate::store::Store;
use crate::ui::{self, Size, Tone, Variant, btn, colors, field, status_message, type_scale};

pub fn pairing(store: Store) -> View {
    let offered = link::offered_pairing();
    let offer = signal(offered.as_ref().map(|o| o.0.clone()).unwrap_or_default());
    let code = signal(offered.as_ref().map(|o| o.1.clone()).unwrap_or_default());
    let fingerprint = offered.and_then(|o| o.2);
    let name = signal(String::from("Browser"));
    let state = signal(None::<(String, Tone)>);
    let busy = signal(false);
    let from_link = offer.with_untracked(|o| !o.is_empty());
    let submit = move || {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        state.set(Some((
            "Confirm the pairing in the chat you asked from…".into(),
            Tone::Accent,
        )));
        let fingerprint = fingerprint.clone();
        spawn(async move {
            let result = link::pair(
                store,
                offer.get_untracked().trim().to_owned(),
                code.get_untracked().trim().to_owned(),
                name.get_untracked().trim().to_owned(),
                fingerprint,
            )
            .await;
            // On success the screen is already gone: its signals with it.
            let _ = busy.try_set(false);
            if let Err(why) = result {
                let _ = state.try_set(Some((why, Tone::Danger)));
            }
        });
    };
    // A link that carries its code pairs at once: opening it is the ask,
    // and the owner still confirms in the chat it came from.
    if from_link && code.with_untracked(|c| !c.trim().is_empty()) {
        submit();
    }
    view().flex_1().items_center().justify_center().p_6().child(
        ui::surface()
            .w(px(420.0))
            .max_w(percentage(1.0))
            .p_6()
            .gap_4()
            .child(
                text("Pair this device")
                    .text_size(px(ui::fit::title()))
                    .font_weight(FontWeight::SEMIBOLD),
            )
            .child(
                text("Ask your agent for a pairing code with /pair_device, then open its link here or enter the code. You confirm the pairing in that same chat.")
                    .text_size(px(ui::fit::small()))
                    .line_height(px(type_scale::LH_SM))
                    .text_color(colors::MUTED),
            )
            .child(when(!from_link, move || ui::labeled("Offer", field("Offer id from the link", offer))))
            .child(ui::labeled("Code", field("Pairing code", code)))
            .child(ui::labeled("Device name", field("How the daemon will list this device", name)))
            .child(
                view().flex_row().child(
                    btn("Pair", Variant::Primary, Size::Md, submit)
                        .disabled(move || busy.get() || code.with(|c| c.trim().is_empty())),
                ),
            )
            // Its own row, every line of it: a refusal's reason is what
            // the owner acts on (it was cut to two lines beside the button).
            .child(dynamic(move || {
                let (message, tone) = state.get()?;
                Some(untracked(move || status_message(message, tone)))
            })),
    )
}

/// Where pairing a phone from this computer stands.
#[derive(Clone, PartialEq)]
enum Phone {
    Idle,
    Starting,
    /// The QR code is up; nothing has redeemed it yet.
    Showing(aidaemon_client_protocol::PairingOffer),
    /// A device redeemed it and waits for the owner: its name, and whether
    /// approving lets it open a shell here.
    Asking(aidaemon_client_protocol::PairingOffer, String, bool),
    Ended(String, Tone),
}

/// Pair a phone from the daemon's own computer: a QR code of the offer's
/// pairing page link (the phone's camera opens it, and the page opens the
/// app, which pairs at once), then the owner approves the phone here.
pub fn pair_phone(store: Store) -> View {
    phone_pairing(store, false, None, Pairs::Phone)
}

/// Pair a VR headset: the offer's link at the VR room's site
/// ([`PairingOffer::headset_link`](aidaemon_client_protocol::PairingOffer::headset_link)),
/// opened in the headset's browser; the owner approves it here. A headset
/// watches, talks with agents and answers approvals, never more.
pub fn pair_headset(store: Store) -> View {
    phone_pairing(store, false, None, Pairs::Headset)
}

/// What a pairing card pairs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pairs {
    Phone,
    Headset,
}

/// [`pair_phone`] for first-run setup: the code shows at once, and
/// `on_paired` runs once a phone is paired.
pub fn pair_phone_now(store: Store, on_paired: std::rc::Rc<dyn Fn()>) -> View {
    phone_pairing(store, true, Some(on_paired), Pairs::Phone)
}

fn phone_pairing(
    store: Store,
    auto: bool,
    on_paired: Option<std::rc::Rc<dyn Fn()>>,
    pairs: Pairs,
) -> View {
    use aidaemon_client_protocol::EnrollmentState;
    use link::owner_pairing;

    let phase = signal(Phone::Idle);
    // Kept behind a copyable handle: the buttons copy `start` and `decide`.
    let on_paired = stored(on_paired);
    let paired = move || {
        if let Some(paired) = on_paired.get() {
            paired();
        }
    };
    // The tasks run under this view, not the pressed button: setting the
    // phase rebuilds the button, and a task under it ended before it sent
    // anything (the press did nothing).
    let owner = Owner::current();
    let start = move || {
        if phase.with_untracked(|p| matches!(p, Phone::Starting)) {
            return;
        }
        phase.set(Phone::Starting);
        owner.run(|| {
            spawn(async move {
                let mut offer = match owner_pairing::offer().await {
                    Ok(offer) => offer,
                    Err(why) => {
                        let _ = phase.try_set(Phone::Ended(why, Tone::Danger));
                        return;
                    }
                };
                // Just started, the daemon may not be on its relay yet: its
                // address (and with it the web app) comes in a few seconds.
                // `remote=` is our own link's parameter (a machine format).
                for _ in 0..8 {
                    if offer.link.contains("&remote=") {
                        break;
                    }
                    timer(std::time::Duration::from_secs(2)).await;
                    match owner_pairing::offer().await {
                        Ok(newer) => offer = newer,
                        Err(_) => break,
                    }
                }
                let id = offer.offer_id.clone();
                if !phase.try_set(Phone::Showing(offer.clone())) {
                    return;
                }
                // Watch the offer while this one is on screen.
                loop {
                    timer(std::time::Duration::from_secs(1)).await;
                    let current = phase.try_get().is_some_and(|p| match p {
                        Phone::Showing(o) | Phone::Asking(o, ..) => o.offer_id == id,
                        _ => false,
                    });
                    if !current {
                        return;
                    }
                    let Ok(enrollment) = owner_pairing::status(id.clone()).await else {
                        continue;
                    };
                    let next = match enrollment.state {
                        EnrollmentState::Open => continue,
                        EnrollmentState::Pending => {
                            if phase.with_untracked(|p| matches!(p, Phone::Asking(..))) {
                                continue;
                            }
                            let shell = enrollment.grants_shell();
                            Phone::Asking(
                                offer.clone(),
                                enrollment.device_name.unwrap_or_else(|| "A device".into()),
                                shell,
                            )
                        }
                        EnrollmentState::Approved => {
                            store.refresh_devices();
                            paired();
                            Phone::Ended("Paired.".into(), Tone::Success)
                        }
                        EnrollmentState::Denied => {
                            Phone::Ended("Not paired.".into(), Tone::Neutral)
                        }
                        _ => {
                            Phone::Ended("The code expired. Show a new one.".into(), Tone::Neutral)
                        }
                    };
                    if !phase.try_set(next) {
                        return;
                    }
                }
            })
        });
    };
    let decide = move |approve: bool| {
        let Some(id) = phase.with_untracked(|p| match p {
            Phone::Asking(o, ..) => Some(o.offer_id.clone()),
            _ => None,
        }) else {
            return;
        };
        owner.run(|| {
            spawn(async move {
                let next = match owner_pairing::decide(id, approve).await {
                    Ok(e) if e.state == EnrollmentState::Approved => {
                        store.refresh_devices();
                        paired();
                        Phone::Ended("Paired.".into(), Tone::Success)
                    }
                    Ok(_) => Phone::Ended("Not paired.".into(), Tone::Neutral),
                    Err(why) => Phone::Ended(why, Tone::Danger),
                };
                let _ = phase.try_set(next);
            })
        });
    };

    if auto {
        start();
    }
    view().gap_2().child(dynamic(move || {
        let now = phase.get();
        Some(untracked(move || match now {
            Phone::Idle | Phone::Starting => view().flex_row().child(
                btn(
                    if pairs == Pairs::Headset {
                        "Pair a headset"
                    } else {
                        "Pair a phone"
                    },
                    Variant::Secondary,
                    Size::Sm,
                    start,
                )
                .disabled(move || phase.with(|p| matches!(p, Phone::Starting))),
            ),
            Phone::Showing(offer) if pairs == Pairs::Headset => {
                let mut card = ui::inset().gap_3().items_start();
                let Some(link) = offer.headset_link() else {
                    return card
                        .child(ui::banner(
                            "A headset reaches AIDaemon by its key, through remote access \
                             ([client_gateway.remote] in config.toml), at the VR room's site \
                             (vr_app there). Turn them on first.",
                            Tone::Warning,
                        ))
                        .child(ui::row_action("Cancel", move || phase.set(Phone::Idle)));
                };
                if let Some(qr) = ui::qr_code(&link, 200.0) {
                    card = card.child(qr);
                }
                card.child(hint(
                    "Open this link in your headset's browser: send it with your \
                     headset maker's phone app (Send to headset), or in a message \
                     you read on the headset. Then press Pair there and approve it \
                     here. A headset sees your chats, talks with your agents and \
                     answers approvals; it never opens a terminal or a screen.",
                ))
                .child(hint(format!(
                    "Code {} · valid 10 minutes · daemon {}",
                    offer.code,
                    short(&offer.fingerprint)
                )))
                .child(
                    view()
                        .flex_row()
                        .flex_wrap()
                        .gap_2()
                        .child(ui::row_action("Copy link", {
                            let link = link.clone();
                            move || drop(set_clipboard_text(link.clone()))
                        }))
                        .child(ui::row_action("Cancel", move || phase.set(Phone::Idle))),
                )
            }
            Phone::Showing(offer) => {
                let mut card = ui::inset().gap_3().items_start();
                if !owner_pairing::reachable_elsewhere(&offer) {
                    card = card.child(ui::banner(
                        "A phone cannot reach AIDaemon yet: it listens only on this computer. \
                         Turn on remote access ([client_gateway.remote] in config.toml, or \
                         Tailscale or a Cloudflare tunnel) first.",
                        Tone::Warning,
                    ));
                }
                if let Some(qr) = ui::qr_code(&offer.phone_link(), 200.0) {
                    card = card.child(qr);
                }
                card.child(hint(
                    "Point your phone's camera at this code and tap the link it \
                     shows. The browser asks whether to open the AIDaemon app \
                     or pair the browser itself. No camera? Send the link to \
                     your phone in a message or mail and tap it there.",
                ))
                .child(hint(format!(
                    "Code {} · valid 10 minutes · daemon {}",
                    offer.code,
                    short(&offer.fingerprint)
                )))
                .child(
                    view()
                        .flex_row()
                        .flex_wrap()
                        .gap_2()
                        .child(when(!in_terminal(), {
                            let link = offer.phone_link();
                            move || {
                                let link = link.clone();
                                ui::action("Send to my phone", move || send_to_phone(link.clone()))
                            }
                        }))
                        .child(ui::row_action("Copy link", {
                            let link = offer.phone_link();
                            move || drop(set_clipboard_text(link.clone()))
                        }))
                        .child(ui::row_action("Cancel", move || phase.set(Phone::Idle))),
                )
            }
            Phone::Asking(_, name, shell) => ui::inset()
                .gap_3()
                .child(ui::card_title(format!("Pair “{name}” with this AIDaemon?")))
                .child(hint(if shell {
                    "It will see your chats, send messages, answer approvals, and open a \
                     shell on this computer to run any command. Pair it only if you just \
                     scanned the code yourself."
                } else {
                    "It will see your chats and can send messages and answer approvals. \
                     Pair it only if you just scanned the code yourself."
                }))
                .child(
                    view()
                        .flex_row()
                        .gap_2()
                        .child(ui::submit("Pair", move || decide(true)))
                        .child(btn("Deny", Variant::Danger, Size::Sm, move || {
                            decide(false)
                        })),
                ),
            Phone::Ended(message, tone) => view()
                .flex_row()
                .items_center()
                .gap_3()
                .child(status_message(message, tone))
                .child(ui::action("Pair another", start)),
        }))
    }))
}

fn hint(words: impl Into<SharedString>) -> Text {
    text(words.into())
        .text_size(px(ui::fit::small()))
        .line_height(px(type_scale::LH_SM))
        .text_color(colors::MUTED)
}

/// The fingerprint's first characters, enough to tell daemons apart.
fn short(fingerprint: &str) -> &str {
    fingerprint.get(..8).unwrap_or(fingerprint)
}

fn in_terminal() -> bool {
    idiom() == nsh_core::platform::Idiom::Terminal
}

/// The system's share sheet with the pairing link, to send it to the
/// owner's phone (Messages, mail, AirDrop, a chat app).
fn send_to_phone(link: String) {
    let request = nsh_extra::share::ShareRequest::new()
        .title("Pair your phone with AIDaemon")
        .text("Open this on your phone to pair it with AIDaemon:")
        .url(link);
    spawn(async move {
        if let Err(why) = nsh_extra::share::show(request).await {
            log::warn!("could not share the pairing link: {why:?}");
        }
    });
}

/// What a paired e-ink reader may do, in the owner's words (the daemon
/// fixes it: `aidaemon-client-gateway`'s `eink` module).
/// What a headset may do, said before it is paired.
const HEADSET_AUTHORITY: &str = "It can watch your conversations, talk with your agents and answer \
     approvals with your hand. No terminal, no screens, no settings that need typing.";

/// Pair a VR headset by the code it shows, as a TV pairs: open
/// vr.aidaemon.ai (or the VR room your daemon serves) in the headset, type
/// the twelve letters and digits it shows here, and it pairs. Works from
/// any device that may pair, a phone included.
pub fn pair_headset_code(store: Store) -> View {
    use aidaemon_client_core::headset::HeadsetPairing;
    let open = signal(false);
    let sent = signal(false);
    let code = signal(String::new());
    let start = move || {
        store.clear_headset_pairing();
        code.set(String::new());
        sent.set(false);
        open.set(true);
    };
    let close = move || {
        store.clear_headset_pairing();
        sent.set(false);
        open.set(false);
    };
    let pair = move || {
        if store.pair_headset_code(&code.get_untracked()) {
            sent.set(true);
        }
    };
    let answer = move || {
        let message = match store.headset_pairing() {
            HeadsetPairing::Idle => return None,
            HeadsetPairing::Pairing => (
                "Pairing: keep the headset's page open (up to 2 minutes).".to_owned(),
                Tone::Accent,
            ),
            HeadsetPairing::Paired(name) => (format!("Paired: {name}"), Tone::Success),
            HeadsetPairing::Failed(why) => (why, Tone::Danger),
        };
        Some(message)
    };
    view().gap_2().child(dynamic(move || {
        let shown = open.get();
        let done = sent.get();
        Some(untracked(move || {
            if !shown {
                return view()
                    .flex_row()
                    .child(ui::action("Pair a headset by its code", start));
            }
            let panel = ui::inset()
                .gap_3()
                .child(ui::card_title("Pair a headset"))
                .child(hint(
                    "In the headset's browser, open vr.aidaemon.ai (or the VR room your \
                     daemon serves) and type the code it shows.",
                ))
                .child(hint(HEADSET_AUTHORITY));
            let panel = if done {
                panel
            } else {
                panel.child(ui::labeled(
                    "Code",
                    field("The 12-character code in the headset", code)
                        .auto_correct(false)
                        .label("Headset pairing code"),
                ))
            };
            panel
                .child(
                    view()
                        .flex_row()
                        .gap_2()
                        .child(ui::submit("Pair", pair).disabled(move || {
                            code.with(|c| c.trim().is_empty())
                                || store.headset_pairing() == HeadsetPairing::Pairing
                        }))
                        .child(ui::row_action(if done { "Done" } else { "Cancel" }, close)),
                )
                .child(dynamic(move || {
                    let (message, tone) = answer()?;
                    Some(untracked(move || status_message(message, tone)))
                }))
        }))
    }))
}

const EINK_AUTHORITY: &str = "It gets Full access: it can chat, see runs, start and steer coding \
     sessions, and answer agent approvals up to high risk once. No shell, no settings. Lower it \
     any time under Paired devices.";

/// Where pairing an e-ink reader from this app stands, on screen.
#[derive(Clone, PartialEq)]
enum Eink {
    Closed,
    /// The owner types the code the reader shows.
    Typing,
    /// A reader's QR link just opened: its check code first.
    Link(aidaemon_client_core::eink::PairLink),
    /// Asked: the daemon's answer shows.
    Sent,
}

/// Pair an e-ink reader (a Kindle): type the code its page shows, or come
/// from its QR link and type the check code its page shows beside it. The
/// daemon pairs it over the bridge with a fixed, small authority.
pub fn pair_eink(store: Store) -> View {
    use aidaemon_client_core::eink::{Check, EinkPairing, grouped};
    use nsh_base::{AlertDialogInput, alert_dialog};

    let phase = signal(Eink::Closed);
    let code = signal(String::new());
    let check = signal(String::new());
    let note = signal(None::<(String, Tone)>);
    // The panel, brought into view when a link was answered (its progress
    // or why it did not pair shows there).
    let here = element_ref();
    // A link just opened: its check code is asked in a dialog first.
    let ask = signal(false);
    let show_here = move || here.reveal(RevealOptions::default().vertical(ScrollAlignment::Center));
    // A reader's QR link opened in this app: offered once, right then.
    effect(move || {
        if !store.eink_link_waiting() {
            return;
        }
        untracked(|| {
            if let Some(link) = store.take_eink_link() {
                store.clear_eink_pairing();
                check.set(String::new());
                note.set(None);
                phase.set(Eink::Link(link));
                ask.set(true);
            }
        });
    });
    // A wrong check code ends it: the link may name someone else's reader.
    effect(move || {
        let typed = check.get();
        let wrong = phase.with_untracked(
            |p| matches!(p, Eink::Link(link) if link.check_typed(&typed) == Check::Wrong),
        );
        if wrong {
            untracked(|| {
                check.set(String::new());
                note.set(Some((
                    "That check code does not match this link. Nothing was paired: scan the \
                     code on your e-ink device again."
                        .into(),
                    Tone::Danger,
                )));
                phase.set(Eink::Closed);
            });
        }
    });
    let open = move || {
        store.clear_eink_pairing();
        code.set(String::new());
        note.set(None);
        phase.set(Eink::Typing);
    };
    let close = move || {
        store.clear_eink_pairing();
        check.set(String::new());
        note.set(None);
        phase.set(Eink::Closed);
    };
    let pair_typed = move || {
        if store.pair_eink_device(&code.get_untracked()) {
            phase.set(Eink::Sent);
        }
    };
    let pair_link = move || {
        let Some(link) = phase.with_untracked(|p| match p {
            Eink::Link(link) => Some(link.clone()),
            _ => None,
        }) else {
            return;
        };
        if link.check_typed(&check.get_untracked()) != Check::Matches {
            return;
        }
        check.set(String::new());
        store.pair_eink_device(&link.code);
        phase.set(Eink::Sent);
    };
    let answer = move || {
        let message = match store.eink_pairing() {
            EinkPairing::Idle => return None,
            EinkPairing::Pairing => (
                "Waiting for your e-ink device to finish (up to 2 minutes). Keep its \
                 pairing page open."
                    .to_owned(),
                Tone::Accent,
            ),
            EinkPairing::Paired(name) => (format!("Paired: {name}"), Tone::Success),
            EinkPairing::Failed(why) => (why, Tone::Danger),
        };
        Some(message)
    };
    // The link's check code, asked where the owner is: a dialog with its
    // field focused (the keyboard up on a phone), not a panel somewhere on
    // the Settings page. Where the platform's alert has no text field, the
    // panel asks instead.
    effect(move || {
        if !ask.get() {
            return;
        }
        untracked(|| {
            ask.set(false);
            let answer = alert_dialog()
                .title("Pair this e-ink device?")
                .description(format!(
                    "Type the 4-character check code your Kindle shows beside the QR \
                     code. {EINK_AUTHORITY}"
                ))
                .input(
                    AlertDialogInput::new()
                        .placeholder("Check code")
                        .required(true),
                )
                .cancel("cancel", "Cancel")
                .action("pair", "Pair")
                .show();
            spawn(async move {
                let Ok(answer) = answer.await else {
                    show_here();
                    return;
                };
                match (answer.action.as_deref(), answer.value) {
                    (Some("pair"), Some(typed)) => {
                        // A wrong code ends it (the check effect says so).
                        check.set(typed.to_string());
                        pair_link();
                        show_here();
                    }
                    // No text field here: the panel asks.
                    (Some("pair"), None) => show_here(),
                    _ => close(),
                }
            });
        });
    });
    view().element_ref(&here).gap_2().child(dynamic(move || {
        let now = phase.get();
        Some(untracked(move || match now {
            Eink::Closed => view()
                .gap_2()
                .child(
                    view()
                        .flex_row()
                        .child(ui::action("Pair an e-ink device", open)),
                )
                .child(dynamic(move || {
                    let (message, tone) = note.get()?;
                    Some(untracked(move || status_message(message, tone)))
                })),
            Eink::Typing => ui::inset()
                .gap_3()
                .child(ui::card_title("Pair an e-ink device"))
                .child(hint(
                    "Open AIDaemon's e-ink page on your Kindle and type the code it shows, \
                     or point your phone's camera at its QR code. Turn on e-ink access \
                     first.",
                ))
                .child(hint(EINK_AUTHORITY))
                .child(ui::labeled(
                    "Code",
                    field("The 25-character code on your e-ink device", code)
                        .auto_correct(false)
                        .label("E-ink pairing code"),
                ))
                .child(
                    view()
                        .flex_row()
                        .gap_2()
                        .child(ui::submit("Pair", pair_typed).disabled(move || {
                            code.with(|c| c.trim().is_empty())
                                || store.eink_pairing() == EinkPairing::Pairing
                        }))
                        .child(ui::row_action("Cancel", close)),
                )
                .child(dynamic(move || {
                    let (message, tone) = answer()?;
                    Some(untracked(move || status_message(message, tone)))
                })),
            Eink::Link(link) => {
                let shown = grouped(&link.code);
                ui::inset()
                    .gap_3()
                    .child(ui::card_title("Pair this e-ink device?"))
                    .child(hint(EINK_AUTHORITY))
                    .child(hint(format!("Code {shown}")))
                    .child(ui::labeled(
                        "Check code",
                        field("4 characters", check)
                            .auto_correct(false)
                            .label("E-ink check code"),
                    ))
                    .child(hint(
                        "Type the 4-character check code shown on your Kindle — never one \
                         from a message.",
                    ))
                    .child(
                        view()
                            .flex_row()
                            .gap_2()
                            .child(ui::submit("Pair", pair_link).disabled(move || {
                                check.with(|typed| link.check_typed(typed)) != Check::Matches
                            }))
                            .child(ui::row_action("Cancel", close)),
                    )
            }
            Eink::Sent => ui::inset()
                .gap_3()
                .child(dynamic(move || {
                    let (message, tone) = answer()?;
                    Some(untracked(move || status_message(message, tone)))
                }))
                .child(view().flex_row().child(ui::action("Done", close))),
        }))
    }))
}
