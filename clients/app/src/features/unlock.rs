//! The two cards about unlocking the Mac from a phone: making the phone's
//! key, and signing one unlock. What a card asks for is read from the very
//! bytes the phone signs; the daemon's own words about it are not shown,
//! since a program on the Mac could have written them.

use aidaemon_client_core::unlock::read_message;
use aidaemon_client_protocol::{Approval, ApprovalDecision};
use nsh_core::prelude::*;

use super::approvals::{detail_text, expires, frame};
use crate::link;
use crate::store::{AnswerSurface, Store, UnlockStage};
use crate::ui::{self, Tone, colors, status_message};

/// Has the guard take the key the daemon kept (`macos/locked-use/README.md`),
/// if it is the key with this phone's `code`.
fn enroll_command(code: &str) -> String {
    format!(
        "sudo /Library/PrivilegedHelperTools/aidaemon-unlock-guard enroll \"$(id -u)\" \
         \"$(cat ~/.aidaemon/unlock-phone-key)\" {code}"
    )
}

/// Make this phone the one that approves unlocks.
pub fn set_up(store: Store, approval: &Approval) -> View {
    frame(
        store,
        approval,
        "Let this phone approve unlocking your Mac".into(),
    )
    .child(detail_text(
        "This phone makes a key that never leaves it. Your Mac then unlocks for a task only \
             after you check that task here with your fingerprint, face or PIN."
            .into(),
    ))
    .child(answers(store, approval, "Use this phone", None))
}

/// Approve one unlock.
pub fn unlock(store: Store, approval: &Approval, message: String) -> View {
    let Some(asked) = read_message(&message) else {
        return frame(store, approval, "Unlock your Mac".into())
            .child(status_message(
                "This request can't be read in full, so it can't be approved.",
                Tone::Danger,
            ))
            .child(deny(store, approval));
    };
    let fact = |name: &'static str, value: String| {
        view().gap_1().child(ui::meta(name)).child(
            text(value)
                .selectable(true)
                .text_size(px(ui::fit::body()))
                .text_color(colors::TEXT),
        )
    };
    frame(store, approval, "Unlock your Mac for this task?".into())
        .child(
            ui::inset()
                .gap_3()
                .child(fact("Task", asked.text.task))
                .child(fact("Apps it may use", asked.text.apps.join(", "))),
        )
        .child(detail_text(
            "The screen stays covered, and the Mac locks again when the task ends or someone \
             touches it."
                .into(),
        ))
        .child(answers(store, approval, "Approve unlock", Some(message)))
}

fn deny(store: Store, approval: &Approval) -> View {
    let id = approval.id.clone();
    view().child(
        ui::action("Deny", move || {
            store.resolve_clicked(AnswerSurface::Card, &id, ApprovalDecision::Deny);
        })
        .when(ui::touch(), |b| b.w_full()),
    )
}

/// The card's answers, where this device can give them, and how far it is.
fn answers(
    store: Store,
    approval: &Approval,
    allow: &'static str,
    message: Option<String>,
) -> View {
    let supported = signal(None::<bool>);
    spawn(async move {
        let yes = link::unlock::supported().await;
        let _ = supported.try_set(Some(yes));
    });
    let signs = message.is_some();
    let id = approval.id.clone();
    let asked = message.clone();
    let stage = {
        let id = id.clone();
        move || store.unlock_stage(&id)
    };
    let allow = dynamic(move || {
        let (id, message) = (id.clone(), message.clone());
        if supported.get()? && (!signs || link::unlock::has_key()) {
            let done = match store.unlock_stage(&id) {
                Some(UnlockStage::Checking | UnlockStage::Enroll(_)) => true,
                Some(UnlockStage::Sent(sent)) => Some(sent) == message,
                _ => false,
            };
            return (!done).then(|| {
                view().child(
                    ui::submit(allow, move || store.allow_unlock(&id, message.clone()))
                        .when(ui::touch(), |b| b.w_full()),
                )
            });
        }
        Some(status_message(
            if signs {
                "Approve this on the phone you set up for it."
            } else {
                "Open app.aidaemon.ai in your phone's browser to set it up. The phone needs a \
                 fingerprint, face or PIN lock."
            },
            Tone::Neutral,
        ))
    });
    let progress = dynamic(move || {
        Some(match stage()? {
            UnlockStage::Checking => {
                status_message("Waiting for your phone's check…", Tone::Accent)
            }
            UnlockStage::Sent(sent) if Some(&sent) != asked.as_ref() => status_message(
                "Your Mac did not accept that. Try again on the phone you set up for it.",
                Tone::Danger,
            ),
            UnlockStage::Sent(_) => status_message("Approval sent to your Mac", Tone::Success),
            UnlockStage::Failed(why) => status_message(why, Tone::Danger),
            UnlockStage::Enroll(code) => {
                let command = enroll_command(&code);
                view()
                    .gap_1()
                    .child(detail_text(
                        "Run this in Terminal on your Mac and enter your Mac password. Copy it \
                         from this phone only: it names this phone's key."
                            .into(),
                    ))
                    .child(ui::inset().child(ui::code(command.clone()).selectable(true)))
                    .child(
                        view().child(
                            ui::action("Copy command", move || {
                                drop(set_clipboard_text(command.clone()));
                                store.say("Copied the command");
                            })
                            .when(ui::touch(), |b| b.w_full()),
                        ),
                    )
            }
        })
    });
    view()
        .gap_2()
        .child(progress)
        .child(allow)
        .child(deny(store, approval))
        .child(ui::meta(
            expires(approval.expires_at_ms).unwrap_or_default(),
        ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_command_to_enroll_carries_the_phones_code() {
        assert_eq!(
            super::enroll_command("0a1b-2c3d-4e5f-6071"),
            "sudo /Library/PrivilegedHelperTools/aidaemon-unlock-guard enroll \"$(id -u)\" \
             \"$(cat ~/.aidaemon/unlock-phone-key)\" 0a1b-2c3d-4e5f-6071"
        );
    }
}
