//! Unlocking the Mac from a phone: the switch that makes the phone's key,
//! and the card for one unlock. What a card asks for is read from the very
//! bytes the phone signs; the daemon's own words about it are not shown,
//! since a program on the Mac could have written them.

use aidaemon_client_core::unlock::read_message;
use aidaemon_client_protocol::{Approval, ApprovalDecision, LockedUse};
use nsh_core::prelude::*;

use super::approvals::{detail_text, expires, frame};
use crate::link;
use crate::store::{AnswerSurface, Store, UnlockKey, UnlockStage};
use crate::ui::{self, Tone, colors, status_message};

/// The General tab's row for using the Mac while it is locked. Only a phone
/// turns it on, since its key is what approves each time.
pub fn locked_use_row(store: Store, now: &LockedUse) -> View {
    let supported = signal(false);
    spawn(async move {
        let yes = ui::touch() && link::unlock::supported().await;
        let _ = supported.try_set(yes);
    });
    let LockedUse {
        on,
        waiting,
        error,
        outdated,
    } = now.clone();
    let title = "Use this Mac while it's locked";
    let words = view()
        .flex_1()
        .min_w(px(0.0))
        .gap_1()
        .child(
            text(title)
                .text_size(px(ui::fit::body()))
                .font_weight(FontWeight::MEDIUM),
        )
        .child(
            ui::meta(
                "When a task needs it, your phone asks you first, each time. The screen stays \
                 covered, and the Mac locks again after the task.",
            )
            .number_of_lines(4),
        );
    let control = dynamic(move || {
        (on || waiting || supported.get()).then(|| {
            view().child(ui::switch_only(
                title,
                move || on || waiting,
                move |next: bool| {
                    if next {
                        store.turn_on_locked_use();
                    } else {
                        store.turn_off_locked_use();
                    }
                },
            ))
        })
    });
    let progress = dynamic(move || {
        let key = store.unlock_key();
        Some(match key {
            Some(UnlockKey::Checking) => {
                status_message("Waiting for your phone's check…", Tone::Accent)
            }
            Some(UnlockKey::Made(code)) if waiting => view()
                .gap_2()
                .child(status_message(
                    "Enter your password in the window on your Mac, only if it shows this code:",
                    Tone::Accent,
                ))
                .child(ui::inset().child(ui::code(code).selectable(true))),
            _ if waiting => {
                status_message("Your Mac is asking for your password there", Tone::Accent)
            }
            Some(UnlockKey::Failed(why)) if !on => status_message(why, Tone::Danger),
            _ => match &error {
                Some(why) => status_message(why.clone(), Tone::Danger),
                None if on || supported.get() => return None,
                None => status_message(
                    "Turn this on from your phone: open app.aidaemon.ai there, then Settings.",
                    Tone::Neutral,
                ),
            },
        })
    });
    view()
        .p_3()
        .gap_2()
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_3()
                .child(words)
                .child(control),
        )
        .child(progress)
        .when(on && outdated && !waiting, |row| {
            row.child(
                view()
                    .flex_row()
                    .items_center()
                    .gap_3()
                    .child(view().flex_1().min_w(px(0.0)).child(status_message(
                        "Update available. Your Mac will ask for its password.",
                        Tone::Accent,
                    )))
                    .child(ui::action("Update", move || store.update_locked_use())),
            )
        })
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
        .child(answers(store, approval, message))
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
fn answers(store: Store, approval: &Approval, message: String) -> View {
    let supported = signal(None::<bool>);
    spawn(async move {
        let yes = link::unlock::supported().await;
        let _ = supported.try_set(Some(yes));
    });
    let id = approval.id.clone();
    let asked = message.clone();
    let stage = {
        let id = id.clone();
        move || store.unlock_stage(&id)
    };
    let allow = dynamic(move || {
        let (id, message) = (id.clone(), message.clone());
        if supported.get()? && link::unlock::has_key() {
            let done = match store.unlock_stage(&id) {
                Some(UnlockStage::Checking) => true,
                Some(UnlockStage::Sent(sent)) => sent == message,
                _ => false,
            };
            return (!done).then(|| {
                view().child(
                    ui::submit("Approve unlock", move || {
                        store.allow_unlock(&id, message.clone())
                    })
                    .when(ui::touch(), |b| b.w_full()),
                )
            });
        }
        Some(status_message(
            "Approve this on the phone you set up for it.",
            Tone::Neutral,
        ))
    });
    let progress = dynamic(move || {
        Some(match stage()? {
            UnlockStage::Checking => {
                status_message("Waiting for your phone's check…", Tone::Accent)
            }
            UnlockStage::Sent(sent) if sent != asked => status_message(
                "Your Mac did not accept that. Try again on the phone you set up for it.",
                Tone::Danger,
            ),
            UnlockStage::Sent(_) => status_message("Approval sent to your Mac", Tone::Success),
            UnlockStage::Failed(why) => status_message(why, Tone::Danger),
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
