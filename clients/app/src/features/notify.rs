//! Telling the owner an approval or an agent's question is waiting, or a
//! reply finished, while
//! they look elsewhere: a note in the app when it is in front, else a
//! system notification per new approval (closed once it is answered
//! anywhere), and the waiting count on the app's icon. Pressing a
//! notification brings that approval into view.

use std::collections::BTreeSet;

use nsh_core::notifications::{Notification, NotificationPermission};
use nsh_core::platform::Lifecycle;
use nsh_core::prelude::*;

use crate::store::Store;

const PREFIX: &str = "approval:";

/// Start watching; lives as long as its caller (the shell).
pub fn approvals(store: Store) {
    let seen = stored(BTreeSet::<String>::new());
    let asked = stored(false);
    effect(move || {
        let waiting = store.approvals();
        untracked(|| {
            set_badge(u32::try_from(waiting.len()).unwrap_or(u32::MAX));
            let ids: BTreeSet<String> = waiting.iter().map(|a| a.id.clone()).collect();
            // Answered here or elsewhere: its notification goes.
            for gone in seen.with(|s| s.difference(&ids).cloned().collect::<Vec<_>>()) {
                close_notification(format!("{PREFIX}{gone}"));
                store.withdraw_note(crate::store::approval_note(&gone));
            }
            let new: Vec<_> = waiting
                .into_iter()
                .filter(|a| !seen.with(|s| s.contains(&a.id)))
                .collect();
            seen.with(|s| *s = ids);
            if new.is_empty() {
                return;
            }
            // In front, but elsewhere: a note in the app, not the system's.
            if lifecycle() == Lifecycle::Active {
                if let Some(approval) = new.iter().find(|a| !on_screen(store, &a.session_id)) {
                    store.say_about(
                        format!(
                            "Needs you in {}: {}",
                            store.title(&approval.session_id),
                            approval.summary
                        ),
                        crate::store::approval_note(&approval.id),
                    );
                }
                return;
            }
            let first_ask = !asked.replace(true);
            spawn(async move {
                let permission = if first_ask {
                    request_notification_permission().await
                } else {
                    notification_permission().await
                };
                if permission != NotificationPermission::Granted {
                    return;
                }
                // A system notification shows on a locked screen: it names
                // the conversation, never what is asked (a command, a
                // file's contents), which the app shows once opened.
                for approval in new {
                    let body = format!("In {} · tap to review", store.title(&approval.session_id));
                    let _ = show_notification(Notification::new(
                        format!("{PREFIX}{}", approval.id),
                        "Approval needed".to_owned(),
                        body,
                    ))
                    .await;
                }
            });
        });
    });
    // A press brings that approval into view.
    spawn(async move {
        loop {
            let id = next_notification_press().await;
            // No notifications here: nothing will ever be pressed.
            if id.is_empty() {
                break;
            }
            if let Some(approval) = id.strip_prefix(PREFIX) {
                store.show_approval(approval);
            } else if let Some(session) = id.strip_prefix(REPLY) {
                store.select(Some(session.to_owned()));
            } else if let Some(question) = id.strip_prefix(QUESTION) {
                // Its conversation, where its card holds the answers.
                if let Some(session) = question.split('#').next() {
                    store.select(Some(session.to_owned()));
                }
            }
        }
    });
}

const REPLY: &str = "reply:";
const QUESTION: &str = "question:";

/// An agent asked the owner a question (typed, through its team) while
/// they look elsewhere: a missed question is what most often stalls a team.
/// Like an approval: a note in the app when it is in front, else a system
/// notification that names the conversation, never the question (it shows
/// on a locked screen), closed once it is answered anywhere.
pub fn questions(store: Store) {
    let seen = stored(BTreeSet::<String>::new());
    effect(move || {
        let open = store.open_questions();
        untracked(|| {
            let ids: BTreeSet<String> = open
                .iter()
                .map(|(session, key, _)| format!("{session}#{key}"))
                .collect();
            // Only a question asked while connected is news: what was open
            // when the app started is in sight on its card.
            let live: BTreeSet<String> = open
                .iter()
                .filter(|(_, _, live)| *live)
                .map(|(session, key, _)| format!("{session}#{key}"))
                .collect();
            for gone in seen.with(|s| s.difference(&ids).cloned().collect::<Vec<_>>()) {
                close_notification(format!("{QUESTION}{gone}"));
            }
            let new: Vec<String> = ids
                .iter()
                .filter(|id| live.contains(*id) && !seen.with(|s| s.contains(*id)))
                .cloned()
                .collect();
            seen.with(|s| *s = ids);
            if new.is_empty() {
                return;
            }
            let session_of = |id: &str| id.split('#').next().unwrap_or_default().to_owned();
            if lifecycle() == Lifecycle::Active {
                if let Some(id) = new.iter().find(|id| !on_screen(store, &session_of(id))) {
                    store.say(format!("Needs you in {}", store.title(&session_of(id))));
                }
                return;
            }
            spawn(async move {
                if notification_permission().await != NotificationPermission::Granted {
                    return;
                }
                for id in new {
                    let body = format!("In {} · tap to answer", store.title(&session_of(&id)));
                    let _ = show_notification(Notification::new(
                        format!("{QUESTION}{id}"),
                        "Question for you".to_owned(),
                        body,
                    ))
                    .await;
                }
            });
        });
    });
}

/// Long or background work that finished while the app is in the
/// background: "Done: …". Pressing it opens that conversation. While the
/// app is in front nothing is said: the conversation's unread dot and its
/// run row already show it.
pub fn replies(store: Store) {
    effect(move || {
        let Some((session, _)) = store.finished() else {
            return;
        };
        untracked(|| {
            if lifecycle() == Lifecycle::Active {
                return;
            }
            let title = store.title(&session);
            spawn(async move {
                if notification_permission().await != NotificationPermission::Granted {
                    return;
                }
                let _ = show_notification(Notification::new(
                    format!("{REPLY}{session}"),
                    format!("Done: {title}"),
                    "Finished. Tap to read the reply.".to_owned(),
                ))
                .await;
            });
        });
    });
}

/// Whether `session`'s conversation is what the owner is looking at.
fn on_screen(store: Store, session: &str) -> bool {
    store.page() == crate::store::Page::Conversation && store.selected().as_deref() == Some(session)
}
