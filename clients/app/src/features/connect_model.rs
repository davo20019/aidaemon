//! Connecting a model where a conversation needs one: a notice above the
//! composer with "Connect a model", which opens the model step of first-run
//! setup as the page's content (in the conversation's place, with Back)
//! against the running daemon (protocol 1.68). Never shown in a
//! coding-agent conversation or a terminal; gone as soon as any device
//! connects a model.

use aidaemon_client_protocol::SetupAction;
use nsh_core::prelude::*;

use crate::store::Store;
use crate::ui::{self, Size, Tone, Variant, btn};

/// What a device that may not connect a model is told.
pub const MAY_NOT_CONNECT: &str = "The owner connects a model from their computer, or from a \
                                   phone that may answer every approval.";

/// What the notice says.
pub const NEEDS_MODEL: &str = "AIDaemon needs a model to answer here.";

/// The notice over the composer. `session`: the conversation (`None`: a
/// new one). Its button opens [`step_page`] in the page's place.
pub fn panel(store: Store, session: Option<String>) -> View {
    let needed = computed(move || store.needs_model(session.as_deref()));
    view().child(when(
        move || needed.get(),
        move || {
            notice(
                store,
                NEEDS_MODEL,
                "Connect one, or set this conversation to a coding agent.",
            )
            .child(when(
                move || !store.connect_open() && !store.model_setup_forbidden(),
                move || {
                    view().flex_row().child(btn(
                        "Connect a model",
                        Variant::Primary,
                        Size::Sm,
                        move || store.open_connect(true),
                    ))
                },
            ))
        },
    ))
}

/// The model step as the page's content, with a way back to the
/// conversation. It scrolls, as setup's own page does.
pub fn step_page(store: Store) -> View {
    view()
        .flex_1()
        .min_h(px(0.0))
        .test_id("connect-model-step")
        .child(view().flex_row().px_4().pt_3().child(btn(
            "Back to the conversation",
            Variant::Ghost,
            Size::Sm,
            move || store.open_connect(false),
        )))
        .child(crate::features::setup::model_step(
            store,
            crate::features::setup::LIVE,
        ))
}

/// Settings' models with none connected: the notice, and the model step in
/// the page (Settings scrolls).
pub fn settings_panel(store: Store) -> View {
    let open = signal(false);
    view().child(when(
        move || !store.model_connected(),
        move || {
            view()
                .w_full()
                .gap_3()
                .child(
                    notice(
                        store,
                        "No model is connected.",
                        "Terminals and coding agents work without one; a chat with AIDaemon \
                         needs one.",
                    )
                    .child(when(
                        move || !open.get() && !store.model_setup_forbidden(),
                        move || {
                            view().flex_row().child(btn(
                                "Connect a model",
                                Variant::Primary,
                                Size::Sm,
                                move || {
                                    open.set(true);
                                    store.model_setup_step(SetupAction::Detect);
                                },
                            ))
                        },
                    )),
                )
                .child(when(
                    move || open.get() && !store.model_setup_forbidden(),
                    move || crate::features::setup::model_step(store, crate::features::setup::LIVE),
                ))
        },
    ))
}

/// The card: what is missing, and who may connect one when this device
/// may not.
fn notice(store: Store, words: &'static str, detail: &'static str) -> View {
    ui::surface()
        .w_full()
        .p_3()
        .gap_2()
        .test_id("connect-model")
        .child(ui::banner(words, Tone::Info))
        .child(text(detail))
        .child(when(
            move || store.model_setup_forbidden(),
            || text(MAY_NOT_CONNECT),
        ))
}

/// The first screen with no model and no conversation yet: what works
/// without one first (a terminal, a coding agent), then a chat with
/// AIDaemon, which needs a model.
pub fn first_screen(store: Store) -> View {
    // Which coding agents are ready, read once the screen is up.
    spawn(async move { store.refresh_models() });
    let agents = computed(move || {
        store
            .model_options()
            .ready()
            .map(|options| {
                options
                    .agents
                    .iter()
                    .map(|agent| agent.name.clone())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    });
    view()
        .w_full()
        .items_center()
        .gap_2()
        .test_id("no-model-start")
        .child(view().flex_row().items_center().gap_3().child(btn(
            "Open a terminal",
            Variant::Outline,
            Size::Md,
            move || store.place_terminal(),
        )))
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_3()
                .child(btn(
                    "Work with a coding agent",
                    Variant::Outline,
                    Size::Md,
                    move || store.place_new(true),
                ))
                .child(dynamic(move || {
                    let names = agents.get();
                    (!names.is_empty()).then(|| untracked(move || text(names.join(", "))))
                })),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_3()
                .child(btn(
                    "Chat with AIDaemon",
                    Variant::Ghost,
                    Size::Md,
                    move || store.place_new(false),
                ))
                .child(ui::section_label("needs a model")),
        )
}
