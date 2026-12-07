//! Components chosen by what they do, not how they look, so every screen
//! looks and reads the same way. A screen says "this is a lone action",
//! "this goes somewhere", "this is metadata", "this failed": the look follows
//! from here (`DESIGN.md`, "Which button", "Text roles", "States").
//! `features_follow_roles` (tests below) keeps screens from styling these by
//! hand again.

use nsh_core::prelude::*;

use super::controls::{Glyph, Size, Variant, banner, btn, icon, nav_btn, working};
use super::theme::{Tone, colors, fit};

/// Words the app says the same way everywhere.
pub mod copy {
    /// Run a failed thing again.
    pub const TRY_AGAIN: &str = "Try again";
    /// Put off an offer for later.
    pub const NOT_NOW: &str = "Not now";
    /// Unfold the rest of something long.
    pub const SHOW_MORE: &str = "Show more";
    /// Fold it back.
    pub const SHOW_LESS: &str = "Show less";
    /// A run or agent waits on the owner (a state's word).
    pub const NEEDS_YOU: &str = "Needs you";
    /// What waits is an approval (a sentence).
    pub const WAITING_FOR_APPROVAL: &str = "Waiting for your approval";

    /// `parts` on one line, " · " between them, empty parts left out. A
    /// part written to stand alone in sentence case ("Uses your
    /// subscription") goes in through [`fragment`] so it reads right after a
    /// dot; names keep their capitals.
    pub fn line(parts: &[&str]) -> String {
        parts
            .iter()
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join(" · ")
    }

    /// Words written to start a line ("Uses your subscription"), to follow
    /// a dot instead ("uses your subscription"). Only for words the caller
    /// knows are a sentence's, never a name.
    pub fn fragment(words: &str) -> String {
        let mut chars = words.chars();
        match chars.next() {
            Some(first) => first.to_lowercase().chain(chars).collect(),
            None => String::new(),
        }
    }
}

// ----- A window's room -----------------------------------------------------

/// What a window has room for beside the page, by its width. The one place
/// that decides it: the shell lays the panes out from it, and the store
/// opens and closes them by it, so a pane is never "open" somewhere the
/// window does not show it. A pane with no room beside the page is a drawer
/// over it (`kit::drawer`), opened from the page's header and closed back
/// to the page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Room {
    /// A phone: the page alone. The list and the details are drawers.
    Narrow,
    /// A small laptop, a tablet: the list beside the page, the details a
    /// drawer.
    Medium,
    /// The list and the details beside the page.
    Wide,
}

impl Room {
    /// From this width the list sits beside the page.
    pub const LIST_BESIDE: f32 = 760.0;
    /// From this width the details sit beside the page too.
    pub const DETAILS_BESIDE: f32 = 1180.0;

    /// The room of a window `width` points wide.
    pub fn of(width: f32) -> Self {
        if width >= Self::DETAILS_BESIDE {
            Self::Wide
        } else if width >= Self::LIST_BESIDE {
            Self::Medium
        } else {
            Self::Narrow
        }
    }

    /// The room of this window now (tracked: reruns as it is resized).
    pub fn now() -> Self {
        Self::of(window().width.0)
    }

    /// The list (the sidebar) is beside the page, not a drawer.
    pub fn list_beside(self) -> bool {
        self != Self::Narrow
    }

    /// The details are beside the page, not a drawer.
    pub fn details_beside(self) -> bool {
        self == Self::Wide
    }
}

// ----- Buttons -------------------------------------------------------------

/// A lone action in content: framed by a line, so on touch (no hover) it
/// never reads as a label.
pub fn action(
    label: impl Into<SharedString>,
    on_press: impl Fn() + 'static,
) -> nsh_base::ButtonElement {
    btn(label, Variant::Outline, Size::Sm, on_press)
}

/// The one main action of a form or step (one per view).
pub fn submit(
    label: impl Into<SharedString>,
    on_press: impl Fn() + 'static,
) -> nsh_base::ButtonElement {
    btn(label, Variant::Primary, Size::Sm, on_press)
}

/// A form's main action that shows only once there is something to do
/// (a field differs from what is saved, a key was typed): never a filled
/// button that does nothing, nor a greyed one on an empty form.
pub fn submit_when(
    label: &'static str,
    ready: impl Fn() -> bool + Copy + 'static,
    on_press: impl Fn() + Clone + 'static,
) -> View {
    view().child(when(ready, move || submit(label, on_press.clone())))
}

/// An action inside a row of controls (the bar under a reply, a list row's
/// actions) or beside a primary (Cancel next to Save): quiet, as its row
/// already says these are actions.
pub fn row_action(
    label: impl Into<SharedString>,
    on_press: impl Fn() + 'static,
) -> nsh_base::ButtonElement {
    btn(label, Variant::Ghost, Size::Sm, on_press)
}

/// Goes to another view in the app: its words and a chevron.
pub fn go(
    label: impl Into<SharedString>,
    on_press: impl Fn() + 'static,
) -> nsh_base::ButtonElement {
    nav_btn(label, Glyph::Chevron, on_press)
}

/// Opens a website: its words and the external glyph, `https:` only.
pub fn web_link(label: impl Into<SharedString>, url: impl Into<String>) -> nsh_base::ButtonElement {
    let url = url.into();
    nav_btn(label, Glyph::External, move || {
        crate::features::links::open_https(url.clone())
    })
}

/// Something that cannot be undone (remove, forget, end, delete): a lone
/// action that asks first, in the platform's alert, naming what goes
/// (`title`, "Forget “editor”?"), what follows (`detail`) and the
/// destructive answer (`confirm`, "Forget").
pub fn destructive(
    label: impl Into<SharedString>,
    title: impl Fn() -> String + 'static,
    detail: impl Fn() -> String + 'static,
    confirm: &'static str,
    then: impl Fn() + Clone + 'static,
) -> nsh_base::ButtonElement {
    btn(label, Variant::Outline, Size::Sm, move || {
        let then = then.clone();
        super::kit::confirm(title(), detail(), confirm, then);
    })
}

/// One of a list row's actions, for [`row_actions`].
#[derive(Clone)]
pub struct RowAction {
    label: SharedString,
    run: std::rc::Rc<dyn Fn()>,
    /// It cannot be undone: asks first, as [`destructive`] does.
    asks: Option<std::rc::Rc<Ask>>,
}

struct Ask {
    title: String,
    detail: String,
    confirm: &'static str,
}

impl RowAction {
    /// A quiet action ([`row_action`]).
    pub fn new(label: impl Into<SharedString>, run: impl Fn() + 'static) -> Self {
        Self {
            label: label.into(),
            run: std::rc::Rc::new(run),
            asks: None,
        }
    }

    /// Something that cannot be undone ([`destructive`]): asks `title`,
    /// with `detail`, and runs on `confirm`.
    pub fn destructive(
        label: impl Into<SharedString>,
        title: impl Into<String>,
        detail: impl Into<String>,
        confirm: &'static str,
        run: impl Fn() + 'static,
    ) -> Self {
        Self {
            label: label.into(),
            run: std::rc::Rc::new(run),
            asks: Some(std::rc::Rc::new(Ask {
                title: title.into(),
                detail: detail.into(),
                confirm,
            })),
        }
    }

    fn press(&self) {
        let run = self.run.clone();
        match &self.asks {
            Some(ask) => super::kit::confirm(
                ask.title.clone(),
                ask.detail.clone(),
                ask.confirm,
                move || run(),
            ),
            None => run(),
        }
    }
}

/// A list row's actions: side by side where the window has room, and
/// behind one More button while `narrow` holds (a phone), so the row's
/// name keeps the width instead of three buttons. `about` names the row
/// for screen readers ("Options for files").
pub fn row_actions(
    about: impl Into<SharedString>,
    narrow: impl Fn() -> bool + Copy + 'static,
    actions: Vec<RowAction>,
) -> View {
    let about: SharedString = about.into();
    let wide = actions.clone();
    let in_menu = actions;
    view()
        .child(when(
            move || !narrow(),
            move || {
                let mut row = view().flex_row().items_center().gap_1();
                for action in wide.iter().cloned() {
                    let label = action.label.clone();
                    row = row.child(if action.asks.is_some() {
                        btn(label, Variant::Outline, Size::Sm, move || action.press())
                    } else {
                        row_action(label, move || action.press())
                    });
                }
                row
            },
        ))
        .child(when(narrow, move || {
            super::kit::press_menu(
                Glyph::More,
                about.clone(),
                in_menu
                    .iter()
                    .cloned()
                    .map(|action| {
                        let label = action.label.clone();
                        super::kit::MenuAction::new(label, move || action.press())
                    })
                    .collect(),
            )
        }))
}

// ----- Text by role --------------------------------------------------------

/// Metadata: times, counts, sizes, a row's second line. 13 on touch, 11
/// elsewhere; digits that change keep their width.
pub fn meta(words: impl IntoReactive<SharedString>) -> Text {
    text(words)
        .tabular_nums()
        .text_size(px(fit::meta()))
        .text_color(colors::FAINT)
}

/// A field's caption, above it.
pub fn caption(words: impl IntoReactive<SharedString>) -> Text {
    text(words)
        .text_size(px(fit::meta()))
        .font_weight(FontWeight::MEDIUM)
        .text_color(colors::MUTED)
}

/// A labelled line across the transcript: a day, or the agent that leads
/// the conversation from here.
pub fn transcript_break(label: impl IntoReactive<SharedString>) -> View {
    view()
        .flex_row()
        .items_center()
        .gap_3()
        .py_1()
        .child(view().flex_1().h(px(1.0)).bg(colors::LINE))
        .child(
            text(label)
                .role(AccessibilityRole::Header)
                .text_size(px(fit::meta()))
                .font_weight(FontWeight::MEDIUM)
                .text_color(colors::FAINT),
        )
        .child(view().flex_1().h(px(1.0)).bg(colors::LINE))
}

/// Words neither the owner nor this conversation's agent wrote (another
/// conversation's lead): under a line that says whose they are, set off by
/// a rule at the left, so they never read as the agent's own reply.
pub fn quoted(whose: impl IntoReactive<SharedString>, words: impl IntoElement) -> View {
    view().w_full().gap_1().child(meta(whose)).child(
        view()
            .w_full()
            .pl_3()
            .border_l_1()
            .border_color(colors::BORDER)
            .child(words),
    )
}

/// Helper text under a control or in a card: what it does, why.
pub fn note(words: impl IntoReactive<SharedString>) -> Text {
    text(words)
        .text_size(px(fit::small()))
        .text_color(colors::MUTED)
}

/// A card's or form's own title (a page's sections take `section_label`).
pub fn card_title(words: impl IntoReactive<SharedString>) -> Text {
    text(words)
        .role(AccessibilityRole::Header)
        .text_size(px(fit::body()))
        .font_weight(FontWeight::MEDIUM)
        .text_color(colors::TEXT)
}

// ----- States --------------------------------------------------------------

/// Reading or working: the animated dots and what it is doing, in words
/// with no ellipsis ("Reading memories"); the dots say it goes on.
pub fn loading(label: impl IntoReactive<SharedString>) -> View {
    working(label)
}

/// A one-line empty state inside a list or card ("No paired devices"),
/// no full stop. A whole page's empty state takes `empty`.
pub fn empty_line(words: impl IntoReactive<SharedString>) -> Text {
    text(words)
        .text_size(px(fit::small()))
        .text_color(colors::FAINT)
}

/// A read or step that failed: what went wrong, and "Try again" when it
/// can be.
pub fn failed(
    why: impl IntoReactive<SharedString>,
    retry: Option<Box<dyn Fn() + 'static>>,
) -> View {
    let mut row = view().w_full().gap_1().child(banner(why, Tone::Danger));
    if let Some(retry) = retry {
        row = row.child(action(copy::TRY_AGAIN, retry).self_start());
    }
    row
}

// ----- Agent work ----------------------------------------------------------

/// Where a coding agent's work stands, the one vocabulary for it in every
/// place it shows (run rows, a team's lanes, the Agents tab, a run's view).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkState {
    Queued,
    Working,
    NeedsYou,
    /// Waiting on another agent or the board.
    Waiting,
    OutOfUsage,
    Finished,
    Failed,
    Stopped,
    StoppedByYou,
}

impl WorkState {
    /// Its glyph and colour: working accent, needs you amber, finished
    /// green, failed red, stopped faint (never amber: that is "needs you").
    pub fn mark(self) -> (Glyph, AdaptiveColor) {
        match self {
            Self::Queued => (Glyph::Clock, colors::FAINT),
            Self::Working => (Glyph::Work, colors::ACCENT),
            Self::NeedsYou => (Glyph::Approval, colors::WARNING),
            Self::Waiting => (Glyph::Clock, colors::MUTED),
            Self::OutOfUsage => (Glyph::Clock, colors::WARNING),
            Self::Finished => (Glyph::Check, colors::SUCCESS),
            Self::Failed => (Glyph::Warning, colors::DANGER),
            Self::Stopped | Self::StoppedByYou => (Glyph::Stop, colors::FAINT),
        }
    }

    /// Its tone, for a badge or status line.
    pub fn tone(self) -> Tone {
        match self {
            Self::Working => Tone::Accent,
            Self::NeedsYou | Self::OutOfUsage => Tone::Warning,
            Self::Finished => Tone::Success,
            Self::Failed => Tone::Danger,
            Self::Queued | Self::Waiting | Self::Stopped | Self::StoppedByYou => Tone::Neutral,
        }
    }

    /// Its word, sentence case ("Working"); after a "·" a line lowercases it.
    pub fn word(self) -> &'static str {
        match self {
            Self::Queued => "Waiting to start",
            Self::Working => "Working",
            Self::NeedsYou => copy::NEEDS_YOU,
            Self::Waiting => "Waiting",
            Self::OutOfUsage => "Out of usage",
            Self::Finished => "Finished",
            Self::Failed => "Failed",
            Self::Stopped => "Stopped",
            Self::StoppedByYou => "Stopped by you",
        }
    }

    /// Its mark as a glyph view.
    pub fn icon(self) -> View {
        let (glyph, color) = self.mark();
        icon(glyph).text_color(color)
    }
}

/// What a working run is doing now, from its step's typed kind (never its
/// words): the one mark for it on every run row. Each kind's glyph has a
/// moving part that says the work (lines read in turn, a cursor blinking,
/// typing dots), and motion stops where the system asks for less of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activity {
    Read,
    Search,
    Write,
    Run,
    Web,
    /// Talking to other agents or conversations.
    Talk,
    /// Handing work to another agent or a helper.
    HandOff,
    Plan,
    /// Blocked on another agent, another conversation or a free slot.
    Wait,
    /// Working, at nothing a kind says.
    Busy,
}

impl Activity {
    /// The mark for a running run's step of `kind`.
    pub fn of(kind: aidaemon_client_protocol::RunStepKind) -> Self {
        use aidaemon_client_protocol::RunStepKind as K;
        match kind {
            K::Read => Self::Read,
            K::Search => Self::Search,
            K::Edit => Self::Write,
            K::Run => Self::Run,
            K::Fetch => Self::Web,
            K::Coordinate => Self::Talk,
            K::Delegate | K::HandOff => Self::HandOff,
            K::Plan => Self::Plan,
            K::Wait => Self::Wait,
            K::Other | K::Unknown => Self::Busy,
        }
    }

    /// Its colour: the working accent, a wait the quieter muted.
    fn color(self) -> AdaptiveColor {
        match self {
            Self::Wait => colors::MUTED,
            _ => colors::ACCENT,
        }
    }

    /// A terminal's one-character mark for it.
    fn symbol(self) -> &'static str {
        match self {
            Self::Read => "≡",
            Self::Search => "⌕",
            Self::Write => "✎",
            Self::Run => "›",
            Self::Web => "◍",
            Self::Talk => "…",
            Self::HandOff => "→",
            Self::Plan => "☰",
            Self::Wait => "◷",
            Self::Busy => "◎",
        }
    }

    /// Its still part and its moving parts (24-unit shapes, each with the
    /// motion it runs and its delay in ms).
    fn layers(self) -> (&'static str, Vec<(&'static str, KeyframeAnimation)>) {
        let pulse = |ms: f32, delay: f32| {
            KeyframeAnimation::new(Keyframes::Pulse)
                .duration(ms)
                .delay(delay)
        };
        let turn = |ms: f32| KeyframeAnimation::new(Keyframes::Spin).duration(ms);
        match self {
            // An open book whose lines brighten in turn, left page to right.
            Self::Read => (
                r#"<path d="M2 4h6a4 4 0 0 1 4 4v13a3 3 0 0 0-3-3H2z"/><path d="M22 4h-6a4 4 0 0 0-4 4v13a3 3 0 0 1 3-3h7z"/>"#,
                vec![
                    (r#"<path d="M5 9h3"/>"#, pulse(1600.0, 0.0)),
                    (r#"<path d="M5 13h3"/>"#, pulse(1600.0, 200.0)),
                    (r#"<path d="M16 9h3"/>"#, pulse(1600.0, 400.0)),
                    (r#"<path d="M16 13h3"/>"#, pulse(1600.0, 600.0)),
                ],
            ),
            // A lens that sends out a ring: looking.
            Self::Search => (
                r#"<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>"#,
                vec![(
                    r#"<circle cx="12" cy="12" r="3"/>"#,
                    KeyframeAnimation::new(Keyframes::Ping).duration(1600.0),
                )],
            ),
            // A pen tapping down on the line it writes.
            Self::Write => (
                r#"<path d="M4 21h10"/>"#,
                vec![(
                    r#"<path d="M15.5 3.5a2.1 2.1 0 0 1 3 3L8 17l-4 1 1-4Z"/>"#,
                    KeyframeAnimation::new(Keyframes::Bounce).duration(900.0),
                )],
            ),
            // A prompt with a blinking cursor.
            Self::Run => (
                r#"<path d="m4 17 6-6-6-6"/>"#,
                vec![(r#"<path d="M12 19h8"/>"#, pulse(1000.0, 0.0))],
            ),
            // A globe whose meridian turns.
            Self::Web => (
                r#"<circle cx="12" cy="12" r="10"/><path d="M2 12h20"/>"#,
                vec![(
                    r#"<path d="M12 2a15 15 0 0 1 4 10 15 15 0 0 1-4 10 15 15 0 0 1-4-10 15 15 0 0 1 4-10z"/>"#,
                    turn(4000.0),
                )],
            ),
            // A speech bubble with typing dots.
            Self::Talk => (
                r#"<path d="M7.9 20A9 9 0 1 0 4 16.1L2 22Z"/>"#,
                vec![
                    (r#"<path d="M8 12h.01"/>"#, pulse(1200.0, 0.0)),
                    (r#"<path d="M12 12h.01"/>"#, pulse(1200.0, 200.0)),
                    (r#"<path d="M16 12h.01"/>"#, pulse(1200.0, 400.0)),
                ],
            ),
            // An arrow going into another's box.
            Self::HandOff => (
                r#"<rect x="13" y="5" width="9" height="14" rx="2"/>"#,
                vec![(r#"<path d="M2 12h8m-3-3 3 3-3 3"/>"#, pulse(1200.0, 0.0))],
            ),
            // A list whose ticks come and go.
            Self::Plan => (
                r#"<path d="M13 6h8M13 12h8M13 18h8"/>"#,
                vec![
                    (r#"<path d="m3 6 2 2 4-4"/>"#, pulse(1500.0, 0.0)),
                    (r#"<path d="m3 12 2 2 4-4"/>"#, pulse(1500.0, 250.0)),
                    (r#"<path d="m3 18 2 2 4-4"/>"#, pulse(1500.0, 500.0)),
                ],
            ),
            // A clock whose hand goes round.
            Self::Wait => (
                r#"<circle cx="12" cy="12" r="10"/>"#,
                vec![(r#"<path d="M12 12V7"/>"#, turn(4000.0))],
            ),
            Self::Busy => (r#"<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>"#, vec![]),
        }
    }

    /// Its mark, moving, in an icon slot. A terminal shows its symbol.
    pub fn icon(self) -> View {
        let slot = view()
            .w(px(fit::icon_slot()))
            .h(px(fit::icon_slot()))
            .items_center()
            .justify_center()
            .accessibility_elements_hidden(true);
        if idiom() == nsh_core::platform::Idiom::Terminal {
            return slot.child(
                text(self.symbol())
                    .text_center()
                    .text_size(px(fit::icon_glyph()))
                    .line_height(px(fit::icon_slot()))
                    .text_color(self.color()),
            );
        }
        let side = px(fit::icon_glyph());
        let shape = |shapes: &str| {
            svg(nsh_core::element::ImageSrc::svg_markup(&format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{shapes}</svg>"#
            )))
            .w(side)
            .h(side)
            .text_color(self.color())
        };
        let (still, moving) = self.layers();
        let mut glyph = view().w(side).h(side).child(shape(still));
        if moving.is_empty() {
            // Nothing of its own moves: the whole mark breathes.
            glyph = glyph.animation(KeyframeAnimation::new(Keyframes::Pulse).duration(1600.0));
        }
        for (shapes, motion) in moving {
            glyph = glyph.child(
                view()
                    .absolute()
                    .top(px(0.0))
                    .left(px(0.0))
                    .w(side)
                    .h(side)
                    .animation(motion)
                    .child(shape(shapes)),
            );
        }
        slot.child(glyph)
    }
}

impl From<aidaemon_client_core::teams::LaneState> for WorkState {
    fn from(state: aidaemon_client_core::teams::LaneState) -> Self {
        use aidaemon_client_core::teams::LaneState as L;
        match state {
            L::Queued => Self::Queued,
            L::Working => Self::Working,
            L::NeedsYou => Self::NeedsYou,
            L::Waiting => Self::Waiting,
            L::OutOfUsage => Self::OutOfUsage,
            L::Finished => Self::Finished,
            L::Failed => Self::Failed,
            L::Stopped => Self::Stopped,
            L::StoppedByYou => Self::StoppedByYou,
        }
    }
}

impl WorkState {
    /// A run's state from its record: waiting on an approval comes first.
    pub fn of_run(run: &aidaemon_client_protocol::RunSummary, needs_you: bool) -> Self {
        use aidaemon_client_protocol::RunPhase;
        if needs_you {
            return Self::NeedsYou;
        }
        match run.phase {
            RunPhase::Running if run.queued => Self::Queued,
            RunPhase::Running => Self::Working,
            RunPhase::Succeeded => Self::Finished,
            RunPhase::Failed => Self::Failed,
            RunPhase::Stopped if run.out_of_usage.is_some() => Self::OutOfUsage,
            RunPhase::Stopped if run.stopped_by_owner => Self::StoppedByYou,
            RunPhase::Stopped => Self::Stopped,
            RunPhase::Unknown => Self::Queued,
        }
    }
}

#[cfg(test)]
mod tests {
    /// A run lined up behind another reads as waiting to start, not as
    /// working, until its agent starts.
    #[test]
    fn a_queued_run_reads_as_waiting_to_start() {
        use super::WorkState;
        let mut run: aidaemon_client_protocol::RunSummary =
            serde_json::from_value(serde_json::json!({
                "id": "cli-agent-q1", "session_id": "app:synthetic", "label": "Continue",
                "agent": "Claude Code", "phase": "running", "background": true,
                "started_at_ms": 1000, "queued": true,
                "step": "Waiting for Claude Code to finish"
            }))
            .unwrap();
        assert_eq!(WorkState::of_run(&run, false), WorkState::Queued);
        assert_eq!(WorkState::of_run(&run, false).word(), "Waiting to start");
        assert_eq!(WorkState::of_run(&run, true), WorkState::NeedsYou);
        run.queued = false;
        assert_eq!(WorkState::of_run(&run, false), WorkState::Working);
    }

    #[test]
    fn a_line_joins_its_parts_and_a_fragment_follows_a_dot() {
        use super::copy::{fragment, line};
        assert_eq!(
            line(&["ChatGPT sign-in", &fragment("Uses your subscription")]),
            "ChatGPT sign-in · uses your subscription"
        );
        assert_eq!(line(&["Finished", "", "Codex"]), "Finished · Codex");
    }

    /// Each width has one room, and the panes beside the page at their
    /// first widths leave the page room to read in: a pane never pushes
    /// the page (or itself) out of the window.
    #[test]
    fn a_window_s_room_follows_its_width_and_leaves_the_page_its_own() {
        use super::Room;
        use crate::ui::size;
        for (width, room) in [
            (320.0, Room::Narrow),
            (375.0, Room::Narrow),
            (759.0, Room::Narrow),
            (760.0, Room::Medium),
            (768.0, Room::Medium),
            (1024.0, Room::Medium),
            (1179.0, Room::Medium),
            (1180.0, Room::Wide),
            (1280.0, Room::Wide),
        ] {
            assert_eq!(Room::of(width), room, "at {width} pt");
        }
        assert!(!Room::Narrow.list_beside() && !Room::Narrow.details_beside());
        assert!(Room::Medium.list_beside() && !Room::Medium.details_beside());
        assert!(Room::Wide.list_beside() && Room::Wide.details_beside());
        // The narrowest window of each room, with its panes as they start.
        const PAGE: f32 = 440.0;
        const {
            assert!(Room::LIST_BESIDE - size::SIDEBAR >= PAGE);
            assert!(Room::DETAILS_BESIDE - size::SIDEBAR - size::INSPECTOR >= PAGE);
        }
    }

    /// Screens use the roles above instead of styling by hand: a rule a
    /// screen can break is a rule that drifts (the 12-03 audit found 140
    /// places). Each kept exception says why next to it, with this marker:
    /// `// role: <why>`.
    #[test]
    fn features_follow_roles() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/features");
        // Source patterns (a machine format: Rust source), each with what to
        // use instead.
        let banned: &[(&str, &str)] = &[
            (
                "Variant::Ghost",
                "ui::row_action (in a row of controls) or ui::action (alone)",
            ),
            ("type_scale::XS", "ui::meta / ui::fit::meta() (13 on touch)"),
            (
                "type_scale::SM)",
                "ui::note / ui::fit::small() (13 on touch)",
            ),
            ("open_url(", "ui::web_link or links::open_https"),
            ("\"Retry\"", "ui::copy::TRY_AGAIN"),
            (
                "window().width",
                "ui::Room, through the store (is_compact, details_beside)",
            ),
            ("\"Skip for now\"", "ui::copy::NOT_NOW"),
        ];
        let mut found = Vec::new();
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            let source = std::fs::read_to_string(&path).unwrap();
            // Tests may build anything.
            let body = source.split("#[cfg(test)]").next().unwrap_or(&source);
            for (n, line) in body.lines().enumerate() {
                if line.contains("// role:") {
                    continue;
                }
                for (pattern, instead) in banned {
                    // links.rs is where websites are opened.
                    if *pattern == "open_url(" && name == "links.rs" {
                        continue;
                    }
                    if line.contains(pattern) {
                        found.push(format!("{name}:{}: `{pattern}`: use {instead}", n + 1));
                    }
                }
            }
        }
        assert!(
            found.is_empty(),
            "screens styling by hand:\n{}",
            found.join("\n")
        );
    }
}
