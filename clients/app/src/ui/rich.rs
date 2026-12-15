//! The app's looks over `nsh_base`'s larger views: a diff, program output
//! in a terminal, a code editor, charts, a file tree, a searchable field
//! and a hover preview. Features use these, never the views directly.

use std::{cell::RefCell, rc::Rc};

use nsh_base::{DiffLayout, DiffView, DiffViewApi, diff_view};
use nsh_core::prelude::*;

use super::theme::{MONO, text as type_scale};

/// A unified diff (`git diff`'s section for one or more files), as code
/// review tools show it: line numbers, the words changed within lines,
/// unchanged lines collapsed into separators that expand, highlighted by
/// `language` (a file name works). Only the rows in view are made, so a
/// long diff needs no "Show all". `split` lays it side by side.
pub fn diff(
    patch: impl Into<SharedString>,
    language: impl Into<SharedString>,
    split: impl Fn() -> bool + 'static,
    handle: &DiffRef,
) -> View {
    let patch: SharedString = patch.into();
    let language: SharedString = language.into();
    view().flex_1().min_h(px(0.0)).child(
        diff_view()
            .patch(patch)
            .language(language)
            .layout(move || {
                if split() {
                    DiffLayout::Split
                } else {
                    DiffLayout::Unified
                }
            })
            .soft_wrap(true)
            .font_family(SharedString::from(MONO))
            .font_size(px(type_scale::XS))
            .line_height(px(18.0))
            .component_ref(handle)
            .size_full(),
    )
}

/// The ref of a [`diff`]'s view, for its next and previous change.
pub type DiffRef = ComponentRef<DiffView>;

/// Moves `diff` to its next (`forward`) or previous change.
pub fn diff_step(diff: &DiffRef, forward: bool) {
    if let Some(api) = diff.api::<DiffViewApi>() {
        if forward {
            api.next_hunk();
        } else {
            api.previous_hunk();
        }
    }
}

/// A program's output (a command's, a tool's) in a terminal: its colours
/// and cursor moves drawn as a terminal would, scrolled back like a list
/// and following the end while the owner is there. `content` is the whole
/// output so far; what it adds is written as it arrives, and anything else
/// starts the terminal over. `rows` is how many lines show.
pub fn output(
    content: impl Fn() -> String + 'static,
    rows: impl Fn() -> u32 + 'static,
    label: impl Into<SharedString>,
) -> View {
    use std::{cell::RefCell, rc::Rc};

    use nsh_base::{Terminal, TerminalApi, terminal};

    // In a terminal the output is its own text: emulating a terminal in a
    // few cells of one adds nothing, and nsh 0.5.0's emulator panics on a
    // double-width character in a one-column screen (live 2026-11-15, cargo
    // output in the Steps pane of `aidaemon-app --tui`).
    if idiom() == nsh_core::platform::Idiom::Terminal {
        return view().w_full().child(
            text(move || {
                let plain = aidaemon_client_core::text::plain_output(&content());
                let lines: Vec<&str> = plain.lines().collect();
                let keep = (rows() as usize).max(1);
                lines[lines.len().saturating_sub(keep)..].join("\n")
            })
            .selectable(true)
            .font_family(MONO)
            .text_size(px(type_scale::XS)),
        );
    }
    const LINE: f32 = 16.0;
    let term = component_ref::<Terminal>();
    let written: Rc<RefCell<String>> = Rc::default();
    let content = Rc::new(content);
    // Its width in cells, from its last resize (0 before its first layout).
    let cols: Rc<std::cell::Cell<u32>> = Rc::default();
    // Writes what is new since the last write. Nothing is written while it
    // is narrower than a double-width character: the emulator starts one
    // cell wide before its first layout, and nsh's emulator panics on such
    // a character there (`vt.rs`), which in the web build stops the whole
    // app, its link included (live 2026-11-18: a delegated run's output
    // froze the page until a reload). It is caught up on its next resize.
    let sync = {
        let (written, content, cols) = (written.clone(), content.clone(), cols.clone());
        move || {
            if cols.get() < 2 {
                return;
            }
            let now = untracked(|| content());
            let Some(api) = term.api::<TerminalApi>() else {
                return;
            };
            let mut done = written.borrow_mut();
            if let Some(added) = now.strip_prefix(done.as_str()) {
                if !added.is_empty() {
                    api.write(for_terminal(added));
                }
            } else {
                api.reset();
                api.write(for_terminal(&now));
            }
            *done = now;
        }
    };
    {
        let (sync, content) = (sync.clone(), content.clone());
        effect(move || {
            content();
            sync();
        });
    }
    view()
        .w_full()
        // Never a screen narrow enough to break the emulator.
        .min_w(px(120.0))
        .h(move || Length::from(px(rows() as f32 * LINE + 8.0)))
        .child(
            terminal()
                .font_family(super::face::mono)
                .font_size(px(type_scale::XS))
                .line_height(px(LINE))
                .scrollback(5000)
                .accessibility_label(label.into())
                .on_resize(move |event: &nsh_base::TerminalEvent| {
                    if let nsh_base::TerminalEvent::Resize(width, _) = event {
                        cols.set(*width);
                    }
                    sync();
                })
                .component_ref(&term)
                .size_full(),
        )
}

/// On a phone each letter goes to the program as it is typed, though the
/// keyboard is still composing the word (autocorrect rewrites go as
/// backspaces and the new text): another screen on the session shows the
/// typing as it happens, not a word at a time.
fn live_typing(terminal: nsh_base::TerminalElement, on: bool) -> nsh_base::TerminalElement {
    terminal.send_composing(on)
}

/// Forgets what was typed into `term`'s hidden input, as its own Enter
/// does, after the app sent Enter itself (the key bar): a phone's keyboard
/// then composes only the next line, not every line typed before run
/// together.
pub fn clear_typed(term: nsh_core::element::ComponentRef<nsh_base::Terminal>) {
    if let Some(api) = term.api::<nsh_base::TerminalApi>() {
        api.clear_input();
    }
}

/// How long a blinking terminal cursor stays on, and then off.
const CURSOR_BLINK_MS: u64 = 530;

/// The height of a terminal's row, in points.
const TERMINAL_LINE: f32 = 18.0;
/// How far a screen scales a shell another screen sized: small enough for a
/// phone to show a computer's terminal whole, large enough for a computer
/// to show a phone's at a readable size.
const TERMINAL_MIN_SCALE: f32 = 0.3;
const TERMINAL_MAX_SCALE: f32 = 1.8;

/// A terminal the owner types into, filling its box: a conversation's
/// shell. `term` takes what the program writes (`write`, `reset`);
/// `on_event` gets the typing, the size in cells and the title.
pub fn interactive_terminal(
    term: nsh_core::element::ComponentRef<nsh_base::Terminal>,
    wrote: Signal<u64>,
    shell: Signal<Option<(u16, u16)>>,
    on_event: impl Fn(&nsh_base::TerminalEvent) + Clone + 'static,
    label: impl Into<SharedString>,
) -> View {
    use super::theme::colors;
    use nsh_base::terminal;
    // The cursor blinks as a terminal's does, on and off every half second,
    // and stays on while the owner types (a blink paused for a beat after
    // each key). Only while the terminal has the keyboard: elsewhere it
    // stays lit and nothing wakes the app for it. Steady with reduced
    // motion.
    let lit = signal(true);
    let typing = signal(false);
    let focused = signal(false);
    let host = element_ref();
    host.on_focus_in(move || focused.set(true));
    host.on_focus_out(move || {
        focused.set(false);
        lit.set(true);
    });
    if !reduce_motion() {
        super::tick_while(
            move || focused.get(),
            std::time::Duration::from_millis(CURSOR_BLINK_MS),
            move || {
                if typing.get() {
                    typing.set(false);
                    lit.set(true);
                } else {
                    lit.update(|on| *on = !*on);
                }
            },
        );
    }
    // A shell has one size, the screen typed on last's. While another
    // screen holds it, this one draws the shell's columns scaled to fit its
    // own width (smaller on a phone showing a computer's terminal, larger on
    // a computer showing a phone's) rather than wrap the program's lines at
    // its own: every screen keeps the program's layout, and none resizes
    // another. It still tells the daemon its own size, the one the shell
    // takes when the owner types here.
    let cell = {
        let css = format!(
            "{}px {}",
            type_scale::SM,
            nsh_core::css_font_families(&super::face::mono())
        );
        (measure_text(&css, "0000000000").0 / 10.0).max(1.0)
    };
    // The width the cells have: the box's, its padding (px_2) off.
    let room = signal(0.0f32);
    let scale = computed(move || {
        let width = room.get();
        let Some((cols, _)) = shell.get() else {
            return 1.0f32;
        };
        if width <= 0.0 || cols == 0 {
            return 1.0;
        }
        let own = (width / cell).floor();
        if (own - f32::from(cols)).abs() < 1.0 {
            return 1.0;
        }
        // Just under the fit, so the emulator's whole columns are the shell's.
        (width / (f32::from(cols) * cell) * 0.995).clamp(TERMINAL_MIN_SCALE, TERMINAL_MAX_SCALE)
    });
    let line = move || TERMINAL_LINE * scale.get();
    let on_resize = {
        let on_event = on_event.clone();
        move |event: &nsh_base::TerminalEvent| match event {
            // Scaled, the emulator's size is the shell's: the daemon is told
            // this screen's own.
            nsh_base::TerminalEvent::Resize(cols, rows) => {
                let s = scale.get_untracked();
                if (s - 1.0).abs() < f32::EPSILON {
                    on_event(event);
                } else {
                    let own_cols = (room.get_untracked() / cell).floor().max(1.0) as u32;
                    let own_rows = ((*rows as f32) * s).floor().max(1.0) as u32;
                    let _ = cols;
                    on_event(&nsh_base::TerminalEvent::Resize(own_cols, own_rows));
                }
            }
            _ => on_event(event),
        }
    };
    let on_data = move |data: &SharedString| {
        typing.set(true);
        lit.set(true);
        on_event(&nsh_base::TerminalEvent::Data(data.clone()));
    };
    // On a phone the keyboard coming and going would resize the terminal
    // every time, and a program redraws for each size (Claude Code's
    // redraw, made for the old size, lands in the wrong rows). The terminal
    // keeps the tallest height its box had at this width instead (a new
    // width, the phone turned, starts over). While the keyboard takes part
    // of it, the terminal slides up only as far as its last written row
    // and the cursor's under it need: a new shell's prompt on the top row
    // stays in view, a long session shows its end.
    let tall = signal((0.0f32, 0.0f32));
    let seen = signal(0.0f32);
    // The terminal's rows, as it last reported them.
    let rows = signal(0usize);
    let fit = move |b: &Bounds<Points>| {
        let (w, h) = (b.size.width.0, b.size.height.0);
        let (width, height) = tall.get_untracked();
        if (w - width).abs() > 0.5 || h > height + 0.5 {
            tall.set((w, h));
        }
        if (h - seen.get_untracked()).abs() > 0.5 {
            seen.set(h);
        }
    };
    // The emulator, shared with the lift below: it reads the screen's rows
    // only, not the whole scrollback the terminal's `text` joins, for each
    // chunk a program writes while the keyboard is up.
    let screen = ScreenProbe::default();
    let lift = {
        let screen = screen.clone();
        move || -> f32 {
            let full = tall.get().1;
            let room = seen.get();
            if room + 0.5 >= full {
                return 0.0;
            }
            let _ = wrote.get();
            let rows = rows.get().max(1);
            // The last row written, and one under it for the cursor.
            let used = match screen.used_rows(rows) {
                Some(used) => used,
                None => {
                    let Some(api) = term.api::<nsh_base::TerminalApi>() else {
                        return 0.0;
                    };
                    let text = api.text();
                    let lines: Vec<&str> = text.split('\n').collect();
                    used_rows(&lines[lines.len().saturating_sub(rows)..], rows)
                }
            };
            // The rows sit at the bottom of the terminal's box: what is left
            // of a row's height is above them.
            let content = full - 8.0;
            let line = line();
            let above = (content - rows as f32 * line).max(0.0);
            (above + used as f32 * line - (room - 8.0)).max(0.0)
        }
    };
    let held = super::touch();
    let label: SharedString = label.into();
    let make_terminal = move || {
        let (on_data, on_resize, lift) = (on_data.clone(), on_resize.clone(), lift.clone());
        live_typing(terminal(), held)
            .font_family(super::face::mono)
            .font_size(move || px(type_scale::SM * scale.get()))
            .line_height(move || px(line()))
            .scrollback(10_000)
            .accessibility_label(label.clone())
            // A block over the cursor's cell, see-through so its letter
            // shows (unstyled, the cursor box draws nothing).
            .cursor_class(move || lit.get().then(|| SharedString::from("bg-foreground/60")))
            .on_data(on_data)
            .on_resize(move |event: &nsh_base::TerminalEvent| {
                if let nsh_base::TerminalEvent::Resize(_, r) = event {
                    rows.set(*r as usize);
                }
                on_resize(event)
            })
            .component_ref(&term)
            // Its width set, not only its font: the emulator counts its
            // cells when its box changes, so a new scale is a new box.
            .w(move || {
                let s = scale.get();
                let width = room.get();
                if (s - 1.0).abs() < f32::EPSILON {
                    px(width)
                } else {
                    let cols = shell.get().map_or(0.0, |(c, _)| f32::from(c));
                    px((cols * cell * s + 0.5).min(width))
                }
            })
            .when(held, |t| {
                t.flex_shrink_0()
                    .h(move || {
                        // The content box: the padding (py_1) off.
                        px((tall.get().1 - 8.0).max(0.0))
                    })
                    .mt(move || px(-lift()))
            })
            .when(!held, |t| t.flex_1())
    };
    let frame = view()
        .element_ref(&host)
        .flex_1()
        .w_full()
        .min_h(px(0.0))
        // Never a screen narrow enough to break the emulator.
        .min_w(px(120.0))
        .bg(colors::INSET)
        .px_2()
        .py_1()
        .overflow_hidden()
        .on_layout(move |b: &Bounds<Points>| {
            let width = (b.size.width.0 - 16.0).max(0.0);
            if (width - room.get_untracked()).abs() > 0.5 {
                room.set(width);
            }
            if held {
                fit(b)
            }
        });
    if !held {
        return frame.child(make_terminal());
    }
    // On a phone its emulator is the shared one, given to this terminal
    // alone (a branch of its own holds the context).
    frame.child(when(
        || true,
        move || {
            provide_context(screen.factory());
            make_terminal()
        },
    ))
}

/// The terminal's emulator (NSH's own), shared with what reads its screen:
/// `TerminalApi::text` joins every line of the scrollback, too much to do
/// for each chunk a program writes.
#[derive(Clone, Default)]
struct ScreenProbe(Rc<RefCell<Option<Rc<RefCell<nsh_base::VtEmulator>>>>>);

impl ScreenProbe {
    /// Makes the emulator of the terminal below and keeps it.
    fn factory(&self) -> nsh_base::TerminalEmulatorFactory {
        let probe = self.clone();
        nsh_base::TerminalEmulatorFactory::new(move |size, scrollback| probe.make(size, scrollback))
    }

    fn make(
        &self,
        size: nsh_base::TerminalSize,
        scrollback: usize,
    ) -> Box<dyn nsh_base::TerminalEmulator> {
        let emu = Rc::new(RefCell::new(nsh_base::VtEmulator::new(size, scrollback)));
        *self.0.borrow_mut() = Some(emu.clone());
        Box::new(SharedEmulator(emu))
    }

    /// The rows of the screen's `rows` in use: the last written and one
    /// under it for the cursor. `None` before the terminal is made.
    fn used_rows(&self, rows: usize) -> Option<usize> {
        use nsh_base::TerminalEmulator;
        let kept = self.0.borrow();
        let emu = kept.as_ref()?.try_borrow().ok()?;
        let count = emu.line_count();
        let start = count.saturating_sub(rows);
        // From the bottom: most screens are written down to the cursor.
        let last = (start..count)
            .rev()
            .find(|&i| !emu.line(i).text().trim_end().is_empty());
        Some(last.map_or(1, |at| at - start + 2).min(rows))
    }
}

/// The rows of a screen in use, `screen` being its last `rows` lines: the
/// last written and one under it for the cursor (as
/// [`ScreenProbe::used_rows`] counts them).
fn used_rows(screen: &[impl AsRef<str>], rows: usize) -> usize {
    screen
        .iter()
        .rposition(|line| !line.as_ref().trim_end().is_empty())
        .map_or(1, |at| at + 2)
        .min(rows)
}

/// A [`nsh_base::VtEmulator`] another part of the app can read.
struct SharedEmulator(Rc<RefCell<nsh_base::VtEmulator>>);

impl nsh_base::TerminalEmulator for SharedEmulator {
    fn feed(&mut self, bytes: &[u8]) {
        self.0.borrow_mut().feed(bytes);
    }
    fn resize(&mut self, size: nsh_base::TerminalSize) {
        self.0.borrow_mut().resize(size);
    }
    fn line_count(&self) -> usize {
        self.0.borrow().line_count()
    }
    fn line(&self, index: usize) -> nsh_base::TerminalLine {
        self.0.borrow().line(index)
    }
    fn cursor(&self) -> Option<nsh_base::TerminalCursor> {
        self.0.borrow().cursor()
    }
    fn cursor_position(&self) -> nsh_base::TerminalCursor {
        self.0.borrow().cursor_position()
    }
    fn take_events(&mut self) -> Vec<nsh_base::TerminalEmulatorEvent> {
        self.0.borrow_mut().take_events()
    }
    fn modes(&self) -> nsh_base::TerminalModes {
        self.0.borrow().modes()
    }
}

/// Program output on an inset well: its last 8 lines in a terminal, or
/// 24 with Show more (the terminal scrolls back through the rest), with
/// Copy. `label` names it for screen readers.
pub fn output_panel(detail: impl Fn() -> String + Clone + 'static, label: &'static str) -> View {
    use super::{Size, Variant, btn, colors, radius};
    let all = signal(false);
    let lines = {
        let detail = detail.clone();
        move || detail().lines().count()
    };
    let more = {
        let lines = lines.clone();
        move || lines() > 8
    };
    let rows = {
        let lines = lines.clone();
        move || (lines().max(1) as u32).min(if all.get() { 24 } else { 8 })
    };
    let copy = detail.clone();
    view()
        .gap_1()
        .rounded(px(radius::SMALL))
        .bg(colors::INSET)
        .px_2()
        .py_1()
        .child(output(detail, rows, label))
        .child(
            view()
                .flex_row()
                .gap_1()
                .child(when(more, move || {
                    view().child(dynamic(move || {
                        let label = if all.get() { "Show less" } else { "Show more" };
                        Some(untracked(move || {
                            btn(label, Variant::Ghost, Size::Sm, move || {
                                all.update(|a| *a = !*a)
                            })
                        }))
                    }))
                }))
                .child(btn("Copy", Variant::Ghost, Size::Sm, move || {
                    drop(set_clipboard_text(copy()));
                })),
        )
}

/// Output for a terminal: lines end in a carriage return and a line feed,
/// as a program's own terminal would send them.
fn for_terminal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + text.len() / 32);
    let mut last = '\0';
    for c in text.chars() {
        if c == '\n' && last != '\r' {
            out.push('\r');
        }
        out.push(c);
        last = c;
    }
    out
}

/// A code editor over `value` (TOML, a script, a prompt): highlighted by
/// `language`, brackets closed and lines indented as an editor does,
/// growing from one row to `max_rows` before it scrolls. Line numbers show
/// once it holds more than one line.
pub fn code_editor(
    value: Signal<String>,
    language: &'static str,
    label: impl Into<SharedString>,
    max_rows: u32,
) -> View {
    use nsh_base::editor;

    use super::theme::{colors, radius};

    view()
        .w_full()
        .rounded(px(radius::CONTROL))
        .border_1()
        .border_color(colors::BORDER)
        .bg(colors::INSET)
        .focus_within(|s| s.border_color(colors::ACCENT))
        .py_1()
        .child(
            editor()
                .value(move || SharedString::from(value.get()))
                .language(SharedString::from(language))
                .on_change(move |text: &SharedString| value.set(text.to_string()))
                .line_numbers(move || value.with(|v| v.contains('\n')))
                .folding(false)
                .indent_guides(false)
                .active_line(false)
                .tab_size(2u32)
                .min_rows(1u32)
                .max_rows(max_rows)
                .font_family(SharedString::from(MONO))
                .font_size(px(type_scale::SM))
                .line_height(px(20.0))
                .accessibility_label(label.into())
                .w_full(),
        )
}

/// A file's text, read-only, filling its parent: highlighted by `file`'s
/// name (`main.rs`, `Dockerfile`), with line numbers; it can be selected
/// and copied but not changed. The same editor as [`code_editor`], so a
/// later quick edit turns `read_only` off rather than swapping the view.
pub fn code_viewer(text: String, file: String, label: impl Into<SharedString>) -> View {
    use nsh_base::editor;

    use super::theme::colors;

    let text = SharedString::from(text);
    view()
        .flex_1()
        .min_h(px(0.0))
        .w_full()
        .bg(colors::INSET)
        .child(
            editor()
                .value(move || text.clone())
                .language(SharedString::from(file))
                .read_only(true)
                .active_line(false)
                .folding(true)
                .font_family(SharedString::from(MONO))
                .font_size(px(type_scale::SM))
                .line_height(px(20.0))
                .accessibility_label(label.into())
                .size_full(),
        )
}

/// Two numbers per day (what went in, what came out), as stacked bars,
/// oldest at the left. `days` are the bars' names, in order; the bar under
/// the pointer names itself through `hovered`.
pub fn day_bars(
    label: impl Into<SharedString>,
    days: usize,
    first: Vec<f64>,
    second: Vec<f64>,
    hovered: Signal<Option<u32>>,
) -> View {
    use nsh_base::plot::{BarCornerRadii, bar, plot};
    use nsh_core::element::{RowAccessor, Rows};

    use super::theme::colors;

    let rows = Rows::from_columns(days, [("first".into(), first), ("second".into(), second)]);
    // A band per day: bars need width along x. nsh 0.8's plot places rows
    // as points by default (no width, so nothing drew), so the bars ask
    // for bands, with a gap between days.
    let mut bands = nsh_base::plot::BandScale::default();
    bands.padding_inner = Percentage(0.3);
    bands.padding_outer = Percentage(0.15);
    view().w_full().h(px(96.0)).child(
        plot()
            .data(rows)
            .x_scale(nsh_base::plot::Scale::Band(bands))
            .y(RowAccessor::key("first"))
            .accessibility_label(label.into())
            .on_hover_change(move |index: &Option<u32>| hovered.set(*index))
            .size_full()
            .child(
                bar()
                    .value(RowAccessor::key("first"))
                    .stack(SharedString::from("day"))
                    .fill_color(colors::MUTED)
                    .inactive_opacity(Percentage(0.5)),
            )
            .child(
                bar()
                    .value(RowAccessor::key("second"))
                    .stack(SharedString::from("day"))
                    .corner_radii(BarCornerRadii::from(px(2.0)))
                    .fill_color(colors::ACCENT)
                    .inactive_opacity(Percentage(0.5)),
            ),
    )
}

/// A file of a [`file_tree`]: its path (`/` between folders) and what its
/// row shows beside its name.
#[derive(Clone, Debug, PartialEq)]
pub struct TreeFile {
    pub path: String,
    /// A letter for how it changed (M, A, D...), in `tone`.
    pub letter: &'static str,
    pub tone: super::theme::Tone,
    /// `+3 −1`, or empty.
    pub stats: String,
    /// Marked with an accent dot (written in this conversation).
    pub marked: bool,
    /// What screen readers say for its row.
    pub label: String,
}

/// Files under their folders, folders open: a folder of one folder shows
/// as one row (`src/ui`). Pressing a folder opens or closes it; pressing a
/// file calls `open` with its path.
///
/// Plain rows, not `nsh_base::tree`: its virtualized rows (nsh 0.7.1) read
/// a disposed memo when a folder closes, a panic that leaves the page
/// unresponsive. A changed-files list is short; it needs no virtualizing.
pub fn file_tree(
    label: &'static str,
    files: Vec<TreeFile>,
    open: impl Fn(String) + 'static,
) -> View {
    use std::rc::Rc;

    let items = tree_items(&files);
    let mut folders = Vec::new();
    folder_ids(&items, &mut folders);
    let expanded = signal(folders);
    let tree = TreeRows {
        files: Rc::new(files),
        expanded,
        open: Rc::new(open),
    };
    view()
        .w_full()
        .role(AccessibilityRole::Tree)
        .label(SharedString::from(label))
        .child(tree.rows(Rc::new(items), 0))
}

/// What every row of a [`file_tree`] shares.
#[derive(Clone)]
struct TreeRows {
    files: std::rc::Rc<Vec<TreeFile>>,
    expanded: Signal<Vec<SharedString>>,
    open: std::rc::Rc<dyn Fn(String)>,
}

impl TreeRows {
    /// `items`' rows at `depth`, an open folder's below it.
    fn rows(&self, items: std::rc::Rc<Vec<nsh_base::TreeItem>>, depth: usize) -> View {
        let mut list = view().w_full();
        for item in items.iter() {
            list = if item.children.is_empty() {
                list.child(self.file_row(item, depth))
            } else {
                let id = item.id.clone();
                let expanded = self.expanded;
                let children = std::rc::Rc::new(item.children.clone());
                let rows = self.clone();
                list.child(self.folder_row(item, depth)).child(when(
                    move || expanded.with(|ids| ids.contains(&id)),
                    move || rows.rows(children.clone(), depth + 1),
                ))
            };
        }
        list
    }

    fn shell(depth: usize, press: impl Fn() + 'static) -> nsh_base::ButtonElement {
        use super::theme::fit;

        super::controls::row(|| false, press)
            .w_full()
            .h(px(fit::row()))
            .pl(px(4.0 + depth as f32 * 12.0))
    }

    fn folder_row(&self, item: &nsh_base::TreeItem, depth: usize) -> View {
        use super::controls::{Glyph, icon};
        use super::theme::colors;

        let expanded = self.expanded;
        let toggle = item.id.clone();
        view().child(
            Self::shell(depth, move || {
                expanded.update(|ids| {
                    if let Some(at) = ids.iter().position(|i| *i == toggle) {
                        ids.remove(at);
                    } else {
                        ids.push(toggle.clone());
                    }
                })
            })
            .role(AccessibilityRole::TreeItem)
            .accessibility_label(item.label.clone())
            .child(icon(Glyph::Folder).text_color(colors::FAINT))
            .child(
                text(item.label.clone())
                    .flex_1()
                    .min_w(px(0.0))
                    .number_of_lines(1)
                    .font_family(MONO)
                    .text_size(px(type_scale::XS))
                    .text_color(colors::MUTED),
            ),
        )
    }

    fn file_row(&self, item: &nsh_base::TreeItem, depth: usize) -> View {
        use super::controls::{Glyph, icon};
        use super::theme::colors;

        let path = item.id.strip_prefix("f:").unwrap_or(&item.id).to_owned();
        let Some(file) = self.files.iter().find(|f| f.path == path) else {
            return view();
        };
        let name = path.rsplit('/').next().unwrap_or(&path).to_owned();
        let open = self.open.clone();
        let mut row = Self::shell(depth, move || open(path.clone()))
            .role(AccessibilityRole::TreeItem)
            .accessibility_label(file.label.clone())
            .child(
                text(file.letter)
                    .w(px(14.0))
                    .font_family(MONO)
                    .text_size(px(type_scale::XS))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(file.tone.color()),
            )
            .child(
                text(name)
                    .flex_1()
                    .min_w(px(0.0))
                    .number_of_lines(1)
                    .font_family(MONO)
                    .text_size(px(type_scale::XS))
                    .text_color(if file.marked {
                        colors::TEXT
                    } else {
                        colors::MUTED
                    }),
            );
        if !file.stats.is_empty() {
            row = row.child(
                text(file.stats.clone())
                    .font_family(MONO)
                    .text_size(px(type_scale::XS))
                    .text_color(colors::FAINT),
            );
        }
        if file.marked {
            row = row.child(icon(Glyph::Dot).text_color(colors::ACCENT));
        }
        view().child(row)
    }
}

/// The tree of `files`' paths: folders (`d:` ids) before files (`f:`
/// ids), each in path order, a folder holding only a folder joined to it.
fn tree_items(files: &[TreeFile]) -> Vec<nsh_base::TreeItem> {
    use std::collections::BTreeMap;

    use nsh_base::TreeItem;

    #[derive(Default)]
    struct Node {
        folders: BTreeMap<String, Node>,
        files: Vec<(String, String)>,
    }
    let mut root = Node::default();
    for file in files {
        let parts: Vec<&str> = file.path.split('/').filter(|p| !p.is_empty()).collect();
        let Some((_, dirs)) = parts.split_last() else {
            continue;
        };
        let mut node = &mut root;
        for dir in dirs {
            node = node.folders.entry((*dir).to_owned()).or_default();
        }
        node.files.push((file.label.clone(), file.path.clone()));
    }
    fn build(node: Node, prefix: &str) -> Vec<TreeItem> {
        let mut items = Vec::new();
        for (name, mut child) in node.folders {
            let mut name = name;
            // A folder holding one folder and nothing else is one row.
            while child.files.is_empty() && child.folders.len() == 1 {
                let (inner, grandchild) = child.folders.pop_first().expect("one folder");
                name = format!("{name}/{inner}");
                child = grandchild;
            }
            let path = format!("{prefix}{name}/");
            items.push(TreeItem::new(format!("d:{path}"), name).children(build(child, &path)));
        }
        let mut files = node.files;
        files.sort_by(|a, b| a.1.cmp(&b.1));
        // A file's label is what screen readers say; its row shows its name.
        for (label, path) in files {
            items.push(TreeItem::new(format!("f:{path}"), label));
        }
        items
    }
    build(root, "")
}

fn folder_ids(items: &[nsh_base::TreeItem], out: &mut Vec<SharedString>) {
    for item in items {
        if !item.children.is_empty() {
            out.push(item.id.clone());
            folder_ids(&item.children, out);
        }
    }
}

#[cfg(test)]
mod tree_tests {
    use super::{TreeFile, tree_items};
    use crate::ui::Tone;

    fn file(path: &str) -> TreeFile {
        TreeFile {
            path: path.into(),
            letter: "M",
            tone: Tone::Warning,
            stats: String::new(),
            marked: false,
            label: path.into(),
        }
    }

    #[test]
    fn folders_of_one_folder_join_and_files_follow_folders() {
        let items = tree_items(&[
            file("src/ui/rich.rs"),
            file("src/ui/kit.rs"),
            file("README.md"),
            file("crates/core/src/lib.rs"),
        ]);
        let labels: Vec<&str> = items.iter().map(|i| i.label.as_ref()).collect();
        assert_eq!(labels, ["crates/core/src", "src/ui", "README.md"]);
        assert_eq!(items[1].children.len(), 2);
        assert_eq!(items[1].children[0].id.as_ref(), "f:src/ui/kit.rs");
    }
}

/// A text field that suggests from `suggestions` as the owner types (a
/// setting's key, a name): the list filters by what is typed, a pick fills
/// the field, and anything else typed stays as typed.
pub fn suggest_field(
    label: impl Into<SharedString>,
    placeholder: &'static str,
    value: Signal<String>,
    suggestions: Vec<String>,
) -> View {
    use nsh_base::{SelectEntry, SelectItem, combobox};

    use super::theme::{colors, fit, radius};

    view().w_full().child(
        combobox()
            .items(
                suggestions
                    .into_iter()
                    .map(|s| SelectItem::new(s.clone(), s))
                    .collect::<Vec<_>>(),
            )
            .placeholder(placeholder)
            .accessibility_label(label.into())
            .query(move || Some(SharedString::from(value.get())))
            .on_query_change(move |q: &SharedString| value.set(q.to_string()))
            .value(move || Some(Vec::new()))
            .on_change(move |picked: &Vec<SharedString>| {
                if let Some(first) = picked.first() {
                    value.set(first.to_string())
                }
            })
            .input_class(if super::touch() {
                "flex-1 w-full h-12 px-3 text-base rounded-md border border-border bg-card focus:border-ring"
            } else {
                "flex-1 w-full h-8 px-3 text-sm rounded-md border border-border bg-card focus:border-ring"
            })
            .popup_style(|s| {
                s.bg(colors::SURFACE)
                    .border_1()
                    .border_color(colors::EDGE)
                    .rounded(px(radius::CONTROL))
                    .shadow_lg()
                    .p_1()
                    .max_h(px(280.0))
            })
            .item_class("rounded-sm focus:bg-accent")
            .render_item(|e: &SelectEntry| {
                text(e.title.clone())
                    .px_2()
                    .py(px(5.0))
                    .number_of_lines(1)
                    .font_family(MONO)
                    .text_size(px(fit::small()))
                    .text_color(colors::TEXT)
            })
            .w_full(),
    )
}

/// `trigger` with a card of more about it shown while the pointer rests on
/// it (or it has the keyboard focus), except while `quiet` holds (what it
/// previews is already on the page: a card would only cover it). Touch
/// screens and terminals have no hover: there, a press keeps meaning what
/// it meant, and only `trigger` shows.
pub fn with_preview(
    trigger: impl IntoElement + 'static,
    card: impl FnOnce() -> View,
    quiet: impl Fn() -> bool + Copy + 'static,
) -> View {
    use nsh_base::hover_card;

    use super::theme::{colors, radius};

    if super::touch() || idiom() == nsh_core::platform::Idiom::Terminal {
        return view().child(trigger);
    }
    // Asked for by the pointer, shown unless quiet: pressing the row opens
    // what it previews, and the card goes at once.
    let open = signal(false);
    view().child(
        hover_card()
            .open(move || Some(open.get() && !quiet()))
            .on_open_change(move |event: &nsh_base::HoverCardEvent| {
                if let nsh_base::HoverCardEvent::OpenChange(now_open, _) = event {
                    open.set(*now_open && !untracked(quiet));
                }
            })
            .open_delay(600.0)
            .close_delay(150.0)
            .offset(px(6.0))
            .placement(Placement::Right)
            .popup_style(|s| {
                s.bg(colors::SURFACE)
                    .border_1()
                    .border_color(colors::EDGE)
                    .rounded(px(radius::CONTROL))
                    .shadow_lg()
                    .p_3()
                    .w(px(280.0))
            })
            .popup_starting_class("opacity-0")
            .popup_ending_class("opacity-0")
            .trigger(trigger)
            .child(card()),
    )
}

#[cfg(test)]
mod tests {
    use super::for_terminal;

    #[test]
    fn line_feeds_return_the_carriage() {
        assert_eq!(for_terminal("a\nb\r\nc"), "a\r\nb\r\nc");
    }
}

/// Literal approval/request content: never parse Markdown, fences, or ANSI.
/// Both states retain the full selectable text in a bounded scroll viewport.
pub fn literal_detail(value: String) -> View {
    use super::{Size, Variant, btn, code, colors, radius};
    let expanded = signal(false);
    view()
        .gap_1()
        .child(
            scroll()
                .test_id("literal-detail-viewport")
                .max_h(move || px(if expanded.get() { 320.0 } else { 120.0 }))
                .rounded(px(radius::CONTROL))
                .bg(colors::INSET)
                .child(view().px_3().py_2().child(code(value).selectable(true))),
        )
        .child(dynamic(move || {
            let label = if expanded.get() {
                "Show less"
            } else {
                "Show more"
            };
            Some(untracked(move || {
                btn(label, Variant::Ghost, Size::Sm, move || {
                    expanded.update(|open| *open = !*open);
                })
            }))
        }))
}

#[cfg(test)]
mod screen_tests {
    use nsh_base::{TerminalEmulator, TerminalSize};

    use super::*;

    #[test]
    fn the_probe_counts_the_rows_in_use_as_the_text_does() {
        let probe = ScreenProbe::default();
        assert_eq!(probe.used_rows(24), None);
        let mut emu = probe.make(TerminalSize::new(20, 6), 100);
        let count = |probe: &ScreenProbe, emu: &dyn TerminalEmulator| {
            let text: Vec<String> = (0..emu.line_count())
                .map(|i| emu.line(i).text().trim_end().to_owned())
                .collect();
            let from_text = used_rows(&text[text.len().saturating_sub(6)..], 6);
            assert_eq!(probe.used_rows(6), Some(from_text));
            from_text
        };
        assert_eq!(count(&probe, &*emu), 1);
        emu.feed(b"$ ");
        assert_eq!(count(&probe, &*emu), 2);
        emu.feed(b"ls\r\na b\r\n$ ");
        assert_eq!(count(&probe, &*emu), 4);
        // Past a screenful, the whole screen.
        for _ in 0..20 {
            emu.feed(b"line\r\n");
        }
        assert_eq!(count(&probe, &*emu), 6);
        // Cleared: the prompt on the top row again.
        emu.feed(b"\x1b[2J\x1b[H$ ");
        assert_eq!(count(&probe, &*emu), 2);
    }
}
