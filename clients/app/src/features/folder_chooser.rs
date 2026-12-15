//! Choosing a folder on the daemon's computer from any device (protocol
//! 1.93): a phone, the web app or another computer cannot open that
//! computer's own folder chooser, so the daemon lists its folders, one at a
//! time, and this draws them. It opens in place under the field it fills:
//! the folder shown at the top with Up and Home beside it, its folders
//! below (a press opens one), hidden ones when asked for, a new folder
//! where the daemon may make one, and "Use this folder" to fill the field.

use aidaemon_client_protocol::FolderListing;
use nsh_core::prelude::*;

use crate::store::{FoldersRead, Store};
use crate::ui::{self, Glyph, Size, Tone, Variant, colors};

/// The chooser, starting at `start` (the field's folder; empty: home).
/// `chosen` gets the folder picked; `close` ends the chooser.
pub fn chooser(
    store: Store,
    start: String,
    chosen: impl Fn(String) + Clone + 'static,
    close: impl Fn() + Clone + 'static,
) -> View {
    let start = start.trim().to_owned();
    // Where to read: `None` is home.
    let at: Signal<Option<String>> = signal((!start.is_empty()).then_some(start));
    let hidden = signal(false);
    let naming = signal(false);
    let new_name = signal(String::new());
    effect(move || {
        let (path, all) = (at.get(), hidden.get());
        untracked(move || store.list_folders(path.as_deref(), all));
    });
    cleanup(move || store.close_folders());
    let room = ui::Paged::new();
    effect(move || {
        let _ = (at.get(), hidden.get());
        room.reset();
    });
    let listing = move || store.folders().ready().cloned();
    let go = move |path: Option<String>| {
        naming.set(false);
        at.set(path);
    };

    let head = view()
        .flex_row()
        .items_center()
        .gap_1()
        .child(ui::icon_btn(
            Glyph::Back,
            "Up one folder",
            Size::Sm,
            move || {
                if let Some(parent) = listing().and_then(|l| l.parent) {
                    go(Some(parent));
                }
            },
        ))
        .child(ui::icon_btn(
            Glyph::Folder,
            "Home folder",
            Size::Sm,
            move || go(None),
        ))
        .child(
            view()
                .flex_1()
                .min_w(px(0.0))
                .child(
                    text(move || match store.folders() {
                        FoldersRead::Ready(l) => place(&l).0,
                        _ => String::new(),
                    })
                    .number_of_lines(1)
                    .text_size(px(ui::fit::small()))
                    .font_weight(FontWeight::SEMIBOLD)
                    .role(AccessibilityRole::Header),
                )
                .child(
                    ui::meta(move || match store.folders() {
                        FoldersRead::Ready(l) => place(&l).1,
                        _ => at.get().unwrap_or_else(|| "~".to_owned()),
                    })
                    .number_of_lines(1)
                    .font_family(ui::theme::MONO),
                ),
        );

    let options = view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(view().flex_1().min_w(px(0.0)).child(ui::toggle(
            "Hidden folders",
            move || hidden.get(),
            move |next| hidden.set(next),
        )))
        .child(when(
            move || listing().is_some_and(|l| l.can_make) && !naming.get(),
            move || {
                ui::btn("New folder", Variant::Ghost, Size::Sm, move || {
                    new_name.set(String::new());
                    naming.set(true);
                })
            },
        ));

    let make = move || {
        let name = new_name.get_untracked();
        if name.trim().is_empty() {
            return;
        }
        if let Some(parent) = listing().map(|l| l.path) {
            naming.set(false);
            store.make_folder(&parent, &name);
        }
    };
    let naming_row = when(
        move || naming.get(),
        move || {
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(
                    ui::field("New folder name", new_name)
                        .label("New folder name")
                        .auto_focus(true)
                        .on_submit(move |_: &str| make())
                        .flex_1()
                        .min_w(px(0.0)),
                )
                .child(
                    ui::btn("Make", Variant::Secondary, Size::Sm, make)
                        .disabled(move || new_name.with(|n| n.trim().is_empty())),
                )
                .child(ui::btn("Cancel", Variant::Ghost, Size::Sm, move || {
                    naming.set(false)
                }))
        },
    );

    let list = scroll()
        .max_h(px(ui::fit::row() * 7.5))
        .on_scroll(move |e: &ScrollEvent| room.on_scroll(e))
        .child(view().gap(px(2.0)).child(dynamic(move || {
            let read = store.folders();
            let _ = room.room();
            Some(untracked(move || {
                rows(read, room, go, move || {
                    store.list_folders(at.get_untracked().as_deref(), hidden.get_untracked())
                })
            }))
        })));

    let footer = {
        let use_close = close.clone();
        view()
            .flex_row()
            .gap_2()
            .child(
                ui::btn("Use this folder", Variant::Primary, Size::Sm, move || {
                    if let Some(listing) = listing() {
                        chosen(listing.path);
                        use_close();
                    }
                })
                .disabled(move || listing().is_none()),
            )
            .child(ui::btn("Cancel", Variant::Ghost, Size::Sm, close))
    };

    ui::inset()
        .gap_2()
        .child(head)
        .child(options)
        .child(naming_row)
        .child(list)
        .child(footer)
}

/// The folder shown: its name, and its path with the home folder as `~`.
fn place(listing: &FolderListing) -> (String, String) {
    let short = match listing.home.as_deref() {
        Some(home) if listing.path == home => "~".to_owned(),
        Some(home) => match std::path::Path::new(&listing.path).strip_prefix(home) {
            Ok(rest) => format!("~/{}", rest.to_string_lossy()),
            Err(_) => listing.path.clone(),
        },
        None => listing.path.clone(),
    };
    let name = if short == "~" {
        "Home".to_owned()
    } else {
        std::path::Path::new(&listing.path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| listing.path.clone())
    };
    (name, short)
}

fn rows(
    read: FoldersRead,
    room: ui::Paged,
    go: impl Fn(Option<String>) + Copy + 'static,
    retry: impl Fn() + 'static,
) -> View {
    match read {
        FoldersRead::NotYet | FoldersRead::Loading => {
            view().p_2().child(ui::loading("Reading folders"))
        }
        FoldersRead::Failed(reason) => view()
            .p_2()
            .child(ui::failed(reason, Some(Box::new(retry)))),
        FoldersRead::Ready(listing) if listing.folders.is_empty() => {
            view().p_2().child(ui::empty_line("No folders in here"))
        }
        FoldersRead::Ready(listing) => folder_rows(listing, room, go),
    }
}

fn folder_rows(
    listing: FolderListing,
    room: ui::Paged,
    go: impl Fn(Option<String>) + Copy + 'static,
) -> View {
    let mut list = view().gap(px(2.0));
    let made = room.take(listing.folders.len());
    let base = std::path::Path::new(&listing.path);
    for folder in listing.folders.into_iter().take(made) {
        let path = base.join(&folder.name).to_string_lossy().into_owned();
        let mut label = format!("{}, folder", folder.name);
        if folder.repository {
            label.push_str(", git repository");
        }
        let ink = if folder.hidden {
            colors::FAINT
        } else {
            colors::TEXT
        };
        let mut row = ui::row(|| false, move || go(Some(path.clone())))
            .accessibility_label(label)
            .child(ui::icon(Glyph::Folder).text_color(colors::FAINT))
            .child(
                text(folder.name)
                    .flex_1()
                    .min_w(px(0.0))
                    .number_of_lines(1)
                    .text_size(px(ui::fit::small()))
                    .text_color(ink),
            );
        if folder.repository {
            row = row.child(ui::badge("git", Tone::Neutral));
        }
        list = list.child(row.child(ui::icon(Glyph::Chevron).text_color(colors::FAINT)));
    }
    if listing.truncated {
        list = list.child(ui::banner(
            "This folder holds more folders than are shown.",
            Tone::Warning,
        ));
    }
    list
}
