//! A long list made a page at a time. The web lays out and places every
//! element itself, so a list made whole costs in proportion to its length
//! each time it shows: the sidebar's ~450 conversations took 180 ms on Back
//! from a project, the Memory page's 2,000 memories a second. A [`Paged`]
//! list makes its first page, and the next each time scrolling brings the
//! end of what is made within two screens. Nothing is held back: scrolling
//! reaches every row.

use nsh_core::prelude::*;

/// Rows a list makes at first, and how many more each time.
pub const PAGE: usize = 60;

/// How many rows of a long list are made. Copy it into the list's builder
/// ([`Paged::take`]) and its scroll view ([`Paged::on_scroll`]).
#[derive(Clone, Copy)]
pub struct Paged {
    room: Signal<usize>,
    /// The longest list it was asked to cut: past it, scrolling makes no
    /// more.
    longest: Signal<usize>,
}

impl Paged {
    pub fn new() -> Self {
        Self {
            room: signal(PAGE),
            longest: signal(0),
        }
    }

    /// How many rows to make (read in a binding, it runs again as scrolling
    /// makes more).
    pub fn room(self) -> usize {
        self.room.get()
    }

    /// Back to the first page: another view, tab or filter.
    pub fn reset(self) {
        untracked(|| {
            self.room.set(PAGE);
            self.longest.set(0);
        });
    }

    /// The rows of a list of `len` to make now: the first [`Paged::room`].
    pub fn take(self, len: usize) -> usize {
        untracked(|| {
            if len > self.longest.get() {
                self.longest.set(len);
            }
        });
        len.min(self.room())
    }

    /// The first [`Paged::room`] of `ids`, as a list's rows.
    pub fn of(self, ids: Memo<Vec<String>>) -> Memo<Vec<String>> {
        computed(move || {
            let len = ids.with(Vec::len);
            let room = self.take(len);
            ids.with(|ids| ids[..room].to_vec())
        })
    }

    /// The list's scroll view moved: near the end of what is made, make the
    /// next page.
    pub fn on_scroll(self, e: &ScrollEvent) {
        let left = e.content_size.height - (e.offset.y + e.size.height);
        let room = self.room.get_untracked();
        if left < e.size.height * 2.0 && room < self.longest.get_untracked() {
            self.room.set(room + PAGE);
        }
    }
}

impl Default for Paged {
    fn default() -> Self {
        Self::new()
    }
}
