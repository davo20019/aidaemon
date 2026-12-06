//! Whether the page a view is on is the one showing. The shell keeps the
//! pages it has built (a conversation, Memory, Settings, ...) and only
//! hides the others: going back to one shows it as it was, at once,
//! instead of building it again. A kept page lives on while hidden, so what
//! acts beyond its own views (a key binding, a timer) is made with
//! [`while_shown`]: there only while its page shows.

use nsh_core::prelude::*;

/// The page's own "am I showing" (the shell provides it to each page).
#[derive(Clone, Copy)]
pub struct PageShown(pub Memo<bool>);

/// Whether the page this is built on shows now (`true` outside a kept
/// page: a page built alone).
pub fn page_shown() -> bool {
    use_context::<PageShown>().is_none_or(|PageShown(shown)| shown.get())
}

/// Runs `make` while the page it is on shows, and undoes what it made (key
/// bindings, timers: whatever it made belongs to that time) when the page
/// is hidden; again each time it shows. Put the result among the page's
/// children.
pub fn while_shown(make: impl Fn() + 'static) -> View {
    match use_context::<PageShown>() {
        Some(PageShown(shown)) => view().hidden().child(when(shown, make)),
        None => {
            make();
            view().hidden()
        }
    }
}
