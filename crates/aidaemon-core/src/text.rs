//! Cutting a long text to its two ends.

/// The two ends of a text cut by [`split_ends`], borrowed from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ends<'a> {
    /// The first characters kept.
    pub head: &'a str,
    /// The last characters kept.
    pub tail: &'a str,
    /// Characters in the whole text.
    pub total: usize,
    /// Characters kept in all (`head` and `tail`).
    pub kept: usize,
}

impl Ends<'_> {
    /// Characters left out between the two ends.
    pub fn omitted(&self) -> usize {
        self.total - self.kept
    }
}

/// When `text` is longer than `max_chars` characters, its first
/// `max_chars - tail_chars` and last `tail_chars` characters (`tail_chars`
/// is capped at `max_chars`); `None` when it fits. Counts and cuts at
/// characters, never inside one. The caller writes its own marker between
/// the ends: what to say about the cut belongs to where the text goes.
pub fn split_ends(text: &str, max_chars: usize, tail_chars: usize) -> Option<Ends<'_>> {
    let total = text.chars().count();
    if total <= max_chars {
        return None;
    }
    let tail_chars = tail_chars.min(max_chars);
    let head_chars = max_chars - tail_chars;
    let at = |nth: usize| text.char_indices().nth(nth).map_or(text.len(), |(i, _)| i);
    Some(Ends {
        head: &text[..at(head_chars)],
        tail: &text[at(total - tail_chars)..],
        total,
        kept: max_chars,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_that_fits_is_not_cut() {
        assert_eq!(split_ends("short", 5, 2), None);
        assert_eq!(split_ends("", 0, 0), None);
    }

    #[test]
    fn keeps_both_ends_by_characters() {
        let ends = split_ends("héllo wörld", 6, 2).unwrap();
        assert_eq!(ends.head, "héll");
        assert_eq!(ends.tail, "ld");
        assert_eq!((ends.total, ends.kept, ends.omitted()), (11, 6, 5));
    }

    #[test]
    fn the_tail_share_is_capped_and_zero_keeps_nothing() {
        let ends = split_ends("abcdef", 2, 9).unwrap();
        assert_eq!((ends.head, ends.tail), ("", "ef"));
        let ends = split_ends("abcdef", 0, 0).unwrap();
        assert_eq!((ends.head, ends.tail, ends.omitted()), ("", "", 6));
    }

    /// The cut every caller made by hand before, character for character.
    #[test]
    fn matches_the_take_and_skip_cut_it_replaced() {
        for text in ["", "abc", "héllo wörld, ünïcödé 🦀 text", "🦀🦀🦀🦀🦀🦀🦀"]
        {
            let total = text.chars().count();
            for max in 0..=total + 1 {
                for tail in 0..=max {
                    let ends = split_ends(text, max, tail);
                    if total <= max {
                        assert_eq!(ends, None);
                        continue;
                    }
                    let ends = ends.unwrap();
                    let head: String = text.chars().take(max - tail).collect();
                    let rest: String = text.chars().skip(total - tail).collect();
                    assert_eq!((ends.head, ends.tail), (head.as_str(), rest.as_str()));
                    assert_eq!(ends.omitted(), total - max);
                }
            }
        }
    }
}
