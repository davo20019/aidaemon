//! What is known about model families, whichever provider serves them: how
//! large a window is, whether the model sees images and whether it is a
//! frontier model. One table, so a new family is one row here and every
//! list the harness keeps (context budgets, vision, trust tier, computer
//! use) follows it.
//!
//! A pattern is a lowercase piece of a model id. A pattern written as
//! `<family>-<version>` (`gpt-6`, `gemini-2.5`) also covers later versions
//! of that family, so a new release needs no row. Context windows match
//! the start of the id's last path segment (`openrouter/` and other routes
//! are ignored) and the first row that matches wins, so a specific pattern
//! comes before its family's; vision and frontier match the pattern
//! anywhere in the id.

/// One model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelFamily {
    pub pattern: &'static str,
    /// The input window in tokens; `None`: not known here (the owner's
    /// configured budget applies).
    pub context_window: Option<usize>,
    /// It takes images as input.
    pub vision: bool,
    /// A frontier model: the harness trusts it to direct itself.
    pub frontier: bool,
}

impl ModelFamily {
    /// A row that says nothing yet, to fill with struct update syntax.
    const UNKNOWN: Self = Self {
        pattern: "",
        context_window: None,
        vision: false,
        frontier: false,
    };
}

/// Every family the harness knows. Order matters only for context windows
/// (see the module docs).
pub const MODEL_FAMILIES: &[ModelFamily] = &[
    // OpenAI. GPT models use the window the ChatGPT/Codex backend serves
    // (272k), not the larger public API one.
    ModelFamily {
        pattern: "gpt-6",
        context_window: Some(272_000),
        vision: true,
        frontier: true,
    },
    ModelFamily {
        pattern: "gpt-5",
        context_window: Some(272_000),
        vision: true,
        frontier: true,
    },
    ModelFamily {
        pattern: "gpt-4.1",
        context_window: Some(1_000_000),
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "gpt-4o",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "gpt-4",
        vision: true,
        frontier: true,
        ..ModelFamily::UNKNOWN
    },
    // The o-series is frontier too; its ids are too short for substring
    // matching, so the trust tier recognizes them by path segment.
    ModelFamily {
        pattern: "o1",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "o3",
        context_window: Some(200_000),
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "o4",
        context_window: Some(200_000),
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    // Anthropic. 200K although the current models take 1M: the window also
    // sets when history is summarized, and a 1M history would multiply
    // every call's cost on an API key.
    ModelFamily {
        pattern: "claude-",
        context_window: Some(200_000),
        frontier: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "claude-3",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "claude-sonnet",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "claude-opus",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "claude-haiku",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "fable",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    // Google.
    ModelFamily {
        pattern: "gemini-",
        context_window: Some(1_000_000),
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "gemini",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "gemini-2.5",
        frontier: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "gemini-3",
        frontier: true,
        ..ModelFamily::UNKNOWN
    },
    // xAI.
    ModelFamily {
        pattern: "grok-4",
        context_window: Some(256_000),
        frontier: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "grok-3",
        frontier: true,
        ..ModelFamily::UNKNOWN
    },
    // SubQ: serves 4M; 1M for the same reason as Claude's 200K.
    ModelFamily {
        pattern: "subq-savant",
        context_window: Some(1_000_000),
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    // Meta: 1,048,576 each. Ember is its Haiku-class model.
    ModelFamily {
        pattern: "muse-wonder",
        context_window: Some(1_000_000),
        vision: true,
        frontier: true,
    },
    ModelFamily {
        pattern: "muse-spark",
        context_window: Some(1_000_000),
        vision: true,
        frontier: true,
    },
    ModelFamily {
        pattern: "muse-ember",
        context_window: Some(1_000_000),
        vision: true,
        frontier: true,
    },
    // Open-weight vision families, whoever serves them.
    ModelFamily {
        pattern: "gemma",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "llava",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "qwen-vl",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "qwen2-vl",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "qwen2.5-vl",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "qwen3-vl",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "internvl",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "vision",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "pixtral",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
    ModelFamily {
        pattern: "mistral-large",
        vision: true,
        ..ModelFamily::UNKNOWN
    },
];

/// `(pattern, window)` of every family with a known window, in table order.
pub fn context_windows() -> impl Iterator<Item = (&'static str, usize)> {
    MODEL_FAMILIES
        .iter()
        .filter_map(|family| family.context_window.map(|window| (family.pattern, window)))
}

/// The patterns of families that see images.
pub fn vision_patterns() -> impl Iterator<Item = &'static str> {
    MODEL_FAMILIES
        .iter()
        .filter(|family| family.vision)
        .map(|family| family.pattern)
}

/// The patterns of frontier families.
pub fn frontier_patterns() -> impl Iterator<Item = &'static str> {
    MODEL_FAMILIES
        .iter()
        .filter(|family| family.frontier)
        .map(|family| family.pattern)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_are_lowercase_and_unique() {
        let mut seen = std::collections::HashSet::new();
        for family in MODEL_FAMILIES {
            assert!(!family.pattern.is_empty());
            assert_eq!(family.pattern, family.pattern.to_ascii_lowercase());
            assert!(seen.insert(family.pattern), "{} twice", family.pattern);
            assert!(
                family.context_window.is_some() || family.vision || family.frontier,
                "{} says nothing",
                family.pattern
            );
        }
    }

    /// A family's window must not be hidden by a broader row above it.
    #[test]
    fn no_window_row_is_shadowed() {
        let rows: Vec<_> = context_windows().collect();
        for (i, (pattern, _)) in rows.iter().enumerate() {
            assert!(
                !rows[..i]
                    .iter()
                    .any(|(above, _)| pattern.starts_with(above)),
                "{pattern} is shadowed"
            );
        }
    }
}
