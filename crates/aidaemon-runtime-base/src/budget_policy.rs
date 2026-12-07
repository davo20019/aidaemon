//! Token budget limits and the pure policy for a used-up budget, below the
//! engine so authority and the turn can name them.

pub const GOAL_BUDGET_EXHAUSTED: &str = "the goal's token budget is used up";
/// How often, and how far, a used-up budget may extend.
pub const TASK_MAX_BUDGET_EXTENSIONS: usize = 3;
pub const TASK_HARD_TOKEN_CAP: u64 = 2_000_000;
pub const SCHEDULED_MAX_BUDGET_EXTENSIONS: usize = 1;
pub const SCHEDULED_HARD_TOKEN_CAP: i64 = 2_000_000;
pub const MANDATE_BUDGET_EXHAUSTED: &str = "the mandate cycle's token balance is exhausted";

/// The task budget's one 80% warning is due: past 80%, not yet exhausted,
/// not already given.
pub fn task_budget_warning_due(used: u64, budget: u64, already_sent: bool) -> bool {
    budget > 0 && !already_sent && used >= budget.saturating_mul(80) / 100 && used < budget
}

/// The run's task token budget (0 means none). A scheduled run with a
/// per-check budget is bounded by that run budget (with its own extension
/// and alert), so the task budget does not stack on top of it. Without one,
/// the configured task budget applies.
pub fn task_token_budget(configured: Option<u64>, scheduled_per_check: Option<i64>) -> u64 {
    match scheduled_per_check.filter(|budget| *budget > 0) {
        Some(_) => 0,
        None => configured.unwrap_or(0),
    }
}

/// One request's task token budget: the whole tree's, the turn and every
/// plain sub-agent it starts. Its tokens, its limit, its extensions and its
/// progress are one record, so the tree is charged once and extended once
/// (live 2026-11-13: two helpers charged the tree's shared counter but each
/// held its own 500,000 limit and its own extension count, so each
/// compared the tree's 513,391 tokens with its own limit, one extended on
/// its own and the other asked the owner mid-run).
#[derive(Debug, Default)]
pub struct TreeBudget {
    tokens: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// 0: none. Set by the tree's first turn ([`Self::start`]).
    limit: std::sync::atomic::AtomicU64,
    started: std::sync::atomic::AtomicBool,
    /// Distinct successful operations across the tree: its progress.
    successes: std::sync::atomic::AtomicUsize,
    /// Each member's (the turn's and each helper's, by session) latest
    /// model call, which its next call is charged against
    /// ([`aidaemon_events::provider::TokenUsage::work_tokens`]).
    prior_calls:
        std::sync::Mutex<std::collections::HashMap<String, aidaemon_events::provider::PriorCall>>,
    warned: std::sync::atomic::AtomicBool,
    /// Extensions so far, and the progress at the last one. Held while one
    /// member decides, so a second member that hit the same limit waits for
    /// that decision instead of making its own.
    extensions: tokio::sync::Mutex<Extensions>,
    /// `extensions.count`, readable without the lock: the 80% warning reads
    /// it while a member may be deciding ([`Self::outlook`]).
    extension_count: std::sync::atomic::AtomicUsize,
}

/// What a used-up task budget will do, as far as it is known before the
/// limit: the typed facts the 80% warning states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetOutlook {
    /// A run still making progress is extended without asking, up to `to`.
    Extendable { to: u64 },
    /// The owner decides whether it continues ([`BudgetStep::Ask`] to the
    /// owner: the automatic extensions are used up).
    OwnerDecides,
    /// It stops there: the hard cap, or a request that is not the owner's
    /// (whose ask has no one to answer it).
    Stops,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Extensions {
    pub count: usize,
    pub successes_at_last: usize,
}

impl TreeBudget {
    /// The tree's budget as its first turn sets it; later members keep it.
    pub fn start(&self, limit: u64) {
        if !self.started.swap(true, std::sync::atomic::Ordering::SeqCst) {
            self.limit.store(limit, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// The tree's token counter.
    pub fn tokens(&self) -> std::sync::Arc<std::sync::atomic::AtomicU64> {
        self.tokens.clone()
    }

    /// The latest model call `member` was charged for, if any.
    pub fn prior_call(&self, member: &str) -> Option<aidaemon_events::provider::PriorCall> {
        self.prior_calls
            .lock()
            .ok()
            .and_then(|calls| calls.get(member).copied())
    }

    /// Charge `member`'s latest model call by the work rule
    /// ([`aidaemon_events::provider::TokenUsage::work_tokens`]: a cache
    /// miss, the provider's or a context cut's, is not new work) and
    /// remember it for the member's next call. Returns the charge and the
    /// tree's total after it.
    pub fn charge_call(
        &self,
        member: &str,
        usage: &aidaemon_events::provider::TokenUsage,
    ) -> (u64, u64) {
        let delta = match self.prior_calls.lock() {
            Ok(mut calls) => {
                let prior = calls.get(member).copied();
                calls.insert(member.to_string(), usage.as_prior(prior));
                usage.work_tokens(prior)
            }
            Err(_) => usage.budget_tokens(),
        };
        (delta, self.charge(delta))
    }

    /// Charge `delta` tokens; the tree's total after it.
    pub fn charge(&self, delta: u64) -> u64 {
        self.tokens
            .fetch_add(delta, std::sync::atomic::Ordering::Relaxed)
            + delta
    }

    pub fn used(&self) -> u64 {
        self.tokens.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn limit(&self) -> u64 {
        self.limit.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// A member of the tree made a new distinct successful operation (a
    /// tool and arguments not seen succeed before in its run).
    pub fn note_success(&self) {
        self.successes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether the tree made progress since its last budget decision: some
    /// member made a new distinct successful operation since the last
    /// extension (the first decision counts from the start). Its receipts
    /// decide, not whether its latest call repeated an earlier one: a
    /// repeat adds nothing and takes nothing away, so re-reading a result
    /// the context window cut to a stub is neutral, and a helper checking
    /// on its running command while its sibling works is waiting, not
    /// stuck (live 2026-11-14: asked at 500,044 of 500,000 tokens,
    /// "Nothing new has succeeded", while two helpers were installing a
    /// site each).
    pub fn progressed(&self, extensions: &Extensions) -> bool {
        self.successes() > extensions.successes_at_last
    }

    pub fn successes(&self) -> usize {
        self.successes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// How high an owner's run of this tree may still be extended without
    /// asking ([`task_budget_step`]): `None` when no extension is left (the
    /// hard cap is reached or every extension used). Read without the
    /// decision lock, so a member deciding meanwhile changes nothing.
    /// Extensions also need progress, which only the step at the limit can
    /// judge.
    pub fn extendable_to(&self) -> Option<u64> {
        let count = self
            .extension_count
            .load(std::sync::atomic::Ordering::SeqCst);
        (count < TASK_MAX_BUDGET_EXTENSIONS && self.limit() < TASK_HARD_TOKEN_CAP)
            .then_some(TASK_HARD_TOKEN_CAP)
    }

    /// What the limit will do for a run of this tree, `owners` when the
    /// owner wrote the request: the step [`task_budget_step`] takes there,
    /// with progress still to be judged.
    pub fn outlook(&self, owners: bool) -> BudgetOutlook {
        if self.limit() >= TASK_HARD_TOKEN_CAP || !owners {
            return BudgetOutlook::Stops;
        }
        match self.extendable_to() {
            Some(to) => BudgetOutlook::Extendable { to },
            None => BudgetOutlook::OwnerDecides,
        }
    }

    /// The tree's one 80% warning: `true` once, for the member that gives it.
    pub fn take_warning(&self) -> bool {
        let (used, limit) = (self.used(), self.limit());
        task_budget_warning_due(
            used,
            limit,
            self.warned.load(std::sync::atomic::Ordering::Relaxed),
        ) && !self.warned.swap(true, std::sync::atomic::Ordering::Relaxed)
    }

    /// Decide over the tree's extensions, one member at a time.
    pub async fn deciding(&self) -> tokio::sync::MutexGuard<'_, Extensions> {
        self.extensions.lock().await
    }

    /// Raise the limit, recording the extension and the progress at it.
    pub fn extend(&self, to: u64, extensions: &mut Extensions) {
        self.limit.store(to, std::sync::atomic::Ordering::SeqCst);
        extensions.count += 1;
        extensions.successes_at_last = self.successes();
        self.extension_count
            .store(extensions.count, std::sync::atomic::Ordering::SeqCst);
    }
}

/// What a used-up task budget does next, under the configured
/// auto-extension policy: up to [`TASK_MAX_BUDGET_EXTENSIONS`] extensions,
/// never past [`TASK_HARD_TOKEN_CAP`], each while the tree made new
/// progress since the last.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetStep {
    /// Within the policy: extend without asking.
    Extend { to: u64 },
    /// Past the policy: more spending is the owner's decision.
    Ask { to: u64, why: AskWhy },
    /// At the hard cap: nothing can extend it.
    Stop,
}

/// Why spending more is the owner's decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AskWhy {
    /// The automatic extensions the policy allows are used up.
    ExtensionsUsed(usize),
    /// Nothing new succeeded anywhere in the request since the budget last
    /// grew.
    NoProgress,
    /// The request is not the owner's own.
    NotOwners,
}

impl AskWhy {
    /// Why the owner is asked, in plain words.
    pub fn words(self) -> String {
        match self {
            Self::ExtensionsUsed(count) => format!(
                "It already grew {count} time{} on its own, the most the budget policy allows.",
                if count == 1 { "" } else { "s" }
            ),
            Self::NoProgress => {
                "Nothing new has succeeded since the budget last grew, so it may be stuck."
                    .to_string()
            }
            Self::NotOwners => "This request did not come from you.".to_string(),
        }
    }
}

/// The policy for a used-up task budget of `limit` at `used` tokens, given
/// whether the tree made progress since its last extension
/// ([`TreeBudget::progressed`]).
pub fn task_budget_step(
    used: u64,
    limit: u64,
    extensions: Extensions,
    progressed: bool,
    owners: bool,
) -> BudgetStep {
    let cap = TASK_HARD_TOKEN_CAP;
    let to = limit
        .saturating_mul(2)
        .max(used.saturating_add(limit / 2))
        .min(cap);
    if limit >= cap || to <= used {
        return BudgetStep::Stop;
    }
    let why = if !owners {
        AskWhy::NotOwners
    } else if extensions.count >= TASK_MAX_BUDGET_EXTENSIONS {
        AskWhy::ExtensionsUsed(extensions.count)
    } else if !progressed {
        AskWhy::NoProgress
    } else {
        return BudgetStep::Extend { to };
    };
    BudgetStep::Ask { to, why }
}

#[cfg(test)]
mod extendable_tests {
    use super::*;

    #[tokio::test]
    async fn a_tree_is_extendable_until_its_extensions_or_the_cap_run_out() {
        let tree = TreeBudget::default();
        tree.start(500_000);
        assert_eq!(tree.extendable_to(), Some(TASK_HARD_TOKEN_CAP));
        {
            let mut extensions = tree.deciding().await;
            // A member deciding does not hide what is still possible (the
            // 80% warning used to say "wrap up" whenever one was).
            assert_eq!(tree.extendable_to(), Some(TASK_HARD_TOKEN_CAP));
            assert_eq!(
                tree.outlook(true),
                BudgetOutlook::Extendable {
                    to: TASK_HARD_TOKEN_CAP
                }
            );
            for _ in 0..TASK_MAX_BUDGET_EXTENSIONS {
                tree.extend(1_000_000, &mut extensions);
            }
        }
        assert_eq!(tree.extendable_to(), None, "every extension used");
        assert_eq!(tree.outlook(true), BudgetOutlook::OwnerDecides);
        assert_eq!(tree.outlook(false), BudgetOutlook::Stops);

        let capped = TreeBudget::default();
        capped.start(TASK_HARD_TOKEN_CAP);
        assert_eq!(capped.extendable_to(), None, "already at the cap");
        assert_eq!(capped.outlook(true), BudgetOutlook::Stops);
    }

    /// Each member is charged against its own previous call: a helper's
    /// first call is not mistaken for growth over its parent's.
    #[test]
    fn each_member_is_charged_against_its_own_previous_call() {
        use aidaemon_events::provider::TokenUsage;
        let call = |input: u32, cached: u32| TokenUsage {
            input_tokens: input,
            output_tokens: 100,
            cached_input_tokens: Some(cached),
            ..Default::default()
        };
        let tree = TreeBudget::default();
        assert_eq!(tree.charge_call("turn", &call(20_000, 0)), (20_100, 20_100));
        assert_eq!(tree.charge_call("helper", &call(8_000, 0)).0, 8_100);
        // The turn's next call misses the cache: its 3,000-token growth is
        // the work, but a miss is charged at least a quarter of its fresh
        // input (5,750).
        assert_eq!(tree.charge_call("turn", &call(23_000, 0)).0, 5_850);
        assert_eq!(tree.used(), 34_050);
        assert_eq!(
            tree.prior_call("helper").map(|p| p.input_tokens),
            Some(8_000)
        );
    }
}
