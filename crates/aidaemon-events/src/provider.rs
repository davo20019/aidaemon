use serde_json::Value;

use crate::conversation::ToolCall;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderErrorKind {
    /// 401/403 — bad API key or permissions.
    Auth,
    /// 402 — billing/quota exhausted.
    Billing,
    /// 429 — rate limited; check retry_after_secs.
    RateLimit,
    /// A usage quota (a subscription plan's cap, a daily allowance) is used
    /// up until `resets_at`; waiting seconds does not help.
    QuotaExhausted,
    /// 400 — malformed request (e.g. missing thought_signature, invalid schema).
    BadRequest,
    /// 404 or "model not found" — bad model name.
    NotFound,
    /// 408, request timeout, or provider took too long.
    Timeout,
    /// Connection refused, DNS failure, reset, etc.
    Network,
    /// 500/502/503/504 — provider-side outage.
    ServerError,
    /// Provider returned a malformed success payload.
    /// Recovery is reason-aware (parse may be transient; shape is often deterministic).
    MalformedResponse,
    /// Anything else.
    Unknown,
    /// No model is connected. Not an infrastructure failure: waiting does
    /// not help, so it is never retried or deferred.
    NotConfigured,
}

impl ProviderErrorKind {
    /// Provider/account/platform failures that should preserve autonomous work
    /// for a later retry rather than count as semantic no-progress. Request
    /// shape and malformed-response failures are deliberately excluded.
    pub fn is_infrastructure_failure(self) -> bool {
        matches!(
            self,
            Self::Auth
                | Self::Billing
                | Self::QuotaExhausted
                | Self::RateLimit
                | Self::NotFound
                | Self::Timeout
                | Self::Network
                | Self::ServerError
        )
    }
}

/// Structured response mode requested for a provider call.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ResponseMode {
    /// Default free-form text / tool-call behavior.
    #[default]
    Text,
    /// Provider should return a JSON object response.
    JsonObject,
    /// Provider should enforce a specific JSON schema.
    JsonSchema {
        /// Schema name identifier for provider telemetry/debugging.
        name: String,
        /// Draft-compatible JSON schema object.
        schema: Value,
        /// Strict schema enforcement if supported by provider.
        strict: bool,
    },
}

/// Tool-call behavior requested for a provider call.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ToolChoiceMode {
    /// Provider decides whether to call tools.
    #[default]
    Auto,
    /// Disable all tool calls.
    None,
    /// Require at least one tool call.
    Required,
    /// Require a specific tool name.
    Specific(String),
}

/// Per-call provider control surface used by the agent loop.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ChatOptions {
    pub response_mode: ResponseMode,
    pub tool_choice: ToolChoiceMode,
    /// Override the provider's configured max_tokens for this call only.
    /// Used for billing-aware retry: when a 402 tells us how many tokens
    /// we can afford, we retry with a reduced cap instead of cascading.
    pub max_tokens_override: Option<u32>,
    /// Override the provider's configured reasoning_effort for this call only.
    /// Used for truncation recovery: when a thinking model spends all tokens on
    /// reasoning with no usable output, the retry reduces effort to "low".
    pub reasoning_effort_override: Option<String>,
    /// Security-sensitive callers can require exactly one physical provider
    /// attempt. Any provider error must return immediately instead of retrying,
    /// cascading, or stripping controls; otherwise failed attempts can consume
    /// unknowable tokens outside a hard aggregate budget.
    pub single_attempt_fail_closed: bool,
    /// With `single_attempt_fail_closed`, a failover chain may still move to
    /// its next model after an error that proves the attempt used nothing
    /// (a refused quota, bad credentials, an unknown model, no credit).
    /// Anything that may have been paid for still ends the call.
    pub fallback_when_unspent: bool,
    /// True when the current request has committed no tool work yet. A
    /// transient provider outage at that point costs nothing to wait out, so
    /// the recovery ladder may use a longer bounded backoff window before it
    /// gives up; once work has committed the ladder stays short so a
    /// half-done task closes from its receipts quickly.
    pub uncommitted_work: bool,
    /// llama.cpp KV-cache slot pin (`id_slot`) for this call only.
    ///
    /// `None` (the default) means "use the provider's background slot" when slot
    /// routing is enabled, and "omit the field entirely" when it is disabled.
    /// The interactive generation loop sets `Some(interactive_slot)` to keep the
    /// conversation's KV cache warm against background-task eviction.
    pub id_slot: Option<u32>,
    /// The conversation this call belongs to, for providers that route
    /// prompt-cache lookups by key.
    pub cache_key: Option<String>,
    /// The run's deferred tools and where each was loaded: an
    /// `aidaemon_core::ToolSurfacing` as JSON, carried through so a provider
    /// that keeps one tool block can surface loads without changing it.
    pub tool_surfacing: Option<serde_json::Value>,
}

/// Token usage statistics from an LLM API response.
#[derive(Debug, Clone, Default)]
pub struct TokenUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    /// Input tokens served from a provider-side cache, when reported.
    pub cached_input_tokens: Option<u32>,
    /// Input tokens newly written into a provider-side cache, when reported.
    pub cache_creation_input_tokens: Option<u32>,
    pub model: String,
    /// Server-reported prefill (prompt evaluation) wall time in milliseconds,
    /// when the backend exposes it (llama.cpp `timings.prompt_ms`). Lets us
    /// split end-to-end `latency_ms` into prefill vs decode instead of inferring
    /// it from token counts.
    pub prompt_ms: Option<f64>,
    /// Server-reported decode (token generation) wall time in milliseconds,
    /// when the backend exposes it (llama.cpp `timings.predicted_ms`).
    pub decode_ms: Option<f64>,
}

impl TokenUsage {
    pub fn fresh_input_tokens(&self) -> Option<u32> {
        self.cached_input_tokens
            .map(|cached| self.input_tokens.saturating_sub(cached))
    }

    /// Tokens to charge against work/cost budgets for this call: fresh input
    /// (cache-read tokens excluded — on a prefix-caching backend they are
    /// re-read from KV cache, not recomputed) plus output. Falls back to full
    /// input when the backend does not report cache info, so budgets never
    /// undercount blindly.
    ///
    /// This keeps daily/per-run goal budgets measuring real incremental work
    /// instead of re-billing the (~95%+ cached) system-prompt prefix on every
    /// turn, which otherwise made multi-turn goals hit their cap on near-free
    /// cache reads.
    pub fn budget_tokens(&self) -> u64 {
        let input = self.fresh_input_tokens().unwrap_or(self.input_tokens);
        input as u64 + self.output_tokens as u64
    }

    /// The fresh input a run's call is charged, given the run's previous
    /// call: a budget measures the work, not the health of the prompt cache.
    ///
    /// Each call of a run re-sends the previous request plus what is new
    /// since (the previous reply and its tool results), so on a working
    /// cache its uncached input is that growth. Uncached input past the
    /// growth is a cache miss, whether the provider's (an evicted or
    /// unrouted cache) or the daemon's own (a context-window cut rewrote the
    /// prefix, which the next call rebuilds): no new work, so it is not
    /// charged. The rule, with `prior` the run's previous call:
    ///
    /// - no previous call, or no cache info in the run so far:
    ///   [`Self::budget_tokens`]'s input (a miss reads as no info, so once a
    ///   call reported its cache, silence is a miss);
    /// - the request grew: fresh input, at most the growth;
    /// - the request shrank or stayed (a cut or a compaction): the growth is
    ///   unknown, so fresh input at most what the previous call was charged.
    ///
    /// Still, at least a [`MISS_CHARGE_DIVISOR`]th of the fresh input is
    /// charged: the budget also bounds what a run really spends, so a
    /// provider that stops caching altogether cannot run a task past it
    /// unseen (at most that many times its budget in real fresh input).
    ///
    /// Never more than [`Self::budget_tokens`] charges. Raw usage (events,
    /// telemetry, cost) keeps the provider's numbers; only budgets use this.
    pub fn work_input_tokens(&self, prior: Option<PriorCall>) -> u32 {
        let fresh = match self.fresh_input_tokens() {
            Some(fresh) => fresh,
            None if prior.is_some_and(|prior| prior.cache_reported) => self.input_tokens,
            None => return self.input_tokens,
        };
        let work = match prior {
            None => fresh,
            Some(prior) if self.input_tokens > prior.input_tokens => {
                fresh.min(self.input_tokens - prior.input_tokens)
            }
            Some(prior) => fresh.min(prior.charged_input),
        };
        work.max(fresh / MISS_CHARGE_DIVISOR)
    }

    /// [`Self::work_input_tokens`] plus output: what a run's call charges.
    pub fn work_tokens(&self, prior: Option<PriorCall>) -> u64 {
        u64::from(self.work_input_tokens(prior)) + u64::from(self.output_tokens)
    }

    /// What this call leaves for charging the run's next one.
    pub fn as_prior(&self, prior: Option<PriorCall>) -> PriorCall {
        PriorCall {
            input_tokens: self.input_tokens,
            charged_input: self.work_input_tokens(prior),
            cache_reported: self.cached_input_tokens.is_some()
                || prior.is_some_and(|prior| prior.cache_reported),
        }
    }
}

/// The share of a cache miss's fresh input a budget is still charged:
/// one in this many tokens ([`TokenUsage::work_input_tokens`]).
pub const MISS_CHARGE_DIVISOR: u32 = 4;

/// A run's previous model call, as [`TokenUsage::work_input_tokens`]
/// charges the next one against it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PriorCall {
    /// Its whole input, cached and fresh.
    pub input_tokens: u32,
    /// The fresh input it was charged.
    pub charged_input: u32,
    /// The provider reported its cache use, on this call or one before it.
    pub cache_reported: bool,
}

#[cfg(test)]
mod token_usage_budget_tests {
    use super::TokenUsage;

    #[test]
    fn budget_tokens_excludes_cached_prefix_reads() {
        // 15k prompt, 14.8k of it a cache hit -> only 200 fresh + 300 output is work.
        let u = TokenUsage {
            input_tokens: 15_000,
            output_tokens: 300,
            cached_input_tokens: Some(14_800),
            ..Default::default()
        };
        assert_eq!(u.budget_tokens(), 500);
    }

    #[test]
    fn budget_tokens_falls_back_to_full_input_without_cache_info() {
        let u = TokenUsage {
            input_tokens: 15_000,
            output_tokens: 300,
            cached_input_tokens: None,
            ..Default::default()
        };
        assert_eq!(u.budget_tokens(), 15_300);
    }

    fn call(input: u32, cached: u32, output: u32) -> TokenUsage {
        TokenUsage {
            input_tokens: input,
            output_tokens: output,
            cached_input_tokens: Some(cached),
            ..Default::default()
        }
    }

    /// Charge a run's calls in order, as the budget does.
    fn charge(calls: &[TokenUsage]) -> u64 {
        let mut prior = None;
        let mut total = 0;
        for usage in calls {
            total += usage.work_tokens(prior);
            prior = Some(usage.as_prior(prior));
        }
        total
    }

    /// A 30-call run that grows 2,000 tokens a call on a 20,000-token start,
    /// three ways: fully cached; with the provider missing its cache on
    /// three calls; and with the daemon cutting the context back twice (each
    /// cut call rebuilds all but the fixed start). The work is the same, so
    /// the charge is too, within one round's growth per cut.
    #[test]
    fn cache_misses_cost_the_budget_nothing() {
        let rounds = 30u32;
        let cached_run: Vec<TokenUsage> = (0..rounds)
            .map(|i| {
                let input = 20_000 + 2_000 * i;
                let cached = if i == 0 { 0 } else { input - 2_000 };
                call(input, cached, 300)
            })
            .collect();
        let fully_cached = charge(&cached_run);
        assert_eq!(fully_cached, 20_000 + 29 * 2_000 + 30 * 300);

        // A miss costs a quarter of its fresh input, not all of it.
        let mut provider_miss = cached_run.clone();
        let mut quarters = 0u64;
        for i in [5, 12, 20] {
            provider_miss[i as usize].cached_input_tokens = Some(0);
            quarters += u64::from(provider_miss[i as usize].input_tokens / 4 - 2_000);
        }
        assert_eq!(charge(&provider_miss), fully_cached + quarters);
        let raw: u64 = provider_miss.iter().map(TokenUsage::budget_tokens).sum();
        assert!(charge(&provider_miss) < raw);

        // Cuts at calls 10 and 20 bring the request back to 40,000 tokens;
        // only the fixed 15,000-token start stays cached on the cut call.
        let mut input = 20_000;
        let mut cut_run = Vec::new();
        for i in 0..rounds {
            let (sent, cached) = if i == 0 {
                (input, 0)
            } else if i == 10 || i == 20 {
                input = 40_000;
                (input, 15_000)
            } else {
                input += 2_000;
                (input, input - 2_000)
            };
            cut_run.push(call(sent, cached, 300));
        }
        let with_cuts = charge(&cut_run);
        // Charged as before, each cut's rebuild cost 23,000 tokens more; now
        // each costs at most a quarter of its 25,000 fresh tokens.
        let old: u64 = cut_run.iter().map(TokenUsage::budget_tokens).sum();
        assert_eq!(old, fully_cached + 2 * 23_000);
        assert!(
            with_cuts <= fully_cached + 2 * 25_000 / 4,
            "{with_cuts} vs {fully_cached}"
        );
    }

    /// A provider that never caches still runs a task into its budget: each
    /// call is charged at least a quarter of its fresh input.
    /// A miss arrives as no cache info at all.
    #[test]
    fn silence_after_a_report_is_a_miss() {
        let run = |missed| {
            let mut calls = vec![
                call(20_000, 10_000, 0),
                call(22_000, 0, 0),
                call(24_000, 0, 0),
            ];
            for silent in &mut calls[1..] {
                silent.cached_input_tokens = missed;
            }
            charge(&calls)
        };
        assert_eq!(run(None), run(Some(0)));
    }

    #[test]
    fn a_run_that_is_never_cached_is_still_charged() {
        let run: Vec<TokenUsage> = (0..40u32)
            .map(|i| call(150_000 + 1_000 * i, 0, 300))
            .collect();
        let raw: u64 = run.iter().map(TokenUsage::budget_tokens).sum();
        assert!(
            charge(&run) * 4 >= raw - 40 * 300 * 3,
            "{} vs {raw}",
            charge(&run)
        );
    }

    /// The rule never charges more than the fresh input, and keeps the old
    /// charge when the provider never reported cache use.
    #[test]
    fn the_work_charge_never_exceeds_the_fresh_charge() {
        let prior = Some(call(10_000, 9_000, 100).as_prior(None));
        let cheap = call(12_000, 11_500, 100);
        assert_eq!(cheap.work_tokens(prior), cheap.budget_tokens());
        let unreported = TokenUsage {
            input_tokens: 12_000,
            output_tokens: 100,
            ..Default::default()
        };
        let never = Some(call(10_000, 0, 100).as_prior(None)).map(|prior| super::PriorCall {
            cache_reported: false,
            ..prior
        });
        assert_eq!(unreported.work_tokens(never), 12_100);
        assert_eq!(call(12_000, 0, 100).work_tokens(None), 12_100);
    }
}

/// The LLM's response: either content text, tool calls, or both.
#[derive(Debug, Clone)]
pub struct ProviderResponse {
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Option<TokenUsage>,
    /// Internal reasoning from thinking models (e.g. Gemini thought parts).
    /// Not shown to users directly but available as fallback when content is empty.
    pub thinking: Option<String>,
    /// Optional provider-specific note about why no useful output was returned
    /// (for example Gemini finishReason/safety blocking metadata).
    pub response_note: Option<String>,
    /// The reply stopped at the output-token limit: its text is cut short.
    pub cut_off: bool,
}

/// A record of token usage from the database.
#[derive(Debug, Clone)]
pub struct TokenUsageRecord {
    pub model: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cached_input_tokens: Option<i64>,
    pub cache_creation_input_tokens: Option<i64>,
    pub call_id: Option<String>,
    pub created_at: String,
}

/// Token usage persistence.
#[async_trait::async_trait]
pub trait TokenUsageStore: Send + Sync {
    /// Record token usage from an LLM call.
    async fn record_token_usage(
        &self,
        _session_id: &str,
        _usage: &TokenUsage,
        _call_id: Option<&str>,
    ) -> anyhow::Result<()> {
        Ok(()) // default no-op
    }

    /// Get token usage records since a given datetime string (ISO 8601).
    async fn get_token_usage_since(&self, _since: &str) -> anyhow::Result<Vec<TokenUsageRecord>> {
        Ok(vec![]) // default no-op
    }

    /// Get token usage grouped by session_id since a given datetime.
    /// Returns Vec of (session_id, total_input_tokens, total_output_tokens, request_count).
    async fn get_token_usage_by_session(
        &self,
        _since: &str,
    ) -> anyhow::Result<Vec<(String, i64, i64, i64)>> {
        Ok(vec![]) // default no-op
    }

    /// Create (once) and read the immutable token budget for one mandate
    /// decision run. Implementations must validate the exact active mandate
    /// authority epoch and running goal-run fence. Returning success without
    /// durable enforcement would make autonomous execution fail open, so the
    /// default is deliberately unsupported.
    async fn ensure_mandate_run_token_budget(
        &self,
        _goal_run_id: &str,
        _mandate_id: &str,
        _mandate_version: i64,
        _budget_per_cycle: i64,
    ) -> anyhow::Result<(i64, i64)> {
        anyhow::bail!("durable mandate run token budgets are not supported by this store")
    }

    /// Try to serialize one model call across every worker in a mandate run.
    /// Returns `(acquired, tokens_used, budget_per_cycle)`. `acquired = false`
    /// means either another call holds the lease or the immutable cycle budget
    /// is exhausted; callers distinguish those states from the counters.
    async fn try_acquire_mandate_run_token_lease(
        &self,
        _goal_run_id: &str,
        _mandate_id: &str,
        _mandate_version: i64,
        _lease_token: &str,
        _lease_secs: i64,
    ) -> anyhow::Result<(bool, i64, i64)> {
        anyhow::bail!("durable mandate run token budgets are not supported by this store")
    }

    /// Mark the exact acquired lease as physically dispatched and
    /// pessimistically reserve its entire remaining cycle balance. This must
    /// commit before provider I/O begins.
    async fn mark_mandate_run_token_lease_dispatched(
        &self,
        _goal_run_id: &str,
        _mandate_id: &str,
        _mandate_version: i64,
        _lease_token: &str,
    ) -> anyhow::Result<bool> {
        anyhow::bail!("durable mandate run token budgets are not supported by this store")
    }

    /// Atomically replace a dispatched call's pessimistic reservation with
    /// trusted actual usage and release the exact call lease. Returns
    /// `(tokens_used, budget_per_cycle)`.
    async fn settle_mandate_run_token_lease(
        &self,
        _goal_run_id: &str,
        _lease_token: &str,
        _delta_tokens: i64,
    ) -> anyhow::Result<(i64, i64)> {
        anyhow::bail!("durable mandate run token budgets are not supported by this store")
    }

    /// Release a call lease only when the caller proves provider dispatch never
    /// began. A stale/mismatched lease must not release a newer worker's call.
    async fn release_mandate_run_token_lease(
        &self,
        _goal_run_id: &str,
        _lease_token: &str,
    ) -> anyhow::Result<bool> {
        anyhow::bail!("durable mandate run token budgets are not supported by this store")
    }
}
