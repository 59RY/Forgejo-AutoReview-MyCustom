use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// Answer budget, in tokens, below which a review body is unlikely
/// to fit next to the thinking budget; see
/// [`reasoning_cap_risks_starving_answer`].
pub const MIN_REASONING_ANSWER_TOKENS: u32 = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    Cheap,
    Embedding,
    Reasoning,
}

/// Reasoning effort requested from the provider on chat completions,
/// sent as the `reasoning.effort` field. Backends that do not support
/// reasoning models ignore it. Serializes lowercase (`low` / `medium`
/// / `high`) to match the wire vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    High,
    Low,
    Medium,
}

impl ReasoningEffort {
    /// Wire name of this effort level (`low` / `medium` / `high`).
    #[inline]
    #[must_use = "the wire name is the result; ignoring it discards the conversion"]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Low => "low",
            Self::Medium => "medium",
        }
    }

    /// Parse a wire name, tolerating surrounding whitespace and any
    /// letter case, so operator-supplied env values like `High` work.
    #[inline]
    #[must_use = "the parsed effort is the result; ignoring it discards the parse"]
    pub fn from_wire_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "high" => Some(Self::High),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            _ => None,
        }
    }

    /// Approximate percentage of a completion cap that `OpenRouter`
    /// carves out for the Anthropic thinking budget at this effort
    /// (low ~20%, medium ~50%, high ~80%). The ratios are the
    /// provider's sizing heuristic, not a guarantee; they only feed
    /// the starvation estimate in [`estimated_answer_tokens`].
    #[inline]
    #[must_use = "the percentage is the result; ignoring it discards the estimate input"]
    pub const fn thinking_budget_percent(self) -> u32 {
        match self {
            Self::Low => 20,
            Self::Medium => 50,
            Self::High => 80,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Assistant,
    Tool,
    User,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[expect(
    clippy::exhaustive_structs,
    reason = "ar-review (heal) builds Message by struct literal; #[non_exhaustive] \
              would break that dependent"
)]
#[expect(
    clippy::arbitrary_source_item_ordering,
    reason = "field order is the serialized JSON key order (role before content, as on the \
              OpenAI wire); reordering changes the serialized message"
)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl Message {
    #[inline]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
        }
    }

    #[inline]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    /// JSON Schema constraint. Providers that support `response_format` use it
    /// natively; others fall back to a strict prompt instruction.
    JsonSchema {
        name: String,
        schema: serde_json::Value,
    },
    Text,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[expect(
    clippy::exhaustive_structs,
    reason = "dependents build CompleteRequest by struct literal with ..Default::default(); \
              #[non_exhaustive] would break every call site"
)]
#[expect(
    clippy::arbitrary_source_item_ordering,
    reason = "field order is the serialized JSON key order of a request; reordering changes the \
              serialized request"
)]
pub struct CompleteRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[expect(
    clippy::exhaustive_structs,
    reason = "ar-review, ar-chat and ar-orchestrator (including provider fakes) build \
              CompleteResponse by struct literal; #[non_exhaustive] would break them"
)]
pub struct CompleteResponse {
    pub content: String,
    #[serde(default)]
    pub input_tokens: u32,
    #[serde(default)]
    pub output_tokens: u32,
}

#[derive(Debug, thiserror::Error)]
#[expect(
    clippy::error_impl_error,
    reason = "public name imported crate-wide as ar_llm::Error; renaming it changes the crate API"
)]
pub enum Error {
    #[error("decode error: {0}")]
    Decode(String),
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("invalid base URL: {0}")]
    InvalidBaseUrl(String),
    #[error("no provider configured for tier {0:?}")]
    NoProvider(ModelTier),
    #[error("provider error {status}: {body}")]
    Provider { status: u16, body: String },
    #[error("operation not supported by provider")]
    Unsupported,
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn complete(&self, req: CompleteRequest) -> Result<CompleteResponse, Error>;

    #[inline]
    fn completion_model_name(&self) -> String {
        "completion-model".to_owned()
    }

    #[inline]
    async fn embed(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>, Error> {
        Err(Error::Unsupported)
    }

    #[inline]
    async fn embed_with_usage(&self, texts: &[String]) -> Result<(Vec<Vec<f32>>, u32, u32), Error> {
        let vectors = self.embed(texts).await?;
        Ok((vectors, 0, 0))
    }

    #[inline]
    fn embedding_model_name(&self) -> String {
        "embedding-model".to_owned()
    }

    #[inline]
    fn provider_base_url(&self) -> String {
        String::new()
    }

    #[inline]
    fn provider_model_name(&self, tier: ModelTier) -> String {
        match tier {
            ModelTier::Embedding => self.embedding_model_name(),
            ModelTier::Cheap | ModelTier::Reasoning => self.completion_model_name(),
        }
    }
}

/// Tokens estimated to remain for the answer itself when a
/// completion cap of `max_tokens` is combined with `effort`: the
/// cap minus the effort's approximate thinking share
/// ([`ReasoningEffort::thinking_budget_percent`]).
#[inline]
#[must_use = "the estimate is the result; ignoring it discards the computation"]
pub fn estimated_answer_tokens(effort: ReasoningEffort, max_tokens: u32) -> u32 {
    let percent = u64::from(effort.thinking_budget_percent());
    let cap = u64::from(max_tokens);
    // The product fits a u64 for every u32 cap (percent <= 80) and
    // the quotient never exceeds the cap, so narrowing the quotient
    // back to u32 is lossless; the early returns are unreachable
    // safeguards, not expected paths.
    let Some(product) = cap.checked_mul(percent) else {
        return max_tokens;
    };
    let Some(thinking) = product.checked_div(100) else {
        return max_tokens;
    };
    match u32::try_from(thinking) {
        Ok(thinking_tokens) => max_tokens.saturating_sub(thinking_tokens),
        Err(_) => max_tokens,
    }
}

/// Whether combining `effort` with a completion cap risks starving
/// the answer: both must be set, and the estimated answer budget
/// ([`estimated_answer_tokens`]) must fall under
/// [`MIN_REASONING_ANSWER_TOKENS`].
#[inline]
#[must_use = "the risk verdict is the result; ignoring it discards the check"]
pub fn reasoning_cap_risks_starving_answer(
    effort: Option<ReasoningEffort>,
    max_tokens: Option<u32>,
) -> bool {
    match (effort, max_tokens) {
        (Some(level), Some(cap)) => {
            estimated_answer_tokens(level, cap) < MIN_REASONING_ANSWER_TOKENS
        }
        _ => false,
    }
}

/// Warn when a reasoning effort combined with a small completion
/// cap can starve the answer, per
/// [`reasoning_cap_risks_starving_answer`]. On `OpenRouter` /
/// Anthropic the thinking budget is carved out of `max_tokens`, so
/// a truncated review does not fail open: the self-heal loop
/// retries against the same cap and the review fails. Callers that
/// build a reasoning provider from operator settings (the gateway,
/// `agentcore serve`, `review once`, `bench run`) call this so the
/// combination surfaces at startup rather than at the first failed
/// review.
#[inline]
pub fn warn_if_reasoning_cap_starves_thinking(
    effort: Option<ReasoningEffort>,
    max_tokens: Option<u32>,
) {
    if !reasoning_cap_risks_starving_answer(effort, max_tokens) {
        return;
    }
    let (Some(effort_level), Some(cap)) = (effort, max_tokens) else {
        return;
    };
    tracing::warn!(
        effort = effort_level.as_str(),
        cap,
        estimated_answer_tokens = estimated_answer_tokens(effort_level, cap),
        "LLM_REASONING_MAX_TOKENS is small for the configured LLM_REASONING_EFFORT: \
         on OpenRouter/Anthropic the thinking budget is carved out of max_tokens \
         (roughly 20/50/80% for low/medium/high), so the cap can starve the review \
         JSON and fail reviews through the self-heal retry loop; raise the cap or \
         lower the effort"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimated_answer_tokens_subtracts_the_thinking_share() {
        // Shares are approximate: low ~20%, medium ~50%, high ~80%.
        assert_eq!(estimated_answer_tokens(ReasoningEffort::High, 8192), 1639);
        assert_eq!(estimated_answer_tokens(ReasoningEffort::High, 0x4000), 3277);
        assert_eq!(
            estimated_answer_tokens(ReasoningEffort::Medium, 0x4000),
            8192
        );
        assert_eq!(estimated_answer_tokens(ReasoningEffort::Low, 4096), 3277);
    }

    #[test]
    fn reasoning_cap_risks_starving_answer_only_when_the_estimate_is_small() {
        // High effort leaves ~20% of the cap for the answer, so even
        // 8192 tokens estimate under the floor.
        assert!(reasoning_cap_risks_starving_answer(
            Some(ReasoningEffort::High),
            Some(8192)
        ));
        assert!(reasoning_cap_risks_starving_answer(
            Some(ReasoningEffort::High),
            Some(2048)
        ));
        for (effort, cap) in [
            (Some(ReasoningEffort::Medium), Some(0x4000)),
            (Some(ReasoningEffort::High), Some(0x4000)),
            (Some(ReasoningEffort::Low), Some(4096)),
            (Some(ReasoningEffort::High), None),
            (None, Some(512)),
            (None, None),
        ] {
            assert!(
                !reasoning_cap_risks_starving_answer(effort, cap),
                "effort={effort:?} cap={cap:?} must not warn"
            );
        }
    }
}
