//! Second-pass verification of LLM review findings.
//!
//! Calls the cheap-tier model with the candidate findings and, per
//! finding, the diff excerpt covering its cited lines, and asks for
//! per-finding "keep / drop" verdicts. Drops any finding the
//! verifier doesn't corroborate. Falls open (returns the input
//! unchanged) when the cheap tier isn't configured or the verifier's
//! response is malformed — verifier failures shouldn't drop real
//! findings. A finding whose cited lines have no excerpt in the
//! diff is likewise never dropped: the verifier cannot contradict
//! material it was never shown.

use crate::diff::{excerpt_for_cited_lines, CHEAP_TIER_DIFF_CAP};
use crate::error::ReviewError;
use ar_llm::{CompleteRequest, Message, ModelTier, ResponseFormat, Router};
use ar_prompts::{
    validate_verification_output, verification_schema, verification_system_prompt, FindingSide,
    ReviewFinding, ReviewOutput, ReviewSeverity, VerificationVerdict,
};
use core::fmt::Write as _;
use std::collections::HashSet;

/// Retained findings and which blockers lack corroboration.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) struct Verification {
    /// Output after dropping contradicted findings.
    pub output: ReviewOutput,
    /// Retained blockers with no positive verifier verdict.
    pub uncertain: Vec<ReviewFinding>,
}

impl Verification {
    /// Retain the candidates without treating them as independently confirmed.
    pub(super) fn unavailable(output: ReviewOutput) -> Self {
        let uncertain = output
            .findings
            .iter()
            .filter(|finding| finding.severity == ReviewSeverity::Error)
            .cloned()
            .collect();
        Self { output, uncertain }
    }
}

/// Run the verifier over `output.findings` against the diff that
/// produced them. Returns a new `ReviewOutput` with only the findings
/// the verifier corroborated.
///
/// Behavior when the verifier can't run (no Cheap tier configured,
/// LLM error, malformed JSON): returns the input unchanged. Verifier
/// failures must not silently drop real findings.
///
/// # Errors
///
/// Currently never returns an error: every verifier failure falls open
/// to the unchanged input. The `Result` keeps room for hard failures.
#[inline]
#[expect(
    clippy::module_name_repetitions,
    reason = "ar-cli (bench) calls this as ar_review::verify_findings; renaming it breaks that \
              crate"
)]
pub async fn verify_findings(
    router: &Router,
    output: ReviewOutput,
    diff: &str,
) -> Result<ReviewOutput, ReviewError> {
    Ok(verify_with_evidence(router, output, diff).await.output)
}

/// Verify candidates and preserve uncertainty for omitted or failed verdicts.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) async fn verify_with_evidence(
    router: &Router,
    output: ReviewOutput,
    diff: &str,
) -> Verification {
    if router.provider(ModelTier::Cheap).is_err() || output.findings.is_empty() {
        return Verification::unavailable(output);
    }

    let excerpts = build_excerpts(&output, diff);
    let covered: HashSet<usize> = excerpts
        .iter()
        .enumerate()
        .filter(|pair| pair.1.is_some())
        .map(|(index, _)| index)
        .collect();
    if covered.is_empty() {
        // No finding has any diff material to be judged against;
        // skip the call and fail open entirely.
        return Verification::unavailable(output);
    }

    let prompt = render_user_prompt(&output, &excerpts);
    let req = CompleteRequest {
        system: Some(verification_system_prompt().to_owned()),
        messages: vec![Message::user(prompt)],
        response_format: Some(ResponseFormat::JsonSchema {
            name: "Verification".to_owned(),
            schema: verification_schema().clone(),
        }),
        // Determinism: same finding + diff → same verdict.
        temperature: Some(0.0),
        ..Default::default()
    };

    let resp = match router.complete(ModelTier::Cheap, req).await {
        Ok(response) => response,
        Err(err) => {
            tracing::warn!(error = %err, "verifier LLM call failed; keeping all findings");
            return Verification::unavailable(output);
        }
    };
    let verdicts = match validate_verification_output(&resp.content) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::warn!(error = %err, "verifier output failed validation; keeping all findings");
            return Verification::unavailable(output);
        }
    };

    apply_verdicts(output, &verdicts.verdicts, &covered)
}

/// Excerpt, per finding, the diff material covering its cited
/// lines, bounded in total by the cheap-tier diff budget. A finding
/// whose excerpt would exceed the remaining budget is left
/// uncovered — and therefore fail-open — instead of crowding out
/// the findings after it with material that stops mid-hunk.
fn build_excerpts(output: &ReviewOutput, diff: &str) -> Vec<Option<String>> {
    let mut remaining = CHEAP_TIER_DIFF_CAP;
    let mut excerpts = Vec::with_capacity(output.findings.len());
    for finding in &output.findings {
        let excerpt = excerpt_for_cited_lines(
            diff,
            &finding.path,
            finding.side == FindingSide::Old,
            finding.line_start,
            finding.line_end,
        )
        .filter(|text| text.len() <= remaining);
        if let Some(text) = excerpt.as_deref() {
            remaining = remaining.saturating_sub(text.len());
        }
        excerpts.push(excerpt);
    }
    excerpts
}

/// Drop contradicted findings and mark those without a verdict as
/// uncertain. A drop verdict only counts for a finding in
/// `covered` — one whose cited lines were actually excerpted into
/// the verifier's prompt. Any other finding is retained (and, for
/// errors, reported as uncertain, like a finding with no verdict).
fn apply_verdicts(
    output: ReviewOutput,
    verdicts: &[VerificationVerdict],
    covered: &HashSet<usize>,
) -> Verification {
    let dropped_indices: HashSet<usize> = verdicts
        .iter()
        .filter(|verdict| !verdict.keep && covered.contains(&verdict.finding_index))
        .map(|verdict| verdict.finding_index)
        .collect();

    let kept_indices: HashSet<_> = verdicts
        .iter()
        .filter(|verdict| verdict.keep)
        .map(|verdict| verdict.finding_index)
        .collect();
    let mut uncertain = Vec::new();
    let kept: Vec<_> = output
        .findings
        .into_iter()
        .enumerate()
        .filter_map(|(index, finding)| {
            if dropped_indices.contains(&index) {
                return None;
            }
            if finding.severity == ReviewSeverity::Error && !kept_indices.contains(&index) {
                uncertain.push(finding.clone());
            }
            Some(finding)
        })
        .collect();

    let dropped = dropped_indices.len();
    if dropped > 0 {
        tracing::info!(
            dropped,
            kept = kept.len(),
            "verifier dropped suspect findings"
        );
    }

    Verification {
        output: ReviewOutput {
            findings: kept,
            ..output
        },
        uncertain,
    }
}

/// Render the verifier's user prompt: numbered findings, then the
/// diff excerpt for each finding, labelled by finding index.
fn render_user_prompt(output: &ReviewOutput, excerpts: &[Option<String>]) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("Findings to verify:\n");
    for (index, finding) in output.findings.iter().enumerate() {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "fmt::Write for String never returns Err, so there is no error to handle"
        )]
        #[expect(
            clippy::use_debug,
            reason = "the prompt names each severity by its variant name (Error, Warning, ...), \
                      which is what the Debug format prints"
        )]
        let _ = writeln!(
            out,
            "{index}. [{:?}] {}:{} ({:?} side) — {}",
            finding.severity, finding.path, finding.line_start, finding.side, finding.message
        );
    }
    out.push_str("\nDiff excerpts (the hunks around each finding's cited lines):\n");
    for (index, excerpt) in excerpts.iter().enumerate() {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "fmt::Write for String never returns Err, so there is no error to handle"
        )]
        let _ = writeln!(
            out,
            "\nFor finding {index}:{}",
            if excerpt.is_some() {
                ""
            } else {
                " (no diff excerpt available)"
            }
        );
        if let Some(text) = excerpt.as_deref() {
            out.push_str("```diff\n");
            out.push_str(text);
            if !text.ends_with('\n') {
                out.push('\n');
            }
            out.push_str("```\n");
        }
    }
    out.push_str("\nFor each finding above, decide whether the diff corroborates it.\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::sync::Arc;
    use ar_llm::{CompleteResponse, Error as LlmError, LlmProvider};
    use ar_prompts::{FindingSide, ReviewFinding, ReviewSeverity};
    use async_trait::async_trait;
    use std::sync::Mutex;

    struct CannedProvider(Mutex<Option<String>>);

    #[async_trait]
    impl LlmProvider for CannedProvider {
        #[expect(
            clippy::unwrap_used,
            reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
        )]
        async fn complete(&self, _req: CompleteRequest) -> Result<CompleteResponse, LlmError> {
            Ok(CompleteResponse {
                content: self.0.lock().unwrap().take().unwrap_or_default(),
                input_tokens: 0,
                output_tokens: 0,
            })
        }
    }

    struct CapturingProvider {
        prompt: Arc<Mutex<Option<String>>>,
        response: Mutex<Option<String>>,
    }

    #[async_trait]
    impl LlmProvider for CapturingProvider {
        #[expect(
            clippy::unwrap_used,
            reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
        )]
        async fn complete(&self, req: CompleteRequest) -> Result<CompleteResponse, LlmError> {
            if let Some(message) = req.messages.first() {
                *self.prompt.lock().unwrap() = Some(message.content.clone());
            }
            Ok(CompleteResponse {
                content: self.response.lock().unwrap().take().unwrap_or_default(),
                input_tokens: 0,
                output_tokens: 0,
            })
        }
    }

    /// A small real diff whose file sections cover `f0.rs`..`f3.rs`
    /// on the new side (line 0 = the file header, lines 1–3 = the hunk).
    fn test_diff() -> String {
        concat!(
            "diff --git a/f0.rs b/f0.rs\n--- a/f0.rs\n+++ b/f0.rs\n@@ -1,3 +1,3 @@\n one\n-old\n+new\n three\n",
            "diff --git a/f1.rs b/f1.rs\n--- a/f1.rs\n+++ b/f1.rs\n@@ -1,3 +1,3 @@\n one\n-old\n+new\n three\n",
            "diff --git a/f2.rs b/f2.rs\n--- a/f2.rs\n+++ b/f2.rs\n@@ -1,3 +1,3 @@\n one\n-old\n+new\n three\n",
            "diff --git a/f3.rs b/f3.rs\n--- a/f3.rs\n+++ b/f3.rs\n@@ -1,3 +1,3 @@\n one\n-old\n+new\n three\n",
        )
        .to_owned()
    }

    fn finding(i: u32) -> ReviewFinding {
        ReviewFinding {
            path: format!("f{i}.rs"),
            line_start: i,
            side: FindingSide::New,
            line_end: None,
            severity: ReviewSeverity::Warning,
            message: format!("issue {i}"),
            title: String::new(),
            category: ar_prompts::FindingCategory::Correctness,
        }
    }

    fn out(n: u32) -> ReviewOutput {
        ReviewOutput {
            summary: "s".into(),
            walkthrough: String::new(),
            mermaid: String::new(),
            findings: (0..n).map(finding).collect(),
        }
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    async fn returns_input_unchanged_when_cheap_tier_missing() {
        let router = Router::new();
        let result = verify_findings(&router, out(2), "diff").await.expect("ok");
        assert_eq!(result.findings.len(), 2);
    }

    #[tokio::test]
    #[expect(
        clippy::assert_is_empty,
        reason = "the emptiness assertion stays as written; this lint-only change leaves assertions unedited"
    )]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    async fn returns_input_unchanged_when_findings_empty() {
        let provider = Arc::new(CannedProvider(Mutex::new(Some("ignored".into()))));
        let router = Router::new().with(ModelTier::Cheap, provider);
        let result = verify_findings(&router, out(0), "diff").await.expect("ok");
        assert!(result.findings.is_empty());
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    async fn drops_findings_the_verifier_says_to_drop() {
        // Mark index 0 as keep=false, index 1 as keep=true.
        let json = r#"{
            "verdicts": [
                {"finding_index": 0, "keep": false},
                {"finding_index": 1, "keep": true}
            ]
        }"#;
        let provider = Arc::new(CannedProvider(Mutex::new(Some(json.into()))));
        let router = Router::new().with(ModelTier::Cheap, provider);
        let result = verify_findings(&router, out(2), &test_diff())
            .await
            .expect("ok");
        assert_eq!(result.findings.len(), 1);
        assert_eq!(result.findings[0].path, "f1.rs");
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    async fn keeps_all_findings_on_malformed_verifier_output() {
        let provider = Arc::new(CannedProvider(Mutex::new(Some("not json".into()))));
        let router = Router::new().with(ModelTier::Cheap, provider);
        let result = verify_findings(&router, out(2), &test_diff())
            .await
            .expect("ok");
        // Fail-open: real findings preserved.
        assert_eq!(result.findings.len(), 2);
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    async fn missing_finding_indices_are_kept_implicitly() {
        // The verifier doesn't mention finding 1 — it gets kept.
        let json = r#"{"verdicts":[{"finding_index": 0, "keep": false}]}"#;
        let provider = Arc::new(CannedProvider(Mutex::new(Some(json.into()))));
        let router = Router::new().with(ModelTier::Cheap, provider);
        let result = verify_findings(&router, out(3), &test_diff())
            .await
            .expect("ok");
        // Finding 0 dropped; 1 and 2 kept.
        assert_eq!(result.findings.len(), 2);
        let names: Vec<&str> = result
            .findings
            .iter()
            .map(|finding| finding.path.as_str())
            .collect();
        assert_eq!(names, vec!["f1.rs", "f2.rs"]);
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    async fn kept_findings_keep_their_title_and_category() {
        let json = r#"{"verdicts":[{"finding_index": 0, "keep": false},{"finding_index": 1, "keep": true}]}"#;
        let provider = Arc::new(CannedProvider(Mutex::new(Some(json.into()))));
        let router = Router::new().with(ModelTier::Cheap, provider);
        let mut input = out(2);
        input.findings[1].title = "Slow loop".into();
        input.findings[1].category = ar_prompts::FindingCategory::Performance;
        let expected = input.findings[1].clone();
        let result = verify_findings(&router, input, &test_diff())
            .await
            .expect("ok");
        assert_eq!(result.findings, vec![expected]);
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    async fn preserves_summary_walkthrough_and_mermaid_unchanged() {
        let json = r#"{"verdicts":[{"finding_index": 0, "keep": true}]}"#;
        let provider = Arc::new(CannedProvider(Mutex::new(Some(json.into()))));
        let router = Router::new().with(ModelTier::Cheap, provider);
        let mut input = out(1);
        input.summary = "important summary".into();
        input.walkthrough = "walkthrough text".into();
        input.mermaid = "graph TD".into();
        let result = verify_findings(&router, input, &test_diff())
            .await
            .expect("ok");
        assert_eq!(result.summary, "important summary");
        assert_eq!(result.walkthrough, "walkthrough text");
        assert_eq!(result.mermaid, "graph TD");
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    async fn excerpt_reaches_a_finding_in_a_file_past_the_old_diff_cap() {
        // A leading file far beyond the old 40 KiB flat cap, then a
        // small trailing file. The old prompt rendering truncated the
        // diff at 40 KiB, so the trailing file never reached the
        // verifier and its findings were dropped as uncorroborated.
        let mut diff = String::from(
            "diff --git a/big.rs b/big.rs\n--- a/big.rs\n+++ b/big.rs\n@@ -1,1 +1,6001 @@\n first\n",
        );
        diff.push_str(&"+filler\n".repeat(6000));
        diff.push_str(
            "diff --git a/tail.rs b/tail.rs\n--- a/tail.rs\n+++ b/tail.rs\n@@ -1,1 +1,2 @@\n ctx\n+let tail_marker = true;\n",
        );
        let mut input = out(1);
        input.findings[0].path = "tail.rs".into();
        input.findings[0].line_start = 2;
        let prompt_log = Arc::new(Mutex::new(None));
        let provider = Arc::new(CapturingProvider {
            prompt: Arc::clone(&prompt_log),
            response: Mutex::new(Some(
                r#"{"verdicts":[{"finding_index": 0, "keep": true}]}"#.into(),
            )),
        });
        let router = Router::new().with(ModelTier::Cheap, provider);
        let result = verify_findings(&router, input, &diff).await.expect("ok");
        assert_eq!(result.findings.len(), 1);
        let prompt = prompt_log
            .lock()
            .unwrap()
            .clone()
            .expect("the verifier should have been called");
        assert!(
            prompt.contains("tail_marker"),
            "the trailing file's hunk must reach the verifier prompt"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    async fn finding_absent_from_the_diff_survives_a_drop_verdict() {
        // The verifier can only contradict material it was shown. A
        // finding whose file is not in the diff at all must fail open,
        // even when the verifier answers keep: false for it.
        let mut input = out(1);
        input.findings[0].path = "ghost.rs".into();
        let json = r#"{"verdicts":[{"finding_index": 0, "keep": false}]}"#;
        let provider = Arc::new(CannedProvider(Mutex::new(Some(json.into()))));
        let router = Router::new().with(ModelTier::Cheap, provider);
        let result = verify_findings(&router, input, &test_diff())
            .await
            .expect("ok");
        assert_eq!(result.findings.len(), 1);
        assert_eq!(result.findings[0].path, "ghost.rs");
    }

    #[tokio::test]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    async fn uncovered_error_is_kept_and_marked_uncertain() {
        // Same fail-open rule as above, through the evidence path: an
        // Error the verifier could not see is retained and reported
        // as uncertain instead of being silently dropped.
        let mut input = out(1);
        input.findings[0].path = "ghost.rs".into();
        input.findings[0].severity = ReviewSeverity::Error;
        let json = r#"{"verdicts":[{"finding_index": 0, "keep": false}]}"#;
        let provider = Arc::new(CannedProvider(Mutex::new(Some(json.into()))));
        let router = Router::new().with(ModelTier::Cheap, provider);
        let verification = verify_with_evidence(&router, input, &test_diff()).await;
        assert_eq!(verification.output.findings.len(), 1);
        assert_eq!(verification.uncertain.len(), 1);
    }
}
