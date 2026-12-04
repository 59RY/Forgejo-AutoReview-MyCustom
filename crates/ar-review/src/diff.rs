//! Bound the size of unified-diff content fed to the LLM.
//!
//! Without a cap, a 10-megabyte PR diff is just shoved at the model and
//! context windows are exceeded (or token cost spirals). The cap-strategy
//! here is intentionally simple: split the diff at file boundaries
//! (`diff --git ` markers) and accept files in order until the byte
//! budget is exhausted. Whatever is left is replaced with a summary
//! note so the model knows files were elided.
//!
//! A more sophisticated strategy (importance-rank hunks, summarize
//! remainder) is a Milestone 2 follow-up; this is the pragmatic floor.

use core::iter;

/// Default cap. Roughly ~25k tokens in worst-case English; well below
/// even a small reasoning model's context window.
pub const DEFAULT_MAX_DIFF_BYTES: usize = 100_000;

/// Shared cap for cheap-tier prompts (triage, verifier, agentic
/// verifier). Cheap-tier models often have
/// 32K-token windows; 40 KiB stays comfortably inside.
pub const CHEAP_TIER_DIFF_CAP: usize = 40 * 1024;

/// Lines of context on either side of a finding's cited range that
/// an excerpt keeps from a selected hunk.
const EXCERPT_CONTEXT_LINES: u32 = 5;

/// Most lines of the side opposite a citation that an excerpt may
/// recover in one direction, on top of the context window: the
/// removed lines an added line replaced, or the added lines that
/// replaced a removed one. The cap keeps a large one-sided change
/// block (a whole new or deleted file) from swallowing the
/// excerpt, and with it the finding's chance of fitting the
/// verifier's budget. It also bounds how far the recovery scan
/// travels across same-side lines without reaching an opposite
/// one, so a lone opposite line beyond a lopsided block (one line
/// replaced by thousands, or the reverse) cannot drag the whole
/// block into the excerpt either.
const MAX_RECOVERED_OPPOSITE_LINES: usize = 20;

/// The line numbers one `@@` hunk of a file section starts at.
struct HunkRange {
    /// First line of the hunk in the new file.
    new_start: u32,
    /// First line of the hunk in the old file.
    old_start: u32,
}

/// One `@@` hunk of a file section.
struct Hunk<'diff> {
    /// The hunk's body lines, without the header.
    body: Vec<&'diff str>,
    /// The hunk's `@@ ... @@` header line.
    header: &'diff str,
    /// The line numbers the hunk starts at.
    range: HunkRange,
}

/// Cap `body` at `max_bytes` for inclusion in an LLM prompt.
///
/// When the body fits, returns it unchanged. When it exceeds the
/// cap, returns the prefix walked back to a UTF-8 character
/// boundary, plus a single trailing line containing `marker` (so
/// the model can see the body was abridged). Used by every
/// cheap-tier prompt builder that embeds the PR's unified diff.
#[inline]
#[must_use = "capping has no side effects; the capped body is the only result"]
pub fn cap_for_prompt(body: &str, max_bytes: usize, marker: &str) -> String {
    if body.len() <= max_bytes {
        return body.to_owned();
    }
    let prefix = char_boundary_prefix(body, max_bytes);
    let mut out =
        String::with_capacity(prefix.len().saturating_add(marker.len()).saturating_add(2));
    out.push_str(prefix);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(marker);
    out.push('\n');
    out
}

/// Cap `body` at `max_bytes` for inclusion in an embedding request.
///
/// Unlike [`cap_for_prompt`], this returns the exact prefix (walked
/// back to a UTF-8 character boundary) with no trailing marker —
/// embeddings represent semantic content rather than literal text,
/// and a "[truncated]" suffix would only inflate token usage.
/// Hard upper bound: the returned string is `<= max_bytes`.
#[inline]
#[must_use = "capping has no side effects; the capped body is the only result"]
pub fn cap_for_embed(body: &str, max_bytes: usize) -> String {
    if body.len() <= max_bytes {
        return body.to_owned();
    }
    char_boundary_prefix(body, max_bytes).to_owned()
}

/// Cap a unified diff at `max_bytes`, splitting at `diff --git ` file
/// boundaries. Returns the original diff unchanged when it already fits.
#[inline]
#[must_use = "capping has no side effects; the capped diff is the only result"]
#[expect(
    clippy::module_name_repetitions,
    reason = "ar-cli (commands) and the red-team tests import this as ar_review::cap_diff; \
              renaming it breaks those callers"
)]
pub fn cap_diff(diff: &str, max_bytes: usize) -> String {
    if diff.len() <= max_bytes {
        return diff.to_owned();
    }

    let files = split_files(diff);
    if files.is_empty() {
        // No file markers found at all — fall back to a flat truncation.
        return truncate_flat(diff, max_bytes);
    }

    let mut out = String::with_capacity(max_bytes);
    let mut included: usize = 0;
    let mut omitted: usize = 0;
    for file in files {
        if out.len().saturating_add(file.len()) <= max_bytes {
            out.push_str(file);
            included = included.saturating_add(1);
        } else {
            omitted = omitted.saturating_add(1);
        }
    }

    if omitted > 0 {
        #[expect(
            clippy::format_push_string,
            reason = "a single trailing note per capped diff; write! into a String returns an \
                      infallible fmt::Result that would have to be discarded"
        )]
        #[expect(
            clippy::integer_division,
            clippy::integer_division_remainder_used,
            reason = "the note reports the cap in whole KiB, so rounding down is the intended \
                      display; 1024 is a non-zero constant"
        )]
        out.push_str(&format!(
            "\n\n[auto_review: omitted {omitted} file(s) to fit a {} KiB diff cap; included {included} file(s)]\n",
            max_bytes / 1024
        ));
    }

    out
}

/// Excerpt the part of `diff` that covers one finding's cited lines.
///
/// Returns the file header plus every hunk whose range on the cited
/// side (`old_side` selects the pre-change file) reaches the range
/// `line_start..=line_end`, with hunk bodies trimmed to
/// [`EXCERPT_CONTEXT_LINES`] lines of context around the cited
/// range — except that the trim also recovers up to
/// [`MAX_RECOVERED_OPPOSITE_LINES`] lines of the opposite side
/// next to the cited range, so a cited line does not lose the
/// lines it replaced (or that replaced it). A `line_start` of zero cites a rename or mode change, so
/// the file header alone is the material. Returns `None` when the
/// diff holds no material covering the cited lines; callers must
/// treat such a finding as unverifiable, never as contradicted.
#[must_use = "the excerpt is the only result; dropping it loses the finding's material"]
#[expect(
    clippy::pub_with_shorthand,
    reason = "the pub(crate) spelling is the one rustfmt and the Rust reference use; the restriction \
              group also enables the opposite pub_without_shorthand, so one spelling must carry \
              an expectation"
)]
pub(crate) fn excerpt_for_cited_lines(
    diff: &str,
    path: &str,
    old_side: bool,
    line_start: u32,
    line_end: Option<u32>,
) -> Option<String> {
    let chunk = split_files(diff)
        .into_iter()
        .find(|chunk| chunk_cites_path(chunk, path))?;
    let (header, hunks) = split_hunks(chunk);
    if line_start == 0 {
        return Some(header);
    }
    let cited_end = line_end.unwrap_or(line_start).max(line_start);
    let mut out = String::new();
    let mut covered = false;
    for hunk in &hunks {
        let Some((first, last, hunk_covers)) =
            select_hunk_lines(hunk, old_side, line_start, cited_end)
        else {
            continue;
        };
        covered |= hunk_covers;
        if out.is_empty() {
            out.push_str(&header);
        }
        out.push_str(hunk.header);
        out.push('\n');
        for line in hunk
            .body
            .iter()
            .skip(first)
            .take(last.saturating_sub(first).saturating_add(1))
        {
            out.push_str(line);
            out.push('\n');
        }
    }
    covered.then_some(out)
}

/// Whether a file section belongs to `path`, on either side of it.
fn chunk_cites_path(chunk: &str, path: &str) -> bool {
    let mut old_path: Option<&str> = None;
    let mut new_path: Option<&str> = None;
    for line in chunk.lines() {
        if line.starts_with("@@") {
            break;
        }
        if let Some(cited) = line.strip_prefix("--- a/") {
            old_path = Some(cited);
        }
        if let Some(cited) = line.strip_prefix("+++ b/") {
            new_path = Some(cited);
        }
    }
    if old_path.is_none() && new_path.is_none() {
        // A pure rename or mode change has no `---`/`+++` lines;
        // fall back to the paths on the `diff --git` line itself.
        if let Some(first) = chunk.lines().next() {
            if let Some(rest) = first.strip_prefix("diff --git a/") {
                if let Some((old, new)) = rest.rsplit_once(" b/") {
                    old_path = Some(old);
                    new_path = Some(new);
                }
            }
        }
    }
    old_path == Some(path) || new_path == Some(path)
}

/// Split a file section into its header (everything before the
/// first hunk) and its hunks.
fn split_hunks<'diff>(chunk: &'diff str) -> (String, Vec<Hunk<'diff>>) {
    let mut header = String::new();
    let mut hunks: Vec<Hunk<'diff>> = Vec::new();
    for line in chunk.lines() {
        if let Some(range) = parse_hunk_header(line) {
            hunks.push(Hunk {
                body: Vec::new(),
                header: line,
                range,
            });
        } else if let Some(current) = hunks.last_mut() {
            current.body.push(line);
        } else {
            header.push_str(line);
            header.push('\n');
        }
    }
    (header, hunks)
}

/// Parse an `@@ -old_start,old_len +new_start,new_len @@` header.
fn parse_hunk_header(line: &str) -> Option<HunkRange> {
    let after_prefix = line.strip_prefix("@@ -")?;
    let (old_token, after_old) = after_prefix.split_once(" +")?;
    let new_token = after_old.split(' ').next()?;
    Some(HunkRange {
        new_start: parse_range_start(new_token)?,
        old_start: parse_range_start(old_token)?,
    })
}

/// Parse one `start[,len]` range token and return its start; the
/// length is validated but not needed by the excerpt logic.
fn parse_range_start(token: &str) -> Option<u32> {
    match token.split_once(',') {
        Some((start, len)) => {
            len.parse::<u32>().ok()?;
            start.parse().ok()
        }
        None => token.parse().ok(),
    }
}

/// Pick the span of a hunk body that covers the cited range on the
/// chosen side, widened by [`EXCERPT_CONTEXT_LINES`]. Returns the
/// first/last body indexes to keep and whether the kept span
/// actually covers a cited line.
///
/// The widened window is measured on the cited side only, so it
/// can stop short of the lines on the other side of the change —
/// an added line deep in a block would lose the removed lines it
/// replaced, which are often the finding's whole subject. When an
/// edge of the span falls inside a change block, the span is
/// therefore extended across the block, but only as far as lines
/// of the opposite side justify: same-side lines beyond the window
/// never extend the span on their own, so a pure addition or
/// deletion block (a new or deleted file) earns no extension, and
/// the recovered opposite-side lines are capped at
/// [`MAX_RECOVERED_OPPOSITE_LINES`] per direction, nearest the
/// window first. The scan towards them stops after passing that
/// many same-side lines without reaching an opposite one, so the
/// distance to a recovered line is bounded as well as its count.
fn select_hunk_lines(
    hunk: &Hunk,
    old_side: bool,
    cited_start: u32,
    cited_end: u32,
) -> Option<(usize, usize, bool)> {
    let wide_start = cited_start.saturating_sub(EXCERPT_CONTEXT_LINES);
    let wide_end = cited_end.saturating_add(EXCERPT_CONTEXT_LINES);
    let mut old_line = hunk.range.old_start;
    let mut new_line = hunk.range.new_start;
    let mut first: Option<usize> = None;
    let mut last = 0;
    let mut covers = false;
    for (index, line) in hunk.body.iter().enumerate() {
        let (old_no, new_no) = body_line_numbers(line, old_line, new_line);
        if old_no.is_some() {
            old_line = old_line.saturating_add(1);
        }
        if new_no.is_some() {
            new_line = new_line.saturating_add(1);
        }
        let relevant = if old_side { old_no } else { new_no };
        if let Some(number) = relevant {
            if (wide_start..=wide_end).contains(&number) {
                if first.is_none() {
                    first = Some(index);
                }
                last = index;
            }
            if (cited_start..=cited_end).contains(&number) {
                covers = true;
            }
        }
    }
    first.map(|start| {
        let span_first = extend_span_backwards(&hunk.body, start, old_side);
        let span_last = extend_span_forwards(&hunk.body, last, old_side);
        (span_first, span_last, covers)
    })
}

/// Extend a span's first index backwards over the change block it
/// starts in, recovering lines of the side opposite the citation.
/// Returns `start` unchanged when the span does not start on a
/// change line, or when no opposite-side line adjoins the span
/// through the block. The scan gives up after passing
/// [`MAX_RECOVERED_OPPOSITE_LINES`] same-side lines without
/// reaching an opposite one, so an opposite line stranded beyond
/// a lopsided block does not pull the whole block in with it.
fn extend_span_backwards(body: &[&str], start: usize, old_side: bool) -> usize {
    if !body.get(start).is_some_and(|line| is_change_line(line)) {
        return start;
    }
    let mut extended = start;
    let mut recovered: usize = 0;
    let mut same_side_run: usize = 0;
    let mut index = start;
    while index > 0 {
        let Some(line) = body.get(index.saturating_sub(1)) else {
            break;
        };
        if !is_change_line(line) {
            break;
        }
        index = index.saturating_sub(1);
        if is_opposite_line(line, old_side) {
            recovered = recovered.saturating_add(1);
            extended = index;
            same_side_run = 0;
            if recovered >= MAX_RECOVERED_OPPOSITE_LINES {
                break;
            }
        } else if is_same_side_line(line, old_side) {
            same_side_run = same_side_run.saturating_add(1);
            if same_side_run > MAX_RECOVERED_OPPOSITE_LINES {
                break;
            }
        } else {
            // A `\` marker line: traversed, counted for
            // neither side.
        }
    }
    extended
}

/// Extend a span's last index forwards over the change block it
/// ends in; the mirror of [`extend_span_backwards`].
fn extend_span_forwards(body: &[&str], last: usize, old_side: bool) -> usize {
    if !body.get(last).is_some_and(|line| is_change_line(line)) {
        return last;
    }
    let mut extended = last;
    let mut recovered: usize = 0;
    let mut same_side_run: usize = 0;
    let mut index = last;
    while let Some(line) = body.get(index.saturating_add(1)) {
        if !is_change_line(line) {
            break;
        }
        index = index.saturating_add(1);
        if is_opposite_line(line, old_side) {
            recovered = recovered.saturating_add(1);
            extended = index;
            same_side_run = 0;
            if recovered >= MAX_RECOVERED_OPPOSITE_LINES {
                break;
            }
        } else if is_same_side_line(line, old_side) {
            same_side_run = same_side_run.saturating_add(1);
            if same_side_run > MAX_RECOVERED_OPPOSITE_LINES {
                break;
            }
        } else {
            // A `\` marker line: traversed, counted for
            // neither side.
        }
    }
    extended
}

/// Whether a hunk body line sits on the side opposite the
/// citation: an added line for an old-side citation, a removed
/// line for a new-side one. `\` marker lines annotate a line of
/// either side and count for neither.
fn is_opposite_line(line: &str, old_side: bool) -> bool {
    if old_side {
        line.starts_with('+')
    } else {
        line.starts_with('-')
    }
}

/// Whether a hunk body line sits on the citation's own side: a
/// removed line for an old-side citation, an added line for a
/// new-side one. `\` marker lines count for neither side, so the
/// recovery scan passes them without spending any of its
/// same-side distance on them.
fn is_same_side_line(line: &str, old_side: bool) -> bool {
    if old_side {
        line.starts_with('-')
    } else {
        line.starts_with('+')
    }
}

/// Whether a hunk body line belongs to a change block: a removed
/// or added line, or the `\` marker line that annotates one (e.g.
/// "no newline at end of file"). Context lines end a block.
fn is_change_line(line: &str) -> bool {
    line.starts_with(['-', '+', '\\'])
}

/// The old/new line numbers a hunk body line sits on; an added line
/// has no old number, a removed line no new one, and a `\` marker
/// line (e.g. "no newline at end of file") neither.
fn body_line_numbers(line: &str, old_line: u32, new_line: u32) -> (Option<u32>, Option<u32>) {
    if line.starts_with('+') {
        (None, Some(new_line))
    } else if line.starts_with('-') {
        (Some(old_line), None)
    } else if line.starts_with('\\') {
        (None, None)
    } else {
        (Some(old_line), Some(new_line))
    }
}

/// Longest prefix of `text` that is at most `max_bytes` long and ends on a
/// UTF-8 character boundary.
#[expect(
    clippy::pub_with_shorthand,
    reason = "pub(crate) is the spelling rustfmt and the Rust reference use; the restriction \
              group also enables the opposite pub_without_shorthand, so one spelling must carry \
              an expectation"
)]
pub(crate) fn char_boundary_prefix(text: &str, max_bytes: usize) -> &str {
    let mut end = max_bytes.min(text.len());
    // Don't truncate in the middle of a UTF-8 codepoint.
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    text.get(..end).unwrap_or_default()
}

/// Split `diff` into per-file chunks, each starting at a `diff --git `
/// marker at the start of a line. Returns no chunks when no marker exists.
fn split_files(diff: &str) -> Vec<&str> {
    /// Header that opens each file section of a unified git diff.
    const MARKER: &str = "diff --git ";
    let starts: Vec<usize> = diff
        .match_indices(MARKER)
        .map(|(abs, _)| abs)
        .filter(|abs| {
            abs.checked_sub(1)
                .and_then(|prev| diff.as_bytes().get(prev))
                .is_none_or(|byte| *byte == b'\n')
        })
        .collect();
    let ends = starts.iter().skip(1).copied().chain(iter::once(diff.len()));
    starts
        .iter()
        .copied()
        .zip(ends)
        .filter_map(|(begin, end)| diff.get(begin..end))
        .collect()
}

/// Truncate `diff` to at most `max_bytes` on a character boundary and
/// append a note that the diff was cut.
fn truncate_flat(diff: &str, max_bytes: usize) -> String {
    let mut out = char_boundary_prefix(diff, max_bytes).to_owned();
    out.push_str("\n\n[auto_review: diff truncated to fit byte cap]\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    fn diff_within_cap_is_unchanged() {
        let d = "diff --git a/x b/x\n@@ -1 +1 @@\n-a\n+b\n";
        assert_eq!(cap_diff(d, 1024), d);
    }

    #[test]
    fn oversized_diff_keeps_whole_files_under_cap() {
        let f1 = "diff --git a/a b/a\n@@ -1 +1 @@\n+aaa\n"; // ~36 bytes
        let f2 = "diff --git a/b b/b\n@@ -1 +1 @@\n+bbbbbbbbbbbb\n";
        let f3 = "diff --git a/c b/c\n@@ -1 +1 @@\n+ccc\n";
        let combined = format!("{f1}{f2}{f3}");
        // Cap big enough for f1+f2 but not f3.
        let cap = f1.len() + f2.len() + 10;
        let capped = cap_diff(&combined, cap);
        assert!(capped.starts_with(f1));
        assert!(capped.contains(f2));
        assert!(!capped.contains("+ccc"));
        assert!(capped.contains("omitted 1"));
    }

    #[test]
    fn omits_count_reports_each_dropped_file() {
        let f1 = format!("diff --git a/a b/a\n{}\n", "+".repeat(200));
        let f2 = format!("diff --git a/b b/b\n{}\n", "+".repeat(200));
        let f3 = format!("diff --git a/c b/c\n{}\n", "+".repeat(200));
        let combined = format!("{f1}{f2}{f3}");
        // Cap fits only f1.
        let cap = f1.len() + 10;
        let capped = cap_diff(&combined, cap);
        assert!(capped.contains("omitted 2"));
    }

    #[test]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    fn diff_with_no_file_markers_falls_back_to_flat_truncation() {
        let d = "x".repeat(1000);
        let capped = cap_diff(&d, 100);
        assert!(capped.len() < 200);
        assert!(capped.contains("truncated"));
    }

    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "fully qualified paths appear in this test's assertions, which stay as written"
    )]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::std_instead_of_core,
        reason = "the assertion names std paths and stays as written"
    )]
    fn flat_truncation_does_not_split_utf8_codepoint() {
        // 'é' is two bytes in UTF-8 (0xC3 0xA9).
        let d = format!("héllo {}", "x".repeat(1000));
        let capped = cap_diff(&d, 7); // one byte into 'é' if naïve.
                                      // Whatever we emit must remain valid UTF-8 (and prefix-only of d).
        assert!(capped.is_ascii() || std::str::from_utf8(capped.as_bytes()).is_ok());
    }

    #[test]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    fn split_files_recognizes_file_markers_only_at_line_starts() {
        // The string "diff --git" appearing inside a hunk content line
        // (after a +/-, or with surrounding text) must not be treated as
        // a new file marker.
        let d = "\
diff --git a/a b/a
@@ -1 +1 @@
-old
+new diff --git inside content
diff --git a/b b/b
@@ -1 +1 @@
+x
";
        let files = split_files(d);
        assert_eq!(files.len(), 2);
    }

    #[test]
    fn empty_diff_passes_through_unchanged() {
        assert_eq!(cap_diff("", 100), "");
    }

    #[test]
    fn cap_for_prompt_passes_short_input_through() {
        assert_eq!(cap_for_prompt("brief", 100, "[trunc]"), "brief");
    }

    #[test]
    fn cap_for_prompt_appends_marker_on_overflow() {
        let big = "x".repeat(200);
        let out = cap_for_prompt(&big, 100, "[trunc]");
        assert!(out.contains("[trunc]"));
        // 100 byte prefix + newline + marker + newline ≈ 110 bytes.
        assert!(out.len() < 120, "got {} bytes", out.len());
    }

    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "fully qualified paths appear in this test's assertions, which stay as written"
    )]
    #[expect(
        clippy::assertions_on_result_states,
        reason = "the assertion stays as written; it checks only whether the call failed or succeeded"
    )]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::non_ascii_literal,
        reason = "the fixture and expected text hold the exact non-ASCII characters (em dash, ellipsis, emoji, multi-byte letters) the code under test renders or must cut on a character boundary; escapes would edit what the test checks"
    )]
    #[expect(
        clippy::std_instead_of_core,
        reason = "the assertion names std paths and stays as written"
    )]
    fn cap_for_prompt_walks_back_to_utf8_boundary() {
        // 4-byte emoji at the cut boundary must not be split.
        let mut s = "x".repeat(98);
        s.push_str("🦀tail");
        let out = cap_for_prompt(&s, 100, "[m]");
        // Result must be valid UTF-8.
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());
        assert!(out.contains("[m]"));
    }

    #[test]
    fn cap_for_embed_passes_short_input_through() {
        assert_eq!(cap_for_embed("brief", 100), "brief");
    }

    #[test]
    fn cap_for_embed_strictly_bounds_output_to_max_bytes() {
        let big = "x".repeat(200);
        let out = cap_for_embed(&big, 100);
        // No marker, no trailing newlines: strict <= max_bytes.
        assert_eq!(out.len(), 100);
    }

    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "fully qualified paths appear in this test's assertions, which stay as written"
    )]
    #[expect(
        clippy::assertions_on_result_states,
        reason = "the assertion stays as written; it checks only whether the call failed or succeeded"
    )]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::non_ascii_literal,
        reason = "the fixture and expected text hold the exact non-ASCII characters (em dash, ellipsis, emoji, multi-byte letters) the code under test renders or must cut on a character boundary; escapes would edit what the test checks"
    )]
    #[expect(
        clippy::std_instead_of_core,
        reason = "the assertion names std paths and stays as written"
    )]
    fn cap_for_embed_walks_back_to_utf8_boundary() {
        let mut s = "x".repeat(98);
        s.push_str("🦀tail");
        let out = cap_for_embed(&s, 100);
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());
        // Cut must land on a char boundary at or before byte 100.
        assert!(out.len() <= 100);
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn excerpt_reaches_a_file_behind_a_large_leading_file() {
        let mut diff = String::from(
            "diff --git a/big.rs b/big.rs\n--- a/big.rs\n+++ b/big.rs\n@@ -1,1 +1,6001 @@\n first\n",
        );
        diff.push_str(&"+filler\n".repeat(6000));
        diff.push_str(
            "diff --git a/tail.rs b/tail.rs\n--- a/tail.rs\n+++ b/tail.rs\n@@ -1,1 +1,2 @@\n ctx\n+let tail_marker = true;\n",
        );
        let excerpt = excerpt_for_cited_lines(&diff, "tail.rs", false, 2, None)
            .expect("the trailing file's cited line is in the diff");
        assert!(excerpt.contains("tail_marker"));
        assert!(!excerpt.contains("filler"));
    }

    #[test]
    fn excerpt_is_none_for_a_file_absent_from_the_diff() {
        let diff = "diff --git a/a b/a\n@@ -1 +1 @@\n+x\n";
        assert_eq!(
            excerpt_for_cited_lines(diff, "ghost.rs", false, 1, None),
            None
        );
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn excerpt_is_none_when_no_hunk_covers_the_cited_line() {
        let diff =
            "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,3 +1,3 @@\n one\n-old\n+new\n three\n";
        // Line 40 is in the file's section but in no hunk.
        assert_eq!(excerpt_for_cited_lines(diff, "a", false, 40, None), None);
        let excerpt = excerpt_for_cited_lines(diff, "a", false, 2, None)
            .expect("line 2 is the added line of the only hunk");
        assert!(excerpt.contains("+new"));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn excerpt_for_line_zero_is_the_file_header() {
        // A pure rename has no ---/+++ lines and no hunks; the
        // header alone is the material for a line-0 finding.
        let diff = "diff --git a/old.rs b/new.rs\nsimilarity index 100%\nrename from old.rs\nrename to new.rs\n";
        let excerpt = excerpt_for_cited_lines(diff, "new.rs", false, 0, None)
            .expect("a line-0 finding is covered by the file header");
        assert!(excerpt.contains("rename to new.rs"));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn excerpt_trims_hunk_lines_far_from_the_cited_line() {
        use core::fmt::Write as _;
        const LAST_LINE: u32 = 30;
        let mut body = String::new();
        for n in 1..=LAST_LINE {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "fmt::Write for String never returns Err, so there is no error to handle"
            )]
            let _ = writeln!(body, " line{n}");
        }
        let diff = format!("diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,30 +1,30 @@\n{body}");
        let excerpt = excerpt_for_cited_lines(&diff, "a", false, 2, None)
            .expect("line 2 is a context line of the hunk");
        assert!(excerpt.contains(" line2\n"));
        // The kept window is the cited line ±5: line 7 is the last
        // line inside it, line 8 the first one outside.
        assert!(excerpt.contains(" line7\n"));
        assert!(!excerpt.contains(" line8\n"));
        assert!(!excerpt.contains(" line30\n"));
    }

    /// A hunk that replaces twenty lines with twenty new ones.
    fn replacement_block_diff() -> String {
        sized_replacement_block_diff(20, 20)
    }

    /// A hunk that replaces `old_lines` lines with `new_lines`
    /// ones, as one change block.
    fn sized_replacement_block_diff(old_lines: u32, new_lines: u32) -> String {
        use core::fmt::Write as _;
        let mut body = String::new();
        for n in 1..=old_lines {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "fmt::Write for String never returns Err, so there is no error to handle"
            )]
            let _ = writeln!(body, "-old{n}");
        }
        for n in 1..=new_lines {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "fmt::Write for String never returns Err, so there is no error to handle"
            )]
            let _ = writeln!(body, "+new{n}");
        }
        format!("diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,{old_lines} +1,{new_lines} @@\n{body}")
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn excerpt_keeps_the_removed_lines_a_cited_added_line_replaced() {
        // Regression: citing new line 10 puts the ±5 window inside
        // the added block, but the finding is often *about* the
        // removed lines the block replaced ("this removed the null
        // check"). The excerpt must keep the whole replacement
        // block, not only the cited side's window.
        let excerpt = excerpt_for_cited_lines(&replacement_block_diff(), "a", false, 10, None)
            .expect("new line 10 is an added line of the hunk");
        assert!(excerpt.contains("+new10\n"));
        assert!(excerpt.contains("-old1\n"));
        assert!(excerpt.contains("-old20\n"));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn excerpt_keeps_the_added_lines_that_replaced_a_cited_removed_line() {
        // The mirror image on the old side: citing old line 10 must
        // keep the added block that replaced it.
        let excerpt = excerpt_for_cited_lines(&replacement_block_diff(), "a", true, 10, None)
            .expect("old line 10 is a removed line of the hunk");
        assert!(excerpt.contains("-old10\n"));
        assert!(excerpt.contains("+new1\n"));
        assert!(excerpt.contains("+new20\n"));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::separated_literal_suffix,
        reason = "the restriction group also enables the opposite unseparated_literal_suffix, so one \
                  spelling must carry an expectation"
    )]
    fn excerpt_for_a_line_deep_in_a_large_new_file_stays_small() {
        use core::fmt::Write as _;
        // A new file is a single pure-addition block: there are no
        // removed lines to recover, so citing a line deep inside
        // it must not pull the whole file into the excerpt — the
        // finding would never fit the verifier's budget and would
        // stay unverified. The excerpt staying small is also what
        // makes the finding count as covered upstream.
        let mut body = String::new();
        for n in 1..=2000_u32 {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "fmt::Write for String never returns Err, so there is no error to handle"
            )]
            let _ = writeln!(body, "+line{n}");
        }
        let diff = format!(
            "diff --git a/new.rs b/new.rs\n--- /dev/null\n+++ b/new.rs\n@@ -0,0 +1,2000 @@\n{body}"
        );
        let excerpt = excerpt_for_cited_lines(&diff, "new.rs", false, 1000, None)
            .expect("line 1000 of the new file is in the diff, so the finding is covered");
        assert!(excerpt.contains("+line1000\n"));
        assert!(!excerpt.contains("+line100\n"));
        assert!(!excerpt.contains("+line1900\n"));
        assert!(
            excerpt.lines().count() <= 32,
            "the excerpt ballooned to {} lines",
            excerpt.lines().count()
        );
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn excerpt_caps_recovered_removed_lines_at_twenty() {
        // The removed block is longer than the recovery cap:
        // citing an added line still recovers the twenty removed
        // lines nearest it, but not the far end of the block.
        let excerpt =
            excerpt_for_cited_lines(&sized_replacement_block_diff(30, 20), "a", false, 10, None)
                .expect("new line 10 is an added line of the hunk");
        assert!(excerpt.contains("+new10\n"));
        assert!(excerpt.contains("-old30\n"));
        assert!(excerpt.contains("-old11\n"));
        assert!(!excerpt.contains("-old10\n"));
        assert!(!excerpt.contains("-old1\n"));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn excerpt_caps_recovered_added_lines_at_twenty() {
        // The mirror image on the old side: the added block is
        // longer than the recovery cap.
        let excerpt =
            excerpt_for_cited_lines(&sized_replacement_block_diff(20, 30), "a", true, 10, None)
                .expect("old line 10 is a removed line of the hunk");
        assert!(excerpt.contains("-old10\n"));
        assert!(excerpt.contains("+new1\n"));
        assert!(excerpt.contains("+new20\n"));
        assert!(!excerpt.contains("+new21\n"));
        assert!(!excerpt.contains("+new30\n"));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn excerpt_does_not_drag_in_a_lopsided_addition_block() {
        // Regression: one removed line replaced by a huge added
        // block. The recovery cap limits how many removed lines
        // an excerpt recovers, but the scan that reaches them
        // must also stop: citing a line deep in the block must
        // not travel back across hundreds of added lines to the
        // single removed line, or the excerpt balloons past the
        // verifier's budget and the finding stays unverified.
        let excerpt = excerpt_for_cited_lines(
            &sized_replacement_block_diff(1, 2000),
            "a",
            false,
            1000,
            None,
        )
        .expect("new line 1000 is an added line of the hunk");
        assert!(excerpt.contains("+new1000\n"));
        assert!(!excerpt.contains("-old1\n"));
        assert!(!excerpt.contains("+new100\n"));
        assert!(
            excerpt.lines().count() <= 32,
            "the excerpt ballooned to {} lines",
            excerpt.lines().count()
        );
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn excerpt_does_not_drag_in_a_lopsided_removal_block() {
        // The mirror image: a huge removed block replaced by one
        // added line (the "moved to module X" refactor). Citing
        // a removed line deep in the block must not scan forward
        // across the whole block to recover that one added line.
        let excerpt = excerpt_for_cited_lines(
            &sized_replacement_block_diff(2000, 1),
            "a",
            true,
            1000,
            None,
        )
        .expect("old line 1000 is a removed line of the hunk");
        assert!(excerpt.contains("-old1000\n"));
        assert!(!excerpt.contains("+new1\n"));
        assert!(!excerpt.contains("-old100\n"));
        assert!(
            excerpt.lines().count() <= 32,
            "the excerpt ballooned to {} lines",
            excerpt.lines().count()
        );
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn excerpt_supports_old_side_citations() {
        let diff =
            "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,3 +1,3 @@\n one\n-old_marker\n+new\n three\n";
        let excerpt = excerpt_for_cited_lines(diff, "a", true, 2, None)
            .expect("old line 2 is the removed line of the only hunk");
        assert!(excerpt.contains("-old_marker\n"));
    }
}
