//! Pure-Rust hiragana-level lattice diff engine (`no_std`/`wasm32`-clean).
//!
//! Normalizes learner attempts and accepted lattice paths to NFC hiragana,
//! performs global or semi-global Levenshtein alignment across all valid
//! register-compatible lattice paths, and applies a noise gate so unrelated
//! or gibberish attempts suppress noisy inline diffs.

use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use crate::orthography::{canonicalize_orthography_chars, populate_orthography_readings};
use crate::types::{
    HostStemPartial, RealizationLattice, Register, RegisterPolicy, SentenceAlternative,
};

const MAX_CANDIDATE_PATHS: usize = 256;

const MATCH_IGNORED_PUNCT: &[char] = &[
    '。', '！', '？', '.', '!', '?', '、', ',', '「', '」', '『', '』',
];

/// Inline character/span diff operation between a learner's attempt and an accepted target.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "op", rename_all = "snake_case"))]
pub enum DiffOp {
    Equal { text: String },
    Insert { text: String },
    Delete { text: String },
    Replace { tried: String, expected: String },
}

/// Result of aligning one submitted learner attempt against a prompt's accepted lattice paths.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AttemptDiff {
    pub raw_input: String,
    pub normalized_hiragana: String,
    pub aligned_target: String,
    pub edit_distance: usize,
    pub norm_dist: f64,
    pub is_partial: bool,
    pub show_diff: bool,
    pub diff_ops: Option<Vec<DiffOp>>,
}

fn is_kanji_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2FA1F}'
            | '々'
            | 'ヶ'
            | '〆'
            | '〇'
    )
}

fn kata_to_hira_char(ch: char) -> char {
    if ('\u{30A1}'..='\u{30F4}').contains(&ch) {
        char::from_u32(ch as u32 - 0x60).unwrap_or(ch)
    } else {
        ch
    }
}

fn strip_punct_and_ws(input: &str) -> String {
    input
        .nfc()
        .filter(|&c| !c.is_whitespace() && c != '\u{3000}' && !MATCH_IGNORED_PUNCT.contains(&c))
        .collect()
}

/// Normalize Japanese text to compact NFC hiragana (katakana -> hiragana,
/// whitespace and soft sentence punctuation removed).
pub fn to_hiragana(input: &str) -> String {
    strip_punct_and_ws(input)
        .chars()
        .map(kata_to_hira_char)
        .collect()
}

/// Normalize a learner's attempt to compact NFC hiragana, substituting any known kanji
/// surfaces from `lattice`, `host_partials`, or `extra_readings` with their kana readings
/// (longest surface match first) so IME kanji submissions diff cleanly against kana paths.
pub fn normalize_attempt_with_lattice(
    input: &str,
    lattice: &RealizationLattice,
    host_partials: &[HostStemPartial],
    extra_readings: &[(String, String)],
) -> String {
    normalize_attempt_with_lattice_and_alts(input, lattice, host_partials, &[], extra_readings)
}

/// Normalize a learner's attempt to compact NFC hiragana, substituting any known kanji
/// surfaces from `lattice`, `host_partials`, `sentence_alts`, or `extra_readings` (plus
/// equivalent Japanese orthographic variants and safe kana->kanji readings) with their
/// kana readings (longest surface match first).
pub fn normalize_attempt_with_lattice_and_alts(
    input: &str,
    lattice: &RealizationLattice,
    host_partials: &[HostStemPartial],
    sentence_alts: &[SentenceAlternative],
    extra_readings: &[(String, String)],
) -> String {
    let compact = canonicalize_orthography_chars(input);
    if compact.is_empty() {
        return String::new();
    }
    if !compact.chars().any(is_kanji_char) {
        return to_hiragana(&compact);
    }

    let mut pairs: BTreeMap<String, String> = BTreeMap::new();
    let mut insert_pair = |surf: &str, reading: &str| {
        let surf_c = canonicalize_orthography_chars(surf);
        let read_h = to_hiragana(reading);
        if !surf_c.is_empty()
            && !read_h.is_empty()
            && surf_c.chars().any(is_kanji_char)
            && !read_h.chars().any(is_kanji_char)
        {
            pairs.entry(surf_c).or_insert(read_h);
        }
    };

    for (surf, read) in extra_readings {
        insert_pair(surf, read);
    }
    for slot in &lattice.slots {
        for real in &slot.realizations {
            if real.is_contrast_near_miss {
                continue;
            }
            for surf in &real.accepted_surfaces {
                insert_pair(surf, &real.canonical_display);
            }
        }
    }
    for partial in host_partials {
        for surf in &partial.host_surfaces {
            insert_pair(surf, &partial.host_display);
        }
    }
    for alt in sentence_alts {
        for surf in &alt.accepted_surfaces {
            insert_pair(surf, &alt.canonical_display);
        }
    }
    populate_orthography_readings(&mut pairs);

    normalize_compact_with_reading_map(&compact, &pairs)
}

/// Normalize arbitrary Japanese text (such as a standalone vocab attempt) to compact
/// NFC hiragana using `extra_readings` plus safe orthographic kanji->kana mappings.
pub fn normalize_text_with_orthography_readings(
    input: &str,
    extra_readings: &[(String, String)],
) -> String {
    let compact = canonicalize_orthography_chars(input);
    if compact.is_empty() {
        return String::new();
    }
    if !compact.chars().any(is_kanji_char) {
        return to_hiragana(&compact);
    }
    let mut pairs: BTreeMap<String, String> = BTreeMap::new();
    for (surf, read) in extra_readings {
        let surf_c = canonicalize_orthography_chars(surf);
        let read_h = to_hiragana(read);
        if !surf_c.is_empty()
            && !read_h.is_empty()
            && surf_c.chars().any(is_kanji_char)
            && !read_h.chars().any(is_kanji_char)
        {
            pairs.entry(surf_c).or_insert(read_h);
        }
    }
    populate_orthography_readings(&mut pairs);
    normalize_compact_with_reading_map(&compact, &pairs)
}

fn normalize_compact_with_reading_map(
    compact: &str,
    pairs: &BTreeMap<String, String>,
) -> String {
    let mut sorted_pairs: Vec<(&str, &str)> =
        pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    sorted_pairs.sort_by(|a, b| {
        b.0.chars()
            .count()
            .cmp(&a.0.chars().count())
            .then_with(|| a.0.cmp(b.0))
    });

    let mut out = String::with_capacity(compact.len());
    let mut pos = 0usize;
    while pos < compact.len() {
        let rest = &compact[pos..];
        if let Some((surf, read)) = sorted_pairs.iter().find(|(s, _)| rest.starts_with(s)) {
            out.push_str(read);
            pos += surf.len();
        } else if let Some(ch) = rest.chars().next() {
            out.push(kata_to_hira_char(ch));
            pos += ch.len_utf8();
        } else {
            break;
        }
    }
    out.nfc().collect()
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SlotCandidate {
    hiragana: String,
    register: Option<Register>,
    branches: BTreeMap<String, String>,
    is_alternate: bool,
}

fn candidate_compatible(
    cand: &SlotCandidate,
    locked_reg: Option<Register>,
    locked_branches: &BTreeMap<String, String>,
) -> bool {
    if let (Some(lr), Some(cr)) = (locked_reg, cand.register) {
        if lr != cr {
            return false;
        }
    }
    for (k, v) in &cand.branches {
        if k == "register" {
            if let Some(lr) = locked_reg {
                if lr.as_branch_value() != v.as_str() {
                    return false;
                }
            }
        } else if let Some(lv) = locked_branches.get(k) {
            if lv != v {
                return false;
            }
        }
    }
    true
}

/// Enumerate deduplicated accepted hiragana target paths segmented by slot
/// from `lattice`, excluding `is_contrast_near_miss`, register-mismatched paths,
/// and empty optional slot realizations.
pub fn collect_accepted_hiragana_slot_paths(lattice: &RealizationLattice) -> Vec<Vec<String>> {
    let required_register = match &lattice.register_policy {
        RegisterPolicy::Required { required, .. } => Some(*required),
        RegisterPolicy::Any | RegisterPolicy::PreferredAllowAlternate { .. } => None,
    };

    let mut ordered_slots: Vec<_> = lattice.slots.iter().collect();
    ordered_slots.sort_by_key(|s| (s.display_order, s.id.as_str()));

    let mut per_slot: Vec<Vec<SlotCandidate>> = Vec::with_capacity(ordered_slots.len());
    for slot in &ordered_slots {
        let mut cands = Vec::new();
        let mut seen_keys = BTreeSet::new();
        for real in &slot.realizations {
            if real.is_contrast_near_miss {
                continue;
            }
            if let Some(req) = required_register {
                if real.register.is_some_and(|r| r != req) {
                    continue;
                }
            }
            let mut hira = to_hiragana(&real.canonical_display);
            if hira.is_empty() {
                if let Some(first_kana) = real
                    .accepted_surfaces
                    .iter()
                    .map(|s| to_hiragana(s))
                    .find(|h| !h.is_empty() && !h.chars().any(is_kanji_char))
                {
                    hira = first_kana;
                }
            }
            if hira.is_empty() {
                continue;
            }
            let key = (hira.clone(), real.register, real.branch_constraints.clone());
            if seen_keys.insert(key) {
                cands.push(SlotCandidate {
                    hiragana: hira,
                    register: real.register,
                    branches: real.branch_constraints.clone(),
                    is_alternate: real.is_alternate_only,
                });
            }
        }
        if slot.optional {
            let empty_branches = BTreeMap::new();
            let key = (String::new(), None, empty_branches.clone());
            if seen_keys.insert(key) {
                cands.push(SlotCandidate {
                    hiragana: String::new(),
                    register: None,
                    branches: empty_branches,
                    is_alternate: false,
                });
            }
        }
        if cands.is_empty() {
            return Vec::new();
        }
        per_slot.push(cands);
    }

    let mut paths: Vec<Vec<String>> = Vec::new();
    let mut seen_paths: BTreeSet<Vec<String>> = BTreeSet::new();

    // Seed primary path and all single-slot deviations first so large lattices never lose close alts.
    let mut primary_indices: Vec<usize> = Vec::with_capacity(per_slot.len());
    let mut p_reg: Option<Register> = required_register;
    let mut p_branches: BTreeMap<String, String> = BTreeMap::new();
    let mut primary_ok = true;
    for cands in &per_slot {
        let chosen_idx = cands
            .iter()
            .position(|c| {
                !c.is_alternate
                    && !c.hiragana.is_empty()
                    && candidate_compatible(c, p_reg, &p_branches)
            })
            .or_else(|| {
                cands
                    .iter()
                    .position(|c| candidate_compatible(c, p_reg, &p_branches))
            });
        if let Some(idx) = chosen_idx {
            let c = &cands[idx];
            if p_reg.is_none() {
                p_reg = c.register;
            }
            for (k, v) in &c.branches {
                p_branches.insert(k.clone(), v.clone());
            }
            primary_indices.push(idx);
        } else {
            primary_ok = false;
            break;
        }
    }

    if primary_ok {
        let primary_slots: Vec<String> = primary_indices
            .iter()
            .enumerate()
            .map(|(si, &ci)| per_slot[si][ci].hiragana.clone())
            .filter(|s| !s.is_empty())
            .collect();
        if !primary_slots.is_empty() && seen_paths.insert(primary_slots.clone()) {
            paths.push(primary_slots);
        }
        for (alt_slot, cands) in per_slot.iter().enumerate() {
            for alt_idx in 0..cands.len() {
                if alt_idx == primary_indices[alt_slot] {
                    continue;
                }
                let mut reg = required_register;
                let mut branches = BTreeMap::new();
                let mut valid = true;
                let mut slot_buf = Vec::with_capacity(per_slot.len());
                for (si, slot_cands) in per_slot.iter().enumerate() {
                    let ci = if si == alt_slot {
                        alt_idx
                    } else {
                        primary_indices[si]
                    };
                    let c = &slot_cands[ci];
                    if !candidate_compatible(c, reg, &branches) {
                        valid = false;
                        break;
                    }
                    if reg.is_none() {
                        reg = c.register;
                    }
                    for (k, v) in &c.branches {
                        branches.insert(k.clone(), v.clone());
                    }
                    if !c.hiragana.is_empty() {
                        slot_buf.push(c.hiragana.clone());
                    }
                }
                if valid && !slot_buf.is_empty() && seen_paths.insert(slot_buf.clone()) {
                    paths.push(slot_buf);
                }
            }
        }
    }

    // Bounded DFS over full lattice to pick up multi-slot combinations up to MAX_CANDIDATE_PATHS.
    #[allow(clippy::too_many_arguments)]
    fn dfs(
        slot_idx: usize,
        per_slot: &[Vec<SlotCandidate>],
        locked_reg: Option<Register>,
        locked_branches: &BTreeMap<String, String>,
        buf: &mut Vec<String>,
        seen_paths: &mut BTreeSet<Vec<String>>,
        paths: &mut Vec<Vec<String>>,
    ) {
        if paths.len() >= MAX_CANDIDATE_PATHS {
            return;
        }
        if slot_idx == per_slot.len() {
            if !buf.is_empty() && seen_paths.insert(buf.clone()) {
                paths.push(buf.clone());
            }
            return;
        }
        for cand in &per_slot[slot_idx] {
            if paths.len() >= MAX_CANDIDATE_PATHS {
                return;
            }
            if !candidate_compatible(cand, locked_reg, locked_branches) {
                continue;
            }
            let next_reg = locked_reg.or(cand.register);
            let mut next_branches = locked_branches.clone();
            for (k, v) in &cand.branches {
                next_branches.insert(k.clone(), v.clone());
            }
            let pushed = !cand.hiragana.is_empty();
            if pushed {
                buf.push(cand.hiragana.clone());
            }
            dfs(
                slot_idx + 1,
                per_slot,
                next_reg,
                &next_branches,
                buf,
                seen_paths,
                paths,
            );
            if pushed {
                buf.pop();
            }
        }
    }

    let mut buf = Vec::with_capacity(per_slot.len());
    let init_branches = BTreeMap::new();
    dfs(
        0,
        &per_slot,
        required_register,
        &init_branches,
        &mut buf,
        &mut seen_paths,
        &mut paths,
    );

    paths
}

/// Enumerate deduplicated accepted hiragana target paths segmented by slot
/// from `lattice` and `sentence_alts`, excluding `is_contrast_near_miss`,
/// register-mismatched paths, and empty optional slot realizations.
pub fn collect_accepted_hiragana_slot_paths_with_alts(
    lattice: &RealizationLattice,
    sentence_alts: &[SentenceAlternative],
) -> Vec<Vec<String>> {
    let mut paths = collect_accepted_hiragana_slot_paths(lattice);
    if sentence_alts.is_empty() {
        return paths;
    }
    let required_register = match &lattice.register_policy {
        RegisterPolicy::Required { required, .. } => Some(*required),
        RegisterPolicy::Any | RegisterPolicy::PreferredAllowAlternate { .. } => None,
    };
    let mut seen_paths: BTreeSet<Vec<String>> = paths.iter().cloned().collect();
    for alt in sentence_alts {
        if let Some(req) = required_register {
            if alt.register.is_some_and(|r| r != req) {
                continue;
            }
        }
        let segs: Vec<String> = if alt.slot_readings.is_empty() {
            let h = to_hiragana(&alt.canonical_display);
            if h.is_empty() {
                Vec::new()
            } else {
                vec![h]
            }
        } else {
            alt.slot_readings
                .iter()
                .map(|s| to_hiragana(s))
                .filter(|s| !s.is_empty())
                .collect()
        };
        if !segs.is_empty() && seen_paths.insert(segs.clone()) {
            paths.push(segs);
        }
    }
    paths
}

/// Enumerate deduplicated accepted hiragana target paths from `lattice`,
/// excluding `is_contrast_near_miss` and register-mismatched paths.
pub fn collect_accepted_hiragana_paths(lattice: &RealizationLattice) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for slot_path in collect_accepted_hiragana_slot_paths(lattice) {
        let joined = slot_path.concat();
        if !joined.is_empty() && seen.insert(joined.clone()) {
            out.push(joined);
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BackStep {
    Done,
    Match,
    Sub,
    Del,
    Ins,
}

struct AlignmentOutcome {
    aligned_target: String,
    aligned_target_len: usize,
    edit_distance: usize,
    ops: Vec<DiffOp>,
    equal_chars: usize,
}

fn coalesce_ops(raw_ops: Vec<DiffOp>) -> Vec<DiffOp> {
    let mut out: Vec<DiffOp> = Vec::with_capacity(raw_ops.len());
    for op in raw_ops {
        match (out.last_mut(), op) {
            (Some(DiffOp::Equal { text: prev }), DiffOp::Equal { text }) => {
                prev.push_str(&text);
            }
            (Some(DiffOp::Insert { text: prev }), DiffOp::Insert { text }) => {
                prev.push_str(&text);
            }
            (Some(DiffOp::Delete { text: prev }), DiffOp::Delete { text }) => {
                prev.push_str(&text);
            }
            (
                Some(DiffOp::Replace {
                    tried: pt,
                    expected: pe,
                }),
                DiffOp::Replace { tried, expected },
            ) => {
                pt.push_str(&tried);
                pe.push_str(&expected);
            }
            (_, other) => out.push(other),
        }
    }
    out
}

fn align_chars(
    attempt_chars: &[char],
    target_chars: &[char],
    semi_global: bool,
) -> AlignmentOutcome {
    let m = attempt_chars.len();
    let n = target_chars.len();
    let cols = n + 1;

    let mut dp = vec![0usize; (m + 1) * cols];
    let mut step = vec![BackStep::Done; (m + 1) * cols];
    let mut start_col = vec![0usize; (m + 1) * cols];

    if semi_global {
        for j in 0..=n {
            dp[j] = 0;
            start_col[j] = j;
            step[j] = BackStep::Done;
        }
    } else {
        for j in 1..=n {
            dp[j] = j;
            step[j] = BackStep::Ins;
        }
    }
    for i in 1..=m {
        dp[i * cols] = i;
        step[i * cols] = BackStep::Del;
        start_col[i * cols] = 0;
    }

    for i in 1..=m {
        for j in 1..=n {
            let is_eq = attempt_chars[i - 1] == target_chars[j - 1];
            let diag = dp[(i - 1) * cols + (j - 1)] + usize::from(!is_eq);
            let del = dp[(i - 1) * cols + j] + 1;
            let ins = dp[i * cols + (j - 1)] + 1;

            let mut best = diag;
            let mut chosen = if is_eq {
                BackStep::Match
            } else {
                BackStep::Sub
            };
            let mut best_start = start_col[(i - 1) * cols + (j - 1)];

            if del < best {
                best = del;
                chosen = BackStep::Del;
                best_start = start_col[(i - 1) * cols + j];
            }
            if ins < best {
                best = ins;
                chosen = BackStep::Ins;
                best_start = start_col[i * cols + (j - 1)];
            }

            dp[i * cols + j] = best;
            step[i * cols + j] = chosen;
            start_col[i * cols + j] = best_start;
        }
    }

    let j_end = if semi_global {
        (0..=n)
            .min_by_key(|&j| {
                (
                    dp[m * cols + j],
                    j.saturating_sub(start_col[m * cols + j]).abs_diff(m),
                    j,
                )
            })
            .unwrap_or(0)
    } else {
        n
    };

    let edit_distance = dp[m * cols + j_end];
    let mut rev_ops = Vec::new();
    let mut i = m;
    let mut j = j_end;
    let mut equal_chars = 0usize;

    while i > 0 || (!semi_global && j > 0) {
        match step[i * cols + j] {
            BackStep::Match => {
                let ch = attempt_chars[i - 1];
                rev_ops.push(DiffOp::Equal {
                    text: ch.to_string(),
                });
                equal_chars += 1;
                i -= 1;
                j -= 1;
            }
            BackStep::Sub => {
                rev_ops.push(DiffOp::Replace {
                    tried: attempt_chars[i - 1].to_string(),
                    expected: target_chars[j - 1].to_string(),
                });
                i -= 1;
                j -= 1;
            }
            BackStep::Del => {
                rev_ops.push(DiffOp::Delete {
                    text: attempt_chars[i - 1].to_string(),
                });
                i -= 1;
            }
            BackStep::Ins => {
                rev_ops.push(DiffOp::Insert {
                    text: target_chars[j - 1].to_string(),
                });
                j -= 1;
            }
            BackStep::Done => break,
        }
    }

    let j_start = if semi_global { j } else { 0 };
    rev_ops.reverse();
    let ops = coalesce_ops(rev_ops);
    let aligned_target: String = target_chars[j_start..j_end].iter().collect();
    let aligned_target_len = j_end.saturating_sub(j_start);

    AlignmentOutcome {
        aligned_target,
        aligned_target_len,
        edit_distance,
        ops,
        equal_chars,
    }
}

fn update_best_outcome(
    best: &mut Option<(AlignmentOutcome, String)>,
    outcome: AlignmentOutcome,
    target: &str,
    attempt_len: usize,
) {
    let replace = match best {
        None => true,
        Some((prev, prev_target)) => {
            (
                outcome.edit_distance,
                outcome.aligned_target_len.abs_diff(attempt_len),
                target,
            ) < (
                prev.edit_distance,
                prev.aligned_target_len.abs_diff(attempt_len),
                prev_target.as_str(),
            )
        }
    };
    if replace {
        *best = Some((outcome, target.to_owned()));
    }
}

fn finalize_attempt_diff(
    raw_input: &str,
    normalized_hiragana: &str,
    attempt_len: usize,
    is_partial: bool,
    best_outcome: AlignmentOutcome,
) -> AttemptDiff {
    let denom = attempt_len.max(best_outcome.aligned_target_len).max(1) as f64;
    let norm_dist = (best_outcome.edit_distance as f64) / denom;
    let passes_noise_gate =
        best_outcome.equal_chars > 0 && (norm_dist <= 0.40 || best_outcome.edit_distance <= 3);

    AttemptDiff {
        raw_input: raw_input.to_owned(),
        normalized_hiragana: normalized_hiragana.to_owned(),
        aligned_target: best_outcome.aligned_target,
        edit_distance: best_outcome.edit_distance,
        norm_dist,
        is_partial,
        show_diff: passes_noise_gate,
        diff_ops: passes_noise_gate.then_some(best_outcome.ops),
    }
}

fn empty_attempt_diff(
    raw_input: &str,
    normalized_hiragana: &str,
    attempt_len: usize,
) -> AttemptDiff {
    AttemptDiff {
        raw_input: raw_input.to_owned(),
        normalized_hiragana: normalized_hiragana.to_owned(),
        aligned_target: String::new(),
        edit_distance: attempt_len,
        norm_dist: if attempt_len == 0 { 0.0 } else { 1.0 },
        is_partial: false,
        show_diff: false,
        diff_ops: None,
    }
}

/// Align a single hiragana-normalized attempt against precomputed `accepted_paths`,
/// automatically choosing semi-global alignment for short partial attempts
/// (`attempt_len < 0.60 * shortest_accepted_path_len`) and applying the noise gate
/// (`equal_chars > 0 && (norm_dist <= 0.40 || edit_distance <= 3)`).
pub fn diff_attempt_against_paths(
    raw_input: &str,
    normalized_hiragana: &str,
    accepted_paths: &[String],
) -> AttemptDiff {
    let attempt_chars: Vec<char> = normalized_hiragana.chars().collect();
    let m = attempt_chars.len();
    let shortest_len = accepted_paths
        .iter()
        .map(|p| p.chars().count())
        .filter(|&len| len > 0)
        .min()
        .unwrap_or(0);

    if m == 0 || shortest_len == 0 {
        return empty_attempt_diff(raw_input, normalized_hiragana, m);
    }

    let is_partial = m * 100 < shortest_len * 60;
    let mut best: Option<(AlignmentOutcome, String)> = None;

    for target in accepted_paths {
        if target.is_empty() {
            continue;
        }
        let target_chars: Vec<char> = target.chars().collect();
        let outcome = align_chars(&attempt_chars, &target_chars, is_partial);
        update_best_outcome(&mut best, outcome, target, m);
    }

    let (best_outcome, _) = best.expect("shortest_len > 0 guarantees non-empty target");
    finalize_attempt_diff(raw_input, normalized_hiragana, m, is_partial, best_outcome)
}

/// Align a single hiragana-normalized attempt against precomputed slot-segmented
/// `accepted_slot_paths`. For short partial attempts (`attempt_len < 0.60 *
/// shortest_accepted_path_len`), aligns semi-globally against individual slots
/// and globally against contiguous multi-slot spans so aligned targets never
/// cross a slot boundary mid-word.
pub fn diff_attempt_against_slot_paths(
    raw_input: &str,
    normalized_hiragana: &str,
    accepted_slot_paths: &[Vec<String>],
) -> AttemptDiff {
    let attempt_chars: Vec<char> = normalized_hiragana.chars().collect();
    let m = attempt_chars.len();
    let shortest_len = accepted_slot_paths
        .iter()
        .map(|slots| slots.iter().map(|s| s.chars().count()).sum::<usize>())
        .filter(|&len| len > 0)
        .min()
        .unwrap_or(0);

    if m == 0 || shortest_len == 0 {
        return empty_attempt_diff(raw_input, normalized_hiragana, m);
    }

    let is_partial = m * 100 < shortest_len * 60;
    let mut best: Option<(AlignmentOutcome, String)> = None;

    if is_partial {
        let mut single_slots: BTreeSet<&str> = BTreeSet::new();
        let mut multi_spans: BTreeSet<String> = BTreeSet::new();
        for slots in accepted_slot_paths {
            for s in slots {
                if !s.is_empty() {
                    single_slots.insert(s.as_str());
                }
            }
            for start in 0..slots.len() {
                let mut span = slots[start].clone();
                for next_slot in &slots[(start + 1)..] {
                    span.push_str(next_slot);
                    if !span.is_empty() {
                        multi_spans.insert(span.clone());
                    }
                }
            }
        }
        for slot in single_slots {
            let target_chars: Vec<char> = slot.chars().collect();
            let outcome = align_chars(&attempt_chars, &target_chars, true);
            update_best_outcome(&mut best, outcome, slot, m);
        }
        for span in &multi_spans {
            let target_chars: Vec<char> = span.chars().collect();
            let outcome = align_chars(&attempt_chars, &target_chars, false);
            update_best_outcome(&mut best, outcome, span, m);
        }
    } else {
        let mut joined_paths: BTreeSet<String> = BTreeSet::new();
        for slots in accepted_slot_paths {
            let joined = slots.concat();
            if !joined.is_empty() {
                joined_paths.insert(joined);
            }
        }
        for target in &joined_paths {
            let target_chars: Vec<char> = target.chars().collect();
            let outcome = align_chars(&attempt_chars, &target_chars, false);
            update_best_outcome(&mut best, outcome, target, m);
        }
    }

    let (best_outcome, _) = best.expect("shortest_len > 0 guarantees non-empty target");
    finalize_attempt_diff(raw_input, normalized_hiragana, m, is_partial, best_outcome)
}

/// Normalize `normalized_input` against `lattice` (converting kanji surfaces via lattice/partials
/// and katakana to hiragana) and diff it against all accepted lattice paths.
pub fn diff_attempt_against_lattice(
    raw_input: &str,
    normalized_input: &str,
    lattice: &RealizationLattice,
    host_partials: &[HostStemPartial],
    extra_readings: &[(String, String)],
) -> AttemptDiff {
    diff_attempt_against_lattice_with_alts(
        raw_input,
        normalized_input,
        lattice,
        host_partials,
        &[],
        extra_readings,
    )
}

/// Normalize `normalized_input` against `lattice` and `sentence_alts` and diff it against
/// all accepted lattice and sentence-alternative paths.
pub fn diff_attempt_against_lattice_with_alts(
    raw_input: &str,
    normalized_input: &str,
    lattice: &RealizationLattice,
    host_partials: &[HostStemPartial],
    sentence_alts: &[SentenceAlternative],
    extra_readings: &[(String, String)],
) -> AttemptDiff {
    let accepted_slot_paths =
        collect_accepted_hiragana_slot_paths_with_alts(lattice, sentence_alts);
    let normalized_hiragana = normalize_attempt_with_lattice_and_alts(
        normalized_input,
        lattice,
        host_partials,
        sentence_alts,
        extra_readings,
    );
    diff_attempt_against_slot_paths(raw_input, &normalized_hiragana, &accepted_slot_paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{LpId, Realization, RealizationId, SlotId, SlotSpec};

    fn make_ga_nomu_lattice() -> RealizationLattice {
        RealizationLattice {
            lattice_id: "lat:ga_nomu".to_owned(),
            is_symbolic_fixture: false,
            register_policy: RegisterPolicy::Required {
                required: Register::Polite,
                required_target_lps: vec![LpId::new("lp:gram.ga.subject")],
            },
            terminal_punctuation: "。".to_owned(),
            slots: vec![
                SlotSpec {
                    id: SlotId::new("s0_subj"),
                    display_order: 0,
                    optional: false,
                    placeholder: String::new(),
                    requires_bound_host: true,
                    realizations: vec![
                        Realization {
                            id: RealizationId::new("r_subj_ga"),
                            accepted_surfaces: vec!["ともだちが".to_owned(), "友達が".to_owned()],
                            canonical_display: "ともだちが".to_owned(),
                            register: None,
                            branch_constraints: BTreeMap::new(),
                            is_alternate_only: false,
                            probed_lps: vec![LpId::new("lp:gram.ga.subject")],
                            exposed_lps: Vec::new(),
                            is_contrast_near_miss: false,
                            contrast_failed_lps: Vec::new(),
                            contrast_code: None,
                        },
                        Realization {
                            id: RealizationId::new("r_subj_wa_nm"),
                            accepted_surfaces: vec!["ともだちは".to_owned(), "友達は".to_owned()],
                            canonical_display: "ともだちは".to_owned(),
                            register: None,
                            branch_constraints: BTreeMap::new(),
                            is_alternate_only: false,
                            probed_lps: Vec::new(),
                            exposed_lps: Vec::new(),
                            is_contrast_near_miss: true,
                            contrast_failed_lps: vec![LpId::new("lp:gram.ga.subject")],
                            contrast_code: Some("contrast_near_miss".to_owned()),
                        },
                    ],
                },
                SlotSpec {
                    id: SlotId::new("s1_pred"),
                    display_order: 1,
                    optional: false,
                    placeholder: String::new(),
                    requires_bound_host: true,
                    realizations: vec![
                        Realization {
                            id: RealizationId::new("r_pred_pol"),
                            accepted_surfaces: vec![
                                "のみました".to_owned(),
                                "飲みました".to_owned(),
                            ],
                            canonical_display: "のみました".to_owned(),
                            register: Some(Register::Polite),
                            branch_constraints: BTreeMap::new(),
                            is_alternate_only: false,
                            probed_lps: Vec::new(),
                            exposed_lps: Vec::new(),
                            is_contrast_near_miss: false,
                            contrast_failed_lps: Vec::new(),
                            contrast_code: None,
                        },
                        Realization {
                            id: RealizationId::new("r_pred_cas"),
                            accepted_surfaces: vec!["のんだ".to_owned(), "飲んだ".to_owned()],
                            canonical_display: "のんだ".to_owned(),
                            register: Some(Register::Casual),
                            branch_constraints: BTreeMap::new(),
                            is_alternate_only: true,
                            probed_lps: Vec::new(),
                            exposed_lps: Vec::new(),
                            is_contrast_near_miss: false,
                            contrast_failed_lps: Vec::new(),
                            contrast_code: None,
                        },
                    ],
                },
            ],
            ordering: Vec::new(),
            lp_bindings: Vec::new(),
        }
    }

    #[test]
    fn missing_particle_emits_single_insert_passing_noise_gate() {
        let lat = make_ga_nomu_lattice();
        let paths = collect_accepted_hiragana_paths(&lat);
        assert_eq!(paths, vec!["ともだちがのみました".to_owned()]);

        let converted = kg_input::to_kana("tomodachinomimashita", kg_input::ScriptMode::Hiragana);
        let diff = diff_attempt_against_lattice("tomodachinomimashita", &converted, &lat, &[], &[]);
        assert!(!diff.is_partial);
        assert_eq!(diff.edit_distance, 1);
        assert!(diff.norm_dist <= 0.40);
        assert!(diff.show_diff);
        assert_eq!(
            diff.diff_ops,
            Some(vec![
                DiffOp::Equal {
                    text: "ともだち".to_owned()
                },
                DiffOp::Insert {
                    text: "が".to_owned()
                },
                DiffOp::Equal {
                    text: "のみました".to_owned()
                },
            ])
        );
    }

    #[test]
    fn wrong_particle_emits_replace_and_passes_noise_gate() {
        let lat = make_ga_nomu_lattice();
        let diff = diff_attempt_against_lattice(
            "ともだちをのみました",
            "ともだちをのみました",
            &lat,
            &[],
            &[],
        );
        assert!(!diff.is_partial);
        assert_eq!(diff.edit_distance, 1);
        assert!(diff.show_diff);
        assert_eq!(
            diff.diff_ops,
            Some(vec![
                DiffOp::Equal {
                    text: "ともだち".to_owned()
                },
                DiffOp::Replace {
                    tried: "を".to_owned(),
                    expected: "が".to_owned(),
                },
                DiffOp::Equal {
                    text: "のみました".to_owned()
                },
            ])
        );
    }

    #[test]
    fn short_partial_attempt_uses_semi_global_alignment_without_tail_penalty() {
        let lat = make_ga_nomu_lattice();
        let diff = diff_attempt_against_lattice("ともだち", "ともだち", &lat, &[], &[]);
        assert!(diff.is_partial);
        assert_eq!(diff.edit_distance, 0);
        assert_eq!(diff.aligned_target, "ともだち");
        assert!(diff.show_diff);
        assert_eq!(
            diff.diff_ops,
            Some(vec![DiffOp::Equal {
                text: "ともだち".to_owned()
            }])
        );

        let typo_partial = diff_attempt_against_lattice("ともだつ", "ともだつ", &lat, &[], &[]);
        assert!(typo_partial.is_partial);
        assert_eq!(typo_partial.edit_distance, 1);
        assert_eq!(typo_partial.aligned_target, "ともだち");
        assert!(typo_partial.show_diff);
        assert_eq!(
            typo_partial.diff_ops,
            Some(vec![
                DiffOp::Equal {
                    text: "ともだ".to_owned()
                },
                DiffOp::Replace {
                    tried: "つ".to_owned(),
                    expected: "ち".to_owned(),
                },
            ])
        );
    }

    #[test]
    fn noise_gate_suppresses_unrelated_and_gibberish_attempts() {
        let lat = make_ga_nomu_lattice();
        let gibberish =
            diff_attempt_against_lattice("あいうえおか", "あいうえおか", &lat, &[], &[]);
        assert!(!gibberish.show_diff);
        assert!(gibberish.diff_ops.is_none());
        assert!(gibberish.norm_dist > 0.40);
        assert!(gibberish.edit_distance > 3);

        let short_gibberish = diff_attempt_against_lattice("zzz", "zzz", &lat, &[], &[]);
        assert!(!short_gibberish.show_diff);
        assert!(short_gibberish.diff_ops.is_none());
    }

    #[test]
    fn kanji_surfaces_and_katakana_normalize_cleanly_to_hiragana() {
        let lat = make_ga_nomu_lattice();
        let diff = diff_attempt_against_lattice(
            "友達ハ飲みました",
            "友達ハ飲みました",
            &lat,
            &[HostStemPartial {
                slot_id: SlotId::new("s0_subj"),
                host_surfaces: vec!["友達".to_owned(), "ともだち".to_owned()],
                host_display: "ともだち".to_owned(),
            }],
            &[],
        );
        assert_eq!(diff.normalized_hiragana, "ともだちはのみました");
        assert_eq!(diff.edit_distance, 1);
        assert!(diff.show_diff);
    }

    fn make_kinou_nomu_lattice() -> RealizationLattice {
        RealizationLattice {
            lattice_id: "lat:kinou_nomu".to_owned(),
            is_symbolic_fixture: false,
            register_policy: RegisterPolicy::Required {
                required: Register::Polite,
                required_target_lps: vec![LpId::new("lp:lex.kinou.yesterday")],
            },
            terminal_punctuation: "。".to_owned(),
            slots: vec![
                SlotSpec {
                    id: SlotId::new("s0_time"),
                    display_order: 0,
                    optional: false,
                    placeholder: String::new(),
                    requires_bound_host: true,
                    realizations: vec![Realization {
                        id: RealizationId::new("r_kinou"),
                        accepted_surfaces: vec!["きのう".to_owned(), "昨日".to_owned()],
                        canonical_display: "きのう".to_owned(),
                        register: None,
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![LpId::new("lp:lex.kinou.yesterday")],
                        exposed_lps: Vec::new(),
                        is_contrast_near_miss: false,
                        contrast_failed_lps: Vec::new(),
                        contrast_code: None,
                    }],
                },
                SlotSpec {
                    id: SlotId::new("s1_pred"),
                    display_order: 1,
                    optional: false,
                    placeholder: String::new(),
                    requires_bound_host: true,
                    realizations: vec![Realization {
                        id: RealizationId::new("r_nomu"),
                        accepted_surfaces: vec!["のみました".to_owned(), "飲みました".to_owned()],
                        canonical_display: "のみました".to_owned(),
                        register: Some(Register::Polite),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: Vec::new(),
                        exposed_lps: Vec::new(),
                        is_contrast_near_miss: false,
                        contrast_failed_lps: Vec::new(),
                        contrast_code: None,
                    }],
                },
            ],
            ordering: Vec::new(),
            lp_bindings: Vec::new(),
        }
    }

    #[test]
    fn partial_try_respects_slot_boundaries_without_bleeding_into_next_word() {
        let lat = make_kinou_nomu_lattice();
        let diff = diff_attempt_against_lattice("きのうに", "きのうに", &lat, &[], &[]);
        assert!(diff.is_partial);
        assert_eq!(diff.aligned_target, "きのう");
        assert_eq!(diff.edit_distance, 1);
        assert!(diff.show_diff);
        assert_eq!(
            diff.diff_ops,
            Some(vec![
                DiffOp::Equal {
                    text: "きのう".to_owned(),
                },
                DiffOp::Delete {
                    text: "に".to_owned(),
                },
            ])
        );

        let full_typo =
            diff_attempt_against_lattice("きのをのみました", "きのをのみました", &lat, &[], &[]);
        assert!(!full_typo.is_partial);
        assert_eq!(full_typo.edit_distance, 1);
        assert_eq!(full_typo.aligned_target, "きのうのみました");
        assert_eq!(
            full_typo.diff_ops,
            Some(vec![
                DiffOp::Equal {
                    text: "きの".to_owned(),
                },
                DiffOp::Replace {
                    tried: "を".to_owned(),
                    expected: "う".to_owned(),
                },
                DiffOp::Equal {
                    text: "のみました".to_owned(),
                },
            ])
        );
    }

    #[test]
    fn partial_try_matches_contiguous_multi_slot_spans_cleanly() {
        let slot_paths = vec![vec![
            "きょうは".to_owned(),
            "あめが".to_owned(),
            "ふっています".to_owned(),
        ]];
        let diff = diff_attempt_against_slot_paths("きょうはあめ", "きょうはあめ", &slot_paths);
        assert!(diff.is_partial);
        assert_eq!(diff.aligned_target, "きょうはあめが");
        assert_eq!(diff.edit_distance, 1);
        assert_eq!(
            diff.diff_ops,
            Some(vec![
                DiffOp::Equal {
                    text: "きょうはあめ".to_owned(),
                },
                DiffOp::Insert {
                    text: "が".to_owned(),
                },
            ])
        );
    }
}
