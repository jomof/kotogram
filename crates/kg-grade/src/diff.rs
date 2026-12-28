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

use crate::types::{HostStemPartial, RealizationLattice, Register, RegisterPolicy};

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
    let compact = strip_punct_and_ws(input);
    if compact.is_empty() {
        return String::new();
    }
    if !compact.chars().any(is_kanji_char) {
        return to_hiragana(&compact);
    }

    let mut pairs: BTreeMap<String, String> = BTreeMap::new();
    let mut insert_pair = |surf: &str, reading: &str| {
        let surf_c = strip_punct_and_ws(surf);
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

    let mut sorted_pairs: Vec<(String, String)> = pairs.into_iter().collect();
    sorted_pairs.sort_by(|a, b| {
        b.0.chars()
            .count()
            .cmp(&a.0.chars().count())
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut out = String::with_capacity(compact.len());
    let mut pos = 0usize;
    while pos < compact.len() {
        let rest = &compact[pos..];
        if let Some((surf, read)) = sorted_pairs
            .iter()
            .find(|(s, _)| rest.starts_with(s.as_str()))
        {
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

/// Enumerate deduplicated accepted hiragana target paths from `lattice`,
/// excluding `is_contrast_near_miss` and register-mismatched paths.
pub fn collect_accepted_hiragana_paths(lattice: &RealizationLattice) -> Vec<String> {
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

    let mut paths: Vec<String> = Vec::new();
    let mut seen_paths: BTreeSet<String> = BTreeSet::new();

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
        let primary_str: String = primary_indices
            .iter()
            .enumerate()
            .map(|(si, &ci)| per_slot[si][ci].hiragana.as_str())
            .collect();
        if !primary_str.is_empty() && seen_paths.insert(primary_str.clone()) {
            paths.push(primary_str);
        }
        for (alt_slot, cands) in per_slot.iter().enumerate() {
            for alt_idx in 0..cands.len() {
                if alt_idx == primary_indices[alt_slot] {
                    continue;
                }
                let mut reg = required_register;
                let mut branches = BTreeMap::new();
                let mut valid = true;
                let mut buf = String::new();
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
                    buf.push_str(&c.hiragana);
                }
                if valid && !buf.is_empty() && seen_paths.insert(buf.clone()) {
                    paths.push(buf);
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
        buf: &mut String,
        seen_paths: &mut BTreeSet<String>,
        paths: &mut Vec<String>,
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
            let prev_len = buf.len();
            buf.push_str(&cand.hiragana);
            dfs(
                slot_idx + 1,
                per_slot,
                next_reg,
                &next_branches,
                buf,
                seen_paths,
                paths,
            );
            buf.truncate(prev_len);
        }
    }

    let mut buf = String::new();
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
        return AttemptDiff {
            raw_input: raw_input.to_owned(),
            normalized_hiragana: normalized_hiragana.to_owned(),
            aligned_target: String::new(),
            edit_distance: m,
            norm_dist: if m == 0 { 0.0 } else { 1.0 },
            is_partial: false,
            show_diff: false,
            diff_ops: None,
        };
    }

    let is_partial = m * 100 < shortest_len * 60;
    let mut best: Option<(AlignmentOutcome, String)> = None;

    for target in accepted_paths {
        if target.is_empty() {
            continue;
        }
        let target_chars: Vec<char> = target.chars().collect();
        let outcome = align_chars(&attempt_chars, &target_chars, is_partial);
        let replace = match &best {
            None => true,
            Some((prev, prev_target)) => {
                (
                    outcome.edit_distance,
                    outcome.aligned_target_len.abs_diff(m),
                    target,
                ) < (
                    prev.edit_distance,
                    prev.aligned_target_len.abs_diff(m),
                    prev_target,
                )
            }
        };
        if replace {
            best = Some((outcome, target.clone()));
        }
    }

    let (best_outcome, _) = best.expect("shortest_len > 0 guarantees non-empty target");
    let denom = m.max(best_outcome.aligned_target_len).max(1) as f64;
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

/// Normalize `normalized_input` against `lattice` (converting kanji surfaces via lattice/partials
/// and katakana to hiragana) and diff it against all accepted lattice paths.
pub fn diff_attempt_against_lattice(
    raw_input: &str,
    normalized_input: &str,
    lattice: &RealizationLattice,
    host_partials: &[HostStemPartial],
    extra_readings: &[(String, String)],
) -> AttemptDiff {
    let accepted_paths = collect_accepted_hiragana_paths(lattice);
    let normalized_hiragana =
        normalize_attempt_with_lattice(normalized_input, lattice, host_partials, extra_readings);
    diff_attempt_against_paths(raw_input, &normalized_hiragana, &accepted_paths)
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
}
