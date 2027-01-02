use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use kg_contracts::{FixtureKind, JlptBand, LpId, PromptId, VocabItemId};
use kg_core::VocabItemSpec;
use kg_grade::{HostStemPartial, RealizationLattice, RegisterPolicy, SentenceAlternative};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Exact schema identifier accepted for preview packs (matches `kg play --preview`).
pub const PREVIEW_PACK_SCHEMA: &str = "kotogram-dev-preview/v1";

/// Maximum accepted pack file size in bytes (128 MiB) to guard against unbounded reads.
pub const MAX_PACK_BYTES: usize = 128 * 1024 * 1024;

/// Static, sanitized failure categories for preview pack loading (`GAP-08`).
///
/// Messages never include filesystem paths, item IDs, prompts, answers, LP IDs,
/// or raw JSON parser snippets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum PackLoadError {
    #[error("failed to read pack file")]
    ReadFailed,
    #[error("pack file exceeds maximum allowed size")]
    TooLarge,
    #[error("pack file is not valid UTF-8")]
    InvalidUtf8,
    #[error("pack file is not valid JSON")]
    InvalidJson,
    #[error("unsupported pack schema")]
    UnsupportedSchema,
    #[error("pack rubric_points must be 0")]
    NonZeroRubricPoints,
    #[error("pack contains no items")]
    EmptyItems,
    #[error("pack contains duplicate item id")]
    DuplicateItemId,
    #[error("pack contains invalid or empty field")]
    InvalidField,
    #[error("pack contains invalid realization lattice")]
    InvalidLattice,
    #[error("failed to initialize scheduler")]
    SchedulerInitFailed,
}

impl PackLoadError {
    /// Returns a strictly static error message safe to emit on stderr (`GAP-08`).
    pub const fn static_message(self) -> &'static str {
        match self {
            Self::ReadFailed => "failed to read pack file",
            Self::TooLarge => "pack file exceeds maximum allowed size",
            Self::InvalidUtf8 => "pack file is not valid UTF-8",
            Self::InvalidJson => "pack file is not valid JSON",
            Self::UnsupportedSchema => "unsupported pack schema",
            Self::NonZeroRubricPoints => "pack rubric_points must be 0",
            Self::EmptyItems => "pack contains no items",
            Self::DuplicateItemId => "pack contains duplicate item id",
            Self::InvalidField => "pack contains invalid or empty field",
            Self::InvalidLattice => "pack contains invalid realization lattice",
            Self::SchedulerInitFailed => "failed to initialize scheduler",
        }
    }
}

/// Authored UI chrome labels carried by a `kotogram-dev-preview/v1` pack.
#[derive(Debug, Clone, Deserialize)]
pub struct PreviewPackLabels {
    pub preview: String,
    pub teach: String,
    pub example: String,
    pub practice: String,
    pub so_far: String,
    pub more_needed: String,
    pub placed: String,
    pub not_placed: String,
    pub duplicate: String,
    pub bind: String,
    pub register_mismatch: String,
    pub order: String,
    pub complete: String,
    pub hint: String,
    pub answer: String,
    pub challenge: String,
    pub actions: String,
    #[serde(rename = "continue")]
    pub continue_label: String,
    pub stop: String,
    pub again: String,
    pub saved: String,
    pub review: String,
}

/// Single Japanese surface segment paired with an optional kana reading for kanji runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RubySegment {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reading: Option<String>,
}

/// Post-close word/morpheme gloss breakdown entry aligned to `answer`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnswerGlossPart {
    pub surface: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reading: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gloss: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub form_glosses: Vec<String>,
}

/// Returns `true` when `text` contains an unredacted internal `lp:` identifier token.
pub fn contains_raw_lp_id(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = text[start..].find("lp:") {
        let pos = start + rel;
        let boundary_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        if boundary_ok {
            return true;
        }
        start = pos + 3;
    }
    false
}

fn compact_for_leak_check(raw: &str) -> String {
    raw.chars()
        .filter(|&c| {
            !c.is_whitespace()
                && c != '\u{3000}'
                && !matches!(
                    c,
                    '。' | '！' | '？' | '.' | '!' | '?' | '、' | ',' | '「' | '」' | '『' | '』'
                )
        })
        .collect()
}

/// Returns `true` when a curated near-miss hint leaks the target answer or its reading,
/// or contains an internal `lp:` identifier.
pub fn near_miss_hint_leaks_answer(
    hint: &str,
    answer: &str,
    canonical_reading: Option<&str>,
) -> bool {
    if contains_raw_lp_id(hint) {
        return true;
    }
    let hint_trimmed = hint.trim();
    let hint_compact = compact_for_leak_check(hint_trimmed);
    let mut needles = Vec::new();
    let ans_trimmed = answer.trim();
    if !ans_trimmed.is_empty() {
        needles.push(ans_trimmed.to_owned());
    }
    let ans_compact = compact_for_leak_check(ans_trimmed);
    if !ans_compact.is_empty() {
        needles.push(ans_compact);
    }
    if let Some(read) = canonical_reading {
        let read_trimmed = read.trim();
        if !read_trimmed.is_empty() {
            needles.push(read_trimmed.to_owned());
        }
        let read_compact = compact_for_leak_check(read_trimmed);
        if !read_compact.is_empty() {
            needles.push(read_compact);
        }
    }
    needles.iter().any(|needle| {
        hint_trimmed.contains(needle.as_str()) || hint_compact.contains(needle.as_str())
    })
}

/// Returns `true` when `ch` is a Japanese kanji or kanji iteration/counter glyph requiring furigana.
pub fn is_kanji_for_ruby(ch: char) -> bool {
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

pub fn is_kana_for_ruby_reading(ch: char) -> bool {
    matches!(ch, '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}')
}

fn kata_to_hira(ch: char) -> char {
    if ('\u{30A1}'..='\u{30F4}').contains(&ch) {
        char::from_u32(ch as u32 - 0x60).unwrap_or(ch)
    } else {
        ch
    }
}

/// Coalesces adjacent non-ruby (`reading: None`) segments and drops empty text spans.
pub fn merge_ruby_segments(segments: Vec<RubySegment>) -> Vec<RubySegment> {
    let mut merged: Vec<RubySegment> = Vec::with_capacity(segments.len());
    for seg in segments {
        if seg.text.is_empty() {
            continue;
        }
        if seg.reading.is_none()
            && let Some(prev) = merged.last_mut()
            && prev.reading.is_none()
        {
            prev.text.push_str(&seg.text);
            continue;
        }
        merged.push(seg);
    }
    merged
}

/// Splits a Japanese `surface` paired with its kana `reading` into [`RubySegment`]s so only
/// kanji runs carry `reading: Some(...)` while okurigana and kana prefixes/suffixes carry `None`.
pub fn split_ruby_segments(surface: &str, reading: &str) -> Vec<RubySegment> {
    if surface.is_empty() {
        return Vec::new();
    }
    if !surface.chars().any(is_kanji_for_ruby) || reading.trim().is_empty() {
        return vec![RubySegment {
            text: surface.to_owned(),
            reading: None,
        }];
    }

    let s_chars: Vec<char> = surface.chars().collect();
    let r_chars: Vec<char> = reading.chars().collect();

    let mut tokens: Vec<(bool, usize, usize)> = Vec::new();
    for (idx, &ch) in s_chars.iter().enumerate() {
        let is_k = is_kanji_for_ruby(ch);
        if let Some((prev_k, _, prev_end)) = tokens.last_mut()
            && *prev_k == is_k
        {
            *prev_end = idx + 1;
        } else {
            tokens.push((is_k, idx, idx + 1));
        }
    }

    fn solve(
        ti: usize,
        ri: usize,
        tokens: &[(bool, usize, usize)],
        s_chars: &[char],
        r_chars: &[char],
        memo: &mut BTreeMap<(usize, usize), Vec<Vec<RubySegment>>>,
    ) -> Vec<Vec<RubySegment>> {
        if let Some(cached) = memo.get(&(ti, ri)) {
            return cached.clone();
        }
        if ti == tokens.len() {
            let res = if ri == r_chars.len() {
                vec![Vec::new()]
            } else {
                Vec::new()
            };
            memo.insert((ti, ri), res.clone());
            return res;
        }

        let (is_k, s0, s1) = tokens[ti];
        let mut res: Vec<Vec<RubySegment>> = Vec::new();
        if !is_k {
            let tlen = s1 - s0;
            if ri + tlen <= r_chars.len()
                && s_chars[s0..s1]
                    .iter()
                    .zip(&r_chars[ri..ri + tlen])
                    .all(|(&a, &b)| kata_to_hira(a) == kata_to_hira(b))
            {
                let text: String = s_chars[s0..s1].iter().collect();
                for tail in solve(ti + 1, ri + tlen, tokens, s_chars, r_chars, memo) {
                    let mut cand = Vec::with_capacity(1 + tail.len());
                    cand.push(RubySegment {
                        text: text.clone(),
                        reading: None,
                    });
                    cand.extend(tail);
                    res.push(cand);
                    if res.len() >= 2 {
                        break;
                    }
                }
            }
        } else {
            let text: String = s_chars[s0..s1].iter().collect();
            for rj in (ri + 1)..=r_chars.len() {
                let tails = solve(ti + 1, rj, tokens, s_chars, r_chars, memo);
                if tails.is_empty() {
                    continue;
                }
                let kana: String = r_chars[ri..rj].iter().collect();
                for tail in tails {
                    let mut cand = Vec::with_capacity(1 + tail.len());
                    cand.push(RubySegment {
                        text: text.clone(),
                        reading: Some(kana.clone()),
                    });
                    cand.extend(tail);
                    res.push(cand);
                    if res.len() >= 2 {
                        break;
                    }
                }
                if res.len() >= 2 {
                    break;
                }
            }
        }
        memo.insert((ti, ri), res.clone());
        res
    }

    let mut memo = BTreeMap::new();
    let mut sols = solve(0, 0, &tokens, &s_chars, &r_chars, &mut memo);
    if sols.len() == 1 {
        return merge_ruby_segments(sols.remove(0));
    }

    let mut prefix = 0usize;
    while prefix < s_chars.len()
        && prefix < r_chars.len()
        && !is_kanji_for_ruby(s_chars[prefix])
        && kata_to_hira(s_chars[prefix]) == kata_to_hira(r_chars[prefix])
    {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < s_chars.len() - prefix
        && suffix < r_chars.len() - prefix
        && !is_kanji_for_ruby(s_chars[s_chars.len() - 1 - suffix])
        && kata_to_hira(s_chars[s_chars.len() - 1 - suffix])
            == kata_to_hira(r_chars[r_chars.len() - 1 - suffix])
    {
        suffix += 1;
    }

    let mid_s: String = s_chars[prefix..s_chars.len() - suffix].iter().collect();
    let mid_r: String = r_chars[prefix..r_chars.len() - suffix].iter().collect();
    if mid_s.chars().any(is_kanji_for_ruby) && mid_r.is_empty() {
        return vec![RubySegment {
            text: surface.to_owned(),
            reading: Some(reading.to_owned()),
        }];
    }

    let mut out = Vec::new();
    if prefix > 0 {
        out.push(RubySegment {
            text: s_chars[..prefix].iter().collect(),
            reading: None,
        });
    }
    if !mid_s.is_empty() {
        let reading = mid_s.chars().any(is_kanji_for_ruby).then_some(mid_r);
        out.push(RubySegment {
            text: mid_s,
            reading,
        });
    }
    if suffix > 0 {
        out.push(RubySegment {
            text: s_chars[s_chars.len() - suffix..].iter().collect(),
            reading: None,
        });
    }
    merge_ruby_segments(out)
}

/// Structured view of an item's `example` sentence for the Teach card.
///
/// Every value describes the example sentence, never the quizzed sentence. Packs built before
/// these fields existed omit them, and `None` stays off the wire.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeachExampleParts {
    /// Text of the taught form as it appears in the example. Separated pieces are joined by `〜`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_surface: Option<String>,
    /// Kana reading of `target_surface`, present only when it differs from the surface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_reading: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_ruby: Vec<RubySegment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example_ja: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example_reading: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub example_ruby: Vec<RubySegment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example_en: Option<String>,
}

impl TeachExampleParts {
    fn values(&self) -> impl Iterator<Item = &String> {
        [
            &self.target_surface,
            &self.target_reading,
            &self.example_ja,
            &self.example_reading,
            &self.example_en,
        ]
        .into_iter()
        .flatten()
    }
}

/// Compact self-teach example carried by a sentence item so runtime selection can surface any
/// sibling's example without duplicating `example_ja` (`answer`) or `example_ruby` (`answer_ruby`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfTeachExample {
    pub example: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_surface: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_reading: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_ruby: Vec<RubySegment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example_reading: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example_en: Option<String>,
}

impl SelfTeachExample {
    fn values(&self) -> impl Iterator<Item = &String> {
        [
            &self.target_surface,
            &self.target_reading,
            &self.example_reading,
            &self.example_en,
        ]
        .into_iter()
        .flatten()
    }
}

/// Single authored lesson/practice item inside a `kotogram-dev-preview/v1` pack.
#[derive(Debug, Clone, Deserialize)]
pub struct PreviewPackItem {
    pub id: String,
    pub target_lp: String,
    pub explanation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explanation_ruby: Option<Vec<RubySegment>>,
    pub example: String,
    #[serde(flatten)]
    pub example_parts: TeachExampleParts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub self_teach_example: Option<SelfTeachExample>,
    pub prompt: String,
    pub support: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub support_lps: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prereq_lps: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prereq_any_of: Vec<Vec<String>>,
    pub hint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint_ruby: Option<Vec<RubySegment>>,
    pub answer: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub answer_ruby: Vec<RubySegment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub answer_glosses: Vec<AnswerGlossPart>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub slot_ruby: BTreeMap<String, Vec<RubySegment>>,
    #[serde(default)]
    pub slot_host_partials: Vec<HostStemPartial>,
    #[serde(default)]
    pub sentence_alternatives: Vec<SentenceAlternative>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub near_miss_hints: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub near_miss_hints_ruby: BTreeMap<String, BTreeMap<String, Vec<RubySegment>>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub off_target_notes: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub off_target_notes_ruby: BTreeMap<String, Vec<RubySegment>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band: Option<JlptBand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_holdout: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_tail: Option<bool>,
    pub lattice: RealizationLattice,
}

/// Root `kotogram-dev-preview/v1` JSON document.
#[derive(Debug, Clone, Deserialize)]
pub struct PreviewPack {
    pub schema: String,
    pub author: String,
    pub rubric_points: u64,
    pub labels: PreviewPackLabels,
    pub items: Vec<PreviewPackItem>,
    #[serde(default)]
    pub vocab_items: Vec<VocabItemSpec>,
    #[serde(default)]
    pub lp_utilities: BTreeMap<String, f64>,
}

/// Validated `kotogram-dev-preview/v1` pack paired with its raw-byte lowercase SHA-256 digest.
#[derive(Debug, Clone)]
pub struct LoadedPreviewPack {
    pub pack: PreviewPack,
    pub sha256: String,
}

/// Reads and strictly validates a `kotogram-dev-preview/v1` JSON pack from disk.
pub fn load_preview_pack(path: &Path) -> Result<LoadedPreviewPack, PackLoadError> {
    let file = File::open(path).map_err(|_| PackLoadError::ReadFailed)?;
    let mut limited = file.take((MAX_PACK_BYTES as u64).saturating_add(1));
    let mut raw_bytes = Vec::new();
    limited
        .read_to_end(&mut raw_bytes)
        .map_err(|_| PackLoadError::ReadFailed)?;
    if raw_bytes.len() > MAX_PACK_BYTES {
        return Err(PackLoadError::TooLarge);
    }
    parse_preview_pack_bytes(&raw_bytes)
}

/// Parses and strictly validates raw UTF-8 `kotogram-dev-preview/v1` JSON pack bytes.
pub fn parse_preview_pack_bytes(raw_bytes: &[u8]) -> Result<LoadedPreviewPack, PackLoadError> {
    if raw_bytes.len() > MAX_PACK_BYTES {
        return Err(PackLoadError::TooLarge);
    }
    let text = std::str::from_utf8(raw_bytes).map_err(|_| PackLoadError::InvalidUtf8)?;
    let pack: PreviewPack = serde_json::from_str(text).map_err(|_| PackLoadError::InvalidJson)?;
    validate_pack(&pack)?;
    let sha256 = sha256_hex(raw_bytes);
    Ok(LoadedPreviewPack { pack, sha256 })
}

fn validate_pack(pack: &PreviewPack) -> Result<(), PackLoadError> {
    if pack.schema != PREVIEW_PACK_SCHEMA {
        return Err(PackLoadError::UnsupportedSchema);
    }
    if pack.rubric_points != 0 {
        return Err(PackLoadError::NonZeroRubricPoints);
    }
    validate_non_empty_clean(&pack.author)?;
    validate_labels(&pack.labels)?;

    if pack.items.is_empty() {
        return Err(PackLoadError::EmptyItems);
    }

    let mut seen_ids = BTreeSet::new();
    for item in &pack.items {
        if item.is_holdout == Some(true) {
            return Err(PackLoadError::InvalidField);
        }
        if let Some(role) = &item.role {
            validate_non_empty_clean(role)?;
            if role.trim().eq_ignore_ascii_case("holdout") {
                return Err(PackLoadError::InvalidField);
            }
        }
        validate_non_empty_clean(&item.id)?;
        PromptId::new(&item.id).map_err(|_| PackLoadError::InvalidField)?;
        if !seen_ids.insert(item.id.as_str()) {
            return Err(PackLoadError::DuplicateItemId);
        }
        validate_non_empty_clean(&item.target_lp)?;
        LpId::new(&item.target_lp).map_err(|_| PackLoadError::InvalidField)?;
        validate_non_empty_clean(&item.explanation)?;
        if let Some(segs) = &item.explanation_ruby {
            validate_prose_ruby_segments(segs, &item.explanation)?;
        }
        validate_non_empty_clean(&item.example)?;
        for part in item.example_parts.values() {
            validate_non_empty_clean(part)?;
        }
        validate_ruby_segments(&item.example_parts.target_ruby)?;
        validate_ruby_segments(&item.example_parts.example_ruby)?;
        if let Some(ste) = &item.self_teach_example {
            validate_non_empty_clean(&ste.example)?;
            for part in ste.values() {
                validate_non_empty_clean(part)?;
            }
            validate_ruby_segments(&ste.target_ruby)?;
        }
        validate_non_empty_clean(&item.prompt)?;
        validate_non_empty_clean(&item.hint)?;
        if let Some(segs) = &item.hint_ruby {
            validate_prose_ruby_segments(segs, &item.hint)?;
        }
        validate_non_empty_clean(&item.answer)?;
        validate_ruby_segments(&item.answer_ruby)?;
        validate_answer_glosses(&item.answer_glosses)?;
        for (surf, segs) in &item.slot_ruby {
            validate_non_empty_clean(surf)?;
            validate_ruby_segments(segs)?;
        }
        validate_lattice(&item.lattice)?;
        item.lattice
            .validate_host_partials(&item.slot_host_partials)
            .map_err(|_| PackLoadError::InvalidLattice)?;
        validate_sentence_alternatives(&item.lattice, &item.sentence_alternatives)?;
        let canon_reading = (!item.answer_ruby.is_empty()).then(|| {
            item.answer_ruby
                .iter()
                .map(|seg| seg.reading.as_deref().unwrap_or(&seg.text))
                .collect::<String>()
        });
        validate_near_miss_hints(
            &item.near_miss_hints,
            &item.lattice,
            &item.answer,
            canon_reading.as_deref(),
        )?;
        validate_near_miss_hints_ruby(&item.near_miss_hints_ruby, &item.near_miss_hints)?;
        validate_off_target_notes(&item.off_target_notes)?;
        validate_off_target_notes_ruby(&item.off_target_notes_ruby, &item.off_target_notes)?;
        if let Some(domain) = &item.domain {
            validate_non_empty_clean(domain)?;
        }
        for entry in &item.support {
            validate_non_empty_clean(entry)?;
        }
        for entry in &item.support_lps {
            validate_non_empty_clean(entry)?;
            LpId::new(entry).map_err(|_| PackLoadError::InvalidField)?;
        }
        for entry in &item.prereq_lps {
            validate_non_empty_clean(entry)?;
            LpId::new(entry).map_err(|_| PackLoadError::InvalidField)?;
        }
        for branch in &item.prereq_any_of {
            if branch.is_empty() {
                return Err(PackLoadError::InvalidField);
            }
            for entry in branch {
                validate_non_empty_clean(entry)?;
                LpId::new(entry).map_err(|_| PackLoadError::InvalidField)?;
            }
        }
    }

    validate_vocab_items(&pack.vocab_items)?;

    for (lp_id, &utility) in &pack.lp_utilities {
        validate_non_empty_clean(lp_id)?;
        LpId::new(lp_id).map_err(|_| PackLoadError::InvalidField)?;
        if !utility.is_finite() || utility <= 0.0 {
            return Err(PackLoadError::InvalidField);
        }
    }

    Ok(())
}

fn validate_sentence_alternatives(
    lattice: &RealizationLattice,
    alts: &[SentenceAlternative],
) -> Result<(), PackLoadError> {
    for alt in alts {
        validate_non_empty_clean(&alt.id.0)?;
        validate_non_empty_clean(&alt.canonical_display)?;
        for surf in &alt.accepted_surfaces {
            validate_clean_optional_empty(surf)?;
        }
        for seg in &alt.slot_readings {
            validate_non_empty_clean(seg)?;
        }
        for lp in &alt.probed_lps {
            validate_non_empty_clean(lp.as_str())?;
            LpId::new(lp.as_str()).map_err(|_| PackLoadError::InvalidLattice)?;
        }
        for lp in &alt.exposed_lps {
            validate_non_empty_clean(lp.as_str())?;
        }
    }
    lattice
        .validate_sentence_alternatives(alts)
        .map_err(|_| PackLoadError::InvalidLattice)
}

fn validate_answer_glosses(parts: &[AnswerGlossPart]) -> Result<(), PackLoadError> {
    for part in parts {
        validate_non_empty_clean(&part.surface)?;
        if let Some(reading) = &part.reading {
            validate_non_empty_clean(reading)?;
        }
        if let Some(gloss) = &part.gloss {
            validate_non_empty_clean(gloss)?;
            if contains_raw_lp_id(gloss) {
                return Err(PackLoadError::InvalidField);
            }
        }
        for form_gloss in &part.form_glosses {
            validate_non_empty_clean(form_gloss)?;
            if contains_raw_lp_id(form_gloss) {
                return Err(PackLoadError::InvalidField);
            }
        }
    }
    Ok(())
}

fn validate_near_miss_hints(
    hints: &BTreeMap<String, BTreeMap<String, String>>,
    lattice: &RealizationLattice,
    answer: &str,
    canon_reading: Option<&str>,
) -> Result<(), PackLoadError> {
    for (slot_id, by_surface) in hints {
        validate_non_empty_clean(slot_id)?;
        let Some(slot) = lattice.slots.iter().find(|s| s.id.as_str() == slot_id) else {
            return Err(PackLoadError::InvalidField);
        };
        for (canon_display, hint) in by_surface {
            validate_non_empty_clean(canon_display)?;
            validate_non_empty_clean(hint)?;
            let has_nm = slot
                .realizations
                .iter()
                .any(|r| r.is_contrast_near_miss && r.canonical_display == canon_display.as_str());
            if !has_nm || near_miss_hint_leaks_answer(hint, answer, canon_reading) {
                return Err(PackLoadError::InvalidField);
            }
        }
    }
    Ok(())
}

fn validate_near_miss_hints_ruby(
    hints_ruby: &BTreeMap<String, BTreeMap<String, Vec<RubySegment>>>,
    hints: &BTreeMap<String, BTreeMap<String, String>>,
) -> Result<(), PackLoadError> {
    for (slot_id, by_surface) in hints_ruby {
        let Some(hint_by_surface) = hints.get(slot_id) else {
            return Err(PackLoadError::InvalidField);
        };
        for (canon_display, segs) in by_surface {
            let Some(hint) = hint_by_surface.get(canon_display) else {
                return Err(PackLoadError::InvalidField);
            };
            if segs.is_empty() {
                return Err(PackLoadError::InvalidField);
            }
            validate_prose_ruby_segments(segs, hint)?;
        }
    }
    Ok(())
}

fn validate_off_target_notes(notes: &BTreeMap<String, String>) -> Result<(), PackLoadError> {
    for (key, note) in notes {
        validate_non_empty_clean(key)?;
        validate_non_empty_clean(note)?;
    }
    Ok(())
}

fn validate_off_target_notes_ruby(
    notes_ruby: &BTreeMap<String, Vec<RubySegment>>,
    notes: &BTreeMap<String, String>,
) -> Result<(), PackLoadError> {
    for (key, segs) in notes_ruby {
        let Some(note) = notes.get(key) else {
            return Err(PackLoadError::InvalidField);
        };
        if segs.is_empty() {
            return Err(PackLoadError::InvalidField);
        }
        validate_prose_ruby_segments(segs, note)?;
    }
    Ok(())
}

fn validate_ruby_segments(segments: &[RubySegment]) -> Result<(), PackLoadError> {
    for seg in segments {
        validate_non_empty_clean(&seg.text)?;
        if let Some(reading) = &seg.reading {
            validate_non_empty_clean(reading)?;
            if !reading.chars().all(is_kana_for_ruby_reading) {
                return Err(PackLoadError::InvalidField);
            }
        }
    }
    Ok(())
}

fn validate_prose_ruby_segments(
    segments: &[RubySegment],
    expected: &str,
) -> Result<(), PackLoadError> {
    validate_ruby_segments(segments)?;
    let mut concatenated = String::new();
    for seg in segments {
        let has_kanji = seg.text.chars().any(is_kanji_for_ruby);
        if seg.reading.is_none() && has_kanji {
            return Err(PackLoadError::InvalidField);
        }
        if seg.reading.is_some() && !has_kanji {
            return Err(PackLoadError::InvalidField);
        }
        concatenated.push_str(&seg.text);
    }
    if concatenated != expected {
        return Err(PackLoadError::InvalidField);
    }
    Ok(())
}

/// Strictly validates standalone vocabulary items embedded in a `kotogram-dev-preview/v1` pack.
///
/// Enforces unique IDs, non-scoring (`rubric_points_eligible == false`), `VocabItemSpec::is_eligible()`,
/// clean non-empty fields, valid confusables, and zero pre-close secret-token leakage into
/// `prompt_token` or `hint_cues`.
pub(crate) fn validate_vocab_items(items: &[VocabItemSpec]) -> Result<(), PackLoadError> {
    let mut seen_ids = BTreeSet::new();
    for item in items {
        validate_non_empty_clean(item.vocab_item_id.as_str())?;
        VocabItemId::new(item.vocab_item_id.as_str()).map_err(|_| PackLoadError::InvalidField)?;
        if !seen_ids.insert(item.vocab_item_id.as_str()) {
            return Err(PackLoadError::DuplicateItemId);
        }
        validate_non_empty_clean(item.lp_id.as_str())?;
        LpId::new(item.lp_id.as_str()).map_err(|_| PackLoadError::InvalidField)?;
        if item.rubric_points_eligible {
            return Err(PackLoadError::NonZeroRubricPoints);
        }
        if !item.is_eligible() {
            return Err(PackLoadError::InvalidField);
        }
        validate_non_empty_clean(&item.prompt_token)?;
        validate_non_empty_clean(&item.canonical_display)?;
        if let Some(reading) = &item.canonical_reading {
            validate_non_empty_clean(reading)?;
            if (item.fixture_kind != FixtureKind::SymbolicFixture
                && !reading.chars().all(is_kana_for_ruby_reading))
                || kg_core::grade_vocab_input(item, reading) != kg_core::VocabGradeOutcome::Matched
            {
                return Err(PackLoadError::InvalidField);
            }
        }
        for surf in &item.accepted_surfaces {
            validate_non_empty_clean(surf)?;
        }
        for reading in &item.accepted_readings {
            validate_non_empty_clean(reading)?;
        }
        for cue in &item.hint_cues {
            validate_non_empty_clean(cue)?;
        }
        for conf in &item.confusables {
            validate_non_empty_clean(conf.sibling_lp_id.as_str())?;
            LpId::new(conf.sibling_lp_id.as_str()).map_err(|_| PackLoadError::InvalidField)?;
            if conf.sibling_lp_id == item.lp_id || conf.accepted_surfaces.is_empty() {
                return Err(PackLoadError::InvalidField);
            }
            validate_non_empty_clean(&conf.relation)?;
            for surf in &conf.accepted_surfaces {
                validate_non_empty_clean(surf)?;
            }
        }
        if item.has_pre_close_leak() {
            return Err(PackLoadError::InvalidField);
        }
    }
    Ok(())
}

fn validate_labels(labels: &PreviewPackLabels) -> Result<(), PackLoadError> {
    for value in [
        &labels.preview,
        &labels.teach,
        &labels.example,
        &labels.practice,
        &labels.so_far,
        &labels.more_needed,
        &labels.placed,
        &labels.not_placed,
        &labels.duplicate,
        &labels.bind,
        &labels.register_mismatch,
        &labels.order,
        &labels.complete,
        &labels.hint,
        &labels.answer,
        &labels.challenge,
        &labels.actions,
        &labels.continue_label,
        &labels.stop,
        &labels.again,
        &labels.saved,
        &labels.review,
    ] {
        validate_non_empty_clean(value)?;
    }
    Ok(())
}

fn validate_lattice(lattice: &RealizationLattice) -> Result<(), PackLoadError> {
    validate_non_empty_clean(&lattice.lattice_id)?;
    validate_clean_optional_empty(&lattice.terminal_punctuation)?;

    match &lattice.register_policy {
        RegisterPolicy::Any => {}
        RegisterPolicy::Required {
            required_target_lps,
            ..
        } => {
            for lp in required_target_lps {
                validate_non_empty_clean(lp.as_str())?;
                LpId::new(lp.as_str()).map_err(|_| PackLoadError::InvalidLattice)?;
            }
        }
        RegisterPolicy::PreferredAllowAlternate {
            preferred_target_lps,
            ..
        } => {
            for lp in preferred_target_lps {
                validate_non_empty_clean(lp.as_str())?;
                LpId::new(lp.as_str()).map_err(|_| PackLoadError::InvalidLattice)?;
            }
        }
    }

    for slot in &lattice.slots {
        validate_non_empty_clean(slot.id.as_str())?;
        validate_clean_optional_empty(&slot.placeholder)?;
        for real in &slot.realizations {
            validate_non_empty_clean(&real.id.0)?;
            if real.is_contrast_near_miss {
                validate_clean_optional_empty(&real.canonical_display)?;
            } else {
                validate_non_empty_clean(&real.canonical_display)?;
            }
            for surf in &real.accepted_surfaces {
                validate_clean_optional_empty(surf)?;
            }
            for (k, v) in &real.branch_constraints {
                validate_non_empty_clean(k)?;
                validate_clean_optional_empty(v)?;
            }
            for lp in &real.probed_lps {
                validate_non_empty_clean(lp.as_str())?;
                LpId::new(lp.as_str()).map_err(|_| PackLoadError::InvalidLattice)?;
            }
            for lp in &real.exposed_lps {
                validate_non_empty_clean(lp.as_str())?;
            }
            for lp in &real.contrast_failed_lps {
                validate_non_empty_clean(lp.as_str())?;
            }
            if let Some(code) = &real.contrast_code {
                validate_clean_optional_empty(code)?;
            }
        }
    }

    for binding in &lattice.lp_bindings {
        validate_non_empty_clean(binding.lp_id.as_str())?;
        LpId::new(binding.lp_id.as_str()).map_err(|_| PackLoadError::InvalidLattice)?;
        for (k, v) in &binding.required_branch {
            validate_non_empty_clean(k)?;
            validate_clean_optional_empty(v)?;
        }
    }

    lattice
        .validate()
        .map_err(|_| PackLoadError::InvalidLattice)
}

fn validate_non_empty_clean(value: &str) -> Result<(), PackLoadError> {
    validate_clean_optional_empty(value)?;
    if value.trim().is_empty() {
        return Err(PackLoadError::InvalidField);
    }
    Ok(())
}

fn validate_clean_optional_empty(value: &str) -> Result<(), PackLoadError> {
    if value.chars().any(char::is_control) {
        return Err(PackLoadError::InvalidField);
    }
    Ok(())
}

/// Computes the lowercase 64-hex SHA-256 digest (FIPS 180-4) without adding crate dependencies.
pub fn sha256_hex(data: &[u8]) -> String {
    const H0: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut h = H0;
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, &word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        let delta = [a, b, c, d, e, f, g, hh];
        for (slot, val) in h.iter_mut().zip(delta) {
            *slot = slot.wrapping_add(val);
        }
    }

    let mut out = String::with_capacity(64);
    for word in h {
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
            ),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
        );
    }

    #[test]
    fn load_preview_pack_rejects_missing_file_with_static_error() {
        let err =
            load_preview_pack(Path::new("/nonexistent/secret-pack-dir/pack.json")).unwrap_err();
        assert_eq!(err, PackLoadError::ReadFailed);
        assert_eq!(err.static_message(), "failed to read pack file");
        assert!(!err.to_string().contains("secret-pack-dir"));
    }

    #[test]
    fn parse_rejects_invalid_utf8_json_and_oversized_buffers() {
        assert_eq!(
            parse_preview_pack_bytes(&[0xff, 0xfe]).unwrap_err(),
            PackLoadError::InvalidUtf8
        );
        assert_eq!(
            parse_preview_pack_bytes(b"{not-json").unwrap_err(),
            PackLoadError::InvalidJson
        );
    }

    #[test]
    fn split_ruby_segments_handles_okurigana_jukujikun_and_pure_kana() {
        let seg = |text: &str, reading: Option<&str>| RubySegment {
            text: text.to_owned(),
            reading: reading.map(ToOwned::to_owned),
        };

        assert_eq!(
            split_ruby_segments("食べます", "たべます"),
            vec![seg("食", Some("た")), seg("べます", None)]
        );
        assert_eq!(
            split_ruby_segments("飲みました", "のみました"),
            vec![seg("飲", Some("の")), seg("みました", None)]
        );
        assert_eq!(
            split_ruby_segments("お休み", "おやすみ"),
            vec![seg("お", None), seg("休", Some("やす")), seg("み", None)]
        );
        assert_eq!(
            split_ruby_segments("新しい", "あたらしい"),
            vec![seg("新", Some("あたら")), seg("しい", None)]
        );
        assert_eq!(
            split_ruby_segments("今日", "きょう"),
            vec![seg("今日", Some("きょう"))]
        );
        assert_eq!(
            split_ruby_segments("先生、こんにちは。", "せんせい、こんにちは。"),
            vec![seg("先生", Some("せんせい")), seg("、こんにちは。", None)]
        );
        assert_eq!(
            split_ruby_segments("こんにちは", "こんにちは"),
            vec![seg("こんにちは", None)]
        );
        assert_eq!(
            split_ruby_segments("コーヒー", "こーひー"),
            vec![seg("コーヒー", None)]
        );
        assert_eq!(
            split_ruby_segments("先生", "せんせい"),
            vec![seg("先生", Some("せんせい"))]
        );

        let separated = merge_ruby_segments(vec![
            seg("お", None),
            seg("〜", None),
            seg("ください", None),
        ]);
        assert_eq!(separated, vec![seg("お〜ください", None)]);

        let o_kudasai = merge_ruby_segments(vec![
            seg("お", None),
            seg("〜", None),
            seg("下", Some("くだ")),
            seg("さい", None),
        ]);
        assert_eq!(
            o_kudasai,
            vec![
                seg("お〜", None),
                seg("下", Some("くだ")),
                seg("さい", None)
            ]
        );
    }

    #[test]
    fn validate_ruby_segments_rejects_empty_control_chars_and_non_kana_readings() {
        assert_eq!(
            validate_ruby_segments(&[RubySegment {
                text: String::new(),
                reading: None,
            }])
            .unwrap_err(),
            PackLoadError::InvalidField
        );
        assert_eq!(
            validate_ruby_segments(&[RubySegment {
                text: "食\x07".to_owned(),
                reading: Some("た".to_owned()),
            }])
            .unwrap_err(),
            PackLoadError::InvalidField
        );
        assert_eq!(
            validate_ruby_segments(&[RubySegment {
                text: "食".to_owned(),
                reading: Some(String::new()),
            }])
            .unwrap_err(),
            PackLoadError::InvalidField
        );
        assert_eq!(
            validate_ruby_segments(&[RubySegment {
                text: "食".to_owned(),
                reading: Some("ta".to_owned()),
            }])
            .unwrap_err(),
            PackLoadError::InvalidField
        );
        assert_eq!(
            validate_ruby_segments(&[RubySegment {
                text: "食".to_owned(),
                reading: Some("食".to_owned()),
            }])
            .unwrap_err(),
            PackLoadError::InvalidField
        );
        assert!(
            validate_ruby_segments(&[
                RubySegment {
                    text: "食".to_owned(),
                    reading: Some("た".to_owned()),
                },
                RubySegment {
                    text: "べます".to_owned(),
                    reading: None,
                },
            ])
            .is_ok()
        );
    }
}
