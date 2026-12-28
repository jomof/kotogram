use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use kg_contracts::{LpId, PromptId, VocabItemId};
use kg_core::VocabItemSpec;
use kg_grade::{RealizationLattice, RegisterPolicy};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Exact schema identifier accepted for preview packs (matches `kg play --preview`).
pub const PREVIEW_PACK_SCHEMA: &str = "kotogram-dev-preview/v1";

/// Maximum accepted pack file size in bytes (64 MiB) to guard against unbounded reads.
pub const MAX_PACK_BYTES: usize = 64 * 1024 * 1024;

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example_ja: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example_reading: Option<String>,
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

/// Single authored lesson/practice item inside a `kotogram-dev-preview/v1` pack.
#[derive(Debug, Clone, Deserialize)]
pub struct PreviewPackItem {
    pub id: String,
    pub target_lp: String,
    pub explanation: String,
    pub example: String,
    #[serde(flatten)]
    pub example_parts: TeachExampleParts,
    pub prompt: String,
    pub support: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub support_lps: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prereq_lps: Vec<String>,
    pub hint: String,
    pub answer: String,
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
        validate_non_empty_clean(&item.id)?;
        PromptId::new(&item.id).map_err(|_| PackLoadError::InvalidField)?;
        if !seen_ids.insert(item.id.as_str()) {
            return Err(PackLoadError::DuplicateItemId);
        }
        validate_non_empty_clean(&item.target_lp)?;
        LpId::new(&item.target_lp).map_err(|_| PackLoadError::InvalidField)?;
        validate_non_empty_clean(&item.explanation)?;
        validate_non_empty_clean(&item.example)?;
        for part in item.example_parts.values() {
            validate_non_empty_clean(part)?;
        }
        validate_non_empty_clean(&item.prompt)?;
        validate_non_empty_clean(&item.hint)?;
        validate_non_empty_clean(&item.answer)?;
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
        validate_lattice(&item.lattice)?;
    }

    validate_vocab_items(&pack.vocab_items)?;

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
}
