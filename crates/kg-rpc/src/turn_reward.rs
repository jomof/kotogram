//! Coarse `turn_reward` projection matching `proposals/turn-reward.md` §4–§8.
//!
//! Translates internal `last_question` diffs into a learner-safe summary object
//! with named strength tiers and zero raw FSRS metrics or `lp:`/`st:` identifiers.

use std::collections::BTreeSet;

use kg_contracts::EvidenceChannel;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Current `turn_reward` wire schema version.
pub const TURN_REWARD_VERSION: u8 = 1;

/// Provisional stability growth multiplier below which a gain is `nudged` (`D50` / §4).
const TURN_REWARD_NUDGED_GROWTH_RATIO: f64 = 1.25;

/// Provisional post-review stability threshold (in days) for `solid` (`D50` / §4).
const TURN_REWARD_SOLID_MIN_STABILITY_DAYS: f64 = 7.0;

const MAX_CHANGES: usize = 3;
const MAX_SUPPORTING_CHANGES: usize = 2;
const MAX_LABEL_CHARS: usize = 24;
const MAX_PROSE_CHARS: usize = 120;

/// Coarse per-card learning summary emitted on closed-card RPC responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnReward {
    pub v: u8,
    pub card: String,
    pub summary: String,
    pub detail: Option<String>,
    pub changes: Vec<TurnRewardChange>,
    pub more_supporting: usize,
}

/// Single chip entry inside [`TurnReward::changes`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnRewardChange {
    pub role: String,
    pub label: String,
    pub tier: String,
    pub text: String,
    pub reason: String,
    pub durable_promoted: bool,
}

/// Internal projection input abstracted over `LastQuestionRecord` and JSON fixtures.
pub(crate) struct TurnRewardInput<'a> {
    pub prompt_id: &'a str,
    pub activity_channel: EvidenceChannel,
    pub outcome: &'a str,
    pub side_effects: &'a [String],
    pub affected_lps: Vec<TurnRewardLpInput<'a>>,
}

pub(crate) struct TurnRewardLpInput<'a> {
    pub label: &'a str,
    pub role: &'a str,
    pub track: &'a str,
    pub evidence: &'a str,
    pub srs_rating: Option<&'a str>,
    pub lapse_source: Option<&'a str>,
    pub mastery_before: &'a str,
    pub mastery_after: &'a str,
    pub stability_days_before: Option<f64>,
    pub stability_days_after: Option<f64>,
    pub direction: &'a str,
}

fn outcome_to_card(outcome: &str) -> Option<&'static str> {
    match outcome {
        "clean_one_shot" => Some("one_shot"),
        "partial" => Some("clean_partial"),
        "assisted" => Some("assisted"),
        "given_up" => Some("shown"),
        "moved_on" => Some("moved_on"),
        "abstained" => Some("set_aside"),
        _ => None,
    }
}

fn card_opening(card: &str) -> &'static str {
    match card {
        "clean_partial" => "Complete in parts.",
        "shown" => "Shown.",
        _ => "Complete.",
    }
}

fn tier_chip_text(tier: &str) -> &'static str {
    match tier {
        "nudged" => "a little stronger",
        "stronger" => "stronger",
        "solid" => "solid",
        "durable_mastery" => "long term",
        "back_soon" => "back soon",
        _ => "",
    }
}

fn supporting_gain_rank(tier: &str) -> u8 {
    match tier {
        "durable_mastery" => 1,
        "solid" => 2,
        "stronger" => 3,
        "nudged" => 4,
        _ => 5,
    }
}

fn has_internal_label_prefix(label: &str) -> bool {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("lp:") || lower.starts_with("st:")
}

fn contains_internal_token(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    for prefix in ["lp:", "st:"] {
        let mut start = 0usize;
        while let Some(rel) = lower[start..].find(prefix) {
            let pos = start + rel;
            let boundary_ok = pos == 0 || !lower.as_bytes()[pos - 1].is_ascii_alphanumeric();
            if boundary_ok {
                return true;
            }
            start = pos + prefix.len();
        }
    }
    false
}

pub(crate) fn truncate_chars(text: &str, limit: usize) -> String {
    let count = text.chars().count();
    if count <= limit {
        return text.to_owned();
    }
    if limit <= 1 {
        return text.chars().take(limit).collect();
    }
    let mut out: String = text.chars().take(limit - 1).collect();
    out.push('…');
    out
}

fn fallback_rating(evidence: &str, outcome: &str) -> Option<&'static str> {
    match evidence {
        "implicit_hard" => Some("hard"),
        "implicit_good" => Some("good"),
        "unaided_correct" | "vocab_standalone_recall" => {
            if outcome == "partial" {
                Some("hard")
            } else {
                Some("good")
            }
        }
        "unaided_error" | "vocab_standalone_error" => Some("again"),
        _ => None,
    }
}

fn compute_gain_tier(item: &TurnRewardLpInput<'_>, rating: &str) -> &'static str {
    let is_vocab_drill =
        item.track == "standalone_vocab" || item.evidence == "vocab_standalone_recall";
    if !is_vocab_drill && item.mastery_after == "durable" && item.mastery_before != "durable" {
        return "durable_mastery";
    }

    let small_growth = matches!(
        (item.stability_days_before, item.stability_days_after),
        (Some(before), Some(after))
            if before.is_finite()
                && after.is_finite()
                && before > 0.0
                && after < TURN_REWARD_NUDGED_GROWTH_RATIO * before
    );
    if rating == "hard" || small_growth {
        return "nudged";
    }

    if rating == "good"
        && item
            .stability_days_after
            .is_some_and(|after| after.is_finite() && after >= TURN_REWARD_SOLID_MIN_STABILITY_DAYS)
        && item.evidence != "implicit_good"
    {
        return "solid";
    }

    "stronger"
}

fn compute_lapse_reason(
    item: &TurnRewardLpInput<'_>,
    card: &str,
    activity_channel: EvidenceChannel,
) -> &'static str {
    match item.lapse_source {
        Some("reveal") => return "hint_or_reveal",
        Some("try") => {
            return if card == "shown" {
                "lapse_this_turn"
            } else {
                "lapse_prior_try"
            };
        }
        _ => {}
    }

    let is_vocab =
        item.track == "standalone_vocab" || activity_channel == EvidenceChannel::VocabStandalone;
    let is_sentence_target = !is_vocab && item.role == "target";
    if card == "shown" {
        if is_sentence_target {
            "hint_or_reveal"
        } else {
            "lapse_this_turn"
        }
    } else {
        "lapse_prior_try"
    }
}

pub(crate) fn project_turn_reward_inner(
    input: Option<&TurnRewardInput<'_>>,
    closed_prompt_id: Option<&str>,
) -> Option<TurnReward> {
    let lq = input?;
    if let Some(pid) = closed_prompt_id
        && lq.prompt_id != pid
    {
        return None;
    }
    if lq.side_effects.iter().any(|se| se == "Placement turn") {
        return None;
    }
    let card = outcome_to_card(lq.outcome)?;
    if card == "moved_on" {
        return Some(TurnReward {
            v: TURN_REWARD_VERSION,
            card: card.to_owned(),
            summary: "Moved on.".to_owned(),
            detail: None,
            changes: Vec::new(),
            more_supporting: 0,
        });
    }
    if card == "set_aside" {
        return Some(TurnReward {
            v: TURN_REWARD_VERSION,
            card: card.to_owned(),
            summary: "Set aside for review.".to_owned(),
            detail: None,
            changes: Vec::new(),
            more_supporting: 0,
        });
    }

    struct Candidate {
        change: TurnRewardChange,
        engine_idx: usize,
    }

    let mut withheld_any = false;
    let mut kept: Vec<Candidate> = Vec::new();
    let mut assigned_primary = false;

    for (idx, item) in lq.affected_lps.iter().enumerate() {
        let rating = match item.srs_rating {
            Some(r @ ("again" | "hard" | "good")) => Some(r),
            _ => fallback_rating(item.evidence, lq.outcome),
        };
        if item.direction == "flat" {
            continue;
        }
        if has_internal_label_prefix(item.label) || contains_internal_token(item.label) {
            withheld_any = true;
            continue;
        }

        let (tier, reason) = if rating == Some("again") && item.direction == "down" {
            (
                "back_soon",
                compute_lapse_reason(item, card, lq.activity_channel),
            )
        } else if matches!(rating, Some("hard" | "good")) && item.direction == "up" {
            let tier = compute_gain_tier(item, rating.unwrap_or("good"));
            let reason = if matches!(item.evidence, "implicit_hard" | "implicit_good") {
                "implicit_supporting"
            } else if card == "one_shot" {
                "one_shot"
            } else if card == "clean_partial" {
                "clean_partial"
            } else {
                "clean_slot"
            };
            (tier, reason)
        } else {
            withheld_any = true;
            continue;
        };

        let role = if item.role == "target" && !assigned_primary {
            assigned_primary = true;
            "primary"
        } else {
            "supporting"
        };
        let safe_label = truncate_chars(item.label, MAX_LABEL_CHARS);
        let text = format!("{safe_label} · {}", tier_chip_text(tier));
        kept.push(Candidate {
            change: TurnRewardChange {
                role: role.to_owned(),
                label: safe_label,
                tier: tier.to_owned(),
                text,
                reason: reason.to_owned(),
                durable_promoted: tier == "durable_mastery",
            },
            engine_idx: idx,
        });
    }

    kept.sort_by_key(|c| {
        if c.change.role == "primary" {
            (0u8, 0u8, c.engine_idx)
        } else if c.change.tier == "back_soon" {
            (1u8, 0u8, c.engine_idx)
        } else {
            (2u8, supporting_gain_rank(&c.change.tier), c.engine_idx)
        }
    });

    let mut changes = Vec::with_capacity(MAX_CHANGES);
    let mut used_labels = BTreeSet::new();
    let mut supporting_kept = 0usize;
    let mut more_supporting = 0usize;

    for cand in kept {
        if used_labels.contains(&cand.change.label) {
            continue;
        }
        if cand.change.role == "primary" {
            used_labels.insert(cand.change.label.clone());
            changes.push(cand.change);
        } else if supporting_kept < MAX_SUPPORTING_CHANGES {
            used_labels.insert(cand.change.label.clone());
            changes.push(cand.change);
            supporting_kept += 1;
        } else {
            more_supporting += 1;
        }
    }
    if changes.len() > MAX_CHANGES {
        changes.truncate(MAX_CHANGES);
    }

    let opening = card_opening(card);
    let mut detail: Option<String> = None;

    let first_lapse = changes.iter().find(|c| c.tier == "back_soon");
    let first_durable = changes.iter().find(|c| c.tier == "durable_mastery");

    let summary = if let Some(lapse) = first_lapse.filter(|c| c.reason == "lapse_prior_try") {
        detail = Some(
            "Your finished answer was right. The schedule keeps the earlier miss.".to_owned(),
        );
        format!(
            "{opening} {} comes back soon: an earlier try missed it.",
            lapse.label
        )
    } else if let Some(lapse) = first_lapse {
        format!("{opening} {} comes back soon.", lapse.label)
    } else if let Some(durable) = first_durable {
        format!("{opening} {} is now remembered long term.", durable.label)
    } else if let Some(first) = changes.first()
        && first.reason == "clean_partial"
    {
        detail = Some("Long term needs the whole answer in one go.".to_owned());
        format!("{opening} Lighter boost for {}.", first.label)
    } else if let Some(first) = changes.first() {
        format!("{opening} {} is {}.", first.label, tier_chip_text(&first.tier))
    } else if withheld_any {
        opening.to_owned()
    } else {
        format!("{opening} No review change.")
    };

    let summary = truncate_chars(&summary, MAX_PROSE_CHARS);
    let detail = detail.map(|d| truncate_chars(&d, MAX_PROSE_CHARS));
    if contains_internal_token(&summary) || detail.as_deref().is_some_and(contains_internal_token) {
        return None;
    }

    Some(TurnReward {
        v: TURN_REWARD_VERSION,
        card: card.to_owned(),
        summary,
        detail,
        changes,
        more_supporting,
    })
}

/// Project a `last_question` JSON object (from `admin.srs_inspector`) into coarse `turn_reward`.
pub fn project_turn_reward_from_last_question_json(
    last_question: Option<&Value>,
    closed_prompt_id: Option<&str>,
) -> Option<TurnReward> {
    let obj = last_question?.as_object()?;
    let prompt_id = obj.get("prompt_id")?.as_str()?;
    let activity_channel = match obj.get("activity_channel").and_then(Value::as_str)? {
        "vocab_standalone" => EvidenceChannel::VocabStandalone,
        "sentence_production" => EvidenceChannel::SentenceProduction,
        _ => return None,
    };
    let outcome = obj.get("outcome").and_then(Value::as_str).unwrap_or("");
    let side_effects: Vec<String> = obj
        .get("side_effects")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let empty = Vec::new();
    let raw_lps = obj
        .get("affected_lps")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let mut affected_lps = Vec::with_capacity(raw_lps.len());
    for item in raw_lps {
        let Some(map) = item.as_object() else {
            continue;
        };
        let evidence_str = match map.get("evidence") {
            Some(Value::String(s)) => s.as_str(),
            _ => "",
        };
        affected_lps.push(TurnRewardLpInput {
            label: map.get("label").and_then(Value::as_str).unwrap_or(""),
            role: map.get("role").and_then(Value::as_str).unwrap_or(""),
            track: map.get("track").and_then(Value::as_str).unwrap_or(""),
            evidence: evidence_str,
            srs_rating: map.get("srs_rating").and_then(Value::as_str),
            lapse_source: map.get("lapse_source").and_then(Value::as_str),
            mastery_before: map
                .get("mastery_before")
                .and_then(Value::as_str)
                .unwrap_or(""),
            mastery_after: map
                .get("mastery_after")
                .and_then(Value::as_str)
                .unwrap_or(""),
            stability_days_before: map.get("stability_days_before").and_then(Value::as_f64),
            stability_days_after: map.get("stability_days_after").and_then(Value::as_f64),
            direction: map
                .get("direction")
                .and_then(Value::as_str)
                .unwrap_or("flat"),
        });
    }

    let input = TurnRewardInput {
        prompt_id,
        activity_channel,
        outcome,
        side_effects: &side_effects,
        affected_lps,
    };
    project_turn_reward_inner(Some(&input), closed_prompt_id)
}
