//! Blind Imperfect Learner for the real preview engine (`kotogram-dev-preview/v1`).
//!
//! **Compile-time information barrier:**
//! - Generic strictly over `B: SimBackend` — **NO `PrivilegedOracle` bound**.
//! - Does NOT import `RealPreviewBackend`, `kg_cli`, `kg_grade`, `kg_schedule`, or `kg_store`.
//! - Sees ONLY the rendered `PreviewPromptSurface` and `PreviewFeedbackSurface` delivered
//!   through `SimBackend` (prompt text, Teach-mode explanation/example, non-review support
//!   glosses, `LearnerView` placed fragments + `more_needed`, feedback codes, hint prose
//!   after calling `session_hint`, and revealed answer ONLY after calling `session_give_up`).
//!
//! Models (all private to this learner, zero hardcoded Japanese prose/rules):
//! - Generic parenthetical reading extraction `X (Y)` with common-suffix stem stripping
//!   from legitimately rendered Teach/support/hint text, cached per `context_signature`
//!   and overlaid ahead of the global fallback map so context-dependent readings stay
//!   scoped to the prompt where they were shown
//! - Learner-specific per-prompt difficulty and forgetting curve (`R = exp(-dt / S)`)
//! - Support-removal context penalty on the first unassisted `Review`
//! - Confusable swaps drawn exclusively from strings this learner already observed
//! - Deterministic character-level romaji typos
//! - Hints (acting as retrieval cues without leaking hidden answers), give-ups,
//!   and occasional `ChallengeUnseenAlt` abstentions
//! - Realistic multi-day attendance regimes (short 5m sessions, weekends, crams, dropouts).

use std::collections::{BTreeMap, BTreeSet};

use crate::blind_learner::{BlindLearnerParams, BlindRunOutcome};
use crate::clock::{plan_sessions, VirtualClock, SECONDS_PER_DAY};
use crate::protocol::{
    FeedbackKind, PreviewDealMode, PreviewPromptSurface, RequestIdGen, RpcError, SessionNextResult,
    SessionRev, SimBackend,
};
use crate::rng::DetRng;
use crate::romaji::{feed_keystroke_stream, is_cjk_ideograph, is_kana, kana_to_romaji};
use crate::telemetry::BlindBehaviorCounters;

const MAX_TURNS_PER_PROMPT: u8 = 12;
const MIN_STABILITY_SECS: f64 = 3_600.0;
const MAX_STABILITY_SECS: f64 = 28.0 * (SECONDS_PER_DAY as f64);
/// Minimum post-reveal stability as a fraction of initial stability
/// (`base_stability_secs / difficulty`) so repeated answer reveals act as
/// bounded re-learning exposures instead of collapsing to 1 hour forever.
const REVEAL_STABILITY_FLOOR_RATIO: f64 = 0.50;
/// Stability fraction restored when a full `Teach` re-entry card
/// (explanation/example) is rendered for an already-seen prompt.
const RETEACH_STABILITY_RATIO: f64 = 1.0;

#[derive(Debug, Clone)]
struct PromptMemory {
    chunks: Vec<String>,
    difficulty: f64,
    stability_secs: f64,
    last_seen_secs: u64,
    seen_without_support: bool,
}

/// Runs the Blind Imperfect Learner against any preview-capable `B: SimBackend`
/// (strictly NO `PrivilegedOracle` access).
pub fn run_blind_preview_learner<B: SimBackend>(
    backend: &mut B,
    seed: u64,
    params: &BlindLearnerParams,
) -> BlindRunOutcome {
    let mut rng = DetRng::derive(seed, 0, "blind_preview_learner");
    let mut sched_rng = DetRng::derive(seed, 1, "blind_preview_attendance");
    let mut ids = RequestIdGen::new(seed ^ 0xB11D_CAFE);
    let mut rev = SessionRev(0);
    let mut clock = VirtualClock::new(0);
    let mut memory: BTreeMap<String, PromptMemory> = BTreeMap::new();
    let mut glosses: BTreeMap<String, String> = BTreeMap::new();
    let mut prompt_glosses_by_sig: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut naive_pool: BTreeSet<String> = BTreeSet::new();
    let mut behavior = BlindBehaviorCounters::default();
    let mut error_or_deadlock = None;

    let sessions = plan_sessions(params.regime, params.total_days, &mut sched_rng);

    'outer: for session in sessions {
        clock.advance_to(session.start_secs);
        if let Err(err) = backend.advance_clock(clock.now_secs()) {
            error_or_deadlock = Some(format!("clock_error: {err}"));
            break 'outer;
        }

        if session.is_weekend {
            behavior.weekend_sessions += 1;
        }
        if session.is_cram {
            behavior.cram_sessions += 1;
        }
        if session.after_dropout_gap {
            behavior.dropout_returns += 1;
        }

        let session_end = session.start_secs.saturating_add(session.budget_secs);
        let mut session_active = 0u64;

        while clock.now_secs() < session_end {
            let req = ids.next_id();
            match backend.session_next(&req, rev) {
                Err(RpcError::MisconfiguredEmptyCorpus(msg)) => {
                    error_or_deadlock = Some(format!("misconfigured_empty_corpus: {msg}"));
                    break 'outer;
                }
                Err(err) => {
                    error_or_deadlock = Some(format!("rpc_error: {err}"));
                    break 'outer;
                }
                Ok((_, SessionNextResult::SessionComplete { .. })) => {
                    behavior.sessions_completed += 1;
                    return BlindRunOutcome {
                        completed: true,
                        final_clock_secs: clock.now_secs(),
                        behavior,
                        error_or_deadlock: None,
                    };
                }
                Ok((_, SessionNextResult::Deadlock { reason, .. })) => {
                    error_or_deadlock = Some(reason);
                    break 'outer;
                }
                Ok((nr, SessionNextResult::IdleNoContent { .. })) => {
                    rev = nr;
                    break;
                }
                Ok((nr, SessionNextResult::Prompt(view))) => {
                    rev = nr;
                    let Some(surface) = view.surface.as_ref() else {
                        error_or_deadlock = Some("missing_preview_surface".to_string());
                        break 'outer;
                    };

                    // Observe ONLY legitimately rendered text (glosses + naive kana runs).
                    // Extract prompt-specific support/hint glosses before LP-level
                    // explanation/example text so sibling examples do not shadow the
                    // active prompt's reading. Keyed by `context_signature` (stable across
                    // Teach/Review deals of the same prompt; `prompt_id` changes per attempt).
                    let prompt_glosses = prompt_glosses_by_sig
                        .entry(view.context_signature.clone())
                        .or_default();
                    observe_surface_glosses(surface, prompt_glosses, &mut glosses, &mut naive_pool);
                    if surface.mode == PreviewDealMode::Teach
                        && (surface.explanation.is_some() || surface.example.is_some())
                    {
                        observe_reteach(
                            &mut memory,
                            &view.context_signature,
                            clock.now_secs(),
                            params,
                        );
                    }

                    let mut placed = surface.placed_fragments.clone();
                    let mut hint_used = surface.hint_shown;
                    let mut hint_boost = false;
                    let mut misses = 0u8;
                    let mut turns_on_prompt = 0u8;
                    let mut tried_naive: BTreeSet<String> = BTreeSet::new();
                    let is_review = surface.mode == PreviewDealMode::Review;

                    while clock.now_secs() < session_end && turns_on_prompt < MAX_TURNS_PER_PROMPT {
                        turns_on_prompt += 1;
                        behavior.total_turns += 1;

                        let elapsed_turn = 12u64 + rng.gen_range(10) as u64;
                        clock.advance(elapsed_turn);
                        session_active += elapsed_turn;
                        behavior.active_seconds += elapsed_turn;
                        if let Err(err) = backend.advance_clock(clock.now_secs()) {
                            error_or_deadlock = Some(format!("clock_error: {err}"));
                            break 'outer;
                        }

                        // Occasional neutral unseen-alt challenge on review prompts.
                        if misses == 0 && is_review && rng.chance(params.challenge_unseen_alt_rate)
                        {
                            let fb_req = ids.next_id();
                            match backend.feedback_submit(
                                &fb_req,
                                rev,
                                FeedbackKind::ChallengeUnseenAlt,
                            ) {
                                Ok((nr2, _)) => {
                                    rev = nr2;
                                    behavior.challenge_unseen_alt_sent += 1;
                                    break;
                                }
                                Err(err) => {
                                    error_or_deadlock = Some(format!("feedback_error: {err}"));
                                    break 'outer;
                                }
                            }
                        }

                        // Decide action purely from private observed memory.
                        let decision = choose_preview_action(
                            &view.context_signature,
                            is_review,
                            hint_used,
                            hint_boost,
                            &placed,
                            clock.now_secs(),
                            &memory,
                            &naive_pool,
                            &mut tried_naive,
                            params,
                            &mut rng,
                            &mut behavior,
                        );

                        match decision {
                            LearnerAction::RequestHint => {
                                let hreq = ids.next_id();
                                match backend.session_hint(&hreq, rev) {
                                    Ok((nr2, fb)) => {
                                        rev = nr2;
                                        hint_used = true;
                                        hint_boost = memory.contains_key(&view.context_signature);
                                        behavior.hints_requested += 1;
                                        if let Some(ht) =
                                            fb.surface.as_ref().and_then(|s| s.hint_text.as_deref())
                                        {
                                            record_rendered_glosses(
                                                ht,
                                                prompt_glosses,
                                                &mut glosses,
                                            );
                                        }
                                    }
                                    Err(err) => {
                                        error_or_deadlock = Some(format!("hint_error: {err}"));
                                        break 'outer;
                                    }
                                }
                            }
                            LearnerAction::Submit(candidate) => {
                                let candidate = if candidate.is_ascii() {
                                    candidate
                                } else {
                                    "unknown".to_string()
                                };
                                let sreq = ids.next_id();
                                match backend.attempt_submit(&sreq, rev, &candidate) {
                                    Ok((nr2, fb)) => {
                                        rev = nr2;
                                        if let Some(fs) = &fb.surface {
                                            placed = fs.placed_fragments.clone();
                                            if fb.completed {
                                                if let Some(done) = &fs.completed_sentence {
                                                    let chunks = surface_to_romaji_chunks(
                                                        done,
                                                        &glosses,
                                                        prompt_glosses,
                                                    );
                                                    let existing = memory
                                                        .get(&view.context_signature)
                                                        .map(|m| m.chunks.clone());
                                                    let save_chunks = match existing {
                                                        Some(prev) if !prev.is_empty() => prev,
                                                        _ => chunks,
                                                    };
                                                    if !save_chunks.is_empty() {
                                                        let outcome = if misses == 0 && !hint_used {
                                                            RetrievalOutcome::Clean
                                                        } else {
                                                            RetrievalOutcome::Assisted
                                                        };
                                                        record_memory(
                                                            &mut memory,
                                                            &view.context_signature,
                                                            save_chunks,
                                                            clock.now_secs(),
                                                            outcome,
                                                            is_review,
                                                            params,
                                                            &mut rng,
                                                        );
                                                    }
                                                }
                                                break;
                                            }
                                        } else if fb.completed {
                                            break;
                                        }

                                        if !fb.accepted_this_turn && !fb.duplicate_noop {
                                            misses += 1;
                                        } else if fb.accepted_this_turn {
                                            // Reset hint_boost only on next prompt; allow multi-chunk completion.
                                            hint_boost = false;
                                        }

                                        if misses >= params.give_up_after_misses {
                                            let greq = ids.next_id();
                                            match backend.session_give_up(&greq, rev) {
                                                Ok((nr3, gfb)) => {
                                                    rev = nr3;
                                                    behavior.give_ups += 1;
                                                    if let Some(ans) = gfb
                                                        .surface
                                                        .as_ref()
                                                        .and_then(|s| s.revealed_answer.as_deref())
                                                    {
                                                        let chunks = surface_to_romaji_chunks(
                                                            ans,
                                                            &glosses,
                                                            prompt_glosses,
                                                        );
                                                        if !chunks.is_empty() {
                                                            record_memory(
                                                                &mut memory,
                                                                &view.context_signature,
                                                                chunks,
                                                                clock.now_secs(),
                                                                RetrievalOutcome::Revealed,
                                                                is_review,
                                                                params,
                                                                &mut rng,
                                                            );
                                                        }
                                                    }
                                                    break;
                                                }
                                                Err(err) => {
                                                    error_or_deadlock =
                                                        Some(format!("give_up_error: {err}"));
                                                    break 'outer;
                                                }
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        error_or_deadlock = Some(format!("submit_error: {err}"));
                                        break 'outer;
                                    }
                                }
                            }
                        }
                    }

                    // Respect good stopping point cues (and avoid spamming optional practice in cram windows).
                    if view.good_stopping_point
                        && (view.corpus_fallback_active
                            || session_active >= session.budget_secs / 2)
                    {
                        break;
                    }
                }
            }
        }

        behavior.sessions_completed += 1;
    }

    BlindRunOutcome {
        completed: error_or_deadlock.is_none(),
        final_clock_secs: clock.now_secs(),
        behavior,
        error_or_deadlock,
    }
}

enum LearnerAction {
    RequestHint,
    Submit(String),
}

#[allow(clippy::too_many_arguments)]
fn choose_preview_action(
    context_sig: &str,
    is_review: bool,
    hint_used: bool,
    hint_boost: bool,
    placed: &[String],
    now_secs: u64,
    memory: &BTreeMap<String, PromptMemory>,
    naive_pool: &BTreeSet<String>,
    tried_naive: &mut BTreeSet<String>,
    params: &BlindLearnerParams,
    rng: &mut DetRng,
    behavior: &mut BlindBehaviorCounters,
) -> LearnerAction {
    let Some(mem) = memory.get(context_sig) else {
        if !hint_used && rng.chance(params.hint_when_uncertain_rate) {
            return LearnerAction::RequestHint;
        }
        let untried: Vec<&str> = naive_pool
            .iter()
            .filter(|cand| !tried_naive.contains(cand.as_str()))
            .filter(|cand| {
                let committed = feed_keystroke_stream(cand).committed;
                !placed.iter().any(|p| p == &committed)
            })
            .map(String::as_str)
            .collect();
        if !untried.is_empty() {
            let pick = untried[rng.gen_range(untried.len())].to_string();
            tried_naive.insert(pick.clone());
            return LearnerAction::Submit(pick);
        }
        return LearnerAction::Submit("unknown".to_string());
    };

    // Select the next learned chunk whose committed form is not already placed.
    let target_chunk = mem
        .chunks
        .iter()
        .find(|chunk| {
            let committed = feed_keystroke_stream(chunk).committed;
            !committed.is_empty() && !placed.iter().any(|p| p == &committed)
        })
        .or_else(|| mem.chunks.first())
        .cloned()
        .unwrap_or_else(|| "unknown".to_string());

    let dt = now_secs.saturating_sub(mem.last_seen_secs) as f64;
    let base_recall = (-dt / mem.stability_secs.max(1.0)).exp();
    let ability_factor = (params.learner_ability / mem.difficulty.max(0.2)).min(1.0);
    let mut recall_prob = base_recall * ability_factor;

    if is_review && !mem.seen_without_support {
        recall_prob = (recall_prob - params.context_penalty).max(0.05);
        behavior.context_penalties_triggered += 1;
    }
    if hint_boost {
        recall_prob = (recall_prob + 0.40).min(0.95);
    }

    if !rng.chance(recall_prob) {
        behavior.forgetting_lapses += 1;
        if !hint_used && rng.chance(params.hint_when_uncertain_rate) {
            return LearnerAction::RequestHint;
        }
        if let Some(swapped) =
            pick_confusable_observed(context_sig, &target_chunk, memory, naive_pool, rng)
        {
            behavior.confusable_swaps_injected += 1;
            return LearnerAction::Submit(swapped);
        }
        return LearnerAction::Submit("symforget".to_string());
    }

    if rng.chance(params.confusable_swap_rate) {
        if let Some(swapped) =
            pick_confusable_observed(context_sig, &target_chunk, memory, naive_pool, rng)
        {
            behavior.confusable_swaps_injected += 1;
            return LearnerAction::Submit(swapped);
        }
    }

    if rng.chance(params.typo_rate) {
        behavior.typos_injected += 1;
        return LearnerAction::Submit(inject_romaji_typo(&target_chunk, rng));
    }

    LearnerAction::Submit(target_chunk)
}

fn observe_reteach(
    memory: &mut BTreeMap<String, PromptMemory>,
    context_sig: &str,
    now_secs: u64,
    params: &BlindLearnerParams,
) {
    let Some(entry) = memory.get_mut(context_sig) else {
        return;
    };
    let initial = params.base_stability_secs / entry.difficulty.max(0.25);
    let restored =
        (initial * RETEACH_STABILITY_RATIO).clamp(MIN_STABILITY_SECS, MAX_STABILITY_SECS);
    entry.last_seen_secs = now_secs;
    entry.stability_secs = entry.stability_secs.max(restored);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RetrievalOutcome {
    Clean,
    Assisted,
    Revealed,
}

#[allow(clippy::too_many_arguments)]
fn record_memory(
    memory: &mut BTreeMap<String, PromptMemory>,
    context_sig: &str,
    chunks: Vec<String>,
    now_secs: u64,
    outcome: RetrievalOutcome,
    is_review: bool,
    params: &BlindLearnerParams,
    rng: &mut DetRng,
) {
    let entry = memory.entry(context_sig.to_string()).or_insert_with(|| {
        let diff = rng.gen_f64_range(
            (1.0 - params.difficulty_spread).max(0.25),
            1.0 + params.difficulty_spread,
        );
        PromptMemory {
            chunks: chunks.clone(),
            difficulty: diff,
            stability_secs: params.base_stability_secs / diff,
            last_seen_secs: now_secs,
            seen_without_support: false,
        }
    });
    entry.chunks = chunks;
    entry.last_seen_secs = now_secs;
    if is_review {
        entry.seen_without_support = true;
    }
    let initial = params.base_stability_secs / entry.difficulty.max(0.25);
    let relearn_floor =
        (initial * REVEAL_STABILITY_FLOOR_RATIO).clamp(MIN_STABILITY_SECS, MAX_STABILITY_SECS);
    entry.stability_secs = match outcome {
        RetrievalOutcome::Clean => (entry.stability_secs * 1.65).min(MAX_STABILITY_SECS),
        RetrievalOutcome::Assisted => {
            (entry.stability_secs * 1.15).clamp(relearn_floor, MAX_STABILITY_SECS)
        }
        RetrievalOutcome::Revealed => {
            (entry.stability_secs * 0.85).clamp(relearn_floor, MAX_STABILITY_SECS)
        }
    };
}

fn pick_confusable_observed(
    context_sig: &str,
    own_chunk: &str,
    memory: &BTreeMap<String, PromptMemory>,
    naive_pool: &BTreeSet<String>,
    rng: &mut DetRng,
) -> Option<String> {
    let mut from_memory: Vec<&str> = memory
        .iter()
        .filter(|(k, _)| k.as_str() != context_sig)
        .flat_map(|(_, v)| v.chunks.iter().map(String::as_str))
        .filter(|c| *c != own_chunk)
        .collect();
    if !from_memory.is_empty() {
        from_memory.sort_unstable();
        from_memory.dedup();
        return Some(from_memory[rng.gen_range(from_memory.len())].to_string());
    }
    let from_pool: Vec<&str> = naive_pool
        .iter()
        .map(String::as_str)
        .filter(|c| *c != own_chunk)
        .collect();
    if from_pool.is_empty() {
        return None;
    }
    Some(from_pool[rng.gen_range(from_pool.len())].to_string())
}

fn inject_romaji_typo(s: &str, rng: &mut DetRng) -> String {
    let mut chars: Vec<char> = s.chars().collect();
    if chars.len() < 2 {
        chars.push('x');
        return chars.into_iter().collect();
    }
    match rng.gen_range(3) {
        0 => {
            let i = rng.gen_range(chars.len() - 1);
            chars.swap(i, i + 1);
            if chars.iter().collect::<String>() == s {
                chars.push('x');
            }
        }
        1 => {
            let i = rng.gen_range(chars.len());
            chars.remove(i);
        }
        _ => {
            let i = rng.gen_range(chars.len());
            let ch = if chars[i] == 'x' { 'z' } else { 'x' };
            chars.insert(i, ch);
        }
    }
    chars.into_iter().collect()
}

/// Extracts generic parenthetical reading glosses `X (Y)` where `X` contains at least one
/// CJK ideograph and `Y` is pure kana (plus prolonged sound mark). Also derives stem pairs
/// by stripping shared trailing/leading kana affixes.
pub(crate) fn extract_glosses(text: &str, glosses: &mut BTreeMap<String, String>) {
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let close = match chars[i] {
            '(' => ')',
            '\u{FF08}' => '\u{FF09}',
            _ => {
                i += 1;
                continue;
            }
        };
        let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == close) else {
            break;
        };
        let end = i + 1 + rel_end;
        let inner: String = chars[i + 1..end].iter().collect();
        let inner_trimmed = inner.trim();
        if !inner_trimmed.is_empty() && inner_trimmed.chars().all(is_kana) {
            let mut left_end = i;
            while left_end > 0 && chars[left_end - 1].is_whitespace() {
                left_end -= 1;
            }
            let mut left_start = left_end;
            while left_start > 0 {
                let c = chars[left_start - 1];
                if is_cjk_ideograph(c) || is_kana(c) || c == '\u{3005}' {
                    left_start -= 1;
                } else {
                    break;
                }
            }
            let left: String = chars[left_start..left_end].iter().collect();
            if left.chars().any(is_cjk_ideograph) {
                insert_gloss_with_stems(&left, inner_trimmed, glosses);
            }
        }
        i = end + 1;
    }
}

fn insert_gloss_with_stems(left: &str, right: &str, glosses: &mut BTreeMap<String, String>) {
    glosses
        .entry(left.to_string())
        .or_insert_with(|| right.to_string());

    let mut l_chars: Vec<char> = left.chars().collect();
    let mut r_chars: Vec<char> = right.chars().collect();

    // Strip common trailing kana suffix (e.g. inflected verb/adjective ending).
    while l_chars.len() > 1 && r_chars.len() > 1 && l_chars.last() == r_chars.last() {
        let Some(&tail) = l_chars.last() else {
            break;
        };
        if !is_kana(tail) {
            break;
        }
        l_chars.pop();
        r_chars.pop();
    }

    // Strip common leading kana prefix (e.g. honorific prefix).
    let mut l_start = 0usize;
    let mut r_start = 0usize;
    while l_chars.len().saturating_sub(l_start) > 1
        && r_chars.len().saturating_sub(r_start) > 1
        && l_chars[l_start] == r_chars[r_start]
        && is_kana(l_chars[l_start])
    {
        l_start += 1;
        r_start += 1;
    }

    let stem_l: String = l_chars[l_start..].iter().collect();
    let stem_r: String = r_chars[r_start..].iter().collect();
    if stem_l != left
        && !stem_l.is_empty()
        && !stem_r.is_empty()
        && stem_l.chars().any(is_cjk_ideograph)
        && stem_r.chars().all(is_kana)
    {
        glosses.entry(stem_l).or_insert(stem_r);
    }
}

fn extract_naive_candidates(text: &str, pool: &mut BTreeSet<String>) {
    let mut run = String::new();
    for ch in text.chars() {
        if is_kana(ch) {
            run.push(ch);
        } else {
            if run.chars().count() >= 2 {
                let rom = kana_to_romaji(&run);
                if !rom.is_empty() && rom.is_ascii() {
                    pool.insert(rom);
                }
            }
            run.clear();
        }
    }
    if run.chars().count() >= 2 {
        let rom = kana_to_romaji(&run);
        if !rom.is_empty() && rom.is_ascii() {
            pool.insert(rom);
        }
    }
}

fn record_rendered_glosses(
    text: &str,
    prompt_glosses: &mut BTreeMap<String, String>,
    global_glosses: &mut BTreeMap<String, String>,
) {
    extract_glosses(text, prompt_glosses);
    extract_glosses(text, global_glosses);
}

fn observe_surface_glosses(
    surface: &PreviewPromptSurface,
    prompt_glosses: &mut BTreeMap<String, String>,
    global_glosses: &mut BTreeMap<String, String>,
    naive_pool: &mut BTreeSet<String>,
) {
    for sup in &surface.support {
        record_rendered_glosses(sup, prompt_glosses, global_glosses);
        extract_naive_candidates(sup, naive_pool);
    }
    if let Some(hint) = &surface.hint_text {
        record_rendered_glosses(hint, prompt_glosses, global_glosses);
    }
    if let Some(exp) = &surface.explanation {
        record_rendered_glosses(exp, prompt_glosses, global_glosses);
        extract_naive_candidates(exp, naive_pool);
    }
    if let Some(ex) = &surface.example {
        record_rendered_glosses(ex, prompt_glosses, global_glosses);
        extract_naive_candidates(ex, naive_pool);
    }
}

pub(crate) fn apply_glosses(
    text: &str,
    fallback: &BTreeMap<String, String>,
    prompt_override: &BTreeMap<String, String>,
) -> String {
    if fallback.is_empty() && prompt_override.is_empty() {
        return text.to_string();
    }
    let mut keys: Vec<(&str, &str)> = Vec::with_capacity(fallback.len() + prompt_override.len());
    for (k, v) in prompt_override {
        keys.push((k.as_str(), v.as_str()));
    }
    for (k, v) in fallback {
        if !prompt_override.contains_key(k.as_str()) {
            keys.push((k.as_str(), v.as_str()));
        }
    }
    keys.sort_by(|a, b| {
        b.0.chars()
            .count()
            .cmp(&a.0.chars().count())
            .then_with(|| a.0.cmp(b.0))
    });

    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        if let Some((k, v)) = keys.iter().find(|(k, _)| rest.starts_with(*k)) {
            out.push_str(v);
            rest = &rest[k.len()..];
        } else if let Some(ch) = rest.chars().next() {
            out.push(ch);
            rest = &rest[ch.len_utf8()..];
        } else {
            break;
        }
    }
    out
}

pub(crate) fn surface_to_romaji_chunks(
    text: &str,
    fallback: &BTreeMap<String, String>,
    prompt_override: &BTreeMap<String, String>,
) -> Vec<String> {
    let replaced = apply_glosses(text, fallback, prompt_override);
    let trimmed = replaced
        .trim()
        .trim_end_matches(['.', '\u{3002}', '!', '\u{FF01}', '?', '\u{FF1F}']);
    let mut chunks = Vec::new();
    for part in trimmed.split_whitespace() {
        let rom = kana_to_romaji(part);
        if !rom.is_empty() && rom.is_ascii() {
            chunks.push(rom);
        }
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_glosses_and_strips_common_kana_suffix() {
        let mut glosses = BTreeMap::new();
        // Synthetic CJK + non-lexical kana pairs (zero authored prose).
        extract_glosses(
            "\u{4E00}\u{3071}\u{3074} (\u{3077}\u{3071}\u{3074})",
            &mut glosses,
        );
        assert_eq!(
            glosses.get("\u{4E00}\u{3071}\u{3074}").map(String::as_str),
            Some("\u{3077}\u{3071}\u{3074}")
        );
        assert_eq!(
            glosses.get("\u{4E00}").map(String::as_str),
            Some("\u{3077}")
        );
        let empty = BTreeMap::new();
        let replaced = apply_glosses("\u{4E00}\u{307D}\u{3071}\u{3002}", &glosses, &empty);
        assert_eq!(replaced, "\u{3077}\u{307D}\u{3071}\u{3002}");
        let chunks = surface_to_romaji_chunks("\u{4E00}\u{307D}\u{3071}\u{3002}", &glosses, &empty);
        assert_eq!(chunks, vec!["pupopa"]);
    }

    #[test]
    fn prompt_gloss_overlay_supersedes_global_and_prefers_support_over_example() {
        let mut global = BTreeMap::new();
        let mut naive = BTreeSet::new();
        // Earlier prompt seeds global glosses (including a longer compound entry).
        let mut prompt_a = BTreeMap::new();
        let surface_a = PreviewPromptSurface {
            mode: PreviewDealMode::Teach,
            prompt: "SYM_A".to_string(),
            explanation: None,
            example: None,
            support: vec![
                "\u{4E00}\u{3071}\u{3074} (\u{307D}\u{3071}\u{3074})".to_string(),
                "\u{4E00}\u{4E8C} (\u{306C}\u{306D})".to_string(),
                "\u{4E09} (\u{307A}\u{3071})".to_string(),
            ],
            placed_fragments: Vec::new(),
            more_needed: true,
            hint_shown: false,
            hint_text: None,
        };
        observe_surface_glosses(&surface_a, &mut prompt_a, &mut global, &mut naive);
        assert_eq!(global.get("\u{4E00}").map(String::as_str), Some("\u{307D}"));

        // Later prompt overrides the stem in `support` despite a conflicting sibling `example`.
        let mut prompt_b = BTreeMap::new();
        let surface_b = PreviewPromptSurface {
            mode: PreviewDealMode::Teach,
            prompt: "SYM_B".to_string(),
            explanation: Some("\u{4E00} (\u{306C})".to_string()),
            example: Some("\u{4E00}\u{3077} (\u{306C}\u{3077})".to_string()),
            support: vec!["\u{4E00} (\u{3074})".to_string()],
            placed_fragments: Vec::new(),
            more_needed: true,
            hint_shown: false,
            hint_text: None,
        };
        observe_surface_glosses(&surface_b, &mut prompt_b, &mut global, &mut naive);

        // Prompt B uses its own support reading, preserves the longer compound and
        // non-colliding fallback entry, and does not poison global or prompt A.
        assert_eq!(
            apply_glosses(
                "\u{4E00}\u{307A} \u{4E00}\u{4E8C} \u{4E09}\u{3002}",
                &global,
                &prompt_b
            ),
            "\u{3074}\u{307A} \u{306C}\u{306D} \u{307A}\u{3071}\u{3002}"
        );
        assert_eq!(
            apply_glosses("\u{4E00}\u{307A}\u{3002}", &global, &prompt_a),
            "\u{307D}\u{307A}\u{3002}"
        );
        assert_eq!(
            apply_glosses("\u{4E00}\u{307A}\u{3002}", &global, &BTreeMap::new()),
            "\u{307D}\u{307A}\u{3002}"
        );

        // A later Review deal with empty support preserves prompt B's cached override,
        // and a prompt-specific hint can add an override without mutating global.
        let review_b = PreviewPromptSurface {
            mode: PreviewDealMode::Review,
            prompt: "SYM_B".to_string(),
            explanation: None,
            example: None,
            support: Vec::new(),
            placed_fragments: Vec::new(),
            more_needed: true,
            hint_shown: true,
            hint_text: Some("\u{4E09} (\u{3074}\u{307D})".to_string()),
        };
        observe_surface_glosses(&review_b, &mut prompt_b, &mut global, &mut naive);
        assert_eq!(
            surface_to_romaji_chunks("\u{4E00}\u{307A} \u{4E09}\u{3002}", &global, &prompt_b),
            vec!["pipe", "pipo"]
        );
        assert_eq!(
            surface_to_romaji_chunks("\u{4E09}\u{3002}", &global, &prompt_a),
            vec!["pepa"]
        );
    }

    #[test]
    fn repeated_reveals_keep_bounded_relearn_floor_and_reteach_refreshes_trace() {
        let params = BlindLearnerParams::default();
        let mut rng = DetRng::derive(42, 0, "test_relearn");
        let mut memory = BTreeMap::new();
        let sig = "ctx-sym-01";
        let chunks = vec!["nune".to_string()];

        for step in 0..50u64 {
            record_memory(
                &mut memory,
                sig,
                chunks.clone(),
                step * 1_000,
                RetrievalOutcome::Revealed,
                true,
                &params,
                &mut rng,
            );
        }
        let after_lapses = memory.get(sig).unwrap().clone();
        let initial = params.base_stability_secs / after_lapses.difficulty;
        let expected_floor = initial * REVEAL_STABILITY_FLOOR_RATIO;
        assert!(
            after_lapses.stability_secs > MIN_STABILITY_SECS * 10.0,
            "repeated reveals must not collapse stability to 3600s: {}",
            after_lapses.stability_secs
        );
        assert!(
            (after_lapses.stability_secs - expected_floor).abs() < 1e-6,
            "expected floor {expected_floor}, got {}",
            after_lapses.stability_secs
        );
        assert!(after_lapses.stability_secs < initial);

        let reteach_time = 200_000u64;
        observe_reteach(&mut memory, sig, reteach_time, &params);
        let after_reteach = memory.get(sig).unwrap();
        assert_eq!(after_reteach.last_seen_secs, reteach_time);
        assert!(
            (after_reteach.stability_secs - initial * RETEACH_STABILITY_RATIO).abs() < 1e-6,
            "expected reteach stability {}, got {}",
            initial * RETEACH_STABILITY_RATIO,
            after_reteach.stability_secs
        );
        assert!(after_reteach.stability_secs < MAX_STABILITY_SECS);

        // Assisted completion gives modest consolidation (smaller than clean 1.65x).
        let before_assist = after_reteach.stability_secs;
        record_memory(
            &mut memory,
            sig,
            chunks,
            reteach_time + 1_000,
            RetrievalOutcome::Assisted,
            true,
            &params,
            &mut rng,
        );
        let after_assist = memory.get(sig).unwrap().stability_secs;
        assert!(after_assist > before_assist);
        assert!(after_assist < before_assist * 1.65);
    }

    #[test]
    fn unglossed_kanji_and_non_roundtrip_kana_never_emit_non_ascii_chunks() {
        let mut glosses = BTreeMap::new();
        extract_glosses("\u{4E00} (\u{3071}\u{3074})", &mut glosses);
        let empty = BTreeMap::new();

        // Pure unglossed CJK word is skipped rather than passed through verbatim.
        assert!(surface_to_romaji_chunks("\u{4E8C}\u{4E09}\u{3002}", &glosses, &empty).is_empty());

        // Mixed glossed + unglossed sentence retains only valid ASCII romaji chunks.
        let mixed = surface_to_romaji_chunks(
            "\u{4E00} \u{306E} \u{4E8C}\u{4E09}\u{3002}",
            &glosses,
            &empty,
        );
        assert_eq!(mixed, vec!["papi", "no"]);
        assert!(mixed.iter().all(|c| c.is_ascii()));

        // Naive pool skips kana runs that fail ASCII round-trip (e.g. leading prolonged mark).
        let mut pool = BTreeSet::new();
        extract_naive_candidates("\u{30FC}\u{3071}\u{3074} \u{306C}\u{306D}", &mut pool);
        assert!(pool.iter().all(|c| c.is_ascii()));
        assert!(pool.contains("nune"));
    }
}
