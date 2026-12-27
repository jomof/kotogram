//! Blind Imperfect Learner agent.
//!
//! Compile-time information barrier:
//! - Depends strictly on `B: SimBackend` — **NO `PrivilegedOracle` bound**.
//! - Physically cannot inspect answer keys prior to attempt, internal LP dependency graphs,
//!   confusable metadata, SRS state, or holdout flags.
//!
//! Models (all private to the learner):
//! - Learner-specific LP/cue difficulty
//! - Independent per-cue forgetting curve (`R = exp(-dt / stability_secs)`)
//! - Context dependence (novel context signature lowers recall probability)
//! - Confusable swaps (computed solely among cues the learner has *already observed*)
//! - Deterministic character-level romaji typos
//! - Realistic attendance regimes (5m sessions, weekends, marathon crams, dropouts)
//! - Occasional hints, give-ups, and `ChallengeUnseenAlt` feedback submissions.

use std::collections::{BTreeMap, BTreeSet};

use crate::clock::{plan_sessions, AttendanceRegime, VirtualClock, SECONDS_PER_DAY};
use crate::protocol::{
    FeedbackKind, RequestIdGen, RpcError, SessionNextResult, SessionRev, SimBackend,
};
use crate::rng::DetRng;
use crate::telemetry::BlindBehaviorCounters;

/// Tunable cognitive parameters for a simulated blind learner.
#[derive(Debug, Clone)]
pub struct BlindLearnerParams {
    pub learner_ability: f64,
    pub difficulty_spread: f64,
    pub base_stability_secs: f64,
    pub context_penalty: f64,
    pub typo_rate: f64,
    pub confusable_swap_rate: f64,
    pub hint_when_uncertain_rate: f64,
    pub give_up_after_misses: u8,
    pub challenge_unseen_alt_rate: f64,
    pub total_days: u64,
    pub regime: AttendanceRegime,
}

impl Default for BlindLearnerParams {
    fn default() -> Self {
        Self {
            learner_ability: 0.85,
            difficulty_spread: 0.35,
            base_stability_secs: 2.5 * (SECONDS_PER_DAY as f64),
            context_penalty: 0.14,
            typo_rate: 0.08,
            confusable_swap_rate: 0.10,
            hint_when_uncertain_rate: 0.30,
            give_up_after_misses: 2,
            challenge_unseen_alt_rate: 0.04,
            total_days: 35,
            regime: AttendanceRegime::MixedRealistic,
        }
    }
}

#[derive(Debug, Clone)]
struct CueMemory {
    learned_token: String,
    difficulty: f64,
    stability_secs: f64,
    last_seen_secs: u64,
    seen_contexts: BTreeSet<String>,
}

/// Output returned strictly from the blind learner side.
#[derive(Debug, Clone)]
pub struct BlindRunOutcome {
    pub completed: bool,
    pub final_clock_secs: u64,
    pub behavior: BlindBehaviorCounters,
    pub error_or_deadlock: Option<String>,
}

/// Runs a Blind Imperfect Learner against any `B: SimBackend` (NO oracle access).
pub fn run_blind_learner<B: SimBackend>(
    backend: &mut B,
    seed: u64,
    params: &BlindLearnerParams,
) -> BlindRunOutcome {
    let mut rng = DetRng::derive(seed, 0, "blind_learner");
    let mut sched_rng = DetRng::derive(seed, 1, "attendance");
    let mut ids = RequestIdGen::new(seed ^ 0x51F0_BEEF);
    let mut rev = SessionRev(0);
    let mut clock = VirtualClock::new(0);
    let mut memory: BTreeMap<String, CueMemory> = BTreeMap::new();
    let mut behavior = BlindBehaviorCounters::default();
    let mut error_or_deadlock = None;

    let sessions = plan_sessions(params.regime, params.total_days, &mut sched_rng);

    'outer: for session in sessions {
        clock.advance_to(session.start_secs);
        let _ = backend.advance_clock(clock.now_secs());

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
            let next_res = backend.session_next(&req, rev);
            match next_res {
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

                    // Learn strictly from delivered intro examples (just like a human reading UI).
                    if view.is_intro {
                        for (cue, tok) in &view.intro_examples {
                            observe_reveal(
                                &mut memory,
                                cue,
                                tok,
                                &view.context_signature,
                                clock.now_secs(),
                                params,
                                &mut rng,
                                false,
                            );
                        }
                    }

                    let mut misses_on_prompt = 0u8;
                    let mut filled_flags: Vec<bool> =
                        view.slots.iter().map(|s| s.filled_text.is_some()).collect();

                    loop {
                        if clock.now_secs() >= session_end {
                            break;
                        }
                        let Some(slot_idx) = filled_flags.iter().position(|f| !*f) else {
                            break;
                        };
                        let slot = &view.slots[slot_idx];
                        behavior.total_turns += 1;

                        let elapsed_turn = 12u64 + rng.gen_range(10) as u64;
                        clock.advance(elapsed_turn);
                        session_active += elapsed_turn;
                        behavior.active_seconds += elapsed_turn;
                        let _ = backend.advance_clock(clock.now_secs());

                        // Occasional unseen-alt challenge to exercise neutral abstain path.
                        if misses_on_prompt == 0
                            && !view.is_intro
                            && rng.chance(params.challenge_unseen_alt_rate)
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

                        // Decide attempt purely from learner's OWN private memory model.
                        let (candidate, used_hint) = choose_response(
                            &slot.cue_symbol,
                            &view.context_signature,
                            clock.now_secs(),
                            &memory,
                            params,
                            &mut rng,
                            &mut behavior,
                        );

                        if used_hint {
                            let hreq = ids.next_id();
                            match backend.session_hint(&hreq, rev) {
                                Ok((nr2, fb)) => {
                                    rev = nr2;
                                    behavior.hints_requested += 1;
                                    if let Some((cue, tok)) = fb.hint_reveal {
                                        observe_reveal(
                                            &mut memory,
                                            &cue,
                                            &tok,
                                            &view.context_signature,
                                            clock.now_secs(),
                                            params,
                                            &mut rng,
                                            false,
                                        );
                                    }
                                    continue;
                                }
                                Err(err) => {
                                    error_or_deadlock = Some(format!("hint_error: {err}"));
                                    break 'outer;
                                }
                            }
                        }

                        // Submit keystrokes through `attempt.submit`.
                        let sreq = ids.next_id();
                        match backend.attempt_submit(&sreq, rev, &candidate) {
                            Ok((nr2, fb)) => {
                                rev = nr2;
                                if fb.accepted_this_turn {
                                    observe_reveal(
                                        &mut memory,
                                        &slot.cue_symbol,
                                        &candidate,
                                        &view.context_signature,
                                        clock.now_secs(),
                                        params,
                                        &mut rng,
                                        true,
                                    );
                                } else if !fb.duplicate_noop {
                                    misses_on_prompt += 1;
                                    for (cue, tok) in &fb.repair_reveal {
                                        observe_reveal(
                                            &mut memory,
                                            cue,
                                            tok,
                                            &view.context_signature,
                                            clock.now_secs(),
                                            params,
                                            &mut rng,
                                            false,
                                        );
                                    }
                                }

                                for (i, _) in &fb.filled_slots {
                                    if *i < filled_flags.len() {
                                        filled_flags[*i] = true;
                                    }
                                }

                                if fb.completed {
                                    break;
                                }

                                if misses_on_prompt >= params.give_up_after_misses {
                                    let greq = ids.next_id();
                                    match backend.session_give_up(&greq, rev) {
                                        Ok((nr3, gfb)) => {
                                            rev = nr3;
                                            behavior.give_ups += 1;
                                            for (cue, tok) in &gfb.repair_reveal {
                                                observe_reveal(
                                                    &mut memory,
                                                    cue,
                                                    tok,
                                                    &view.context_signature,
                                                    clock.now_secs(),
                                                    params,
                                                    &mut rng,
                                                    false,
                                                );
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

                    if view.good_stopping_point && session_active >= session.budget_secs / 2 {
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

#[allow(clippy::too_many_arguments)]
fn observe_reveal(
    memory: &mut BTreeMap<String, CueMemory>,
    cue: &str,
    tok: &str,
    context_sig: &str,
    now_secs: u64,
    params: &BlindLearnerParams,
    rng: &mut DetRng,
    successful_retrieval: bool,
) {
    let entry = memory.entry(cue.to_string()).or_insert_with(|| {
        let diff = rng.gen_f64_range(
            (1.0 - params.difficulty_spread).max(0.25),
            1.0 + params.difficulty_spread,
        );
        CueMemory {
            learned_token: tok.to_string(),
            difficulty: diff,
            stability_secs: params.base_stability_secs / diff,
            last_seen_secs: now_secs,
            seen_contexts: BTreeSet::new(),
        }
    });
    entry.learned_token = tok.to_string();
    entry.last_seen_secs = now_secs;
    entry.seen_contexts.insert(context_sig.to_string());
    if successful_retrieval {
        entry.stability_secs = (entry.stability_secs * 1.65).min(28.0 * (SECONDS_PER_DAY as f64));
    } else {
        entry.stability_secs = (entry.stability_secs * 0.85).max(3_600.0);
    }
}

/// Returns `(romaji_guess, requested_hint)` using ONLY private observed memory.
fn choose_response(
    cue: &str,
    context_sig: &str,
    now_secs: u64,
    memory: &BTreeMap<String, CueMemory>,
    params: &BlindLearnerParams,
    rng: &mut DetRng,
    behavior: &mut BlindBehaviorCounters,
) -> (String, bool) {
    let Some(mem) = memory.get(cue) else {
        if rng.chance(params.hint_when_uncertain_rate) {
            return (String::new(), true);
        }
        return ("unknown".to_string(), false);
    };

    // Independent forgetting curve: R(dt) = exp(-dt / S).
    let dt = now_secs.saturating_sub(mem.last_seen_secs) as f64;
    let base_recall = (-dt / mem.stability_secs.max(1.0)).exp();
    let ability_factor = (params.learner_ability / mem.difficulty.max(0.2)).min(1.0);
    let mut recall_prob = base_recall * ability_factor;

    // Context dependence penalty when cue appears in a novel sentence frame.
    if !mem.seen_contexts.contains(context_sig) {
        recall_prob = (recall_prob - params.context_penalty).max(0.05);
        behavior.context_penalties_triggered += 1;
    }

    if !rng.chance(recall_prob) {
        behavior.forgetting_lapses += 1;
        if rng.chance(params.hint_when_uncertain_rate) {
            return (String::new(), true);
        }
        // Confusable swap among OTHER cues already observed by this blind learner.
        if let Some(swapped) = pick_confusable_observed_token(cue, &mem.learned_token, memory, rng)
        {
            behavior.confusable_swaps_injected += 1;
            return (swapped, false);
        }
        return ("symforget".to_string(), false);
    }

    // Even when recalled, occasionally swap with a previously seen similar token.
    if rng.chance(params.confusable_swap_rate) {
        if let Some(swapped) = pick_confusable_observed_token(cue, &mem.learned_token, memory, rng)
        {
            behavior.confusable_swaps_injected += 1;
            return (swapped, false);
        }
    }

    // Occasional deterministic keyboard typo.
    if rng.chance(params.typo_rate) {
        behavior.typos_injected += 1;
        return (inject_typo(&mem.learned_token, rng), false);
    }

    (mem.learned_token.clone(), false)
}

fn pick_confusable_observed_token(
    cue: &str,
    own_token: &str,
    memory: &BTreeMap<String, CueMemory>,
    rng: &mut DetRng,
) -> Option<String> {
    let candidates: Vec<&str> = memory
        .iter()
        .filter(|(k, v)| k.as_str() != cue && v.learned_token != own_token)
        .filter(|(_, v)| shared_prefix_len(&v.learned_token, own_token) >= 3)
        .map(|(_, v)| v.learned_token.as_str())
        .collect();
    if candidates.is_empty() {
        return None;
    }
    Some(candidates[rng.gen_range(candidates.len())].to_string())
}

fn shared_prefix_len(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

fn inject_typo(s: &str, rng: &mut DetRng) -> String {
    let mut chars: Vec<char> = s.chars().collect();
    if chars.len() < 2 {
        chars.push('x');
        return chars.into_iter().collect();
    }
    match rng.gen_range(3) {
        // Adjacent transposition.
        0 => {
            let i = rng.gen_range(chars.len() - 1);
            chars.swap(i, i + 1);
            if chars.iter().collect::<String>() == s {
                chars.push('x');
            }
        }
        // Omission.
        1 => {
            let i = rng.gen_range(chars.len());
            chars.remove(i);
        }
        // Extra char insertion.
        _ => {
            let i = rng.gen_range(chars.len());
            let ch = if chars[i] == 'x' { 'z' } else { 'x' };
            chars.insert(i, ch);
        }
    }
    chars.into_iter().collect()
}
