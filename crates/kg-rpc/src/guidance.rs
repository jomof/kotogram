//! Unified contextual guidance builder and ladder walker (`D36`).
//!
//! Server-only builder [`build_guidance`] produces the complete 4-step cue structure
//! (`lesson`, `gloss`, `kana`, `part`) from pack metadata without mutating `.wasm` or `pack.json`.
//! Both `strict_server` (`kg-rpc`) and `wasm_batch` (`web/kg-play.js`) run the identical
//! [`walk_guidance`] selection over `(open_slots, placed_fragments, shown)`.

use std::collections::{BTreeMap, BTreeSet};

use kg_grade::{HostStemPartial, Realization, RealizationLattice, SlotId, SlotSpec};
use serde::{Deserialize, Serialize};

use crate::pack::{AnswerGlossPart, RubySegment};

/// Kind of slot-level cue emitted by the D36 guidance ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CueKind {
    Gloss,
    Kana,
    Part,
}

/// Kind of cue returned by [`walk_guidance`] (includes the prompt-level lesson cue).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkCueKind {
    Lesson,
    Slot(CueKind),
}

/// Single step in a slot's guidance ladder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Cue {
    pub kind: CueKind,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ruby: Option<Vec<RubySegment>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unless_placed: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub only_if_placed: Option<String>,
}

/// Ordered cues for one required slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SlotCues {
    pub slot_id: String,
    pub cues: Vec<Cue>,
}

/// Prompt-level lesson cue metadata (`meta.hint` text stays outside [`Guidance`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LessonCue {
    pub slots: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unless_placed: Option<Vec<String>>,
}

/// Precomputed D36 guidance ladder attached to a pack prompt and prefetch card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Guidance {
    pub lesson: LessonCue,
    pub slots: Vec<SlotCues>,
}

/// Materialized cue returned by [`walk_guidance`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkCue {
    pub kind: WalkCueKind,
    pub slot_id: Option<String>,
    pub text: String,
    pub ruby: Option<Vec<RubySegment>>,
}

/// Current on-screen cues and next step for the active turn state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuidanceView {
    pub live: Vec<WalkCue>,
    pub next: Option<WalkCue>,
}

fn is_guidance_punct(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '、' | '。'
                | '！'
                | '？'
                | '!'
                | '?'
                | '「'
                | '」'
                | '『'
                | '』'
                | '…'
                | '・'
                | ','
                | '.'
                | '〜'
                | 'ー'
                | '–'
                | '—'
        )
}

fn bare(s: &str) -> String {
    s.chars().filter(|ch| !is_guidance_punct(*ch)).collect()
}

fn has_jp_char(s: &str) -> bool {
    s.chars()
        .any(|ch| matches!(ch, '\u{3041}'..='\u{30FF}' | '\u{3400}'..='\u{9FFF}'))
}

fn tidy_gloss(g: &str) -> &str {
    let trimmed = g.trim();
    trimmed.strip_suffix('.').unwrap_or(trimmed)
}

fn canon_of(slot: &SlotSpec) -> Option<&Realization> {
    slot.realizations
        .iter()
        .find(|r| !r.is_contrast_near_miss && !r.is_alternate_only)
}

fn in_order_slots(lattice: &RealizationLattice) -> Vec<&SlotSpec> {
    let mut slots: Vec<&SlotSpec> = lattice.slots.iter().collect();
    slots.sort_by(|a, b| {
        (a.display_order, a.id.0.as_str()).cmp(&(b.display_order, b.id.0.as_str()))
    });
    slots
}

/// Aligns `answer_glosses` parts left-to-right across all lattice slots by surface/reading spelling.
/// All-or-nothing per item (`None` if any slot fails to align).
fn align_glosses<'a>(
    answer_glosses: &'a [AnswerGlossPart],
    slots: &[&SlotSpec],
) -> Option<BTreeMap<String, Vec<&'a AnswerGlossPart>>> {
    let mut out = BTreeMap::new();
    let mut i = 0usize;
    for slot in slots {
        let real = canon_of(slot)?;
        let mut spellings: BTreeSet<String> =
            real.accepted_surfaces.iter().map(|s| bare(s)).collect();
        spellings.insert(bare(&real.canonical_display));

        while i < answer_glosses.len() && bare(&answer_glosses[i].surface).is_empty() {
            i += 1;
        }

        let mut texts = BTreeSet::new();
        texts.insert(String::new());
        let mut taken = Vec::new();
        let mut j = i;
        let mut hit = false;
        while j < answer_glosses.len() && j < i + 8 && !hit {
            let part = &answer_glosses[j];
            j += 1;
            let surf_bare = bare(&part.surface);
            if surf_bare.is_empty() {
                continue;
            }
            let read_bare = part.reading.as_deref().map(bare).filter(|r| !r.is_empty());
            let mut next_texts = BTreeSet::new();
            for prefix in &texts {
                next_texts.insert(format!("{prefix}{surf_bare}"));
                if let Some(ref rb) = read_bare {
                    next_texts.insert(format!("{prefix}{rb}"));
                }
            }
            texts = next_texts;
            taken.push(part);
            hit = texts.iter().any(|t| spellings.contains(t));
        }
        if !hit {
            return None;
        }
        out.insert(slot.id.0.clone(), taken);
        i = j;
    }
    Some(out)
}

fn target_slots(target_lp: &str, lattice: &RealizationLattice, slots: &[&SlotSpec]) -> Vec<String> {
    let mut bound = BTreeSet::new();
    for binding in &lattice.lp_bindings {
        if binding.lp_id.0 == target_lp {
            for sid in &binding.required_slots {
                bound.insert(sid.0.as_str());
            }
        }
    }
    slots
        .iter()
        .filter(|s| {
            bound.contains(s.id.0.as_str())
                || canon_of(s).is_some_and(|r| r.probed_lps.iter().any(|lp| lp.0 == target_lp))
        })
        .map(|s| s.id.0.clone())
        .collect()
}

fn builds_on(real: &Realization, host: &HostStemPartial) -> bool {
    real.accepted_surfaces.iter().any(|s| {
        host.host_surfaces
            .iter()
            .any(|x| s.starts_with(x.as_str()) && s.len() > x.len())
    })
}

fn is_host_part(host: &HostStemPartial, part: &AnswerGlossPart) -> bool {
    let part_bare = bare(&part.surface);
    host.host_surfaces.iter().any(|s| bare(s) == part_bare)
}

/// Returns how many leading `parts` concatenate (by surface or reading) to one of `host.host_surfaces`.
fn host_covered_part_count(host: &HostStemPartial, parts: &[&AnswerGlossPart]) -> usize {
    let targets: BTreeSet<String> = host
        .host_surfaces
        .iter()
        .map(|s| bare(s))
        .filter(|s| !s.is_empty())
        .collect();
    if targets.is_empty() {
        return 0;
    }
    let mut texts = BTreeSet::new();
    texts.insert(String::new());
    for (idx, part) in parts.iter().enumerate() {
        let surf_bare = bare(&part.surface);
        let read_bare = part.reading.as_deref().map(bare).filter(|r| !r.is_empty());
        let mut next_texts = BTreeSet::new();
        for prefix in &texts {
            next_texts.insert(format!("{prefix}{surf_bare}"));
            if let Some(ref rb) = read_bare {
                next_texts.insert(format!("{prefix}{rb}"));
            }
        }
        texts = next_texts;
        if !surf_bare.is_empty() && texts.iter().any(|t| targets.contains(t)) {
            return idx + 1;
        }
    }
    usize::from(parts.first().is_some_and(|p| is_host_part(host, p)))
}

fn part_ruby_with_prefix(
    slot_ruby: &BTreeMap<String, Vec<RubySegment>>,
    reading_key: &str,
    expected_surface: &str,
) -> Option<Vec<RubySegment>> {
    let segs = slot_ruby.get(reading_key)?;
    if segs.is_empty() || !segs.iter().any(|s| s.reading.is_some()) {
        return None;
    }
    let joined: String = segs.iter().map(|s| s.text.as_str()).collect();
    if joined != expected_surface {
        return None;
    }
    let mut out = Vec::with_capacity(segs.len() + 1);
    out.push(RubySegment {
        text: "Type this next: ".to_owned(),
        reading: None,
    });
    out.extend(segs.iter().cloned());
    Some(out)
}

fn describe_parts(
    parts: &[&AnswerGlossPart],
    is_target: bool,
    hint: &str,
    real: &Realization,
) -> Option<String> {
    let mut known = 0usize;
    let mut words = Vec::new();
    for p in parts {
        let Some(ref raw_gloss) = p.gloss else {
            words.push("a word");
            continue;
        };
        let g = tidy_gloss(raw_gloss);
        let said = is_target && hint.contains(g);
        let leaks = g.contains(p.surface.as_str())
            || real
                .accepted_surfaces
                .iter()
                .any(|s| has_jp_char(s) && g.contains(s.as_str()));
        if said || leaks {
            continue;
        }
        known += 1;
        if !g.is_empty() {
            words.push(g);
        }
    }
    if known == 0 {
        return None;
    }
    let joined: String = words.into_iter().take(3).collect::<Vec<_>>().join(" + ");
    Some(format!("Next part: {joined}."))
}

/// Builds the D36 contextual guidance ladder for one prompt.
/// Returns `None` for older/symbolic packs that carry no `answer_glosses`.
pub fn build_guidance(
    target_lp: &str,
    hint: &str,
    answer_glosses: &[AnswerGlossPart],
    slot_ruby: &BTreeMap<String, Vec<RubySegment>>,
    lattice: &RealizationLattice,
    hosts: &[HostStemPartial],
) -> Option<Guidance> {
    if answer_glosses.is_empty() || lattice.is_symbolic_fixture {
        return None;
    }
    let slots = in_order_slots(lattice);
    let required: Vec<&SlotSpec> = slots.iter().copied().filter(|s| !s.optional).collect();
    let aligned = align_glosses(answer_glosses, &slots);
    let targets = target_slots(target_lp, lattice, &slots);

    let hosts_of = |slot: &SlotSpec| -> Vec<&HostStemPartial> {
        hosts.iter().filter(|h| h.slot_id == slot.id).collect()
    };
    let canon_host = |slot: &SlotSpec| -> Option<&HostStemPartial> {
        let real = canon_of(slot)?;
        hosts_of(slot).into_iter().find(|h| builds_on(real, h))
    };

    // The lesson hint is about the host word when that is the only part of the slot it glosses.
    let mut lesson_unless_placed: Option<Vec<String>> = None;
    if targets.len() == 1
        && let Some(only_target) = slots.iter().copied().find(|s| s.id.0 == targets[0])
        && let Some(ref aligned_map) = aligned
        && let Some(host) = canon_host(only_target)
        && let Some(parts) = aligned_map.get(&targets[0])
    {
        let covered_count = host_covered_part_count(host, parts);
        let covered_indices: Vec<(usize, &&AnswerGlossPart)> = parts
            .iter()
            .enumerate()
            .filter(|(_, p)| p.gloss.as_deref().is_some_and(|g| hint.contains(g)))
            .collect();
        let all_in_host = if covered_count > 0 {
            covered_indices.iter().all(|&(idx, _)| idx < covered_count)
        } else {
            covered_indices.iter().all(|(_, p)| is_host_part(host, p))
        };
        if !covered_indices.is_empty() && all_in_host {
            lesson_unless_placed = Some(
                hosts_of(only_target)
                    .into_iter()
                    .map(|h| h.host_display.clone())
                    .collect(),
            );
        }
    }

    let mut slot_cues = Vec::with_capacity(required.len());
    for slot in &required {
        let Some(real) = canon_of(slot) else {
            slot_cues.push(SlotCues {
                slot_id: slot.id.0.clone(),
                cues: Vec::new(),
            });
            continue;
        };
        let host = canon_host(slot);
        let slot_hosts = hosts_of(slot);
        let others: Vec<&HostStemPartial> = slot_hosts
            .iter()
            .copied()
            .filter(|h| !builds_on(real, h))
            .collect();
        let when_empty: Option<Vec<String>> = (!slot_hosts.is_empty())
            .then(|| slot_hosts.iter().map(|h| h.host_display.clone()).collect());
        let is_target = targets.iter().any(|t| t == &slot.id.0);

        let mut cues = Vec::new();
        let parts = aligned.as_ref().and_then(|m| m.get(&slot.id.0));
        if let Some(parts) = parts {
            if let Some(all_text) = describe_parts(parts, is_target, hint, real) {
                cues.push(Cue {
                    kind: CueKind::Gloss,
                    text: all_text,
                    ruby: None,
                    unless_placed: when_empty.clone(),
                    only_if_placed: None,
                });
            }
            if let Some(h) = host {
                let covered_count = host_covered_part_count(h, parts);
                let rest_parts: Vec<&AnswerGlossPart> = if covered_count > 0 {
                    parts[covered_count..].to_vec()
                } else {
                    parts
                        .iter()
                        .copied()
                        .filter(|p| !is_host_part(h, p))
                        .collect()
                };
                if let Some(rest_text) = describe_parts(&rest_parts, is_target, hint, real) {
                    cues.push(Cue {
                        kind: CueKind::Gloss,
                        text: rest_text,
                        ruby: None,
                        unless_placed: None,
                        only_if_placed: Some(h.host_display.clone()),
                    });
                }
            }
        }

        let reading = &real.canonical_display;
        if let Some(first_ch) = reading.chars().next()
            && reading.chars().count() >= 3
        {
            cues.push(Cue {
                kind: CueKind::Kana,
                text: format!("Next part starts with {first_ch}___."),
                ruby: None,
                unless_placed: when_empty,
                only_if_placed: None,
            });
        }

        if required.len() > 1 {
            let kanji = match parts {
                Some(p) => p.iter().map(|x| x.surface.as_str()).collect::<String>(),
                None => reading.clone(),
            };
            let others_unless: Option<Vec<String>> = (!others.is_empty())
                .then(|| others.iter().map(|h| h.host_display.clone()).collect());
            cues.push(Cue {
                kind: CueKind::Part,
                text: format!("Type this next: {kanji}"),
                ruby: part_ruby_with_prefix(slot_ruby, reading, &kanji),
                unless_placed: others_unless,
                only_if_placed: None,
            });
            for h in others {
                let Some(fit) = slot
                    .realizations
                    .iter()
                    .find(|x| !x.is_contrast_near_miss && !x.is_alternate_only && builds_on(x, h))
                else {
                    continue;
                };
                let text = &fit.canonical_display;
                cues.push(Cue {
                    kind: CueKind::Part,
                    text: format!("Type this next: {text}"),
                    ruby: part_ruby_with_prefix(slot_ruby, text, text),
                    unless_placed: None,
                    only_if_placed: Some(h.host_display.clone()),
                });
            }
        }

        slot_cues.push(SlotCues {
            slot_id: slot.id.0.clone(),
            cues,
        });
    }

    Some(Guidance {
        lesson: LessonCue {
            slots: targets,
            unless_placed: lesson_unless_placed,
        },
        slots: slot_cues,
    })
}

fn fits_placed(
    unless_placed: Option<&[String]>,
    only_if_placed: Option<&str>,
    placed: &[String],
) -> bool {
    let blocked =
        unless_placed.is_some_and(|list| list.iter().any(|h| placed.iter().any(|p| p == h)));
    let missing_req = only_if_placed.is_some_and(|h| !placed.iter().any(|p| p == h));
    !blocked && !missing_req
}

/// Evaluates which guidance cues stay on screen (`live`) and which step comes `next`.
#[allow(clippy::too_many_arguments)]
pub fn walk_guidance(
    guidance: &Guidance,
    meta_hint: &str,
    meta_hint_ruby: Option<&Vec<RubySegment>>,
    open_slots: &BTreeSet<String>,
    placed_fragments: &[String],
    lesson_shown: bool,
    shown_cues: &BTreeSet<(SlotId, CueKind)>,
) -> GuidanceView {
    let mut live = Vec::new();
    let mut next: Option<WalkCue> = None;

    let lesson_open = guidance
        .lesson
        .slots
        .iter()
        .any(|id| open_slots.contains(id.as_str()));
    let lesson_fits = fits_placed(
        guidance.lesson.unless_placed.as_deref(),
        None,
        placed_fragments,
    );
    if lesson_open && lesson_fits {
        let cue = WalkCue {
            kind: WalkCueKind::Lesson,
            slot_id: None,
            text: meta_hint.to_owned(),
            ruby: meta_hint_ruby.filter(|r| !r.is_empty()).cloned(),
        };
        if lesson_shown {
            live.push(cue);
        } else {
            next = Some(cue);
        }
    }

    if let Some(focus) = guidance
        .slots
        .iter()
        .find(|s| open_slots.contains(s.slot_id.as_str()))
    {
        let focus_sid = SlotId(focus.slot_id.clone());
        let part_shown = shown_cues.contains(&(focus_sid.clone(), CueKind::Part));
        for cue in &focus.cues {
            let key = (focus_sid.clone(), cue.kind);
            let fits = fits_placed(
                cue.unless_placed.as_deref(),
                cue.only_if_placed.as_deref(),
                placed_fragments,
            );
            if shown_cues.contains(&key) {
                if fits && (!part_shown || cue.kind == CueKind::Part) {
                    live.push(WalkCue {
                        kind: WalkCueKind::Slot(cue.kind),
                        slot_id: Some(focus.slot_id.clone()),
                        text: cue.text.clone(),
                        ruby: cue.ruby.clone(),
                    });
                }
            } else if next.is_none() && !part_shown && fits {
                next = Some(WalkCue {
                    kind: WalkCueKind::Slot(cue.kind),
                    slot_id: Some(focus.slot_id.clone()),
                    text: cue.text.clone(),
                    ruby: cue.ruby.clone(),
                });
            }
        }
    }

    GuidanceView { live, next }
}

/// Returns `true` iff `slot_id` is the sole remaining open target slot in `guidance`.
pub fn is_last_open_target_slot(
    guidance: &Guidance,
    open_slots: &BTreeSet<String>,
    slot_id: &str,
) -> bool {
    let mut open_targets = guidance
        .lesson
        .slots
        .iter()
        .filter(|id| open_slots.contains(id.as_str()));
    open_targets.next().is_some_and(|first| first == slot_id) && open_targets.next().is_none()
}
