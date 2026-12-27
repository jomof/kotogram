//! Strictly `symbolic_fixture` graph fixtures for self-play testing.
//!
//! Governance notice:
//! - Every fixture here carries `fixture_marker = "symbolic_fixture"` and earns **0** rubric points.
//! - Zero human-facing Japanese curriculum prose, zero raw legacy YAML data.
//! - Symbolic ASCII cues/tokens only (`sym_*`), designed to test graph traversal,
//!   AND/OR prerequisites, register locking, partial-credit slots, confusables,
//!   tail non-starvation, corpus growth, holdout isolation, and forced deadlocks.

use crate::protocol::{Band, LpId, LpKind};

/// Single symbolic Learning Point definition.
#[derive(Debug, Clone, PartialEq)]
pub struct SymbolLp {
    pub id: LpId,
    pub kind: LpKind,
    pub band: Band,
    /// Disjunctive normal form: satisfied if ANY inner bundle has ALL prereqs introduced.
    pub prereqs: Vec<Vec<LpId>>,
    /// Symbolic prompt cue token (never reveals the answer token directly).
    pub cue_symbol: String,
    /// Canonical symbolic romaji input expected for this slot.
    pub canonical_input: String,
    /// Alternate valid input allowed when register is NOT strictly required.
    pub alternate_input: Option<String>,
    /// Required register tag if this LP enforces strict register locking.
    pub register_required: Option<String>,
    /// Confusable sibling LPs (known only to oracle, never exposed to blind learner).
    pub confusable_with: Vec<LpId>,
    pub utility: f64,
}

/// Symbolic prompt/sentence fixture binding one anchor LP plus optional support slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolSentence {
    pub id: String,
    pub anchor_lp: LpId,
    pub slot_lps: Vec<LpId>,
    pub context_signature: String,
    pub required_register: Option<String>,
    pub is_intro: bool,
    /// Strictly segregated evaluation holdout prompt (never served on intro/review turns).
    pub is_holdout_transfer: bool,
    /// Initially approved in the snapshot (false = staging queue awaiting CorpusGrowth promotion).
    pub initially_approved: bool,
}

/// Complete symbolic fixture passed into `MockBackend`.
#[derive(Debug, Clone, PartialEq)]
pub struct SymbolFixture {
    pub name: String,
    pub fixture_marker: &'static str,
    pub rubric_points: u32,
    pub lps: Vec<SymbolLp>,
    pub sentences: Vec<SymbolSentence>,
}

#[allow(clippy::too_many_arguments)]
fn lp(
    id: &str,
    kind: LpKind,
    band: Band,
    prereqs: Vec<Vec<&str>>,
    cue: &str,
    input: &str,
    alt: Option<&str>,
    reg: Option<&str>,
    conf: Vec<&str>,
    utility: f64,
) -> SymbolLp {
    SymbolLp {
        id: LpId(id.to_string()),
        kind,
        band,
        prereqs: prereqs
            .into_iter()
            .map(|b| b.into_iter().map(|s| LpId(s.to_string())).collect())
            .collect(),
        cue_symbol: cue.to_string(),
        canonical_input: input.to_string(),
        alternate_input: alt.map(str::to_string),
        register_required: reg.map(str::to_string),
        confusable_with: conf.into_iter().map(|s| LpId(s.to_string())).collect(),
        utility,
    }
}

fn build_sentences_for_lps(
    lps: &[SymbolLp],
    with_delayed_holdouts: bool,
    hold_tail_in_staging: bool,
) -> Vec<SymbolSentence> {
    let mut sentences = Vec::new();
    for (idx, item) in lps.iter().enumerate() {
        let support = item
            .prereqs
            .first()
            .and_then(|b| b.first())
            .cloned()
            .filter(|p| p != &item.id);
        let mut slot_lps = Vec::new();
        if let Some(ref sup) = support {
            slot_lps.push(sup.clone());
        }
        slot_lps.push(item.id.clone());

        let initially_approved = !(hold_tail_in_staging && item.kind == LpKind::Tail);

        // Intro sentence (1 slot: anchor LP only so intro isolates 1 new LP).
        sentences.push(SymbolSentence {
            id: format!("sent_{}_intro", item.id.0),
            anchor_lp: item.id.clone(),
            slot_lps: vec![item.id.clone()],
            context_signature: format!("ctx_intro_{}", idx),
            required_register: item.register_required.clone(),
            is_intro: true,
            is_holdout_transfer: false,
            initially_approved,
        });

        // Review sentence (combines support + anchor for out-of-order partial-credit fills).
        sentences.push(SymbolSentence {
            id: format!("sent_{}_rev", item.id.0),
            anchor_lp: item.id.clone(),
            slot_lps: slot_lps.clone(),
            context_signature: format!("ctx_rev_{}", idx),
            required_register: item.register_required.clone(),
            is_intro: false,
            is_holdout_transfer: false,
            initially_approved,
        });

        // Segregated holdout delayed transfer sentence (never used as intro/normal review).
        if with_delayed_holdouts {
            sentences.push(SymbolSentence {
                id: format!("sent_{}_holdout", item.id.0),
                anchor_lp: item.id.clone(),
                slot_lps,
                context_signature: format!("ctx_holdout_novel_{}", idx),
                required_register: item.register_required.clone(),
                is_intro: false,
                is_holdout_transfer: true,
                initially_approved: true,
            });
        }
    }
    sentences
}

/// Cross-level symbolic smoke fixture (N5..N1 + cross, grammar/vocab/tail, AND/OR prereqs,
/// register lock, confusable siblings, and segregated holdout prompts).
pub fn cross_level_smoke_fixture() -> SymbolFixture {
    let lps = vec![
        lp(
            "sym_v_root_a",
            LpKind::Vocab,
            Band::N5,
            vec![],
            "cue_va",
            "symalpha",
            None,
            None,
            vec!["sym_v_root_b"],
            1.0,
        ),
        lp(
            "sym_v_root_b",
            LpKind::Vocab,
            Band::N5,
            vec![],
            "cue_vb",
            "symalpta",
            None,
            None,
            vec!["sym_v_root_a"],
            0.9,
        ),
        lp(
            "sym_g_copula",
            LpKind::Grammar,
            Band::N5,
            vec![vec!["sym_v_root_a"]],
            "cue_gc",
            "symdesu",
            Some("symda"),
            Some("polite"),
            vec![],
            1.0,
        ),
        lp(
            "sym_g_conj_pair",
            LpKind::Grammar,
            Band::N4,
            vec![vec!["sym_v_root_a"], vec!["sym_v_root_b"]],
            "cue_gp",
            "symmasu",
            Some("symru"),
            Some("polite"),
            vec!["sym_g_role_x"],
            0.95,
        ),
        lp(
            "sym_g_role_x",
            LpKind::Grammar,
            Band::N3,
            vec![vec!["sym_g_copula", "sym_g_conj_pair"]],
            "cue_gx",
            "symniag",
            None,
            None,
            vec!["sym_g_role_y"],
            0.85,
        ),
        lp(
            "sym_g_role_y",
            LpKind::Grammar,
            Band::N2,
            vec![vec!["sym_g_role_x"]],
            "cue_gy",
            "symnisr",
            None,
            None,
            vec!["sym_g_role_x"],
            0.75,
        ),
        lp(
            "sym_t_n1_rare",
            LpKind::Tail,
            Band::N1,
            vec![vec!["sym_g_role_y"]],
            "cue_tn1",
            "symkagon",
            None,
            Some("formal"),
            vec![],
            0.25,
        ),
        lp(
            "sym_t_cross_idiom",
            LpKind::Tail,
            Band::Cross,
            vec![vec!["sym_g_conj_pair"]],
            "cue_tc",
            "symzuru",
            None,
            None,
            vec![],
            0.20,
        ),
    ];
    let sentences = build_sentences_for_lps(&lps, true, false);
    SymbolFixture {
        name: "cross_level_smoke".to_string(),
        fixture_marker: "symbolic_fixture",
        rubric_points: 0,
        lps,
        sentences,
    }
}

/// Medium symbolic fixture with 15 LPs (grammar, vocab, and rare tail items held in staging
/// when running `CorpusGrowth` mode to test async ticket promotion & non-blocking fallback).
pub fn chain_and_tail_fixture(hold_tail_in_staging: bool) -> SymbolFixture {
    let lps = vec![
        // Vocab roots & mid items
        lp(
            "v_01",
            LpKind::Vocab,
            Band::N5,
            vec![],
            "cue_v01",
            "tokana",
            None,
            None,
            vec!["v_02"],
            1.00,
        ),
        lp(
            "v_02",
            LpKind::Vocab,
            Band::N5,
            vec![],
            "cue_v02",
            "tokanb",
            None,
            None,
            vec!["v_01"],
            0.95,
        ),
        lp(
            "v_03",
            LpKind::Vocab,
            Band::N4,
            vec![vec!["v_01"]],
            "cue_v03",
            "tokmid",
            None,
            None,
            vec![],
            0.85,
        ),
        lp(
            "v_04",
            LpKind::Vocab,
            Band::N3,
            vec![vec!["v_02"]],
            "cue_v04",
            "toknex",
            None,
            None,
            vec!["v_05"],
            0.75,
        ),
        lp(
            "v_05",
            LpKind::Vocab,
            Band::N2,
            vec![vec!["v_03", "v_04"]],
            "cue_v05",
            "toknax",
            None,
            None,
            vec!["v_04"],
            0.65,
        ),
        // Grammar chain with AND/OR bundles & register checks
        lp(
            "g_01",
            LpKind::Grammar,
            Band::N5,
            vec![vec!["v_01"]],
            "cue_g01",
            "patpol",
            Some("patpln"),
            Some("polite"),
            vec!["g_02"],
            1.00,
        ),
        lp(
            "g_02",
            LpKind::Grammar,
            Band::N4,
            vec![vec!["g_01"]],
            "cue_g02",
            "patpst",
            Some("patpa"),
            Some("polite"),
            vec!["g_01"],
            0.92,
        ),
        lp(
            "g_03",
            LpKind::Grammar,
            Band::N3,
            vec![vec!["g_02"], vec!["v_03"]],
            "cue_g03",
            "patpas",
            None,
            None,
            vec!["g_04"],
            0.82,
        ),
        lp(
            "g_04",
            LpKind::Grammar,
            Band::N2,
            vec![vec!["g_03"]],
            "cue_g04",
            "patpot",
            None,
            None,
            vec!["g_03"],
            0.72,
        ),
        lp(
            "g_05",
            LpKind::Grammar,
            Band::N1,
            vec![vec!["g_04", "v_05"]],
            "cue_g05",
            "patclx",
            None,
            Some("formal"),
            vec![],
            0.60,
        ),
        // Rare tail items (low utility — stress-tests tail fairness reservation)
        lp(
            "t_01",
            LpKind::Tail,
            Band::N3,
            vec![vec!["g_01"]],
            "cue_t01",
            "rareaa",
            None,
            None,
            vec!["t_02"],
            0.12,
        ),
        lp(
            "t_02",
            LpKind::Tail,
            Band::N2,
            vec![vec!["g_03"]],
            "cue_t02",
            "rareab",
            None,
            None,
            vec!["t_01"],
            0.10,
        ),
        lp(
            "t_03",
            LpKind::Tail,
            Band::N1,
            vec![vec!["g_04"]],
            "cue_t03",
            "rarenc",
            None,
            Some("formal"),
            vec![],
            0.08,
        ),
        lp(
            "t_04",
            LpKind::Tail,
            Band::N1,
            vec![vec!["g_05"]],
            "cue_t04",
            "rarend",
            None,
            Some("formal"),
            vec![],
            0.06,
        ),
        lp(
            "t_05",
            LpKind::Tail,
            Band::Cross,
            vec![vec!["v_05"]],
            "cue_t05",
            "rarezz",
            None,
            None,
            vec![],
            0.05,
        ),
    ];
    let sentences = build_sentences_for_lps(&lps, true, hold_tail_in_staging);
    SymbolFixture {
        name: if hold_tail_in_staging {
            "chain_and_tail_staged".to_string()
        } else {
            "chain_and_tail_offline".to_string()
        },
        fixture_marker: "symbolic_fixture",
        rubric_points: 0,
        lps,
        sentences,
    }
}

/// Forced-deadlock fixture containing an unsatisfiable AND/OR cycle between `cyc_a` and `cyc_b`.
/// `root_ok` IS reachable so the minimal deadlock reproducer must distinguish reachable vs blocked.
pub fn forced_cycle_deadlock_fixture() -> SymbolFixture {
    let lps = vec![
        lp(
            "root_ok",
            LpKind::Vocab,
            Band::N5,
            vec![],
            "cue_rok",
            "symroot",
            None,
            None,
            vec![],
            1.0,
        ),
        lp(
            "cyc_a",
            LpKind::Grammar,
            Band::N3,
            vec![vec!["root_ok", "cyc_b"]],
            "cue_ca",
            "symcyca",
            None,
            None,
            vec![],
            0.8,
        ),
        lp(
            "cyc_b",
            LpKind::Grammar,
            Band::N3,
            vec![vec!["cyc_a"]],
            "cue_cb",
            "symcycb",
            None,
            None,
            vec![],
            0.8,
        ),
    ];
    let sentences = build_sentences_for_lps(&lps, false, false);
    SymbolFixture {
        name: "forced_cycle_deadlock".to_string(),
        fixture_marker: "symbolic_fixture",
        rubric_points: 0,
        lps,
        sentences,
    }
}

/// Forced-deadlock fixture with an orphan LP referencing a nonexistent prerequisite.
pub fn forced_missing_prereq_fixture() -> SymbolFixture {
    let lps = vec![
        lp(
            "root_ok",
            LpKind::Vocab,
            Band::N5,
            vec![],
            "cue_rok",
            "symroot",
            None,
            None,
            vec![],
            1.0,
        ),
        lp(
            "orphan_n1",
            LpKind::Tail,
            Band::N1,
            vec![vec!["does_not_exist"]],
            "cue_on1",
            "symorph",
            None,
            None,
            vec![],
            0.2,
        ),
    ];
    let sentences = build_sentences_for_lps(&lps, false, false);
    SymbolFixture {
        name: "forced_missing_prereq".to_string(),
        fixture_marker: "symbolic_fixture",
        rubric_points: 0,
        lps,
        sentences,
    }
}

/// Misconfigured empty corpus fixture: zero approved content and no generator.
pub fn forced_empty_corpus_misconfig_fixture() -> SymbolFixture {
    SymbolFixture {
        name: "forced_empty_corpus_misconfig".to_string(),
        fixture_marker: "symbolic_fixture",
        rubric_points: 0,
        lps: vec![lp(
            "root_empty",
            LpKind::Vocab,
            Band::N5,
            vec![],
            "cue_re",
            "symemp",
            None,
            None,
            vec![],
            1.0,
        )],
        sentences: vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixtures_are_marked_symbolic_and_zero_rubric_points() {
        for f in [
            cross_level_smoke_fixture(),
            chain_and_tail_fixture(false),
            chain_and_tail_fixture(true),
            forced_cycle_deadlock_fixture(),
            forced_missing_prereq_fixture(),
            forced_empty_corpus_misconfig_fixture(),
        ] {
            assert_eq!(f.fixture_marker, "symbolic_fixture");
            assert_eq!(f.rubric_points, 0);
        }
    }
}
