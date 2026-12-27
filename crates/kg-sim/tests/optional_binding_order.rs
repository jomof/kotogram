//! Integration tests for optional-slot LP binding rejection and multi-seed ordering
//! in `RealPreviewBackend`.
//!
//! Strictly uses inline `symbolic_fixture` synthetic packs (`rubric_points = 0`)
//! with non-lexical kana syllables — zero authored Japanese prose.

use kg_sim::privileged::{run_privileged_coverage, PrivilegedConfig};
use kg_sim::protocol::{PrivilegedOracle, SimMode};
use kg_sim::real_preview::{RealPreviewBackend, RealPreviewConfig};
use serde_json::{json, Value};

fn pack_with_binding_and_optional(bound_slot_optional: bool, include_unbound_opt: bool) -> Value {
    let mut slots = vec![
        json!({
            "id": "SYM_S0",
            "display_order": 0,
            "optional": false,
            "placeholder": "",
            "requires_bound_host": true,
            "realizations": [{
                "id": "SYM_R0",
                "accepted_surfaces": ["\u{3071}\u{3074}"],
                "canonical_display": "\u{3071}\u{3074}"
            }]
        }),
        json!({
            "id": "SYM_S1",
            "display_order": 1,
            "optional": false,
            "placeholder": "",
            "requires_bound_host": true,
            "realizations": [{
                "id": "SYM_R1",
                "accepted_surfaces": ["\u{3077}\u{307A}"],
                "canonical_display": "\u{3077}\u{307A}"
            }]
        }),
        json!({
            "id": "SYM_S2",
            "display_order": 2,
            "optional": bound_slot_optional,
            "placeholder": "",
            "requires_bound_host": true,
            "realizations": [{
                "id": "SYM_R2",
                "accepted_surfaces": ["\u{307D}\u{3071}"],
                "canonical_display": "\u{307D}\u{3071}"
            }]
        }),
        json!({
            "id": "SYM_S3",
            "display_order": 3,
            "optional": false,
            "placeholder": "",
            "requires_bound_host": true,
            "realizations": [{
                "id": "SYM_R3",
                "accepted_surfaces": ["\u{306C}\u{306D}"],
                "canonical_display": "\u{306C}\u{306D}"
            }]
        }),
    ];

    if include_unbound_opt {
        slots.push(json!({
            "id": "SYM_S4_OPT",
            "display_order": 4,
            "optional": true,
            "placeholder": "",
            "requires_bound_host": true,
            "realizations": [{
                "id": "SYM_R4",
                "accepted_surfaces": ["\u{3074}\u{3083}\u{3074}\u{3085}"],
                "canonical_display": "\u{3074}\u{3083}\u{3074}\u{3085}"
            }]
        }));
    }

    json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": {
            "preview": "SYM_PREVIEW",
            "teach": "SYM_TEACH",
            "example": "SYM_EXAMPLE",
            "practice": "SYM_PRACTICE",
            "so_far": "SYM_SO_FAR",
            "more_needed": "[SYM_MORE]",
            "placed": "SYM_PLACED",
            "not_placed": "SYM_NOT_PLACED",
            "duplicate": "SYM_DUP",
            "bind": "SYM_BIND",
            "register_mismatch": "SYM_REG_MISMATCH",
            "order": "SYM_ORDER",
            "complete": "SYM_COMPLETE",
            "hint": "SYM_HINT",
            "answer": "SYM_ANSWER",
            "challenge": "SYM_CHALLENGE",
            "actions": "SYM_ACTIONS",
            "continue": "SYM_CONTINUE",
            "stop": "SYM_STOP",
            "again": "SYM_AGAIN",
            "saved": "SYM_SAVED",
            "review": "SYM_REVIEW"
        },
        "items": [{
            "id": "SYM_ITEM_BIND",
            "target_lp": "lp:gram.sym_contrastive_bind",
            "explanation": "SYM_EXP",
            "example": "SYM_EX",
            "prompt": "SYM_PROMPT",
            "support": ["SYM_SUP"],
            "hint": "SYM_HINT",
            "answer": "\u{3071}\u{3074} \u{3077}\u{307A} \u{307D}\u{3071} \u{306C}\u{306D}\u{3002}",
            "lattice": {
                "lattice_id": "sym:lat_contrastive_bind",
                "is_symbolic_fixture": true,
                "register_policy": {"kind": "any"},
                "terminal_punctuation": "\u{3002}",
                "slots": slots,
                "ordering": [],
                "lp_bindings": [{
                    "lp_id": "lp:gram.sym_contrastive_bind",
                    "required_slots": ["SYM_S0", "SYM_S2"]
                }]
            }
        }]
    })
}

#[test]
fn preview_pack_loader_rejects_optional_slot_in_lp_binding() {
    let bytes = serde_json::to_vec(&pack_with_binding_and_optional(true, false)).unwrap();
    let err = match RealPreviewBackend::from_pack_bytes(&bytes, RealPreviewConfig::privileged(3)) {
        Ok(_) => panic!("optional slot in lp_bindings.required_slots must fail validation"),
        Err(err) => err,
    };
    let msg = format!("{err:#}");
    assert!(
        msg.contains("OptionalSlotInLpBinding"),
        "expected OptionalSlotInLpBinding in error message, got: {msg}"
    );
}

#[test]
fn privileged_coverage_completes_across_odd_and_even_seeds_with_unbound_optional_slot() {
    let bytes = serde_json::to_vec(&pack_with_binding_and_optional(false, true)).unwrap();
    for seed in 1u64..=10 {
        let mut backend =
            RealPreviewBackend::from_pack_bytes(&bytes, RealPreviewConfig::privileged(seed))
                .expect("valid pack with unbound optional slot must load");
        let cfg = PrivilegedConfig::new("sym_opt_binding", SimMode::FrozenOffline, seed);
        let tel = run_privileged_coverage(&mut backend, &cfg);
        assert!(
            tel.completed && tel.deadlock.is_none(),
            "seed {seed} failed: completed={} deadlock={:?}",
            tel.completed,
            tel.deadlock
        );
        let oracle = backend.oracle_snapshot();
        assert_eq!(oracle.durable_lps.len(), 1);
    }
}
