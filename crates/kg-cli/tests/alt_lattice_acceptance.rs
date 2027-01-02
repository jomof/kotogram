#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use kg_cli::pack_compiler::{compile_staged_dir, BuildPackOptions};
use kg_grade::{
    diff_attempt_against_lattice_with_alts, CreditTier, EvidenceKind, GradeSession, LpId,
    SessionStatus, TurnOutcome,
};
use kg_rpc::{
    AuthContext, CoreSessionEngine, FixedClock, JsonRpcRequest, RpcDispatcher, JSONRPC_VERSION,
    METHOD_ATTEMPT_SUBMIT, METHOD_SESSION_NEXT,
};
use kg_store::RedbEventStore;
use serde_json::{json, Value};
use tempfile::TempDir;
use uuid::Uuid;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

struct StagedAltCase {
    japanese: String,
    reading: String,
    verdict: String,
    same_politeness: bool,
}

fn collect_staged_alts() -> BTreeMap<String, Vec<StagedAltCase>> {
    let staged_dir = repo_root().join("data/staged");
    let mut out: BTreeMap<String, Vec<StagedAltCase>> = BTreeMap::new();
    for entry in fs::read_dir(&staged_dir).expect("read data/staged") {
        let entry = entry.expect("dir entry");
        let content_path = entry.path().join("content.json");
        if !content_path.is_file() {
            continue;
        }
        let doc: Value = serde_json::from_slice(&fs::read(&content_path).expect("read content"))
            .expect("parse content.json");
        let Some(lps) = doc["learning_points"].as_array() else {
            continue;
        };
        for lp in lps {
            let Some(sents) = lp["sentences"].as_array() else {
                continue;
            };
            for sent in sents {
                let Some(sid) = sent["id"].as_str() else {
                    continue;
                };
                let canon_pol = sent["register"]["politeness"].as_str().unwrap_or("");
                let canon_form = sent["register"]["formality"].as_str().unwrap_or("");
                let canon_hon = sent["register"]["honorific"].as_str().unwrap_or("none");
                let mut cases = Vec::new();
                if let Some(alts) = sent["valid_alternatives"].as_array() {
                    for alt in alts {
                        let alt_pol = alt["register"]["politeness"].as_str().unwrap_or("");
                        let alt_form = alt["register"]["formality"].as_str().unwrap_or("");
                        let alt_hon = alt["register"]["honorific"].as_str().unwrap_or("none");
                        let reading = match alt["reading"].as_str().filter(|s| !s.is_empty()) {
                            Some(r) => r.to_owned(),
                            None => alt["slots"]
                                .as_array()
                                .map(|slots| {
                                    slots
                                        .iter()
                                        .filter_map(|s| s["reading"].as_str())
                                        .collect::<String>()
                                })
                                .unwrap_or_default(),
                        };
                        cases.push(StagedAltCase {
                            japanese: alt["japanese"].as_str().unwrap_or("").to_owned(),
                            reading,
                            verdict: alt["verdict"].as_str().unwrap_or("").to_owned(),
                            same_politeness: (canon_pol, canon_form, canon_hon)
                                == (alt_pol, alt_form, alt_hon),
                        });
                    }
                }
                out.insert(sid.to_owned(), cases);
            }
        }
    }
    out
}

fn check_full_credit_accepted(session: &mut GradeSession, input: &str, target_lp: &str) -> bool {
    let turn = session.submit(input);
    turn.status == SessionStatus::Completed
        && matches!(
            turn.outcome,
            TurnOutcome::Filled {
                completed_sentence: true,
                is_alternate_meaning: false,
                ..
            }
        )
        && turn
            .cumulative_evidence
            .get(&LpId::from(target_lp))
            .is_some_and(|ev| *ev == EvidenceKind::UnaidedCorrect)
}

#[test]
fn full_39_pack_grade_session_before_vs_after_and_zero_cross_product() {
    let staged_dir = repo_root().join("data/staged");
    let artifact = compile_staged_dir(
        &staged_dir,
        &BuildPackOptions {
            allow_unratified: true,
            edition_id: None,
            prose_ruby_path: None,
        },
    )
    .expect("compile_staged_dir");

    assert_eq!(artifact.summary.pack_count, 90);
    assert_eq!(artifact.summary.item_count, 11201);
    assert_eq!(artifact.summary.verified_canonical_count, 11201);
    assert_eq!(artifact.summary.false_nm_completions, 0);
    assert_eq!(artifact.summary.alt_compiled_count, 23346);
    assert_eq!(artifact.summary.alt_dropped_count, 139);

    let staged_alts = collect_staged_alts();
    let mut fc_total = 0usize;
    let mut fc_before_accepted = 0usize;
    let mut fc_after_accepted = 0usize;
    let mut fc_reading_after_accepted = 0usize;

    let mut mok_total = 0usize;
    let mut mok_before_completed = 0usize;
    let mut mok_after_completed = 0usize;
    let mut mok_branch_conflicts = 0usize;
    let mut tco_reg_rejected_after = 0usize;

    for item in &artifact.pack.items {
        let cases = staged_alts
            .get(&item.id)
            .unwrap_or_else(|| panic!("missing staged sentence {}", item.id));
        for alt in cases {
            match alt.verdict.as_str() {
                "full_credit" => {
                    fc_total += 1;
                    let mut before = GradeSession::with_host_partials(
                        item.lattice.clone(),
                        item.slot_host_partials.clone(),
                    )
                    .expect("before session");
                    if check_full_credit_accepted(&mut before, &alt.japanese, &item.target_lp) {
                        fc_before_accepted += 1;
                    }

                    let mut after_jp = GradeSession::with_side_tables(
                        item.lattice.clone(),
                        item.slot_host_partials.clone(),
                        item.sentence_alternatives.clone(),
                    )
                    .expect("after jp session");
                    assert!(
                        check_full_credit_accepted(&mut after_jp, &alt.japanese, &item.target_lp),
                        "full_credit alt japanese rejected on {}: {:?}",
                        item.id,
                        alt.japanese
                    );
                    fc_after_accepted += 1;

                    let mut after_rd = GradeSession::with_side_tables(
                        item.lattice.clone(),
                        item.slot_host_partials.clone(),
                        item.sentence_alternatives.clone(),
                    )
                    .expect("after rd session");
                    assert!(
                        check_full_credit_accepted(&mut after_rd, &alt.reading, &item.target_lp),
                        "full_credit alt reading rejected on {}: {:?}",
                        item.id,
                        alt.reading
                    );
                    fc_reading_after_accepted += 1;
                }
                "meaning_ok_no_target_credit" => {
                    mok_total += 1;
                    let mut before = GradeSession::with_host_partials(
                        item.lattice.clone(),
                        item.slot_host_partials.clone(),
                    )
                    .expect("before session");
                    if before.submit(&alt.japanese).status == SessionStatus::Completed {
                        mok_before_completed += 1;
                    }
                    for surface in [&alt.japanese, &alt.reading] {
                        if surface.is_empty() {
                            continue;
                        }
                        let mut after = GradeSession::with_side_tables(
                            item.lattice.clone(),
                            item.slot_host_partials.clone(),
                            item.sentence_alternatives.clone(),
                        )
                        .expect("after session");
                        let turn = after.submit(surface);
                        if matches!(turn.outcome, TurnOutcome::RejectedBranchConflict { .. }) {
                            mok_branch_conflicts += 1;
                        }
                        assert_ne!(
                            turn.cumulative_evidence
                                .get(&LpId::from(item.target_lp.as_str())),
                            Some(&EvidenceKind::UnaidedCorrect),
                            "meaning_ok_no_target_credit alt must not grant target credit on {} ({surface:?})",
                            item.id
                        );
                        if std::ptr::eq(surface, &alt.japanese)
                            && turn.status == SessionStatus::Completed
                        {
                            mok_after_completed += 1;
                        }
                    }
                }
                "target_credit_only" | "target_credit_register_missed" => {
                    let mut after = GradeSession::with_side_tables(
                        item.lattice.clone(),
                        item.slot_host_partials.clone(),
                        item.sentence_alternatives.clone(),
                    )
                    .expect("after session");
                    let turn = after.submit(&alt.japanese);
                    assert!(
                        !matches!(turn.outcome, TurnOutcome::RejectedBranchConflict { .. }),
                        "target_credit alt hit RejectedBranchConflict on {} ({:?}): {:?}",
                        item.id,
                        alt.japanese,
                        turn.outcome
                    );
                    if !alt.same_politeness
                        && matches!(turn.outcome, TurnOutcome::RejectedRegisterMismatch { .. })
                    {
                        tco_reg_rejected_after += 1;
                    }
                }
                other => panic!("unexpected verdict {other:?} on {}", item.id),
            }
        }
    }

    println!(
        "AUDIT full_credit: total={fc_total} before_accepted={fc_before_accepted} after_jp_accepted={fc_after_accepted} after_rd_accepted={fc_reading_after_accepted}; meaning_ok: total={mok_total} before={mok_before_completed} after={mok_after_completed} branch_conflicts={mok_branch_conflicts}; tco_reg_rejected={tco_reg_rejected_after}"
    );
    assert_eq!(fc_total, 16213);
    assert!(
        fc_before_accepted < 7000,
        "expected ~6000 BEFORE accepted, got {fc_before_accepted}"
    );
    assert_eq!(fc_after_accepted, 16213);
    assert_eq!(fc_reading_after_accepted, 16213);
    assert_eq!(mok_total, 6882);
    assert_eq!(
        mok_branch_conflicts, 0,
        "zero meaning_ok_no_target_credit alts may hit REJECT_BRANCH_CONFLICT"
    );
    assert!(mok_after_completed > mok_before_completed);
    assert!(tco_reg_rejected_after > 200);

    let items_by_id: BTreeMap<&str, _> = artifact
        .pack
        .items
        .iter()
        .map(|it| (it.id.as_str(), it))
        .collect();

    // Concrete #931 examples: all 4 previously failed, now complete 1-shot full credit.
    for (sid, surface) in [
        ("st:lex.tsumetai.cold-touch/probe", "冷たいです。"),
        ("st:gram.wa.topic/intro", "友達はもう帰りました。"),
        ("st:gram.to.with/probe", "友達と一緒に見た。"),
        ("st:morph.plain-past.godan-ku/intro", "もう聞いた。"),
    ] {
        let item = items_by_id[sid];
        let mut before =
            GradeSession::with_host_partials(item.lattice.clone(), item.slot_host_partials.clone())
                .unwrap();
        assert_ne!(
            before.submit(surface).status,
            SessionStatus::Completed,
            "BEFORE should not complete {sid} on {surface:?}"
        );

        let mut after = GradeSession::with_side_tables(
            item.lattice.clone(),
            item.slot_host_partials.clone(),
            item.sentence_alternatives.clone(),
        )
        .unwrap();
        let turn = after.submit(surface);
        assert_eq!(turn.status, SessionStatus::Completed, "{sid}");
        assert!(turn.metrics.one_shot_complete, "{sid}");
        assert_eq!(turn.metrics.credit_tier, CreditTier::FullOneShot, "{sid}");
        assert_eq!(
            turn.cumulative_evidence
                .get(&LpId::from(item.target_lp.as_str())),
            Some(&EvidenceKind::UnaidedCorrect),
            "{sid}"
        );
    }

    // Specific seq 701 / Wave 13 multi-slot-credit `meaning_ok_no_target_credit` regressions:
    // `st:gram.datta.plain-copula-past/delayed_1` (`弟の本だよ。` / `おとうとのほんだよ`) and
    // the 3 `bridge-b` `st:gram.nakereba.if-not` cases must complete without
    // `REJECT_BRANCH_CONFLICT` and without granting target credit, while canonical
    // `弟の本だった。` still earns `UnaidedCorrect`.
    for (sid, alt_inputs, canon_input) in [
        (
            "st:gram.datta.plain-copula-past/delayed_1",
            vec!["弟の本だよ。", "おとうとのほんだよ"],
            "弟の本だった。",
        ),
        (
            "st:gram.nakereba.if-not/delayed_1",
            vec!["友達が来なかったら、帰る。"],
            "友達が来なければ、私は帰る。",
        ),
        (
            "st:gram.nakereba.if-not/intro",
            vec!["お茶がなかったら、水を飲む。"],
            "お茶がなければ、水を飲む。",
        ),
        (
            "st:gram.nakereba.if-not/probe",
            vec!["雨じゃなかったら、行く。"],
            "雨じゃなければ、行く。",
        ),
    ] {
        let item = items_by_id[sid];
        let target_lp = LpId::from(item.target_lp.as_str());
        for alt_input in alt_inputs {
            let mut s_alt = GradeSession::with_side_tables(
                item.lattice.clone(),
                item.slot_host_partials.clone(),
                item.sentence_alternatives.clone(),
            )
            .unwrap();
            let turn = s_alt.submit(alt_input);
            assert!(
                !matches!(turn.outcome, TurnOutcome::RejectedBranchConflict { .. }),
                "{sid} ({alt_input:?}) hit REJECT_BRANCH_CONFLICT: {:?}",
                turn.outcome
            );
            assert_eq!(turn.status, SessionStatus::Completed, "{sid} {alt_input:?}");
            assert!(
                matches!(
                    turn.outcome,
                    TurnOutcome::Filled {
                        completed_sentence: true,
                        is_alternate_meaning: true,
                        ..
                    }
                ),
                "{sid} {alt_input:?}: {:?}",
                turn.outcome
            );
            assert_ne!(
                turn.cumulative_evidence.get(&target_lp),
                Some(&EvidenceKind::UnaidedCorrect),
                "{sid} {alt_input:?} must not award target credit"
            );
        }
        let mut s_canon = GradeSession::with_side_tables(
            item.lattice.clone(),
            item.slot_host_partials.clone(),
            item.sentence_alternatives.clone(),
        )
        .unwrap();
        assert!(
            check_full_credit_accepted(&mut s_canon, canon_input, &item.target_lp),
            "{sid} canonical {canon_input:?} must earn full credit"
        );
    }

    // Zero false cross-product over-generation on reordered & extra-slot sentences.
    let photo_item = items_by_id["st:lex.kono.this/delayed_1"];
    let mut s_alt = GradeSession::with_side_tables(
        photo_item.lattice.clone(),
        photo_item.slot_host_partials.clone(),
        photo_item.sentence_alternatives.clone(),
    )
    .unwrap();
    assert_eq!(
        s_alt.submit("友達がこの写真を撮りました。").status,
        SessionStatus::Completed
    );
    for invalid_cross in [
        "友達が友達が撮りました。",
        "この写真は撮りました。",
        "友達がこの写真",
    ] {
        let mut s_bad = GradeSession::with_side_tables(
            photo_item.lattice.clone(),
            photo_item.slot_host_partials.clone(),
            photo_item.sentence_alternatives.clone(),
        )
        .unwrap();
        assert_ne!(
            s_bad.submit(invalid_cross).status,
            SessionStatus::Completed,
            "false cross-product accepted: {invalid_cross:?}"
        );
    }

    let with_item = items_by_id["st:gram.to.with/probe"];
    for invalid_frag in ["一緒に", "一緒に見た。"] {
        let mut s_bad = GradeSession::with_side_tables(
            with_item.lattice.clone(),
            with_item.slot_host_partials.clone(),
            with_item.sentence_alternatives.clone(),
        )
        .unwrap();
        assert_ne!(
            s_bad.submit(invalid_frag).status,
            SessionStatus::Completed,
            "incomplete alt fragment completed: {invalid_frag:?}"
        );
    }

    // Partial-fill interactions:
    // 1. Verb-first partial fill on `友達は帰りました。` must not be hijacked by
    //    `帰りました。` (`meaning_ok_no_target_credit`).
    let wa_item = items_by_id["st:gram.wa.topic/intro"];
    let mut s_partial = GradeSession::with_side_tables(
        wa_item.lattice.clone(),
        wa_item.slot_host_partials.clone(),
        wa_item.sentence_alternatives.clone(),
    )
    .unwrap();
    let t1 = s_partial.submit("帰りました");
    assert_eq!(t1.status, SessionStatus::InProgress);
    assert_eq!(t1.learner_view.collapsed_partial, "___かえりました");
    let t2 = s_partial.submit("友達は");
    assert_eq!(t2.status, SessionStatus::Completed);
    assert_eq!(t2.metrics.credit_tier, CreditTier::IterativePartial);
    assert_eq!(
        t2.cumulative_evidence.get(&LpId::from("lp:gram.wa.topic")),
        Some(&EvidenceKind::UnaidedCorrect)
    );

    // 2. Prefix continuation into `友達はもう帰りました。` keeps Turn-1 `UnaidedCorrect`
    //    on `lp:gram.wa.topic`, while post-partial `SentenceAlternative` completion damps
    //    newly-probed LPs (e.g. `友達と` -> `一緒に見た。` on `lp:gram.to.with`).
    let mut s_cont = GradeSession::with_side_tables(
        wa_item.lattice.clone(),
        wa_item.slot_host_partials.clone(),
        wa_item.sentence_alternatives.clone(),
    )
    .unwrap();
    assert_eq!(s_cont.submit("友達は").status, SessionStatus::InProgress);
    let t_done = s_cont.submit("もう帰りました。");
    assert_eq!(t_done.status, SessionStatus::Completed);
    assert_eq!(t_done.metrics.credit_tier, CreditTier::IterativePartial);
    let damped = s_cont.damped_srs_evidence();
    assert_eq!(
        damped.get(&LpId::from("lp:gram.wa.topic")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        damped.get(&LpId::from("lp:lex.kaeru.go-home")),
        Some(&EvidenceKind::ExposedOnly)
    );

    let doko_item = items_by_id["st:b0.lex.doko.where/intro"];
    let mut s_doko_cont = GradeSession::with_side_tables(
        doko_item.lattice.clone(),
        doko_item.slot_host_partials.clone(),
        doko_item.sentence_alternatives.clone(),
    )
    .unwrap();
    assert_eq!(
        s_doko_cont.submit("洗濯機は").status,
        SessionStatus::InProgress
    );
    let t_doko_done = s_doko_cont.submit("どこにありますか。");
    assert_eq!(t_doko_done.status, SessionStatus::Completed);
    assert_eq!(
        t_doko_done.metrics.credit_tier,
        CreditTier::IterativePartial
    );
    assert_eq!(
        s_doko_cont
            .damped_srs_evidence()
            .get(&LpId::from("lp:lex.doko.where")),
        Some(&EvidenceKind::AssistedOrHint)
    );

    // 3. `diff.rs` aligns against SentenceAlternative slot paths cleanly.
    let diff = diff_attempt_against_lattice_with_alts(
        "ともだちといっしょにみた",
        "ともだちといっしょみた",
        &with_item.lattice,
        &with_item.slot_host_partials,
        &with_item.sentence_alternatives,
        &[],
    );
    assert!(diff.show_diff);
    assert_eq!(diff.aligned_target, "ともだちといっしょにみた");
    assert_eq!(diff.edit_distance, 1);

    // 4. `CoreSessionEngine` loads compiled pack and grades `SentenceAlternative`s cleanly.
    let engine = CoreSessionEngine::from_preview_pack_bytes(artifact.encoded_json.as_bytes())
        .expect("CoreSessionEngine::from_preview_pack_bytes");
    assert_eq!(
        engine.pack_sha256(),
        Some(artifact.summary.pack_sha256.as_str())
    );

    let mut seen_alt_ids = BTreeSet::new();
    for item in &artifact.pack.items {
        for alt in &item.sentence_alternatives {
            assert!(
                seen_alt_ids.insert((&item.id, &alt.id.0)),
                "duplicate sentence alternative id"
            );
        }
    }

    // 5. D37 live `st:vw1.lex.watashi.i/intro` (`私は二階の田中です。`): strict-subset
    //    `二階の田中です` (`meaning_ok_no_target_credit`) triggers `ACCEPTED_OFF_TARGET`
    //    followed by `full_one_shot` (10_000 bps) on canonical retry.
    let mut full_doc: Value =
        serde_json::from_str(&artifact.encoded_json).expect("parse compiled preview pack");
    let mut intro_items: Vec<Value> = full_doc["items"]
        .as_array()
        .expect("items array")
        .iter()
        .filter(|it| it["id"] == "st:vw1.lex.watashi.i/intro")
        .cloned()
        .collect();
    assert_eq!(intro_items.len(), 1, "expected st:vw1.lex.watashi.i/intro");
    // Clear prereq/support gating on the isolated 1-item test pack so `session.next` deals it immediately,
    // while keeping the compiled `lattice`, `slot_host_partials`, and `sentence_alternatives` verbatim.
    if let Some(obj) = intro_items[0].as_object_mut() {
        obj.insert("support_lps".to_owned(), json!([]));
        obj.insert("prereq_lps".to_owned(), json!([]));
        obj.insert("prereq_any_of".to_owned(), json!([]));
    }
    full_doc["items"] = Value::Array(intro_items);
    full_doc["vocab_items"] = Value::Array(Vec::new());
    let intro_pack_bytes = serde_json::to_vec(&full_doc).expect("serialize 1-item intro pack");

    let tmp = TempDir::new().expect("tempdir");
    let db_path = tmp.path().join("intro_d37.redb");
    let t0 = 1_700_000_000_000i64;
    {
        let store = RedbEventStore::open(&db_path).expect("open seed store");
        let intro_engine = CoreSessionEngine::from_preview_pack_bytes(&intro_pack_bytes)
            .expect("load 1-item intro pack");
        let seed_d = RpcDispatcher::new(store, intro_engine, FixedClock::new(t0));
        let seed_auth = AuthContext::new("d37-watashi-intro");
        let call_seed = |id: u64, method: &str, params: Value| -> Value {
            let resp = seed_d.handle_request(
                &seed_auth,
                JsonRpcRequest {
                    jsonrpc: JSONRPC_VERSION.to_owned(),
                    id: Some(json!(id)),
                    method: method.to_owned(),
                    params: Some(params),
                },
            );
            assert!(resp.error.is_none(), "{method} failed: {:?}", resp.error);
            resp.result.expect("rpc result")
        };
        let next = call_seed(
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "seed" }),
        );
        let mut srev = next["session_rev"].as_u64().expect("session_rev");
        if next["deal_mode"] == "teach" {
            let begin = call_seed(
                2,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": srev, "session_id": "seed" }),
            );
            srev = begin["session_rev"].as_u64().expect("session_rev");
        }
        let done = call_seed(
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": srev,
                "session_id": "seed",
                "input": "私は二階の田中です"
            }),
        );
        assert_eq!(done["completed"], true);
    }

    let store = RedbEventStore::open(&db_path).expect("open store");
    let intro_engine = CoreSessionEngine::from_preview_pack_bytes(&intro_pack_bytes)
        .expect("load 1-item intro pack");
    let dispatcher = RpcDispatcher::new(store, intro_engine, FixedClock::new(t0 + 4 * 86_400_000));
    let auth = AuthContext::new("d37-watashi-intro");
    let call_rpc = |id: u64, method: &str, params: Value| -> Value {
        let resp = dispatcher.handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(id)),
                method: method.to_owned(),
                params: Some(params),
            },
        );
        assert!(resp.error.is_none(), "{method} failed: {:?}", resp.error);
        resp.result.expect("rpc result")
    };

    let next = call_rpc(
        1,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "mode": "review"
        }),
    );
    assert_eq!(next["deal_mode"], "review");
    let mut rev = next["session_rev"].as_u64().expect("session_rev");

    let off = call_rpc(
        3,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "input": "二階の田中です"
        }),
    );
    rev = off["session_rev"].as_u64().expect("session_rev");
    assert_eq!(off["accepted"], true);
    assert_eq!(off["completed"], false);
    assert_eq!(off["feedback_code"], "ACCEPTED_OFF_TARGET");
    assert_eq!(off["off_target"]["answers"], json!(["二階の田中です"]));

    let done = call_rpc(
        4,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "input": "私は二階の田中です"
        }),
    );
    assert_eq!(done["completed"], true);
    assert_eq!(done["credit_tier"], "full_one_shot");
    assert_eq!(done["credit_bps"], 10_000);
    let watashi_ev = done["closure_evidence"]
        .as_array()
        .expect("closure_evidence")
        .iter()
        .find(|e| e["lp_id"] == "lp:lex.watashi.i")
        .expect("lp:lex.watashi.i in closure_evidence");
    assert_eq!(watashi_ev["kind"], "unaided_correct");
}

#[test]
fn gate33_d37_d38_d39_staged_items_grade_end_to_end() {
    let staged_dir = repo_root().join("data/staged");
    let artifact = compile_staged_dir(
        &staged_dir,
        &BuildPackOptions {
            allow_unratified: false,
            edition_id: Some("v1.1.0".to_owned()),
            prose_ruby_path: None,
        },
    )
    .expect("compile uniform v1.1.0 90-pack data/staged");
    assert_eq!(artifact.summary.pack_count, 90);
    assert_eq!(artifact.summary.item_count, 11201);

    let full_doc: Value =
        serde_json::from_str(&artifact.encoded_json).expect("parse compiled preview pack");

    let build_single_item_dispatcher = |item_id: &str, label: &str, db_dir: &TempDir| {
        let mut doc = full_doc.clone();
        let mut picked: Vec<Value> = doc["items"]
            .as_array()
            .expect("items array")
            .iter()
            .filter(|it| it["id"] == item_id)
            .cloned()
            .collect();
        assert_eq!(picked.len(), 1, "expected {item_id}");
        if let Some(obj) = picked[0].as_object_mut() {
            obj.insert("support_lps".to_owned(), json!([]));
            obj.insert("prereq_lps".to_owned(), json!([]));
            obj.insert("prereq_any_of".to_owned(), json!([]));
        }
        doc["items"] = Value::Array(picked);
        doc["vocab_items"] = Value::Array(Vec::new());
        let pack_bytes = serde_json::to_vec(&doc).expect("serialize 1-item pack");
        let engine =
            CoreSessionEngine::from_preview_pack_bytes(&pack_bytes).expect("load 1-item pack");
        let db_path = db_dir.path().join(format!("{label}.redb"));
        let store = RedbEventStore::open(&db_path).expect("open redb");
        RpcDispatcher::new(store, engine, FixedClock::new(1_700_000_000_000))
    };

    let call_rpc = |d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock>,
                    auth: &AuthContext,
                    id: u64,
                    method: &str,
                    params: Value|
     -> Value {
        let resp = d.handle_request(
            auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(id)),
                method: method.to_owned(),
                params: Some(params),
            },
        );
        assert!(resp.error.is_none(), "{method} failed: {:?}", resp.error);
        resp.result.expect("rpc result")
    };

    let start_review = |d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock>,
                        auth: &AuthContext,
                        session_id: &str|
     -> u64 {
        let next = call_rpc(
            d,
            auth,
            1,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": session_id
            }),
        );
        let mut rev = next["session_rev"].as_u64().expect("session_rev");
        if next["deal_mode"] == "teach" {
            let begin = call_rpc(
                d,
                auth,
                2,
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": session_id
                }),
            );
            rev = begin["session_rev"].as_u64().expect("session_rev");
        }
        rev
    };

    // 1. `st:vw1.lex.watashi.i/delayed_2`: `お茶を飲む` & `お茶にする` -> `ACCEPTED_OFF_TARGET`,
    //    then `私はお茶を飲む` -> `ATTEMPT_COMPLETED`.
    {
        let tmp = TempDir::new().expect("tempdir");
        let d = build_single_item_dispatcher("st:vw1.lex.watashi.i/delayed_2", "watashi_d2", &tmp);
        let auth = AuthContext::new("g33-watashi-d2");
        let mut rev = start_review(&d, &auth, "s_nomu");
        for off_input in ["お茶を飲む", "お茶にする"] {
            let off = call_rpc(
                &d,
                &auth,
                10,
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s_nomu",
                    "input": off_input
                }),
            );
            rev = off["session_rev"].as_u64().expect("session_rev");
            assert_eq!(off["accepted"], true, "{off_input}: {off:?}");
            assert_eq!(off["completed"], false, "{off_input}: {off:?}");
            assert_eq!(
                off["feedback_code"], "ACCEPTED_OFF_TARGET",
                "{off_input}: {off:?}"
            );
        }
        let done = call_rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s_nomu",
                "input": "私はお茶を飲む"
            }),
        );
        assert_eq!(done["completed"], true, "{done:?}");
        assert_eq!(done["feedback_code"], "ATTEMPT_COMPLETED", "{done:?}");
    }

    // 2. `st:vw4.lex.watashi-tachi.we/probe`: `同じ町に住んでいます` -> `ACCEPTED_OFF_TARGET`,
    //    then `私たちは同じ町に住んでいます` -> `ATTEMPT_COMPLETED`.
    {
        let tmp = TempDir::new().expect("tempdir");
        let d = build_single_item_dispatcher(
            "st:vw4.lex.watashi-tachi.we/probe",
            "watashi_tachi_probe",
            &tmp,
        );
        let auth = AuthContext::new("g33-watashi-tachi");
        let mut rev = start_review(&d, &auth, "s_we");
        let off = call_rpc(
            &d,
            &auth,
            20,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s_we",
                "input": "同じ町に住んでいます"
            }),
        );
        rev = off["session_rev"].as_u64().expect("session_rev");
        assert_eq!(off["accepted"], true, "{off:?}");
        assert_eq!(off["completed"], false, "{off:?}");
        assert_eq!(off["feedback_code"], "ACCEPTED_OFF_TARGET", "{off:?}");
        let done = call_rpc(
            &d,
            &auth,
            21,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s_we",
                "input": "私たちは同じ町に住んでいます"
            }),
        );
        assert_eq!(done["completed"], true, "{done:?}");
        assert_eq!(done["feedback_code"], "ATTEMPT_COMPLETED", "{done:?}");
    }

    // 3. `st:gram.ni.static-existence/probe`:
    //    `ある` -> `___ある` (since D39 `#alt4` `家に薬がある。` omits `よ`), then `家に薬がある` -> `ATTEMPT_COMPLETED`;
    //    fresh attempt `薬は家にある` -> `ATTEMPT_COMPLETED`.
    {
        let tmp = TempDir::new().expect("tempdir");
        let d = build_single_item_dispatcher("st:gram.ni.static-existence/probe", "ni_probe", &tmp);
        let auth = AuthContext::new("g33-ni-probe");
        let mut rev = start_review(&d, &auth, "s_aru_ie");
        let partial = call_rpc(
            &d,
            &auth,
            30,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s_aru_ie",
                "input": "ある"
            }),
        );
        rev = partial["session_rev"].as_u64().expect("session_rev");
        assert_eq!(partial["accepted"], true, "{partial:?}");
        assert_eq!(partial["completed"], false, "{partial:?}");
        assert_eq!(partial["feedback_code"], "SLOT_FILLED", "{partial:?}");
        assert_eq!(partial["collapsed_partial"], "___ある", "{partial:?}");
        let done_ie = call_rpc(
            &d,
            &auth,
            31,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s_aru_ie",
                "input": "家に薬がある"
            }),
        );
        assert_eq!(done_ie["completed"], true, "{done_ie:?}");
        assert_eq!(done_ie["feedback_code"], "ATTEMPT_COMPLETED", "{done_ie:?}");

        let tmp2 = TempDir::new().expect("tempdir");
        let d2 =
            build_single_item_dispatcher("st:gram.ni.static-existence/probe", "ni_probe_wa", &tmp2);
        let auth2 = AuthContext::new("g33-ni-probe-wa");
        let rev2 = start_review(&d2, &auth2, "s_kusuri_wa");
        let done_wa = call_rpc(
            &d2,
            &auth2,
            32,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev2,
                "session_id": "s_kusuri_wa",
                "input": "薬は家にある"
            }),
        );
        assert_eq!(done_wa["completed"], true, "{done_wa:?}");
        assert_eq!(done_wa["feedback_code"], "ATTEMPT_COMPLETED", "{done_wa:?}");
    }
}
