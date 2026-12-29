//! WASM-ready pure-Rust boundary module for `kg-grade` (zero JS dependencies).
//!
//! Compiled under `#[cfg(any(feature = "wasm", target_arch = "wasm32"))]`.

use std::collections::BTreeMap;

use crate::{
    AdjudicationTicket, AuditEntry, CreditTier, EvidenceKind, FeedbackCode, FluencyMetrics,
    GradeSession, HostStemPartial, LatticeValidationError, LearnerView, LpId, RealizationLattice,
    SentenceAlternative, SessionStatus, SlotId, TurnResult,
};

/// Thin WASM-ready handle wrapping [`GradeSession`].
#[derive(Debug)]
pub struct WasmGradeSession {
    session: GradeSession,
}

impl WasmGradeSession {
    pub fn new(lattice: RealizationLattice) -> Result<Self, LatticeValidationError> {
        Ok(Self {
            session: GradeSession::new(lattice)?,
        })
    }

    pub fn with_host_partials(
        lattice: RealizationLattice,
        host_partials: Vec<HostStemPartial>,
    ) -> Result<Self, LatticeValidationError> {
        Ok(Self {
            session: GradeSession::with_host_partials(lattice, host_partials)?,
        })
    }

    pub fn with_side_tables(
        lattice: RealizationLattice,
        host_partials: Vec<HostStemPartial>,
        sentence_alts: Vec<SentenceAlternative>,
    ) -> Result<Self, LatticeValidationError> {
        Ok(Self {
            session: GradeSession::with_side_tables(lattice, host_partials, sentence_alts)?,
        })
    }

    pub fn submit(&mut self, input: &str) -> TurnResult {
        self.session.submit(input)
    }

    pub fn apply_hint(&mut self, slot_id: &str) -> Option<FeedbackCode> {
        self.session.apply_hint(&SlotId::new(slot_id))
    }

    pub fn challenge_unseen_alt(&mut self, candidate: Option<&str>) -> Option<AdjudicationTicket> {
        self.session.challenge_unseen_alt(candidate)
    }

    pub fn partial_display(&self) -> String {
        self.session.render_partial_display()
    }

    pub fn collapsed_partial(&self) -> String {
        self.session.render_collapsed_partial()
    }

    pub fn one_shot_complete(&self) -> bool {
        self.session.one_shot_complete()
    }

    pub fn credit_tier(&self) -> CreditTier {
        self.session.credit_tier()
    }

    pub fn damped_srs_evidence(&self) -> BTreeMap<LpId, EvidenceKind> {
        self.session.damped_srs_evidence()
    }

    pub fn status(&self) -> SessionStatus {
        self.session.status()
    }

    pub fn give_up(&mut self) -> BTreeMap<LpId, EvidenceKind> {
        self.session.give_up()
    }

    pub fn give_up_with_reveal(&mut self, answer_revealed: bool) -> BTreeMap<LpId, EvidenceKind> {
        self.session.give_up_with_reveal(answer_revealed)
    }

    pub fn last_contrast_near_misses(&self) -> Vec<(SlotId, String)> {
        self.session
            .last_contrast_near_misses()
            .iter()
            .map(|(slot_id, real)| (slot_id.clone(), real.canonical_display.clone()))
            .collect()
    }

    pub fn learner_view(&self) -> LearnerView {
        self.session.learner_view()
    }

    pub fn ready_to_submit(&self) -> bool {
        self.session.status() == SessionStatus::Completed
    }

    pub fn locked_register(&self) -> Option<&str> {
        self.session
            .locked_branches()
            .get("register")
            .map(String::as_str)
    }

    pub fn metrics(&self) -> FluencyMetrics {
        self.session.metrics()
    }

    pub fn effective_score(&self) -> u32 {
        self.session.metrics().effective_score
    }

    pub fn credit_bps(&self) -> u16 {
        self.session.metrics().credit_bps
    }

    pub fn audit_log(&self) -> &[AuditEntry] {
        self.session.audit_log()
    }

    pub fn lattice(&self) -> &RealizationLattice {
        self.session.lattice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LpId, Realization, RealizationId, RegisterPolicy, SessionStatus, SlotSpec};
    use std::collections::BTreeMap;

    #[test]
    fn wasm_grade_session_handles_submit_and_display() {
        let lattice = RealizationLattice {
            lattice_id: "symbolic_fixture:wasm_smoke".to_string(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Any,
            terminal_punctuation: "。".to_string(),
            slots: vec![SlotSpec {
                id: SlotId::new("s0"),
                display_order: 0,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: false,
                realizations: vec![Realization {
                    id: RealizationId::new("r0"),
                    accepted_surfaces: vec!["きのう".to_string()],
                    canonical_display: "きのう".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:lex:kinou")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            }],
            ordering: vec![],
            lp_bindings: vec![],
        };
        let mut session = WasmGradeSession::new(lattice).expect("valid symbolic lattice");
        assert_eq!(session.partial_display(), "＿＿");
        assert_eq!(session.collapsed_partial(), "___");
        assert!(!session.one_shot_complete());
        let res = session.submit("きのう");
        assert_eq!(res.status, SessionStatus::Completed);
        assert_eq!(session.partial_display(), "きのう。");
        assert_eq!(session.collapsed_partial(), "きのう。");
        assert!(session.one_shot_complete());
        assert_eq!(session.credit_tier(), CreditTier::FullOneShot);
        assert_eq!(
            session
                .damped_srs_evidence()
                .get(&LpId::new("lp:lex:kinou")),
            Some(&EvidenceKind::UnaidedCorrect)
        );
    }

    #[test]
    fn wasm_grade_session_supports_host_partials() {
        let lattice = RealizationLattice {
            lattice_id: "symbolic_fixture:wasm_host_partial".to_string(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Any,
            terminal_punctuation: "。".to_string(),
            slots: vec![SlotSpec {
                id: SlotId::new("s0_obj"),
                display_order: 0,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("r_obj"),
                    accepted_surfaces: vec!["ともだちを".to_string(), "友達を".to_string()],
                    canonical_display: "ともだちを".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:gram.wo.direct-object")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            }],
            ordering: vec![],
            lp_bindings: vec![],
        };
        let partials = vec![HostStemPartial {
            slot_id: SlotId::new("s0_obj"),
            host_surfaces: vec!["ともだち".to_string(), "友達".to_string()],
            host_display: "ともだち".to_string(),
        }];
        let mut session =
            WasmGradeSession::with_host_partials(lattice, partials).expect("valid host partial");
        let r_guard = session.submit("を");
        assert!(matches!(
            r_guard.outcome,
            crate::TurnOutcome::RejectedLoneFragment { .. }
        ));
        let r1 = session.submit("ともだち");
        assert_eq!(r1.status, SessionStatus::InProgress);
        assert_eq!(session.collapsed_partial(), "ともだち___");
        let r2 = session.submit("を");
        assert_eq!(r2.status, SessionStatus::Completed);
        assert_eq!(session.collapsed_partial(), "ともだちを。");
        assert!(!session.one_shot_complete());
        assert_eq!(session.credit_tier(), CreditTier::IterativePartial);
    }
}
