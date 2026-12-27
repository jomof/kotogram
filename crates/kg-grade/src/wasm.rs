//! WASM-ready pure-Rust boundary module for `kg-grade` (zero JS dependencies).
//!
//! Compiled under `#[cfg(any(feature = "wasm", target_arch = "wasm32"))]`.

use std::collections::BTreeMap;

use crate::{
    AdjudicationTicket, CreditTier, EvidenceKind, FeedbackCode, GradeSession,
    LatticeValidationError, LpId, RealizationLattice, SlotId, TurnResult,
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
}
