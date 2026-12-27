use std::collections::{BTreeMap, BTreeSet};

use kg_contracts::{ContractError, FixtureKind, JlptBand, LpId, PromptId, RegisterFormality};
use kg_grade::{
    LpId as GradeLpId, Realization, RealizationId, RealizationLattice, Register, RegisterPolicy,
    SlotId as GradeSlotId, SlotSpec as GradeSlotSpec,
};
use serde::{Deserialize, Serialize};

/// One accepted realization variant for a single slot inside a minimal prompt spec.
/// (Full morphological realization lattice lives in `kg-grade`.)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotVariant {
    pub accepted_token: String,
    pub display_token: String,
    pub register: Option<RegisterFormality>,
    pub probed_lps: Vec<LpId>,
}

/// One fillable slot inside a `PromptSpec`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotSpec {
    pub slot_id: String,
    pub label: String,
    /// Structural hint cues (must never disclose the expected answer token directly).
    pub hint_cues: Vec<String>,
    pub variants: Vec<SlotVariant>,
}

/// Minimal prompt specification executed by `kg-core`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSpec {
    pub prompt_id: PromptId,
    pub fixture_kind: FixtureKind,
    pub rubric_points_eligible: bool,
    pub band: JlptBand,
    pub anchor_lp: LpId,
    pub prompt_token: String,
    pub required_register: Option<RegisterFormality>,
    pub slots: Vec<SlotSpec>,
}

impl PromptSpec {
    /// Collect all accepted input tokens (used only in tests/audits to verify zero leak in `View`).
    pub fn all_accepted_tokens(&self) -> Vec<&str> {
        self.slots
            .iter()
            .flat_map(|s| s.variants.iter().map(|v| v.accepted_token.as_str()))
            .collect()
    }

    /// Lower this minimal `PromptSpec` into a [`RealizationLattice`] executed by `kg-grade`.
    pub fn to_lattice(&self) -> RealizationLattice {
        let register_policy = match self.required_register {
            None => RegisterPolicy::Any,
            Some(required) => {
                let mut required_lps: BTreeSet<LpId> = BTreeSet::new();
                for slot in &self.slots {
                    let mut target_lps = BTreeSet::new();
                    let mut other_lps = BTreeSet::new();
                    for variant in &slot.variants {
                        if variant.register == Some(required) {
                            target_lps.extend(variant.probed_lps.iter().cloned());
                        } else {
                            other_lps.extend(variant.probed_lps.iter().cloned());
                        }
                    }
                    if target_lps.is_empty() {
                        continue;
                    }
                    let contrast: Vec<LpId> = target_lps.difference(&other_lps).cloned().collect();
                    if contrast.is_empty() {
                        required_lps.extend(target_lps);
                    } else {
                        required_lps.extend(contrast);
                    }
                }
                RegisterPolicy::Required {
                    required: Register::from(required),
                    required_target_lps: required_lps.into_iter().map(GradeLpId::from).collect(),
                }
            }
        };

        let slots = self
            .slots
            .iter()
            .enumerate()
            .map(|(display_order, slot)| {
                let realizations = slot
                    .variants
                    .iter()
                    .enumerate()
                    .map(|(idx, variant)| Realization {
                        id: RealizationId::new(format!("{}::v{idx}", slot.slot_id)),
                        accepted_surfaces: vec![variant.accepted_token.clone()],
                        canonical_display: variant.display_token.clone(),
                        register: variant.register.map(Register::from),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: variant.probed_lps.iter().map(GradeLpId::from).collect(),
                        exposed_lps: Vec::new(),
                        is_contrast_near_miss: false,
                        contrast_failed_lps: Vec::new(),
                        contrast_code: None,
                    })
                    .collect();
                GradeSlotSpec {
                    id: GradeSlotId::new(slot.slot_id.clone()),
                    display_order,
                    optional: false,
                    placeholder: "＿＿".to_string(),
                    requires_bound_host: false,
                    realizations,
                }
            })
            .collect();

        RealizationLattice {
            lattice_id: self.prompt_id.as_str().to_string(),
            is_symbolic_fixture: self.fixture_kind == FixtureKind::SymbolicFixture,
            register_policy,
            terminal_punctuation: String::new(),
            slots,
            ordering: Vec::new(),
            lp_bindings: Vec::new(),
        }
    }

    /// Build a `PromptSpec` metadata entry from a [`RealizationLattice`].
    ///
    /// Register the full lattice on [`crate::CoreEngine`] (via
    /// [`crate::CoreEngine::with_lattices`] or [`crate::CoreEngine::register_lattice`])
    /// to retain alternate surfaces, optional slots, ordering DAG edges, contrast
    /// near-misses, `Register::Plain`, and discontinuous `LpSpanBinding`s during grading.
    pub fn from_lattice(
        prompt_id: PromptId,
        band: JlptBand,
        anchor_lp: LpId,
        prompt_token: impl Into<String>,
        lattice: &RealizationLattice,
    ) -> Result<Self, ContractError> {
        let fixture_kind = lattice.fixture_kind();
        let required_register = match &lattice.register_policy {
            RegisterPolicy::Required { required, .. } => {
                RegisterFormality::try_from(*required).ok()
            }
            RegisterPolicy::Any | RegisterPolicy::PreferredAllowAlternate { .. } => None,
        };

        let mut ordered: Vec<&GradeSlotSpec> = lattice.slots.iter().collect();
        ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));

        let mut slots = Vec::with_capacity(ordered.len());
        for slot in ordered {
            let mut variants = Vec::new();
            for real in &slot.realizations {
                if real.is_contrast_near_miss {
                    continue;
                }
                let probed_lps = real
                    .probed_lps
                    .iter()
                    .map(LpId::try_from)
                    .collect::<Result<Vec<_>, _>>()?;
                variants.push(SlotVariant {
                    accepted_token: real.accepted_surfaces.first().cloned().unwrap_or_default(),
                    display_token: real.canonical_display.clone(),
                    register: real
                        .register
                        .and_then(|reg| RegisterFormality::try_from(reg).ok()),
                    probed_lps,
                });
            }
            slots.push(SlotSpec {
                slot_id: slot.id.as_str().to_string(),
                label: slot.id.as_str().to_ascii_uppercase(),
                hint_cues: vec![format!("HINT:SLOT={}", slot.id.as_str())],
                variants,
            });
        }

        Ok(Self {
            prompt_id,
            fixture_kind,
            rubric_points_eligible: fixture_kind.rubric_points_eligible(),
            band,
            anchor_lp,
            prompt_token: prompt_token.into(),
            required_register,
            slots,
        })
    }
}

/// Read-only prompt catalog consumed by `CoreEngine`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCatalog {
    pub prompts: Vec<PromptSpec>,
}

impl PromptCatalog {
    pub fn empty() -> Self {
        Self {
            prompts: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.prompts.is_empty()
    }

    pub fn len(&self) -> usize {
        self.prompts.len()
    }

    pub fn find(&self, prompt_id: &PromptId) -> Option<&PromptSpec> {
        self.prompts.iter().find(|p| &p.prompt_id == prompt_id)
    }
}

fn lp(s: &str) -> LpId {
    LpId::new(s).expect("static symbolic LP ID must be valid")
}

fn pid(s: &str) -> PromptId {
    PromptId::new(s).expect("static symbolic prompt ID must be valid")
}

/// Cross-level technical smoke catalog spanning N5 -> N4 -> N1.
///
/// Every entry is explicitly tagged `FixtureKind::SymbolicFixture` with
/// `rubric_points_eligible = false` (earns strictly 0 rubric points) and uses
/// opaque placeholder tokens — zero learner-facing Japanese prose.
pub fn symbolic_smoke_catalog() -> PromptCatalog {
    PromptCatalog {
        prompts: vec![
            // 1. N5 starter copula slot pair
            PromptSpec {
                prompt_id: pid("sym.prompt.n5.copula_01"),
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                band: JlptBand::N5,
                anchor_lp: lp("sym.lp.n5.copula_01"),
                prompt_token: "[SYM:N5:001]".to_string(),
                required_register: None,
                slots: vec![
                    SlotSpec {
                        slot_id: "topic".to_string(),
                        label: "TOPIC".to_string(),
                        hint_cues: vec!["HINT:SLOT=TOPIC:CAT=NOMINAL".to_string()],
                        variants: vec![SlotVariant {
                            accepted_token: "sym_topic_a".to_string(),
                            display_token: "SYM_TOPIC_A".to_string(),
                            register: None,
                            probed_lps: vec![lp("sym.lp.n5.topic_01")],
                        }],
                    },
                    SlotSpec {
                        slot_id: "copula".to_string(),
                        label: "COPULA".to_string(),
                        hint_cues: vec!["HINT:SLOT=COPULA:CAT=POLITE".to_string()],
                        variants: vec![SlotVariant {
                            accepted_token: "sym_copula_polite".to_string(),
                            display_token: "SYM_COPULA_POLITE".to_string(),
                            register: Some(RegisterFormality::Polite),
                            probed_lps: vec![lp("sym.lp.n5.copula_01")],
                        }],
                    },
                ],
            },
            // 2. N5/N4 conjugation pair: out-of-order fill, required polite register, lone-fragment guard
            PromptSpec {
                prompt_id: pid("sym.prompt.n5.conj_pair_01"),
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                band: JlptBand::N5,
                anchor_lp: lp("sym.lp.n5.polite_past_01"),
                prompt_token: "[SYM:N5:002]".to_string(),
                required_register: Some(RegisterFormality::Polite),
                slots: vec![
                    SlotSpec {
                        slot_id: "time".to_string(),
                        label: "TIME".to_string(),
                        hint_cues: vec!["HINT:SLOT=TIME:CAT=TEMPORAL".to_string()],
                        variants: vec![SlotVariant {
                            accepted_token: "sym_time_past".to_string(),
                            display_token: "SYM_TIME_PAST".to_string(),
                            register: None,
                            probed_lps: vec![lp("sym.lp.n5.time_01")],
                        }],
                    },
                    SlotSpec {
                        slot_id: "obj".to_string(),
                        label: "OBJ".to_string(),
                        hint_cues: vec!["HINT:SLOT=OBJ:CAT=BOUND_OBJECT".to_string()],
                        variants: vec![SlotVariant {
                            accepted_token: "sym_obj_bound".to_string(),
                            display_token: "SYM_OBJ_BOUND".to_string(),
                            register: None,
                            probed_lps: vec![
                                lp("sym.lp.n5.noun_01"),
                                lp("sym.lp.n5.obj_marker_01"),
                            ],
                        }],
                    },
                    SlotSpec {
                        slot_id: "pred".to_string(),
                        label: "PRED".to_string(),
                        hint_cues: vec!["HINT:SLOT=PRED:REQ_REG=POLITE".to_string()],
                        variants: vec![
                            SlotVariant {
                                accepted_token: "sym_pred_polite_past".to_string(),
                                display_token: "SYM_PRED_POLITE_PAST".to_string(),
                                register: Some(RegisterFormality::Polite),
                                probed_lps: vec![
                                    lp("sym.lp.n5.godan_mu_01"),
                                    lp("sym.lp.n5.polite_past_01"),
                                ],
                            },
                            SlotVariant {
                                accepted_token: "sym_pred_plain_past".to_string(),
                                display_token: "SYM_PRED_PLAIN_PAST".to_string(),
                                register: Some(RegisterFormality::Casual),
                                probed_lps: vec![
                                    lp("sym.lp.n5.godan_mu_01"),
                                    lp("sym.lp.n5.plain_past_01"),
                                ],
                            },
                        ],
                    },
                ],
            },
            // 3. N4 role contrast with unconstrained register (locks branch on first choice)
            PromptSpec {
                prompt_id: pid("sym.prompt.n4.role_contrast_01"),
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                band: JlptBand::N4,
                anchor_lp: lp("sym.lp.n4.role_agent_01"),
                prompt_token: "[SYM:N4:003]".to_string(),
                required_register: None,
                slots: vec![
                    SlotSpec {
                        slot_id: "agent".to_string(),
                        label: "AGENT".to_string(),
                        hint_cues: vec!["HINT:SLOT=AGENT:ROLE=AGENT".to_string()],
                        variants: vec![SlotVariant {
                            accepted_token: "sym_agent_phrase".to_string(),
                            display_token: "SYM_AGENT_PHRASE".to_string(),
                            register: None,
                            probed_lps: vec![lp("sym.lp.n4.role_agent_01")],
                        }],
                    },
                    SlotSpec {
                        slot_id: "pred".to_string(),
                        label: "PASSIVE_PRED".to_string(),
                        hint_cues: vec!["HINT:SLOT=PASSIVE_PRED:REG=ANY".to_string()],
                        variants: vec![
                            SlotVariant {
                                accepted_token: "sym_passive_polite".to_string(),
                                display_token: "SYM_PASSIVE_POLITE".to_string(),
                                register: Some(RegisterFormality::Polite),
                                probed_lps: vec![lp("sym.lp.n4.passive_polite_01")],
                            },
                            SlotVariant {
                                accepted_token: "sym_passive_plain".to_string(),
                                display_token: "SYM_PASSIVE_PLAIN".to_string(),
                                register: Some(RegisterFormality::Casual),
                                probed_lps: vec![lp("sym.lp.n4.passive_plain_01")],
                            },
                        ],
                    },
                    SlotSpec {
                        slot_id: "ender".to_string(),
                        label: "CLAUSE_END".to_string(),
                        hint_cues: vec!["HINT:SLOT=CLAUSE_END:MATCH_LOCKED_REG".to_string()],
                        variants: vec![
                            SlotVariant {
                                accepted_token: "sym_end_polite".to_string(),
                                display_token: "SYM_END_POLITE".to_string(),
                                register: Some(RegisterFormality::Polite),
                                probed_lps: vec![lp("sym.lp.n4.clause_end_polite_01")],
                            },
                            SlotVariant {
                                accepted_token: "sym_end_plain".to_string(),
                                display_token: "SYM_END_PLAIN".to_string(),
                                register: Some(RegisterFormality::Casual),
                                probed_lps: vec![lp("sym.lp.n4.clause_end_plain_01")],
                            },
                        ],
                    },
                ],
            },
            // 4. N1 discontinuous multi-span formal construction
            PromptSpec {
                prompt_id: pid("sym.prompt.n1.discont_clause_01"),
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                band: JlptBand::N1,
                anchor_lp: lp("sym.lp.n1.discont_clause_01"),
                prompt_token: "[SYM:N1:004]".to_string(),
                required_register: Some(RegisterFormality::Formal),
                slots: vec![
                    SlotSpec {
                        slot_id: "head".to_string(),
                        label: "CLAUSE_HEAD".to_string(),
                        hint_cues: vec!["HINT:SLOT=CLAUSE_HEAD:CAT=CLAUSE".to_string()],
                        variants: vec![SlotVariant {
                            accepted_token: "sym_clause_head".to_string(),
                            display_token: "SYM_CLAUSE_HEAD".to_string(),
                            register: None,
                            probed_lps: vec![lp("sym.lp.n2.clause_frame_01")],
                        }],
                    },
                    SlotSpec {
                        slot_id: "mid".to_string(),
                        label: "SPAN_MID".to_string(),
                        hint_cues: vec!["HINT:SLOT=SPAN_MID:PART=1OF2".to_string()],
                        variants: vec![SlotVariant {
                            accepted_token: "sym_span_mid".to_string(),
                            display_token: "SYM_SPAN_MID".to_string(),
                            register: Some(RegisterFormality::Formal),
                            probed_lps: vec![lp("sym.lp.n1.discont_clause_01")],
                        }],
                    },
                    SlotSpec {
                        slot_id: "tail".to_string(),
                        label: "SPAN_TAIL".to_string(),
                        hint_cues: vec!["HINT:SLOT=SPAN_TAIL:PART=2OF2".to_string()],
                        variants: vec![SlotVariant {
                            accepted_token: "sym_span_tail".to_string(),
                            display_token: "SYM_SPAN_TAIL".to_string(),
                            register: Some(RegisterFormality::Formal),
                            probed_lps: vec![lp("sym.lp.n1.discont_clause_01")],
                        }],
                    },
                ],
            },
        ],
    }
}
