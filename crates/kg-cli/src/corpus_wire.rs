#![forbid(unsafe_code)]

//! Live `kg-corpus::CorpusService` adapter implementing `kg-rpc::LiveCorpusSelector`.
//!
//! Keeps `kg-rpc` free of a direct `kg-corpus` crate dependency while letting both
//! `kg-cli` callers and `kg-sim` wire real `CorpusService::select_or_request` selection,
//! non-blocking fallback, and deduplicated ticket emission into `CoreSessionEngine`.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use kg_corpus::{
    CorpusService, DeploymentMode, Formality, LpId, NoveltyHistory, SelectionOutcome,
    SentenceConstraints, SentenceId, WeightedDueLp,
};
use kg_rpc::{LiveCorpusOutcome, LiveCorpusRequest, LiveCorpusSelector};

/// Thread-safe wrapper bridging a [`CorpusService`] into [`CoreSessionEngine`].
#[derive(Debug, Clone)]
pub struct CorpusServiceSelector {
    service: Arc<Mutex<CorpusService>>,
}

impl CorpusServiceSelector {
    /// Wraps an owned [`CorpusService`] in an `Arc<Mutex<_>>`.
    pub fn new(service: CorpusService) -> Self {
        Self {
            service: Arc::new(Mutex::new(service)),
        }
    }

    /// Wraps an already-shared [`CorpusService`] handle so callers can inspect open
    /// tickets or promote drafts between turns.
    pub fn from_shared(service: Arc<Mutex<CorpusService>>) -> Self {
        Self { service }
    }

    /// Loads a digest-verified persisted corpus directory from disk.
    pub fn open_dir(dir: &Path, mode: DeploymentMode) -> Result<Self> {
        let service = CorpusService::load_from_dir(dir, mode)
            .with_context(|| format!("failed to load corpus directory {}", dir.display()))?;
        Ok(Self::new(service))
    }

    /// Returns a reference to the shared [`CorpusService`] mutex.
    pub fn service(&self) -> &Arc<Mutex<CorpusService>> {
        &self.service
    }
}

impl LiveCorpusSelector for CorpusServiceSelector {
    fn select_or_request(
        &self,
        req: &LiveCorpusRequest,
    ) -> std::result::Result<LiveCorpusOutcome, String> {
        let anchor_lp = LpId::new(&req.anchor_lp);
        let co_target_lps: BTreeSet<LpId> = req.co_target_lps.iter().map(LpId::new).collect();
        let optional_due: Vec<WeightedDueLp> = req
            .optional_weighted_due
            .iter()
            .map(|(lp_id, weight)| WeightedDueLp::new(LpId::new(lp_id), *weight))
            .collect();
        let allowed_support: BTreeSet<LpId> = req.allowed_support.iter().map(LpId::new).collect();
        let forbidden_untaught: BTreeSet<LpId> =
            req.forbidden_untaught.iter().map(LpId::new).collect();
        let constraints = SentenceConstraints {
            required_formality: req.required_formality.map(Formality::from),
            ..SentenceConstraints::default()
        };
        let mut novelty = NoveltyHistory::new();
        for (sentence_id, (count, last_turn)) in &req.novelty_exposures {
            for _ in 0..*count {
                novelty.record_seen(SentenceId::new(sentence_id), *last_turn);
            }
        }

        let mut guard = self
            .service
            .lock()
            .map_err(|_| "corpus service lock poisoned".to_owned())?;
        let outcome = if co_target_lps.is_empty() {
            guard.select_or_request(
                &anchor_lp,
                &optional_due,
                &allowed_support,
                &forbidden_untaught,
                &constraints,
                &novelty,
            )
        } else {
            guard.select_or_request_with_co_targets(
                &anchor_lp,
                &co_target_lps,
                &optional_due,
                &allowed_support,
                &forbidden_untaught,
                &constraints,
                &novelty,
            )
        }
        .map_err(|err| err.to_string())?;

        match outcome {
            SelectionOutcome::Hit { matched, .. } => Ok(LiveCorpusOutcome::Hit {
                sentence_id: matched.sentence.id.as_str().to_owned(),
            }),
            SelectionOutcome::Miss {
                ticket,
                ticket_created,
                fallback,
                ..
            } => Ok(LiveCorpusOutcome::Miss {
                ticket_id: ticket.id.as_str().to_owned(),
                ticket_created,
                demand_count: ticket.demand_count,
                fallback_sentence_id: fallback
                    .map(|fb| fb.approved.sentence.id.as_str().to_owned()),
            }),
            SelectionOutcome::MisconfiguredZeroContent { .. } => {
                Ok(LiveCorpusOutcome::MisconfiguredZeroContent)
            }
        }
    }

    fn anchor_candidate_count(&self, anchor_lp: &str) -> Option<usize> {
        let lp = LpId::new(anchor_lp);
        self.service
            .lock()
            .ok()
            .map(|guard| guard.snapshot().candidates_for_anchor(&lp).len())
    }
}
