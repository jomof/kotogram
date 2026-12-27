//! WASM-ready pure-Rust boundary module (zero JS dependencies).
//!
//! Compiled under `#[cfg(any(feature = "wasm", target_arch = "wasm32"))]`.
//! Exposes a thin, deterministic wrapper over [`InputEngine`] with zero OS,
//! filesystem, clock, or JS-runtime calls so a Web frontend can bind it via
//! `wasm-bindgen` or raw WASM exports without duplicating input logic.

use crate::{EventOutcome, InputConfig, InputEngine, InputEvent, InputSnapshot, ScriptMode};

/// Thin WASM-ready handle wrapping [`InputEngine`].
#[derive(Debug, Default)]
pub struct WasmInputSession {
    engine: InputEngine,
}

impl WasmInputSession {
    /// Construct a new session with default WanaKana-compatible configuration.
    pub fn new() -> Self {
        Self {
            engine: InputEngine::new(InputConfig::default()),
        }
    }

    /// Construct a new session with an explicit [`ScriptMode`].
    pub fn with_mode(mode: ScriptMode) -> Self {
        Self {
            engine: InputEngine::new(InputConfig {
                initial_mode: mode,
                ..InputConfig::default()
            }),
        }
    }

    /// Apply a typed [`InputEvent`] and return the updated snapshot and optional submission.
    pub fn apply(&mut self, event: InputEvent) -> EventOutcome {
        self.engine.apply(event)
    }

    /// Inspect current snapshot without mutating state.
    pub fn snapshot(&self) -> InputSnapshot {
        self.engine.snapshot()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_session_matches_native_engine() {
        let mut session = WasmInputSession::new();
        for ch in "kinou".chars() {
            session.apply(InputEvent::Key { ch });
        }
        let out = session.apply(InputEvent::Enter);
        assert_eq!(out.submitted.as_deref(), Some("きのう"));
        assert_eq!(session.snapshot().display, "");
    }
}
