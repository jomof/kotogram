use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

/// Server-owned caller identity bound by the transport layer (never supplied by client params).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthContext {
    pub profile_id: String,
}

impl AuthContext {
    pub fn new(profile_id: impl Into<String>) -> Self {
        Self {
            profile_id: profile_id.into(),
        }
    }
}

/// Server-owned clock abstraction so production uses wall time while tests and
/// virtual-clock self-play inject deterministic timestamps.
pub trait Clock: Send + Sync {
    fn now_ms(&self) -> i64;

    /// Advance a virtual clock monotonically to `target_ms`.
    /// Default fails closed so production `SystemClock` and non-virtual clocks reject advances.
    fn advance_virtual_ms(&self, _target_ms: i64) -> Result<i64, &'static str> {
        Err("virtual clock is disabled")
    }
}

/// Real wall-clock implementation.
#[derive(Debug, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    }
}

/// Deterministic controllable clock for unit tests and virtual-clock self-play.
#[derive(Debug)]
pub struct FixedClock {
    now_ms: AtomicI64,
}

impl FixedClock {
    pub fn new(initial_ms: i64) -> Self {
        Self {
            now_ms: AtomicI64::new(initial_ms),
        }
    }

    pub fn advance_ms(&self, delta_ms: i64) -> i64 {
        self.now_ms.fetch_add(delta_ms, Ordering::SeqCst) + delta_ms
    }

    pub fn set_ms(&self, ms: i64) {
        self.now_ms.store(ms, Ordering::SeqCst);
    }
}

impl Clock for FixedClock {
    fn now_ms(&self) -> i64 {
        self.now_ms.load(Ordering::SeqCst)
    }

    fn advance_virtual_ms(&self, target_ms: i64) -> Result<i64, &'static str> {
        if target_ms < 0 {
            return Err("virtual clock must be non-negative");
        }
        loop {
            let current = self.now_ms.load(Ordering::SeqCst);
            if target_ms < current {
                return Err("virtual clock cannot move backwards");
            }
            if self
                .now_ms
                .compare_exchange(current, target_ms, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return Ok(target_ms);
            }
        }
    }
}

/// Field names that violate Kotogram's zero-client-trust invariant.
/// Clients may never submit grades, clocks, answer keys, evidence records, or spoofed identities.
pub const FORBIDDEN_CLIENT_FIELDS: &[&str] = &[
    "grade",
    "is_correct",
    "correct",
    "score",
    "xp",
    "level",
    "clock",
    "now",
    "timestamp",
    "timestamp_ms",
    "client_time",
    "server_timestamp_ms",
    "answer_key",
    "answer_keys",
    "expected_answer",
    "expected_tokens",
    "expected",
    "evidence",
    "evidence_kind",
    "srs_interval",
    "stability",
    "difficulty",
    "mastered",
    "profile_id",
    "tenant_id",
    "auth_token",
];

/// Recursively scan a JSON `params` payload and reject any forbidden client-supplied trust field.
pub fn reject_untrusted_client_fields(value: &Value) -> Result<(), String> {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let lower = key.to_ascii_lowercase();
                if FORBIDDEN_CLIENT_FIELDS.contains(&lower.as_str()) {
                    return Err(key.clone());
                }
                reject_untrusted_client_fields(child)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                reject_untrusted_client_fields(item)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Constant-time equality comparison for bearer / sidecar tokens.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
