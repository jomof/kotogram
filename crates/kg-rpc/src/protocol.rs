use kg_contracts::StudyActivityMode;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use uuid::Uuid;

pub const JSONRPC_VERSION: &str = "2.0";

// Standard JSON-RPC 2.0 error codes.
pub const ERR_PARSE: i32 = -32700;
pub const ERR_INVALID_REQUEST: i32 = -32600;
pub const ERR_METHOD_NOT_FOUND: i32 = -32601;
pub const ERR_INVALID_PARAMS: i32 = -32602;
pub const ERR_INTERNAL: i32 = -32603;

// Kotogram application error codes (-32000..-32099).
pub const ERR_SESSION_REV_CONFLICT: i32 = -32001;
pub const ERR_IDEMPOTENCY_PAYLOAD_MISMATCH: i32 = -32002;
pub const ERR_UNAUTHORIZED: i32 = -32003;
pub const ERR_NO_ACTIVE_PROMPT: i32 = -32004;
pub const ERR_STORE: i32 = -32005;

// Minimum JSON-RPC 2.0 surface defined in Kotogram-plan.md §8.
pub const METHOD_SESSION_NEXT: &str = "session.next";
pub const METHOD_ATTEMPT_APPLY: &str = "attempt.apply";
pub const METHOD_ATTEMPT_SUBMIT: &str = "attempt.submit";
pub const METHOD_SESSION_HINT: &str = "session.hint";
pub const METHOD_SESSION_GIVE_UP: &str = "session.give_up";
pub const METHOD_SESSION_RESUME: &str = "session.resume";
pub const METHOD_SESSION_SET_MODE: &str = "session.set_mode";
pub const METHOD_FEEDBACK_SUBMIT: &str = "feedback.submit";
pub const METHOD_PROFILE_SUMMARY: &str = "profile.summary";
pub const METHOD_PROFILE_BOOST_DAILY_NEW: &str = "profile.boost_daily_new";
/// Placement lifecycle RPCs, also listed in [`SUPPORTED_METHODS`] and the sidecar's
/// `ALLOWED_RPC_METHODS`.
pub const METHOD_PLACEMENT_START: &str = "placement.start";
pub const METHOD_PLACEMENT_DISMISS_OFFER: &str = "placement.dismiss_offer";
pub const METHOD_PLACEMENT_EXIT: &str = "placement.exit";
pub const METHOD_SESSION_PREFETCH_BATCH: &str = "session.prefetch_batch";
pub const METHOD_SESSION_FLUSH_BATCH: &str = "session.flush_batch";
/// Internal admin-only method; intentionally excluded from [`SUPPORTED_METHODS`]
/// and sidecar `ALLOWED_RPC_METHODS` so `/api/rpc` never exposes it.
pub const METHOD_ADMIN_SRS_INSPECTOR: &str = "admin.srs_inspector";
/// Internal playtest-only monotonic virtual clock advance; excluded from [`SUPPORTED_METHODS`]
/// and sidecar `ALLOWED_RPC_METHODS`, and fail-closed unless `kg rpc --virtual-clock-ms` is set.
pub const METHOD_ADMIN_CLOCK_ADVANCE: &str = "admin.clock_advance";

pub const PLACEMENT_METHODS: &[&str] = &[
    METHOD_PLACEMENT_START,
    METHOD_PLACEMENT_DISMISS_OFFER,
    METHOD_PLACEMENT_EXIT,
    METHOD_SESSION_PREFETCH_BATCH,
    METHOD_SESSION_FLUSH_BATCH,
];

pub const SUPPORTED_METHODS: &[&str] = &[
    METHOD_SESSION_NEXT,
    METHOD_ATTEMPT_APPLY,
    METHOD_ATTEMPT_SUBMIT,
    METHOD_SESSION_HINT,
    METHOD_SESSION_GIVE_UP,
    METHOD_SESSION_RESUME,
    METHOD_SESSION_SET_MODE,
    METHOD_FEEDBACK_SUBMIT,
    METHOD_PROFILE_SUMMARY,
    METHOD_PROFILE_BOOST_DAILY_NEW,
    METHOD_PLACEMENT_START,
    METHOD_PLACEMENT_DISMISS_OFFER,
    METHOD_PLACEMENT_EXIT,
    METHOD_SESSION_PREFETCH_BATCH,
    METHOD_SESSION_FLUSH_BATCH,
];

/// Inbound JSON-RPC 2.0 request envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_present_id"
    )]
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
}

/// JSON-RPC 2.0 restricts `id` (when present) to string, number, or null.
pub(crate) fn is_valid_rpc_id(value: &Value) -> bool {
    matches!(value, Value::Null | Value::String(_) | Value::Number(_))
}

fn deserialize_present_id<'de, D>(deserializer: D) -> Result<Option<Value>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    if is_valid_rpc_id(&value) {
        Ok(Some(value))
    } else {
        Err(serde::de::Error::custom(
            "JSON-RPC id must be a string, number, or null",
        ))
    }
}

/// Outbound JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Outbound JSON-RPC 2.0 response envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

impl JsonRpcResponse {
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: Value, code: i32, message: impl Into<String>, data: Option<Value>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data,
            }),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    Practice,
    Review,
    Consolidation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedbackKind {
    UnseenAltChallenge,
    BugReport,
    UxNote,
}

impl FeedbackKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UnseenAltChallenge => "unseen_alt_challenge",
            Self::BugReport => "bug_report",
            Self::UxNote => "ux_note",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionNextParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
    #[serde(default)]
    pub mode: Option<SessionMode>,
    #[serde(default)]
    pub activity_override: Option<StudyActivityMode>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionSetModeParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
    pub activity_mode: StudyActivityMode,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptApplyParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
    pub input: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptSubmitParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
    #[serde(default)]
    pub input: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionHintParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionGiveUpParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
    #[serde(default)]
    pub move_on: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientGradingMode {
    #[default]
    StrictServer,
    WasmBatch,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientCapabilities {
    #[serde(default)]
    pub client_grading: Option<ClientGradingMode>,
    #[serde(default)]
    pub wasm_abi: Option<String>,
    #[serde(default)]
    pub max_batch_size: Option<u32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionResumeParams {
    pub session_id: String,
    #[serde(default)]
    pub client_capabilities: Option<ClientCapabilities>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionPrefetchBatchParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
    #[serde(default)]
    pub count: Option<u32>,
    #[serde(default)]
    pub after_batch_id: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlushActionKind {
    #[serde(rename = "attempt.submit")]
    AttemptSubmit,
    #[serde(rename = "session.hint")]
    SessionHint,
    #[serde(rename = "session.give_up")]
    SessionGiveUp,
    #[serde(rename = "feedback.submit")]
    FeedbackSubmit,
}

impl FlushActionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AttemptSubmit => METHOD_ATTEMPT_SUBMIT,
            Self::SessionHint => METHOD_SESSION_HINT,
            Self::SessionGiveUp => METHOD_SESSION_GIVE_UP,
            Self::FeedbackSubmit => METHOD_FEEDBACK_SUBMIT,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            METHOD_ATTEMPT_SUBMIT => Some(Self::AttemptSubmit),
            METHOD_SESSION_HINT => Some(Self::SessionHint),
            METHOD_SESSION_GIVE_UP => Some(Self::SessionGiveUp),
            METHOD_FEEDBACK_SUBMIT => Some(Self::FeedbackSubmit),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlushBatchAction {
    pub action_request_id: Uuid,
    pub batch_id: String,
    pub card_idx: usize,
    pub prompt_id: String,
    pub method: String,
    #[serde(default)]
    pub input: Option<String>,
    #[serde(default)]
    pub kind: Option<FeedbackKind>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub move_on: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionFlushBatchParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
    pub actions: Vec<FlushBatchAction>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeedbackSubmitParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
    #[serde(default)]
    pub turn_id: Option<String>,
    #[serde(default)]
    pub prompt_id: Option<String>,
    pub kind: FeedbackKind,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub move_on: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileSummaryParams {}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileBoostDailyNewParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
    #[serde(default)]
    pub delta: Option<u32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdminSrsInspectorParams {
    #[serde(default)]
    pub session_id: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdminClockAdvanceParams {
    pub target_unix_ms: i64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementStartParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
    #[serde(default)]
    pub confirm_rerun: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementDismissOfferParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementExitParams {
    pub request_id: Uuid,
    pub session_rev: u64,
    pub session_id: String,
}
