use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use crate::{ContractError, RequestId, SessionRev};

/// Required JSON-RPC protocol version string.
pub const JSONRPC_VERSION: &str = "2.0";

/// Minimum JSON-RPC 2.0 method names (Plan §8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RpcMethod {
    #[serde(rename = "session.next")]
    SessionNext,
    #[serde(rename = "attempt.apply")]
    AttemptApply,
    #[serde(rename = "attempt.submit")]
    AttemptSubmit,
    #[serde(rename = "session.hint")]
    SessionHint,
    #[serde(rename = "session.give_up")]
    SessionGiveUp,
    #[serde(rename = "session.resume")]
    SessionResume,
    #[serde(rename = "session.set_mode")]
    SessionSetMode,
    #[serde(rename = "feedback.submit")]
    FeedbackSubmit,
    #[serde(rename = "profile.summary")]
    ProfileSummary,
}

impl RpcMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SessionNext => "session.next",
            Self::AttemptApply => "attempt.apply",
            Self::AttemptSubmit => "attempt.submit",
            Self::SessionHint => "session.hint",
            Self::SessionGiveUp => "session.give_up",
            Self::SessionResume => "session.resume",
            Self::SessionSetMode => "session.set_mode",
            Self::FeedbackSubmit => "feedback.submit",
            Self::ProfileSummary => "profile.summary",
        }
    }

    pub fn is_mutating(self) -> bool {
        !matches!(self, Self::ProfileSummary)
    }
}

/// JSON-RPC 2.0 transport-level request/response correlation identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum JsonRpcId {
    String(String),
    Number(i64),
    Null,
}

/// Zero-sized wire-format marker enforcing `"jsonrpc": "2.0"` during serde
/// serialization and deserialization (not a manual `#[non_exhaustive]` field).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct JsonRpcVersion;

fn serialize_jsonrpc_version<S: Serializer>(_: &JsonRpcVersion, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str(JSONRPC_VERSION)
}

fn deserialize_jsonrpc_version<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<JsonRpcVersion, D::Error> {
    let actual = String::deserialize(d)?;
    if actual != JSONRPC_VERSION {
        return Err(serde::de::Error::custom(
            ContractError::InvalidJsonRpcVersion {
                expected: JSONRPC_VERSION,
                actual,
            },
        ));
    }
    Ok(JsonRpcVersion)
}

/// Required metadata on every mutating JSON-RPC request `params` object (Plan §8).
///
/// Kept inside `params` (rather than top-level) to preserve strict JSON-RPC 2.0
/// compliance alongside the transport-level `id` field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationParams<P> {
    pub request_id: RequestId,
    pub session_rev: SessionRev,
    #[serde(flatten)]
    pub payload: P,
}

/// Strict JSON-RPC 2.0 request envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonRpcRequest<P = Value> {
    #[serde(
        rename = "jsonrpc",
        serialize_with = "serialize_jsonrpc_version",
        deserialize_with = "deserialize_jsonrpc_version"
    )]
    version: JsonRpcVersion,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<JsonRpcId>,
    pub method: RpcMethod,
    pub params: P,
}

impl<P> JsonRpcRequest<P> {
    pub fn new(id: JsonRpcId, method: RpcMethod, params: P) -> Self {
        Self {
            version: JsonRpcVersion,
            id: Some(id),
            method,
            params,
        }
    }

    pub fn notification(method: RpcMethod, params: P) -> Self {
        Self {
            version: JsonRpcVersion,
            id: None,
            method,
            params,
        }
    }
}

/// Standard and Kotogram-specific JSON-RPC 2.0 error codes.
pub struct RpcErrorCode;

impl RpcErrorCode {
    pub const PARSE_ERROR: i32 = -32700;
    pub const INVALID_REQUEST: i32 = -32600;
    pub const METHOD_NOT_FOUND: i32 = -32601;
    pub const INVALID_PARAMS: i32 = -32602;
    pub const INTERNAL_ERROR: i32 = -32603;
    /// Optimistic concurrency conflict: client `session_rev` does not match server `session_rev`.
    pub const SESSION_REV_CONFLICT: i32 = -32001;
    /// Idempotency conflict: same `request_id` reused with different command payload.
    pub const IDEMPOTENCY_CONFLICT: i32 = -32002;
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Mutating/read result payload carrying echoed `request_id` and authoritative `session_rev`
/// inside JSON-RPC 2.0's `result` member.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RpcResult<T> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<RequestId>,
    pub session_rev: SessionRev,
    pub replayed: bool,
    pub data: T,
}

/// Mutually exclusive JSON-RPC 2.0 response outcome (`result` XOR `error`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JsonRpcOutcome<R> {
    Result(R),
    Error(JsonRpcError),
}

/// Strict JSON-RPC 2.0 response envelope enforcing `result` XOR `error` and
/// rejecting unknown top-level members.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct JsonRpcResponse<R = Value> {
    #[serde(rename = "jsonrpc", serialize_with = "serialize_jsonrpc_version")]
    version: JsonRpcVersion,
    pub id: JsonRpcId,
    #[serde(flatten)]
    pub outcome: JsonRpcOutcome<R>,
}

fn deserialize_present_some<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "R: Deserialize<'de>"))]
struct RawJsonRpcResponse<R> {
    jsonrpc: String,
    id: JsonRpcId,
    #[serde(default, deserialize_with = "deserialize_present_some")]
    result: Option<R>,
    #[serde(default, deserialize_with = "deserialize_present_some")]
    error: Option<JsonRpcError>,
}

impl<'de, R: Deserialize<'de>> Deserialize<'de> for JsonRpcResponse<R> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = RawJsonRpcResponse::<R>::deserialize(d)?;
        if raw.jsonrpc != JSONRPC_VERSION {
            return Err(serde::de::Error::custom(
                ContractError::InvalidJsonRpcVersion {
                    expected: JSONRPC_VERSION,
                    actual: raw.jsonrpc,
                },
            ));
        }
        let outcome = match (raw.result, raw.error) {
            (Some(r), None) => JsonRpcOutcome::Result(r),
            (None, Some(e)) => JsonRpcOutcome::Error(e),
            (Some(_), Some(_)) => {
                return Err(serde::de::Error::custom(
                    "JSON-RPC 2.0 response must not contain both `result` and `error`",
                ));
            }
            (None, None) => {
                return Err(serde::de::Error::custom(
                    "JSON-RPC 2.0 response must contain either `result` or `error`",
                ));
            }
        };
        Ok(Self {
            version: JsonRpcVersion,
            id: raw.id,
            outcome,
        })
    }
}

impl<R> JsonRpcResponse<R> {
    pub fn ok(id: JsonRpcId, result: R) -> Self {
        Self {
            version: JsonRpcVersion,
            id,
            outcome: JsonRpcOutcome::Result(result),
        }
    }

    pub fn err(id: JsonRpcId, error: JsonRpcError) -> Self {
        Self {
            version: JsonRpcVersion,
            id,
            outcome: JsonRpcOutcome::Error(error),
        }
    }

    pub fn is_ok(&self) -> bool {
        matches!(self.outcome, JsonRpcOutcome::Result(_))
    }
}
