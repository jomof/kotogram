use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use kg_store::{
    CommitInput, CommitStatus, EventStore, IncrementalEvents, ProfileProjection, StoreError,
    StoredEvent, request_fingerprint,
};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::engine::{EngineCommand, EngineError, SessionEngine};
use crate::protocol::{
    AdminClockAdvanceParams, AdminSrsInspectorParams, AttemptApplyParams, AttemptSubmitParams,
    ERR_IDEMPOTENCY_PAYLOAD_MISMATCH, ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND, ERR_NO_ACTIVE_PROMPT, ERR_PARSE, ERR_SESSION_REV_CONFLICT, ERR_STORE,
    ERR_UNAUTHORIZED, FeedbackSubmitParams, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse,
    METHOD_ADMIN_CLOCK_ADVANCE, METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_APPLY,
    METHOD_ATTEMPT_SUBMIT,
    METHOD_FEEDBACK_SUBMIT, METHOD_PLACEMENT_DISMISS_OFFER, METHOD_PLACEMENT_EXIT,
    METHOD_PLACEMENT_START, METHOD_PROFILE_BOOST_DAILY_NEW, METHOD_PROFILE_SUMMARY,
    METHOD_SESSION_FLUSH_BATCH, METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT, METHOD_SESSION_NEXT,
    METHOD_SESSION_PREFETCH_BATCH, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE,
    PlacementDismissOfferParams, PlacementExitParams, PlacementStartParams,
    ProfileBoostDailyNewParams, ProfileSummaryParams, SessionFlushBatchParams, SessionGiveUpParams,
    SessionHintParams, SessionMode, SessionNextParams, SessionPrefetchBatchParams,
    SessionResumeParams, SessionSetModeParams, is_valid_rpc_id,
};
use crate::trust::{AuthContext, Clock, reject_untrusted_client_fields};

const MAX_CACHED_PROFILE_EVENT_LOGS: usize = 64;

#[derive(Clone)]
struct CachedProfileEvents {
    events: Arc<Vec<StoredEvent>>,
    projection: Arc<ProfileProjection>,
    first_seq: u64,
    first_request_id: Uuid,
    last_seq: u64,
    last_request_id: Uuid,
    last_access: u64,
}

#[derive(Default)]
struct ProfileEventCache {
    entries: BTreeMap<String, CachedProfileEvents>,
    access_seq: u64,
}

impl ProfileEventCache {
    fn touch_seq(&mut self) -> u64 {
        self.access_seq = self.access_seq.saturating_add(1);
        self.access_seq
    }

    fn insert(
        &mut self,
        profile_id: String,
        events: Vec<StoredEvent>,
        projection: Option<Arc<ProfileProjection>>,
    ) -> (Arc<ProfileProjection>, Arc<Vec<StoredEvent>>) {
        let Some(first) = events.first() else {
            self.entries.remove(&profile_id);
            let proj = projection
                .unwrap_or_else(|| Arc::new(ProfileProjection::empty(profile_id)));
            return (proj, Arc::new(Vec::new()));
        };
        let last = events.last().expect("non-empty events");
        let first_seq = first.seq;
        let first_request_id = first.request_id;
        let last_seq = last.seq;
        let last_request_id = last.request_id;
        let proj = projection.unwrap_or_else(|| {
            let mut p = ProfileProjection::empty(&profile_id);
            for ev in &events {
                p.apply_event(ev);
            }
            Arc::new(p)
        });
        if !self.entries.contains_key(&profile_id)
            && self.entries.len() >= MAX_CACHED_PROFILE_EVENT_LOGS
            && let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_access)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&oldest_key);
        }
        let access = self.touch_seq();
        let events_arc = Arc::new(events);
        self.entries.insert(
            profile_id,
            CachedProfileEvents {
                events: Arc::clone(&events_arc),
                projection: Arc::clone(&proj),
                first_seq,
                first_request_id,
                last_seq,
                last_request_id,
                last_access: access,
            },
        );
        (proj, events_arc)
    }
}

/// Stateful JSON-RPC 2.0 dispatcher enforcing zero client trust, server-owned clock &
/// identity, optimistic `session_rev` concurrency, and UUID `request_id` idempotency.
pub struct RpcDispatcher<S, E, C> {
    store: S,
    engine: E,
    clock: C,
    admin_inspector_enabled: bool,
    virtual_clock_enabled: bool,
    strict_server: bool,
    event_cache: Mutex<ProfileEventCache>,
}

impl<S: EventStore, E: SessionEngine, C: Clock> RpcDispatcher<S, E, C> {
    pub fn new(store: S, engine: E, clock: C) -> Self {
        Self {
            store,
            engine,
            clock,
            admin_inspector_enabled: false,
            virtual_clock_enabled: false,
            strict_server: false,
            event_cache: Mutex::new(ProfileEventCache::default()),
        }
    }

    /// Enable the internal `admin.srs_inspector` RPC method (fail-closed by default).
    pub fn with_admin_inspector(mut self, enabled: bool) -> Self {
        self.admin_inspector_enabled = enabled;
        self
    }

    /// Enable the internal `admin.clock_advance` RPC method (fail-closed by default).
    pub fn with_virtual_clock(mut self, enabled: bool) -> Self {
        self.virtual_clock_enabled = enabled;
        self
    }

    /// Force `strict_server` mode and reject `session.prefetch_batch` / `session.flush_batch`.
    pub fn with_strict_server(mut self, strict: bool) -> Self {
        self.strict_server = strict;
        self
    }

    pub fn admin_inspector_enabled(&self) -> bool {
        self.admin_inspector_enabled
    }

    pub fn virtual_clock_enabled(&self) -> bool {
        self.virtual_clock_enabled
    }

    pub fn strict_server(&self) -> bool {
        self.strict_server
    }

    pub fn store(&self) -> &S {
        &self.store
    }

    pub fn engine(&self) -> &E {
        &self.engine
    }

    /// Parse and handle a single raw JSON-RPC 2.0 frame.
    /// Returns `None` only for valid JSON-RPC 2.0 notifications (requests without `id`).
    pub fn handle_raw(&self, auth: &AuthContext, raw: &str) -> Option<JsonRpcResponse> {
        let parsed: Value = match serde_json::from_str(raw) {
            Ok(v) => v,
            Err(err) => {
                return Some(JsonRpcResponse::err(
                    Value::Null,
                    ERR_PARSE,
                    format!("Parse error: {err}"),
                    None,
                ));
            }
        };

        let id_hint = parsed.get("id").filter(|v| is_valid_rpc_id(v)).cloned();
        let req: JsonRpcRequest = match serde_json::from_value(parsed) {
            Ok(r) => r,
            Err(err) => {
                return Some(JsonRpcResponse::err(
                    id_hint.unwrap_or(Value::Null),
                    ERR_INVALID_REQUEST,
                    format!("Invalid Request: {err}"),
                    None,
                ));
            }
        };

        let is_notification = req.id.is_none() && req.jsonrpc == JSONRPC_VERSION;
        let resp = self.handle_request(auth, req);
        if is_notification { None } else { Some(resp) }
    }

    /// Dispatch a parsed JSON-RPC 2.0 request using server-authenticated `auth`.
    pub fn handle_request(&self, auth: &AuthContext, req: JsonRpcRequest) -> JsonRpcResponse {
        if let Some(ref raw_id) = req.id
            && !is_valid_rpc_id(raw_id)
        {
            return JsonRpcResponse::err(
                Value::Null,
                ERR_INVALID_REQUEST,
                "Invalid Request: JSON-RPC id must be a string, number, or null",
                None,
            );
        }
        let id = req.id.clone().unwrap_or(Value::Null);

        if req.jsonrpc != JSONRPC_VERSION {
            return JsonRpcResponse::err(
                id,
                ERR_INVALID_REQUEST,
                format!(
                    "Unsupported jsonrpc version '{}'; expected '2.0'",
                    req.jsonrpc
                ),
                None,
            );
        }

        if auth.profile_id.trim().is_empty() {
            return JsonRpcResponse::err(
                id,
                ERR_INTERNAL,
                "Server AuthContext missing profile_id",
                None,
            );
        }

        let raw_params = req.params.unwrap_or_else(|| json!({}));

        // Zero-client-trust gate: reject client-supplied grades, clocks, answer keys, or IDs.
        if let Err(forbidden_field) = reject_untrusted_client_fields(&raw_params) {
            return JsonRpcResponse::err(
                id,
                ERR_INVALID_PARAMS,
                format!("Untrusted client-supplied field rejected: '{forbidden_field}'"),
                Some(json!({
                    "code": "UNTRUSTED_CLIENT_FIELD",
                    "field": forbidden_field,
                })),
            );
        }

        match req.method.as_str() {
            METHOD_SESSION_NEXT => {
                let p: SessionNextParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_SESSION_NEXT,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::SessionNext {
                        session_id: p.session_id.clone(),
                        mode: p.mode.unwrap_or(SessionMode::Practice),
                        activity_override: p.activity_override,
                    },
                )
            }

            METHOD_SESSION_SET_MODE => {
                let p: SessionSetModeParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_SESSION_SET_MODE,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::SessionSetActivityMode {
                        session_id: p.session_id.clone(),
                        activity_mode: p.activity_mode,
                    },
                )
            }

            METHOD_ATTEMPT_APPLY => {
                let p: AttemptApplyParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_ATTEMPT_APPLY,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::AttemptApply {
                        session_id: p.session_id.clone(),
                        input: p.input,
                    },
                )
            }

            METHOD_ATTEMPT_SUBMIT => {
                let p: AttemptSubmitParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_ATTEMPT_SUBMIT,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::AttemptSubmit {
                        session_id: p.session_id.clone(),
                        input: p.input,
                    },
                )
            }

            METHOD_SESSION_HINT => {
                let p: SessionHintParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_SESSION_HINT,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::SessionHint {
                        session_id: p.session_id.clone(),
                    },
                )
            }

            METHOD_SESSION_GIVE_UP => {
                let p: SessionGiveUpParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_SESSION_GIVE_UP,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::SessionGiveUp {
                        session_id: p.session_id.clone(),
                        move_on: p.move_on.unwrap_or(false),
                    },
                )
            }

            METHOD_FEEDBACK_SUBMIT => {
                let p: FeedbackSubmitParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                let (turn_id, prompt_id) = match (p.turn_id, p.prompt_id) {
                    (Some(_), Some(_)) => {
                        return JsonRpcResponse::err(
                            id,
                            ERR_INVALID_PARAMS,
                            "specify either turn_id or prompt_id, not both",
                            None,
                        );
                    }
                    (None, None) => {
                        return JsonRpcResponse::err(
                            id,
                            ERR_INVALID_PARAMS,
                            "turn_id or prompt_id is required",
                            None,
                        );
                    }
                    (Some(t), None) if t.trim().is_empty() => {
                        return JsonRpcResponse::err(
                            id,
                            ERR_INVALID_PARAMS,
                            "turn_id must not be empty",
                            None,
                        );
                    }
                    (None, Some(pid)) if pid.trim().is_empty() => {
                        return JsonRpcResponse::err(
                            id,
                            ERR_INVALID_PARAMS,
                            "prompt_id must not be empty",
                            None,
                        );
                    }
                    pair => pair,
                };
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_FEEDBACK_SUBMIT,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::FeedbackSubmit {
                        session_id: p.session_id.clone(),
                        turn_id,
                        prompt_id,
                        kind: p.kind,
                        note: p.note,
                    },
                )
            }

            METHOD_SESSION_RESUME => {
                let p: SessionResumeParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                if p.session_id.trim().is_empty() {
                    return JsonRpcResponse::err(
                        id,
                        ERR_INVALID_PARAMS,
                        "session_id must not be empty",
                        None,
                    );
                }
                match (
                    self.load_consistent_state(&auth.profile_id),
                    self.store.session_rev(&auth.profile_id, &p.session_id),
                ) {
                    (Ok((proj, events)), Ok(rev)) => {
                        let view = self.engine.build_resume_view_with_capabilities(
                            &proj,
                            &events,
                            &p.session_id,
                            rev,
                            self.clock.now_ms(),
                            p.client_capabilities.as_ref(),
                            self.strict_server,
                        );
                        JsonRpcResponse::ok(id, view)
                    }
                    (Err(err), _) | (_, Err(err)) => map_store_error(id, err),
                }
            }

            METHOD_PROFILE_SUMMARY => {
                let _: ProfileSummaryParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                match self.load_consistent_state(&auth.profile_id) {
                    Ok((proj, events)) => JsonRpcResponse::ok(
                        id,
                        self.engine.build_profile_summary_with_events(
                            &proj,
                            &events,
                            self.clock.now_ms(),
                        ),
                    ),
                    Err(err) => map_store_error(id, err),
                }
            }

            METHOD_PROFILE_BOOST_DAILY_NEW => {
                let p: ProfileBoostDailyNewParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                let delta = p.delta.unwrap_or(5).clamp(1, 20);
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_PROFILE_BOOST_DAILY_NEW,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::ProfileBoostDailyNew {
                        session_id: p.session_id.clone(),
                        delta,
                    },
                )
            }

            METHOD_PLACEMENT_START => {
                let p: PlacementStartParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_PLACEMENT_START,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::PlacementStart {
                        session_id: p.session_id.clone(),
                        confirm_rerun: p.confirm_rerun.unwrap_or(false),
                    },
                )
            }

            METHOD_PLACEMENT_DISMISS_OFFER => {
                let p: PlacementDismissOfferParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_PLACEMENT_DISMISS_OFFER,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::PlacementDismissOffer {
                        session_id: p.session_id.clone(),
                    },
                )
            }

            METHOD_PLACEMENT_EXIT => {
                let p: PlacementExitParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_PLACEMENT_EXIT,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::PlacementExit {
                        session_id: p.session_id.clone(),
                    },
                )
            }

            METHOD_SESSION_PREFETCH_BATCH => {
                let p: SessionPrefetchBatchParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                if self.strict_server {
                    return JsonRpcResponse::err(
                        id,
                        ERR_INVALID_PARAMS,
                        "wasm_batch is disabled under strict_server policy",
                        None,
                    );
                }
                let count = p.count.unwrap_or(4).clamp(1, 5);
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_SESSION_PREFETCH_BATCH,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::SessionPrefetchBatch {
                        session_id: p.session_id.clone(),
                        count,
                        after_batch_id: p.after_batch_id,
                    },
                )
            }

            METHOD_SESSION_FLUSH_BATCH => {
                let p: SessionFlushBatchParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                if self.strict_server {
                    return JsonRpcResponse::err(
                        id,
                        ERR_INVALID_PARAMS,
                        "wasm_batch is disabled under strict_server policy",
                        None,
                    );
                }
                if p.actions.is_empty() || p.actions.len() > 64 {
                    return JsonRpcResponse::err(
                        id,
                        ERR_INVALID_PARAMS,
                        "actions must contain between 1 and 64 entries",
                        None,
                    );
                }
                self.dispatch_mutating(
                    id,
                    auth,
                    METHOD_SESSION_FLUSH_BATCH,
                    &raw_params,
                    p.request_id,
                    p.session_rev,
                    &p.session_id,
                    EngineCommand::SessionFlushBatch {
                        session_id: p.session_id.clone(),
                        actions: p.actions,
                    },
                )
            }

            METHOD_ADMIN_SRS_INSPECTOR => {
                if !self.admin_inspector_enabled {
                    return JsonRpcResponse::err(
                        id,
                        ERR_UNAUTHORIZED,
                        "Admin SRS inspector is disabled",
                        None,
                    );
                }
                let p: AdminSrsInspectorParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                let session_id = match p.session_id {
                    Some(ref sid) if sid.trim().is_empty() => {
                        return JsonRpcResponse::err(
                            id,
                            ERR_INVALID_PARAMS,
                            "session_id must not be empty",
                            None,
                        );
                    }
                    Some(sid) => sid.trim().to_owned(),
                    None => "local-main".to_owned(),
                };
                match self.load_consistent_state(&auth.profile_id) {
                    Ok((proj, events)) => {
                        match self.engine.build_admin_srs_inspector(
                            &proj,
                            &events,
                            &session_id,
                            self.clock.now_ms(),
                        ) {
                            Some(payload) => JsonRpcResponse::ok(id, payload),
                            None => JsonRpcResponse::err(
                                id,
                                ERR_METHOD_NOT_FOUND,
                                "Admin SRS inspector unavailable for current engine",
                                None,
                            ),
                        }
                    }
                    Err(err) => map_store_error(id, err),
                }
            }

            METHOD_ADMIN_CLOCK_ADVANCE => {
                if !self.virtual_clock_enabled {
                    return JsonRpcResponse::err(
                        id,
                        ERR_UNAUTHORIZED,
                        "Virtual clock is disabled",
                        None,
                    );
                }
                let p: AdminClockAdvanceParams = match parse_params(&raw_params) {
                    Ok(v) => v,
                    Err(e) => return e.into_response(id),
                };
                match self.clock.advance_virtual_ms(p.target_unix_ms) {
                    Ok(now_ms) => JsonRpcResponse::ok(id, json!({ "now_ms": now_ms })),
                    Err(msg) => JsonRpcResponse::err(id, ERR_INVALID_PARAMS, msg, None),
                }
            }

            other => JsonRpcResponse::err(
                id,
                ERR_METHOD_NOT_FOUND,
                format!("Method not found: '{other}'"),
                None,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_mutating(
        &self,
        id: Value,
        auth: &AuthContext,
        method: &str,
        raw_params: &Value,
        request_id: Uuid,
        expected_session_rev: u64,
        session_id: &str,
        cmd: EngineCommand,
    ) -> JsonRpcResponse {
        if session_id.trim().is_empty() {
            return JsonRpcResponse::err(
                id,
                ERR_INVALID_PARAMS,
                "session_id must not be empty",
                None,
            );
        }

        let req_hash = request_fingerprint(method, raw_params);

        // Check idempotency before running the engine so retries of terminal transitions
        // (e.g. attempt.submit / session.give_up) replay cleanly even after the active
        // prompt has been cleared and session_rev has advanced.
        if let Some(resp) =
            self.check_idempotency(&id, &auth.profile_id, request_id, method, &req_hash)
        {
            return resp;
        }

        // Check session_rev before running the engine to avoid misleading engine errors
        // on stale tabs; re-check idempotency on mismatch in case a duplicate committed
        // concurrently between the two reads.
        let current_rev = match self.store.session_rev(&auth.profile_id, session_id) {
            Ok(r) => r,
            Err(err) => return map_store_error(id, err),
        };
        if current_rev != expected_session_rev {
            if let Some(resp) =
                self.check_idempotency(&id, &auth.profile_id, request_id, method, &req_hash)
            {
                return resp;
            }
            return map_store_error(
                id,
                StoreError::SessionRevConflict {
                    expected: expected_session_rev,
                    actual: current_rev,
                },
            );
        }

        // Evaluate the pure engine with a consistent projection/event snapshot and server clock.
        let (projection, events) = match self.load_consistent_state(&auth.profile_id) {
            Ok(state) => state,
            Err(err) => return map_store_error(id, err),
        };
        let server_ts_ms = self.clock.now_ms();
        let Some(next_rev) = current_rev.checked_add(1) else {
            return JsonRpcResponse::err(id, ERR_INTERNAL, "session_rev overflow", None);
        };
        let output = match self.engine.evaluate_with_events(
            &projection,
            &events,
            request_id,
            &cmd,
            next_rev,
            server_ts_ms,
        ) {
            Ok(o) => o,
            Err(engine_err) => {
                if let Some(resp) =
                    self.check_idempotency(&id, &auth.profile_id, request_id, method, &req_hash)
                {
                    return resp;
                }
                return match engine_err {
                    EngineError::NoActivePrompt { session_id } => {
                        match self.store.session_rev(&auth.profile_id, &session_id) {
                            Ok(actual) if actual != expected_session_rev => map_store_error(
                                id,
                                StoreError::SessionRevConflict {
                                    expected: expected_session_rev,
                                    actual,
                                },
                            ),
                            Ok(_) => JsonRpcResponse::err(
                                id,
                                ERR_NO_ACTIVE_PROMPT,
                                format!(
                                    "No active prompt in session '{session_id}'; call session.next first"
                                ),
                                Some(json!({
                                    "code": "NO_ACTIVE_PROMPT",
                                    "session_id": session_id,
                                })),
                            ),
                            Err(err) => map_store_error(id, err),
                        }
                    }
                    EngineError::InvalidInput(msg) => {
                        JsonRpcResponse::err(id, ERR_INVALID_PARAMS, msg, None)
                    }
                };
            }
        };

        // Atomically commit inside the event store, re-checking idempotency and
        // session_rev inside the write transaction against concurrent races.
        let commit_input = CommitInput {
            profile_id: auth.profile_id.clone(),
            session_id: session_id.to_owned(),
            request_id,
            method: method.to_owned(),
            request_hash: req_hash,
            expected_session_rev,
            server_timestamp_ms: server_ts_ms,
            content_edition: output.content_edition,
            events: output.events,
            response_json: output.view,
        };

        match self.store.commit_command(commit_input) {
            Ok(outcome) => {
                let replayed = outcome.status == CommitStatus::IdempotentReplay;
                attach_replay_meta(id, outcome.response_json, replayed)
            }
            Err(err) => map_store_error(id, err),
        }
    }
    fn load_consistent_state(
        &self,
        profile_id: &str,
    ) -> Result<(Arc<ProfileProjection>, Arc<Vec<StoredEvent>>), StoreError> {
        if !self.store.supports_projection_cache() {
            let proj = Arc::new(self.store.load_projection(profile_id)?);
            let events =
                self.load_consistent_events_with_proj(profile_id, proj.last_event_seq, Some(Arc::clone(&proj)))?;
            return Ok((proj, events));
        }

        let (expected_first, expected_last) = {
            let guard = self.event_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = guard.entries.get(profile_id) {
                (
                    Some((entry.first_seq, entry.first_request_id)),
                    Some((entry.last_seq, entry.last_request_id)),
                )
            } else {
                (None, None)
            }
        };

        let (last_event_seq, inc) = self.store.read_latest_events_incremental(
            profile_id,
            expected_first,
            expected_last,
        )?;
        if last_event_seq == 0 {
            self.event_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entries
                .remove(profile_id);
            return Ok((
                Arc::new(ProfileProjection::empty(profile_id)),
                Arc::new(Vec::new()),
            ));
        }

        match inc {
            IncrementalEvents::Append(delta) => {
                let mut guard = self.event_cache.lock().unwrap_or_else(|e| e.into_inner());
                let access = guard.touch_seq();
                if let Some(entry) = guard.entries.get_mut(profile_id)
                    && expected_first == Some((entry.first_seq, entry.first_request_id))
                    && expected_last == Some((entry.last_seq, entry.last_request_id))
                {
                    if !delta.is_empty() {
                        let proj = Arc::make_mut(&mut entry.projection);
                        for ev in &delta {
                            proj.apply_event(ev);
                        }
                        let vec = Arc::make_mut(&mut entry.events);
                        vec.extend(delta);
                        if let Some(last) = vec.last() {
                            entry.last_seq = last.seq;
                            entry.last_request_id = last.request_id;
                        }
                    }
                    entry.last_access = access;
                    return Ok((
                        Arc::clone(&entry.projection),
                        Arc::clone(&entry.events),
                    ));
                }
                drop(guard);
                let IncrementalEvents::Reset(events) =
                    self.store
                        .read_events_incremental(profile_id, None, None, last_event_seq)?
                else {
                    unreachable!("None expected keys always return IncrementalEvents::Reset");
                };
                let mut guard = self.event_cache.lock().unwrap_or_else(|e| e.into_inner());
                Ok(guard.insert(profile_id.to_owned(), events, None))
            }
            IncrementalEvents::Reset(events) => {
                let mut guard = self.event_cache.lock().unwrap_or_else(|e| e.into_inner());
                Ok(guard.insert(profile_id.to_owned(), events, None))
            }
        }
    }

    fn load_consistent_events_with_proj(
        &self,
        profile_id: &str,
        last_event_seq: u64,
        external_proj: Option<Arc<ProfileProjection>>,
    ) -> Result<Arc<Vec<StoredEvent>>, StoreError> {
        if last_event_seq == 0 {
            self.event_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entries
                .remove(profile_id);
            return Ok(Arc::new(Vec::new()));
        }

        let (expected_first, expected_last) = {
            let guard = self.event_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = guard.entries.get(profile_id)
                && entry.last_seq <= last_event_seq
            {
                (
                    Some((entry.first_seq, entry.first_request_id)),
                    Some((entry.last_seq, entry.last_request_id)),
                )
            } else {
                (None, None)
            }
        };

        match self.store.read_events_incremental(
            profile_id,
            expected_first,
            expected_last,
            last_event_seq,
        )? {
            IncrementalEvents::Append(delta) => {
                let mut guard = self.event_cache.lock().unwrap_or_else(|e| e.into_inner());
                let access = guard.touch_seq();
                if let Some(entry) = guard.entries.get_mut(profile_id)
                    && expected_first == Some((entry.first_seq, entry.first_request_id))
                    && expected_last == Some((entry.last_seq, entry.last_request_id))
                {
                    if let Some(proj) = external_proj {
                        entry.projection = proj;
                    } else if !delta.is_empty() {
                        let proj = Arc::make_mut(&mut entry.projection);
                        for ev in &delta {
                            proj.apply_event(ev);
                        }
                    }
                    if !delta.is_empty() {
                        let vec = Arc::make_mut(&mut entry.events);
                        vec.extend(delta);
                        if let Some(last) = vec.last() {
                            entry.last_seq = last.seq;
                            entry.last_request_id = last.request_id;
                        }
                    }
                    entry.last_access = access;
                    return Ok(Arc::clone(&entry.events));
                }
                drop(guard);
                // Another thread modified the cache concurrently; fall back to a clean full read.
                let IncrementalEvents::Reset(events) =
                    self.store
                        .read_events_incremental(profile_id, None, None, last_event_seq)?
                else {
                    unreachable!("None expected keys always return IncrementalEvents::Reset");
                };
                let mut guard = self.event_cache.lock().unwrap_or_else(|e| e.into_inner());
                Ok(guard.insert(profile_id.to_owned(), events, external_proj).1)
            }
            IncrementalEvents::Reset(events) => {
                let mut guard = self.event_cache.lock().unwrap_or_else(|e| e.into_inner());
                Ok(guard.insert(profile_id.to_owned(), events, external_proj).1)
            }
        }
    }

    fn check_idempotency(
        &self,
        id: &Value,
        profile_id: &str,
        request_id: Uuid,
        method: &str,
        req_hash: &str,
    ) -> Option<JsonRpcResponse> {
        match self
            .store
            .lookup_idempotency(profile_id, request_id, method, req_hash)
        {
            Ok(Some(replayed)) => {
                Some(attach_replay_meta(id.clone(), replayed.response_json, true))
            }
            Ok(None) => None,
            Err(err) => Some(map_store_error(id.clone(), err)),
        }
    }
}

fn attach_replay_meta(id: Value, mut payload: Value, idempotent_replay: bool) -> JsonRpcResponse {
    if let Value::Object(ref mut map) = payload {
        map.insert(
            "idempotent_replay".to_owned(),
            Value::Bool(idempotent_replay),
        );
    }
    JsonRpcResponse::ok(id, payload)
}

struct ParamParseError(String);

impl ParamParseError {
    fn into_response(self, id: Value) -> JsonRpcResponse {
        JsonRpcResponse::err(
            id,
            ERR_INVALID_PARAMS,
            format!("Invalid params: {}", self.0),
            None,
        )
    }
}

fn parse_params<T: DeserializeOwned>(raw: &Value) -> Result<T, ParamParseError> {
    serde_json::from_value(raw.clone()).map_err(|e| ParamParseError(e.to_string()))
}

fn map_store_error(id: Value, err: StoreError) -> JsonRpcResponse {
    match err {
        StoreError::SessionRevConflict { expected, actual } => JsonRpcResponse::err(
            id,
            ERR_SESSION_REV_CONFLICT,
            format!("Session revision conflict: expected {expected}, actual {actual}"),
            Some(json!({
                "code": "SESSION_REV_CONFLICT",
                "expected_session_rev": expected,
                "actual_session_rev": actual,
            })),
        ),
        StoreError::IdempotencyPayloadMismatch { request_id } => JsonRpcResponse::err(
            id,
            ERR_IDEMPOTENCY_PAYLOAD_MISMATCH,
            format!("request_id {request_id} was already used with a different method or payload"),
            Some(json!({
                "code": "IDEMPOTENCY_PAYLOAD_MISMATCH",
                "request_id": request_id,
            })),
        ),
        other => JsonRpcResponse::err(id, ERR_STORE, other.to_string(), None),
    }
}
