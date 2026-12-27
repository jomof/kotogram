use std::io::{self, BufRead, Write};

use kg_store::EventStore;

use crate::dispatcher::RpcDispatcher;
use crate::engine::SessionEngine;
use crate::protocol::{ERR_INVALID_REQUEST, JsonRpcResponse};
use crate::trust::{AuthContext, Clock};

/// Maximum single NDJSON request line accepted over stdio (1 MiB).
pub const MAX_STDIO_LINE_BYTES: usize = 1024 * 1024;

/// Serve newline-delimited JSON-RPC 2.0 requests from `reader` and write responses to `writer`.
///
/// Designed for `kg rpc` (spawned by the Jetski/Antigravity sidecar bridge or local tooling).
/// Flushes after every line and terminates cleanly on EOF.
pub fn serve_stdio<S, E, C, R, W>(
    dispatcher: &RpcDispatcher<S, E, C>,
    auth: &AuthContext,
    mut reader: R,
    mut writer: W,
) -> io::Result<()>
where
    S: EventStore,
    E: SessionEngine,
    C: Clock,
    R: BufRead,
    W: Write,
{
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = read_bounded_line(&mut reader, &mut buf, MAX_STDIO_LINE_BYTES)?;
        if n == 0 {
            break; // Clean EOF
        }

        if buf.len() > MAX_STDIO_LINE_BYTES {
            let err = JsonRpcResponse::err(
                serde_json::Value::Null,
                ERR_INVALID_REQUEST,
                format!("Request frame exceeds {MAX_STDIO_LINE_BYTES} byte limit"),
                None,
            );
            writeln!(
                writer,
                "{}",
                serde_json::to_string(&err).unwrap_or_default()
            )?;
            writer.flush()?;
            continue;
        }

        let line = match std::str::from_utf8(&buf) {
            Ok(s) => s.trim(),
            Err(_) => {
                let err = JsonRpcResponse::err(
                    serde_json::Value::Null,
                    ERR_INVALID_REQUEST,
                    "Request line is not valid UTF-8",
                    None,
                );
                writeln!(
                    writer,
                    "{}",
                    serde_json::to_string(&err).unwrap_or_default()
                )?;
                writer.flush()?;
                continue;
            }
        };

        if line.is_empty() {
            continue;
        }

        if let Some(response) = dispatcher.handle_raw(auth, line) {
            let encoded = serde_json::to_string(&response)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            writeln!(writer, "{encoded}")?;
            writer.flush()?;
        }
    }

    Ok(())
}

/// Read up to `'\n'` while capping memory growth if a peer sends an oversized line.
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> io::Result<usize> {
    let mut total = 0usize;
    loop {
        let available = match reader.fill_buf() {
            Ok(buf) => buf,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if available.is_empty() {
            return Ok(total);
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let slice = &available[..=pos];
            if out.len() <= max_bytes {
                let take = slice.len().min(max_bytes + 1 - out.len());
                out.extend_from_slice(&slice[..take]);
            }
            let consumed = pos + 1;
            reader.consume(consumed);
            total = total.saturating_add(consumed);
            return Ok(total);
        } else {
            let len = available.len();
            if out.len() <= max_bytes {
                let take = len.min(max_bytes + 1 - out.len());
                out.extend_from_slice(&available[..take]);
            }
            reader.consume(len);
            total = total.saturating_add(len);
        }
    }
}
