//! Pure-Rust WanaKana-compatible romaji-to-kana input state machine.
//!
//! Designed for identical behavior in terminal CLIs and WebAssembly (WASM)
//! frontends with zero JavaScript, filesystem, network, or wall-clock
//! dependencies.
//!
//! # Documented Scope
//! Implements documented WanaKana/Japanese IME behaviors covered by golden
//! keystroke transcripts:
//! - `n` / `nn` / `n'` nasal disambiguation and trailing single `n` on `Enter`
//! - Doubled consonants (`っ`/`ッ`), including `tch` and `cch`
//! - Yoon contractions (`kya`, `sha`/`sya`, `cha`/`tya`/`cya`, `ja`/`jya`/`zya`, etc.)
//! - Small kana via `x`/`l` prefixes (`xa`/`la`, `xtsu`/`ltsu`, `xya`/`lya`, `xka`/`lka`, ...)
//! - `'-'` -> `'ー'` and optional Japanese punctuation mapping
//! - Katakana via both WanaKana `Auto` uppercase (`KA` -> `カ`) and explicit `Katakana` toggle
//! - Backspace over partial romaji first, then NFC extended grapheme clusters
//! - Paste with NFC normalization and configurable trailing-`n` flush
//! - OS IME composition passthrough (`CompositionStart`/`Update`/`End`/`Cancel`)
//! - Strict Unicode NFC normalization maintained across chunk boundaries
//!
//! Note: Do not claim exact WaniKani parity beyond the documented golden cases tested.

#![forbid(unsafe_code)]

pub mod table;
pub mod transcript;

#[cfg(any(feature = "wasm", target_arch = "wasm32"))]
pub mod wasm;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

/// Target kana script mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ScriptMode {
    /// WanaKana-compatible case-sensitive mode:
    /// all-uppercase ASCII romaji tokens become katakana (`KA` -> `カ`, `N'` -> `ン`);
    /// lowercase or mixed-case tokens become hiragana (`ka` -> `か`, `WanaKana` -> `わなかな`).
    #[default]
    Auto,
    /// Force hiragana regardless of ASCII letter case.
    Hiragana,
    /// Force katakana regardless of ASCII letter case (explicit katakana toggle).
    Katakana,
}

/// Configuration for [`InputEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InputConfig {
    /// Initial script mode (defaults to [`ScriptMode::Auto`]).
    pub initial_mode: ScriptMode,
    /// Whether extended ASCII punctuation (`.`, `,`, `[`, `]`, `/`, `~`, `!`, `?`)
    /// converts to Japanese punctuation. `'-'` -> `'ー'` is always active.
    pub convert_extended_punctuation: bool,
    /// Whether `paste()` flushes a trailing pending single `n`/`N` into `ん`/`ン`.
    /// Defaults to `true` so pasting complete words like `"ra-men"` yields `"らーめん"`.
    pub flush_trailing_n_on_paste: bool,
}

impl Default for InputConfig {
    fn default() -> Self {
        Self {
            initial_mode: ScriptMode::Auto,
            convert_extended_punctuation: true,
            flush_trailing_n_on_paste: true,
        }
    }
}

/// Input events accepted by [`InputEngine::apply`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "type", rename_all = "snake_case"))]
pub enum InputEvent {
    /// Single typed character (romaji letter, punctuation, digit, or direct kana/kanji).
    Key { ch: char },
    /// Backspace key.
    Backspace,
    /// Enter / submit key. Flushes trailing single `n` -> `ん`/`ン` and returns submitted text.
    Enter,
    /// Toggle explicit katakana mode on/off (restoring previous non-katakana mode on off).
    ToggleKatakana,
    /// Explicitly set [`ScriptMode`].
    SetMode { mode: ScriptMode },
    /// Clipboard paste of arbitrary UTF-8 text (romaji, kana, kanji, NFD, or mixed).
    Paste { text: String },
    /// OS IME composition session started.
    CompositionStart,
    /// OS IME preedit string updated (passed through verbatim after NFC normalization).
    CompositionUpdate { preedit: String },
    /// OS IME composition committed final text (passed through verbatim after NFC normalization).
    CompositionEnd { text: String },
    /// OS IME composition cancelled without committing preedit.
    CompositionCancel,
    /// Clear all committed, pending, and preedit buffers.
    Clear,
}

/// Immutable snapshot of [`InputEngine`] display state for CLI/WASM rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InputSnapshot {
    /// Committed NFC-normalized text.
    pub committed: String,
    /// Uncommitted partial romaji buffer (empty during OS IME composition).
    pub pending_romaji: String,
    /// Live OS IME composition preedit text (empty unless `is_composing`).
    pub ime_preedit: String,
    /// Full display string (`committed` + active composition/pending buffer).
    pub display: String,
    /// Current script mode.
    pub mode: ScriptMode,
    /// Whether an OS IME composition session is currently active.
    pub is_composing: bool,
}

/// Outcome of applying an [`InputEvent`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct EventOutcome {
    /// Current buffer snapshot after applying the event.
    pub snapshot: InputSnapshot,
    /// Populated when the event was [`InputEvent::Enter`] (and not cancelled by active IME).
    pub submitted: Option<String>,
}

/// Stateful pure-Rust romaji-to-kana input engine.
#[derive(Debug, Clone)]
pub struct InputEngine {
    config: InputConfig,
    mode: ScriptMode,
    prev_non_katakana: ScriptMode,
    committed: String,
    pending_romaji: String,
    ime_composing: bool,
    ime_preedit: String,
}

impl Default for InputEngine {
    fn default() -> Self {
        Self::new(InputConfig::default())
    }
}

impl InputEngine {
    /// Create a new [`InputEngine`] with the given configuration.
    pub fn new(config: InputConfig) -> Self {
        let prev_non_katakana = match config.initial_mode {
            ScriptMode::Katakana => ScriptMode::Auto,
            other => other,
        };
        Self {
            config,
            mode: config.initial_mode,
            prev_non_katakana,
            committed: String::new(),
            pending_romaji: String::new(),
            ime_composing: false,
            ime_preedit: String::new(),
        }
    }

    /// Current script mode.
    pub fn mode(&self) -> ScriptMode {
        self.mode
    }

    /// Returns `true` if explicit katakana mode is active.
    pub fn is_katakana_locked(&self) -> bool {
        self.mode == ScriptMode::Katakana
    }

    /// Committed NFC-normalized text.
    pub fn committed(&self) -> &str {
        &self.committed
    }

    /// Current uncommitted partial romaji buffer.
    pub fn pending_romaji(&self) -> &str {
        &self.pending_romaji
    }

    /// Current OS IME composition preedit text.
    pub fn ime_preedit(&self) -> &str {
        &self.ime_preedit
    }

    /// Returns `true` while an OS IME composition session is active.
    pub fn is_composing(&self) -> bool {
        self.ime_composing
    }

    /// Full visible display text (`committed` + active preedit or pending romaji).
    pub fn display_text(&self) -> String {
        let mut out = String::with_capacity(
            self.committed.len() + self.pending_romaji.len() + self.ime_preedit.len(),
        );
        out.push_str(&self.committed);
        if self.ime_composing {
            out.push_str(&self.ime_preedit);
        } else {
            out.push_str(&self.pending_romaji);
        }
        out
    }

    /// Take an immutable [`InputSnapshot`] of the current state.
    pub fn snapshot(&self) -> InputSnapshot {
        InputSnapshot {
            committed: self.committed.clone(),
            pending_romaji: self.pending_romaji.clone(),
            ime_preedit: self.ime_preedit.clone(),
            display: self.display_text(),
            mode: self.mode,
            is_composing: self.ime_composing,
        }
    }

    /// Apply a single [`InputEvent`] and return the updated snapshot (and submitted text on `Enter`).
    pub fn apply(&mut self, event: InputEvent) -> EventOutcome {
        let mut submitted = None;
        match event {
            InputEvent::Key { ch } => self.push_key(ch),
            InputEvent::Backspace => self.backspace(),
            InputEvent::Enter => {
                submitted = self.enter();
            }
            InputEvent::ToggleKatakana => self.toggle_katakana(),
            InputEvent::SetMode { mode } => self.set_mode(mode),
            InputEvent::Paste { text } => self.paste(&text),
            InputEvent::CompositionStart => self.composition_start(),
            InputEvent::CompositionUpdate { preedit } => self.composition_update(&preedit),
            InputEvent::CompositionEnd { text } => self.composition_end(&text),
            InputEvent::CompositionCancel => self.composition_cancel(),
            InputEvent::Clear => self.clear(),
        }
        EventOutcome {
            snapshot: self.snapshot(),
            submitted,
        }
    }

    /// Set the script mode explicitly.
    pub fn set_mode(&mut self, mode: ScriptMode) {
        if mode != ScriptMode::Katakana {
            self.prev_non_katakana = mode;
        }
        self.mode = mode;
    }

    /// Toggle explicit katakana mode on or off.
    pub fn toggle_katakana(&mut self) {
        if self.mode == ScriptMode::Katakana {
            self.mode = self.prev_non_katakana;
        } else {
            self.prev_non_katakana = self.mode;
            self.mode = ScriptMode::Katakana;
        }
    }

    /// Clear all text buffers while preserving mode and configuration.
    pub fn clear(&mut self) {
        self.committed.clear();
        self.pending_romaji.clear();
        self.ime_preedit.clear();
        self.ime_composing = false;
    }

    /// Handle a typed character.
    ///
    /// While OS IME composition is active, raw key events are ignored so OS IME
    /// preedit/commit events remain the single source of truth.
    pub fn push_key(&mut self, ch: char) {
        if self.ime_composing {
            return;
        }
        self.process_char(ch);
    }

    /// Handle Backspace:
    /// 1. During active OS IME composition, pops one grapheme from `ime_preedit`.
    /// 2. If `pending_romaji` is non-empty, pops one pending romaji character.
    /// 3. Otherwise pops one Unicode extended grapheme cluster from `committed`.
    pub fn backspace(&mut self) {
        if self.ime_composing {
            pop_last_grapheme(&mut self.ime_preedit);
            return;
        }
        if !self.pending_romaji.is_empty() {
            self.pending_romaji.pop();
            return;
        }
        pop_last_grapheme(&mut self.committed);
    }

    /// Handle `Enter`:
    /// - If OS IME composition is active, does not submit (Enter belongs to IME commit).
    /// - Otherwise flushes pending romaji (converting trailing single `n`/`N` -> `ん`/`ン`),
    ///   returns the NFC-normalized submitted string, and clears the buffer for the next turn.
    pub fn enter(&mut self) -> Option<String> {
        if self.ime_composing {
            return None;
        }
        self.flush_pending_all();
        let out = std::mem::take(&mut self.committed);
        Some(out)
    }

    /// Flush pending romaji without clearing the committed buffer (converting trailing `n` -> `ん`).
    pub fn flush_pending_all(&mut self) {
        if self.pending_romaji.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending_romaji);
        let lower = pending.to_ascii_lowercase();
        if lower == "n" {
            let kana = self.apply_script("ん", &pending);
            self.push_committed_nfc(&kana);
        } else if lower.starts_with('n') {
            // E.g. pending "ny" flushed on Enter or boundary -> emit ん + literal remainder.
            let first = &pending[..1];
            let rest = &pending[1..];
            let kana = self.apply_script("ん", first);
            self.push_committed_nfc(&kana);
            self.push_committed_nfc(rest);
        } else {
            self.push_committed_nfc(&pending);
        }
    }

    /// Paste arbitrary UTF-8 text (romaji, kana, kanji, NFD, or mixed).
    ///
    /// An empty paste is a no-op so it does not prematurely flush pending
    /// romaji or commit an active OS IME preedit. Otherwise, incoming text is
    /// NFC-normalized first. If an OS IME preedit was active, it is committed
    /// verbatim before processing the paste. Any preceding pending `n` resolves
    /// cleanly against the pasted stream, and if `config.flush_trailing_n_on_paste`
    /// is enabled, a trailing single `n` is converted to `ん`/`ン`.
    pub fn paste(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if self.ime_composing {
            let preedit = std::mem::take(&mut self.ime_preedit);
            self.ime_composing = false;
            if !preedit.is_empty() {
                self.push_committed_nfc(&preedit);
            }
        }
        let normalized: String = text.nfc().collect();
        for ch in normalized.chars() {
            self.process_char(ch);
        }
        if self.config.flush_trailing_n_on_paste && self.pending_romaji.eq_ignore_ascii_case("n") {
            self.flush_pending_all();
        }
    }

    /// Begin OS IME composition passthrough.
    ///
    /// Flushes any pending single `n` (or partial romaji) cleanly before entering
    /// composition mode so preedit begins on a clean boundary.
    pub fn composition_start(&mut self) {
        self.flush_pending_all();
        self.ime_composing = true;
        self.ime_preedit.clear();
    }

    /// Update OS IME preedit text verbatim (NFC-normalized, zero romaji conversion).
    pub fn composition_update(&mut self, preedit: &str) {
        if !self.ime_composing {
            self.composition_start();
        }
        self.ime_preedit = preedit.nfc().collect();
    }

    /// End OS IME composition and commit `text` verbatim across the NFC boundary.
    ///
    /// If invoked with non-empty `text` while no composition session was active
    /// (e.g., a single-shot `compositionend` without `compositionstart`), any
    /// pending romaji is flushed first so buffered characters are never reordered
    /// after the committed text. A stray empty `compositionend` while inactive is
    /// ignored without disturbing `pending_romaji`.
    pub fn composition_end(&mut self, text: &str) {
        let was_composing = self.ime_composing;
        self.ime_preedit.clear();
        self.ime_composing = false;
        if !text.is_empty() {
            if !was_composing {
                self.flush_pending_all();
            }
            self.push_committed_nfc(text);
        }
    }

    /// Cancel OS IME composition without modifying committed text.
    pub fn composition_cancel(&mut self) {
        self.ime_preedit.clear();
        self.ime_composing = false;
    }

    fn process_char(&mut self, ch: char) {
        if ch == '\'' {
            if self.pending_romaji.eq_ignore_ascii_case("n") {
                let pending = std::mem::take(&mut self.pending_romaji);
                let kana = self.apply_script("ん", &pending);
                self.push_committed_nfc(&kana);
            } else {
                self.flush_pending_all();
                self.push_committed_nfc("'");
            }
            return;
        }

        if ch.is_ascii_alphabetic() {
            self.pending_romaji.push(ch);
            self.drain_pending();
            return;
        }

        // Non-romaji character (punctuation, space, digit, kana, kanji, combining mark, etc.)
        self.flush_pending_all();
        if let Some(mapped) = table::map_punctuation(ch, self.config.convert_extended_punctuation) {
            let mut buf = [0u8; 4];
            self.push_committed_nfc(mapped.encode_utf8(&mut buf));
        } else {
            let mut buf = [0u8; 4];
            self.push_committed_nfc(ch.encode_utf8(&mut buf));
        }
    }

    fn drain_pending(&mut self) {
        while !self.pending_romaji.is_empty() {
            let lower = self.pending_romaji.to_ascii_lowercase();

            // 1. Prefix-free exact match in romaji table.
            if let Some(hiragana) = table::exact_match(&lower) {
                let raw = std::mem::take(&mut self.pending_romaji);
                let out = self.apply_script(hiragana, &raw);
                self.push_committed_nfc(&out);
                return;
            }

            // 2. Valid prefix of a longer romaji sequence -> wait for more input.
            if table::is_strict_prefix(&lower) {
                return;
            }

            // 3. Disambiguate leading 'n' before a consonant other than 'n'/'y' (or invalid ny*).
            if lower.starts_with('n') && lower.len() >= 2 {
                let first = self.pending_romaji.remove(0);
                let mut first_buf = [0u8; 4];
                let first_str = first.encode_utf8(&mut first_buf);
                let out = self.apply_script("ん", first_str);
                self.push_committed_nfc(&out);
                continue;
            }

            // 4. Doubled geminatable consonant -> emit sokuon っ/ッ and retain the second consonant.
            let bytes = lower.as_bytes();
            if bytes.len() >= 2 && bytes[0] == bytes[1] && table::is_geminatable_consonant(bytes[0])
            {
                let pair_upper = self.pending_romaji[..2]
                    .chars()
                    .all(|c| c.is_ascii_uppercase());
                self.pending_romaji.remove(0);
                let sokuon = match self.mode {
                    ScriptMode::Katakana => "ッ",
                    ScriptMode::Hiragana => "っ",
                    ScriptMode::Auto => {
                        if pair_upper {
                            "ッ"
                        } else {
                            "っ"
                        }
                    }
                };
                self.push_committed_nfc(sokuon);
                continue;
            }

            // 5. Fallback: first character cannot start any valid sequence; emit literally.
            let literal = self.pending_romaji.remove(0);
            let mut buf = [0u8; 4];
            self.push_committed_nfc(literal.encode_utf8(&mut buf));
        }
    }

    fn apply_script(&self, hiragana: &str, raw_token: &str) -> String {
        let to_katakana = match self.mode {
            ScriptMode::Katakana => true,
            ScriptMode::Hiragana => false,
            ScriptMode::Auto => {
                let mut saw_alpha = false;
                let mut all_upper = true;
                for c in raw_token.chars() {
                    if c.is_ascii_alphabetic() {
                        saw_alpha = true;
                        if !c.is_ascii_uppercase() {
                            all_upper = false;
                            break;
                        }
                    }
                }
                saw_alpha && all_upper
            }
        };
        if to_katakana {
            table::hiragana_to_katakana(hiragana)
        } else {
            hiragana.to_string()
        }
    }

    /// Append `text` while preserving the NFC invariant across the join boundary.
    ///
    /// For example, appending combining dakuten `U+3099` onto committed `か` (`U+304B`)
    /// composes into a single NFC codepoint `が` (`U+304C`).
    fn push_committed_nfc(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        // Fast path: pure ASCII never combines with prior codepoints and is already NFC.
        if text.is_ascii() {
            self.committed.push_str(text);
            return;
        }
        // Re-normalize across the boundary so combining marks compose cleanly.
        self.committed.push_str(text);
        let normalized: String = self.committed.nfc().collect();
        self.committed = normalized;
    }
}

/// Stateless convenience conversion built on the exact same [`InputEngine`].
///
/// Flushes trailing single `n` -> `ん`/`ン` and normalizes output to NFC.
pub fn to_kana(input: &str, mode: ScriptMode) -> String {
    let mut engine = InputEngine::new(InputConfig {
        initial_mode: mode,
        ..InputConfig::default()
    });
    engine.paste(input);
    engine.flush_pending_all();
    engine.committed().to_string()
}

/// Normalize arbitrary text to Unicode NFC.
pub fn normalize_nfc(text: &str) -> String {
    text.nfc().collect()
}

fn pop_last_grapheme(s: &mut String) {
    if let Some((idx, _)) = s.grapheme_indices(true).next_back() {
        s.truncate(idx);
    }
}
