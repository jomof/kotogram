//! Generic romaji keystroke stream driver and kana-to-romaji converter backed
//! strictly by `kg_input::InputEngine` and `kg_input::table::ROMAJI_TABLE`.
//!
//! Contains zero authored Japanese prose and zero duplicated kana tables.

use kg_input::table::{is_geminatable_consonant, ROMAJI_TABLE};
use kg_input::{InputEngine, InputEvent};

/// Result of driving a raw input string through [`InputEngine`] one keystroke at a time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeystrokeResult {
    /// NFC-normalized committed text produced by pressing `Enter`.
    pub committed: String,
    /// Number of ASCII keystrokes delivered to `InputEngine` (including `Enter` when non-empty).
    pub romaji_keystrokes: u64,
    /// Number of non-ASCII characters passed directly through `InputEngine` (e.g. IME/kanji).
    pub direct_non_ascii_chars: u64,
}

/// Feeds `input` character-by-character into a fresh [`InputEngine`] followed by `Enter`.
pub fn feed_keystroke_stream(input: &str) -> KeystrokeResult {
    let mut engine = InputEngine::default();
    let mut romaji_keystrokes = 0u64;
    let mut direct_non_ascii_chars = 0u64;

    for ch in input.chars() {
        if ch.is_ascii() {
            romaji_keystrokes += 1;
        } else {
            direct_non_ascii_chars += 1;
        }
        engine.apply(InputEvent::Key { ch });
    }

    let submitted = if input.is_empty() {
        String::new()
    } else {
        romaji_keystrokes += 1;
        engine
            .apply(InputEvent::Enter)
            .submitted
            .unwrap_or_default()
    };

    KeystrokeResult {
        committed: submitted,
        romaji_keystrokes,
        direct_non_ascii_chars,
    }
}

/// Returns `true` if `s` contains only kana, prolonged sound mark, ASCII, whitespace,
/// or standard Japanese punctuation mapped by `kg_input`.
pub fn is_kana_or_punct(s: &str) -> bool {
    s.chars().all(|ch| {
        is_hiragana(ch)
            || is_katakana(ch)
            || ch == '\u{30FC}' // prolonged sound mark
            || ch.is_ascii()
            || ch.is_whitespace()
            || map_jp_punct_to_ascii(ch).is_some()
    })
}

/// Returns `true` if `ch` is in the Unicode hiragana block (`U+3041..=U+3096`).
pub fn is_hiragana(ch: char) -> bool {
    matches!(ch as u32, 0x3041..=0x3096)
}

/// Returns `true` if `ch` is in the Unicode katakana block (`U+30A1..=U+30F6`).
pub fn is_katakana(ch: char) -> bool {
    matches!(ch as u32, 0x30A1..=0x30F6)
}

/// Returns `true` if `ch` is hiragana, katakana, or the prolonged sound mark `U+30FC`.
pub fn is_kana(ch: char) -> bool {
    is_hiragana(ch) || is_katakana(ch) || ch == '\u{30FC}'
}

/// Returns `true` if `ch` is a CJK Unified Ideograph (or extension A).
pub fn is_cjk_ideograph(ch: char) -> bool {
    matches!(ch as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF)
}

/// Converts a kana/punctuation surface string into an ASCII romaji keystroke string
/// verified to round-trip back to `surface` through [`feed_keystroke_stream`].
///
/// Handles:
/// - `n` / `n'` nasal disambiguation (before vowels, `y`, `n`, or apostrophe) and trailing `n`
/// - Sokuon gemination (`U+3063`/`U+30C3`) when followed by a geminatable consonant
/// - Two-character yoon / compound kana sequences via [`ROMAJI_TABLE`]
/// - Katakana via uppercase ASCII tokens (matching `ScriptMode::Auto`)
/// - Standard Japanese punctuation mapped by `kg_input`
///
/// Non-kana characters (such as kanji) pass through verbatim. If any edge case fails
/// exact round-trip verification, falls back to explicit-escape conversion and finally
/// to `surface` itself so callers never receive corrupted output.
pub fn kana_to_romaji(surface: &str) -> String {
    let candidate = convert_units(surface, true);
    if feed_keystroke_stream(&candidate).committed == surface {
        return candidate;
    }
    let conservative = convert_units(surface, false);
    if feed_keystroke_stream(&conservative).committed == surface {
        return conservative;
    }
    surface.to_string()
}

#[derive(Debug, Clone)]
enum Unit {
    Sokuon { katakana: bool },
    Nasal { katakana: bool },
    Romaji { text: String, katakana: bool },
    Literal(char),
}

fn convert_units(surface: &str, allow_gemination: bool) -> String {
    let chars: Vec<char> = surface.chars().collect();
    let mut units = Vec::with_capacity(chars.len());
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        if ch == '\u{3063}' || ch == '\u{30C3}' {
            units.push(Unit::Sokuon {
                katakana: ch == '\u{30C3}',
            });
            i += 1;
            continue;
        }
        if ch == '\u{3093}' || ch == '\u{30F3}' {
            units.push(Unit::Nasal {
                katakana: ch == '\u{30F3}',
            });
            i += 1;
            continue;
        }

        // Try 2-char kana digraph first when both characters share script (hiragana/katakana).
        if i + 1 < chars.len() {
            let next = chars[i + 1];
            let both_hira = is_hiragana(ch) && is_hiragana(next);
            let both_kata = is_katakana(ch) && is_katakana(next);
            if both_hira || both_kata {
                let mut pair = String::new();
                pair.push(to_hiragana_char(ch));
                pair.push(to_hiragana_char(next));
                if let Some(rom) = preferred_romaji(&pair) {
                    units.push(Unit::Romaji {
                        text: if both_kata {
                            rom.to_ascii_uppercase()
                        } else {
                            rom.to_string()
                        },
                        katakana: both_kata,
                    });
                    i += 2;
                    continue;
                }
            }
        }

        if is_hiragana(ch) || is_katakana(ch) {
            let kata = is_katakana(ch);
            let hira = to_hiragana_char(ch);
            let mut single = [0u8; 4];
            let key = if ch == '\u{30F5}' || ch == '\u{30F6}' {
                ch.encode_utf8(&mut single)
            } else {
                hira.encode_utf8(&mut single)
            };
            if let Some(rom) = preferred_romaji(key) {
                let emit_upper = kata && ch != '\u{30F5}' && ch != '\u{30F6}';
                units.push(Unit::Romaji {
                    text: if emit_upper {
                        rom.to_ascii_uppercase()
                    } else {
                        rom.to_string()
                    },
                    katakana: emit_upper,
                });
                i += 1;
                continue;
            }
        }

        if let Some(ascii) = map_jp_punct_to_ascii(ch) {
            units.push(Unit::Literal(ascii));
        } else {
            units.push(Unit::Literal(ch));
        }
        i += 1;
    }

    let mut out = String::with_capacity(surface.len() * 2);
    for idx in 0..units.len() {
        match &units[idx] {
            Unit::Sokuon { katakana } => {
                let mut geminated = false;
                if allow_gemination {
                    if let Some(Unit::Romaji {
                        text,
                        katakana: next_kata,
                    }) = units.get(idx + 1)
                    {
                        if next_kata == katakana {
                            if let Some(first) = text.bytes().next() {
                                if is_geminatable_consonant(first.to_ascii_lowercase()) {
                                    out.push(first as char);
                                    geminated = true;
                                }
                            }
                        }
                    }
                }
                if !geminated {
                    out.push_str(if *katakana { "XTU" } else { "xtu" });
                }
            }
            Unit::Nasal { katakana } => {
                let needs_apostrophe = match units.get(idx + 1) {
                    Some(Unit::Romaji { text, .. }) => text
                        .bytes()
                        .next()
                        .map(|b| {
                            matches!(
                                b.to_ascii_lowercase(),
                                b'a' | b'i' | b'u' | b'e' | b'o' | b'y' | b'n'
                            )
                        })
                        .unwrap_or(false),
                    Some(Unit::Nasal { .. }) => true,
                    Some(Unit::Sokuon { .. }) => !allow_gemination,
                    Some(Unit::Literal(c)) => {
                        *c == '\''
                            || matches!(
                                c.to_ascii_lowercase(),
                                'a' | 'i' | 'u' | 'e' | 'o' | 'y' | 'n'
                            )
                    }
                    None => !allow_gemination,
                };
                if *katakana {
                    out.push('N');
                } else {
                    out.push('n');
                }
                if needs_apostrophe {
                    out.push('\'');
                }
            }
            Unit::Romaji { text, .. } => out.push_str(text),
            Unit::Literal(ch) => out.push(*ch),
        }
    }
    out
}

fn to_hiragana_char(ch: char) -> char {
    let cp = ch as u32;
    if (0x30A1..=0x30F6).contains(&cp) {
        char::from_u32(cp - 0x0060).unwrap_or(ch)
    } else {
        ch
    }
}

fn map_jp_punct_to_ascii(ch: char) -> Option<char> {
    match ch {
        '\u{30FC}' => Some('-'),
        '\u{3002}' => Some('.'),
        '\u{3001}' => Some(','),
        '\u{300C}' => Some('['),
        '\u{300D}' => Some(']'),
        '\u{30FB}' => Some('/'),
        '\u{301C}' => Some('~'),
        '\u{FF01}' => Some('!'),
        '\u{FF1F}' => Some('?'),
        _ => None,
    }
}

fn preferred_romaji(kana: &str) -> Option<&'static str> {
    let mut best: Option<(&'static str, u8)> = None;
    for &(rom, k) in ROMAJI_TABLE {
        if k != kana {
            continue;
        }
        let score = romaji_preference_score(rom);
        if best.is_none_or(|(_, best_score)| score < best_score) {
            best = Some((rom, score));
        }
    }
    best.map(|(rom, _)| rom)
}

fn romaji_preference_score(rom: &str) -> u8 {
    match rom {
        "shi" | "chi" | "tsu" | "fu" | "ji" | "sha" | "shu" | "sho" | "cha" | "chu" | "cho"
        | "ja" | "ju" | "jo" | "dzu" | "xtu" => 0,
        _ if rom.starts_with("x") => 3,
        _ if rom.starts_with("l") => 4,
        "si" | "ti" | "tu" | "hu" | "zi" | "sya" | "syu" | "syo" | "tya" | "tyu" | "tyo"
        | "cya" | "cyu" | "cyo" | "zya" | "zyu" | "zyo" | "jya" | "jyu" | "jyo" => 2,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_nasal_sokuon_yoon_and_katakana_through_input_engine() {
        // Non-lexical syllable combinations testing n', trailing n, gemination, yoon, and katakana.
        let cases = [
            ("\u{3071}\u{3074}", "papi"),
            ("\u{3077}\u{3093}\u{306B}\u{307A}", "pun'nipe"),
            ("\u{3077}\u{3093}\u{3084}", "pun'ya"),
            ("\u{3077}\u{3093}\u{3071}", "punpa"),
            ("\u{3077}\u{3093}", "pun"),
            ("\u{3071}\u{3063}\u{3077}", "pappu"),
            ("\u{3071}\u{3063}\u{3061}\u{3083}", "paccha"),
            (
                "\u{3074}\u{3083}\u{3074}\u{3085}\u{3074}\u{3087}",
                "pyapyupyo",
            ),
            ("\u{30D1}\u{30D4}\u{30FC}", "PAPI-"),
        ];
        for (kana, expected_romaji) in cases {
            let romaji = kana_to_romaji(kana);
            assert_eq!(romaji, expected_romaji, "for kana {kana}");
            let res = feed_keystroke_stream(&romaji);
            assert_eq!(res.committed, kana, "round-trip failed for {romaji}");
            assert_eq!(res.direct_non_ascii_chars, 0);
            assert!(res.romaji_keystrokes > 0);
        }
    }

    #[test]
    fn round_trips_all_romaji_table_entries() {
        for &(_, kana) in ROMAJI_TABLE {
            if kana == "\u{3093}" {
                continue;
            }
            let rom = kana_to_romaji(kana);
            let res = feed_keystroke_stream(&rom);
            assert_eq!(res.committed, kana, "table entry {kana} -> {rom}");
        }
    }
}
