//! WanaKana-compatible romaji-to-kana lookup table and helpers.
//!
//! All entries in `ROMAJI_TABLE` are prefix-free: every entry ends with a vowel
//! (except `nn` which commits `ん` eagerly; bare `n` and `n'` are handled by the
//! state machine so `na..no`, `ny*`, `nn`, `n'`, `n`+consonant, and trailing `n`
//! on Enter all resolve deterministically).

/// Sorted `(romaji_lowercase, hiragana)` table.
///
/// NOTE: `lka`/`xka` -> `ヵ` (`U+30F5`) and `lke`/`xke` -> `ヶ` (`U+30F6`),
/// matching WanaKana's default small-ka/ke output.
pub const ROMAJI_TABLE: &[(&str, &str)] = &[
    // Vowels
    ("a", "あ"),
    ("i", "い"),
    ("u", "う"),
    ("e", "え"),
    ("o", "お"),
    // K-row & yoon & kw
    ("ka", "か"),
    ("ki", "き"),
    ("ku", "く"),
    ("ke", "け"),
    ("ko", "こ"),
    ("kya", "きゃ"),
    ("kyi", "きぃ"),
    ("kyu", "きゅ"),
    ("kye", "きぇ"),
    ("kyo", "きょ"),
    ("kwa", "くぁ"),
    ("kwi", "くぃ"),
    ("kwu", "くぅ"),
    ("kwe", "くぇ"),
    ("kwo", "くぉ"),
    // G-row & yoon & gw
    ("ga", "が"),
    ("gi", "ぎ"),
    ("gu", "ぐ"),
    ("ge", "げ"),
    ("go", "ご"),
    ("gya", "ぎゃ"),
    ("gyi", "ぎぃ"),
    ("gyu", "ぎゅ"),
    ("gye", "ぎぇ"),
    ("gyo", "ぎょ"),
    ("gwa", "ぐぁ"),
    ("gwi", "ぐぃ"),
    ("gwu", "ぐぅ"),
    ("gwe", "ぐぇ"),
    ("gwo", "ぐぉ"),
    // S-row, SH, SY, SW
    ("sa", "さ"),
    ("si", "し"),
    ("shi", "し"),
    ("su", "す"),
    ("se", "せ"),
    ("so", "そ"),
    ("sha", "しゃ"),
    ("shu", "しゅ"),
    ("she", "しぇ"),
    ("sho", "しょ"),
    ("sya", "しゃ"),
    ("syi", "しぃ"),
    ("syu", "しゅ"),
    ("sye", "しぇ"),
    ("syo", "しょ"),
    ("swa", "すぁ"),
    ("swi", "すぃ"),
    ("swu", "すぅ"),
    ("swe", "すぇ"),
    ("swo", "すぉ"),
    // Z-row & J-row
    ("za", "ざ"),
    ("zi", "じ"),
    ("zu", "ず"),
    ("ze", "ぜ"),
    ("zo", "ぞ"),
    ("zya", "じゃ"),
    ("zyi", "じぃ"),
    ("zyu", "じゅ"),
    ("zye", "じぇ"),
    ("zyo", "じょ"),
    ("ja", "じゃ"),
    ("ji", "じ"),
    ("ju", "じゅ"),
    ("je", "じぇ"),
    ("jo", "じょ"),
    ("jya", "じゃ"),
    ("jyi", "じぃ"),
    ("jyu", "じゅ"),
    ("jye", "じぇ"),
    ("jyo", "じょ"),
    // T-row, CH, CY, TY, TS, TH, TW, TCH
    ("ta", "た"),
    ("ti", "ち"),
    ("tu", "つ"),
    ("te", "て"),
    ("to", "と"),
    ("chi", "ち"),
    ("tsu", "つ"),
    ("cha", "ちゃ"),
    ("chu", "ちゅ"),
    ("che", "ちぇ"),
    ("cho", "ちょ"),
    ("cya", "ちゃ"),
    ("cyi", "ちぃ"),
    ("cyu", "ちゅ"),
    ("cye", "ちぇ"),
    ("cyo", "ちょ"),
    ("tya", "ちゃ"),
    ("tyi", "ちぃ"),
    ("tyu", "ちゅ"),
    ("tye", "ちぇ"),
    ("tyo", "ちょ"),
    ("tsa", "つぁ"),
    ("tsi", "つぃ"),
    ("tse", "つぇ"),
    ("tso", "つぉ"),
    ("tha", "てゃ"),
    ("thi", "てぃ"),
    ("thu", "てゅ"),
    ("the", "てぇ"),
    ("tho", "てょ"),
    ("twa", "とぁ"),
    ("twi", "とぃ"),
    ("twu", "とぅ"),
    ("twe", "とぇ"),
    ("two", "とぉ"),
    ("tcha", "っちゃ"),
    ("tchi", "っち"),
    ("tchu", "っちゅ"),
    ("tche", "っちぇ"),
    ("tcho", "っちょ"),
    // D-row, DZ, DY, DH, DW
    ("da", "だ"),
    ("di", "ぢ"),
    ("du", "づ"),
    ("de", "で"),
    ("do", "ど"),
    ("dzi", "ぢ"),
    ("dzu", "づ"),
    ("dya", "ぢゃ"),
    ("dyi", "ぢぃ"),
    ("dyu", "ぢゅ"),
    ("dye", "ぢぇ"),
    ("dyo", "ぢょ"),
    ("dha", "でゃ"),
    ("dhi", "でぃ"),
    ("dhu", "でゅ"),
    ("dhe", "でぇ"),
    ("dho", "でょ"),
    ("dwa", "どぁ"),
    ("dwi", "どぃ"),
    ("dwu", "どぅ"),
    ("dwe", "どぇ"),
    ("dwo", "どぉ"),
    // N-row & nn
    ("na", "な"),
    ("ni", "に"),
    ("nu", "ぬ"),
    ("ne", "ね"),
    ("no", "の"),
    ("nya", "にゃ"),
    ("nyi", "にぃ"),
    ("nyu", "にゅ"),
    ("nye", "にぇ"),
    ("nyo", "にょ"),
    ("nn", "ん"),
    // H-row & F-row
    ("ha", "は"),
    ("hi", "ひ"),
    ("hu", "ふ"),
    ("he", "へ"),
    ("ho", "ほ"),
    ("hya", "ひゃ"),
    ("hyi", "ひぃ"),
    ("hyu", "ひゅ"),
    ("hye", "ひぇ"),
    ("hyo", "ひょ"),
    ("fa", "ふぁ"),
    ("fi", "ふぃ"),
    ("fu", "ふ"),
    ("fe", "ふぇ"),
    ("fo", "ふぉ"),
    ("fya", "ふゃ"),
    ("fyi", "ふぃ"),
    ("fyu", "ふゅ"),
    ("fye", "ふぇ"),
    ("fyo", "ふょ"),
    ("fwa", "ふぁ"),
    ("fwi", "ふぃ"),
    ("fwu", "ふぅ"),
    ("fwe", "ふぇ"),
    ("fwo", "ふぉ"),
    // B-row
    ("ba", "ば"),
    ("bi", "び"),
    ("bu", "ぶ"),
    ("be", "べ"),
    ("bo", "ぼ"),
    ("bya", "びゃ"),
    ("byi", "びぃ"),
    ("byu", "びゅ"),
    ("bye", "びぇ"),
    ("byo", "びょ"),
    // P-row
    ("pa", "ぱ"),
    ("pi", "ぴ"),
    ("pu", "ぷ"),
    ("pe", "ぺ"),
    ("po", "ぽ"),
    ("pya", "ぴゃ"),
    ("pyi", "ぴぃ"),
    ("pyu", "ぴゅ"),
    ("pye", "ぴぇ"),
    ("pyo", "ぴょ"),
    // M-row
    ("ma", "ま"),
    ("mi", "み"),
    ("mu", "む"),
    ("me", "め"),
    ("mo", "も"),
    ("mya", "みゃ"),
    ("myi", "みぃ"),
    ("myu", "みゅ"),
    ("mye", "みぇ"),
    ("myo", "みょ"),
    // Y-row
    ("ya", "や"),
    ("yu", "ゆ"),
    ("ye", "いぇ"),
    ("yo", "よ"),
    // R-row
    ("ra", "ら"),
    ("ri", "り"),
    ("ru", "る"),
    ("re", "れ"),
    ("ro", "ろ"),
    ("rya", "りゃ"),
    ("ryi", "りぃ"),
    ("ryu", "りゅ"),
    ("rye", "りぇ"),
    ("ryo", "りょ"),
    // W-row & WH & historical wyi/wye
    ("wa", "わ"),
    ("wi", "うぃ"),
    ("we", "うぇ"),
    ("wo", "を"),
    ("wha", "うぁ"),
    ("whi", "うぃ"),
    ("whu", "う"),
    ("whe", "うぇ"),
    ("who", "うぉ"),
    ("wyi", "ゐ"),
    ("wye", "ゑ"),
    // V-row
    ("va", "ゔぁ"),
    ("vi", "ゔぃ"),
    ("vu", "ゔ"),
    ("ve", "ゔぇ"),
    ("vo", "ゔぉ"),
    ("vya", "ゔゃ"),
    ("vyu", "ゔゅ"),
    ("vyo", "ゔょ"),
    // Q-row (loanword ku-variants)
    ("qa", "くぁ"),
    ("qi", "くぃ"),
    ("qu", "く"),
    ("qe", "くぇ"),
    ("qo", "くぉ"),
    // Small kana: x-prefix
    ("xa", "ぁ"),
    ("xi", "ぃ"),
    ("xu", "ぅ"),
    ("xe", "ぇ"),
    ("xo", "ぉ"),
    ("xya", "ゃ"),
    ("xyi", "ぃ"),
    ("xyu", "ゅ"),
    ("xye", "ぇ"),
    ("xyo", "ょ"),
    ("xtu", "っ"),
    ("xtsu", "っ"),
    ("xwa", "ゎ"),
    ("xka", "ヵ"),
    ("xke", "ヶ"),
    // Small kana: l-prefix
    ("la", "ぁ"),
    ("li", "ぃ"),
    ("lu", "ぅ"),
    ("le", "ぇ"),
    ("lo", "ぉ"),
    ("lya", "ゃ"),
    ("lyi", "ぃ"),
    ("lyu", "ゅ"),
    ("lye", "ぇ"),
    ("lyo", "ょ"),
    ("ltu", "っ"),
    ("ltsu", "っ"),
    ("lwa", "ゎ"),
    ("lka", "ヵ"),
    ("lke", "ヶ"),
];

/// Exact lookup in the romaji table (expects ASCII lowercase).
pub fn exact_match(lower: &str) -> Option<&'static str> {
    ROMAJI_TABLE
        .iter()
        .find_map(|&(romaji, kana)| if romaji == lower { Some(kana) } else { None })
}

/// Returns true iff `lower` is a strict prefix of at least one romaji table entry.
pub fn is_strict_prefix(lower: &str) -> bool {
    if lower.is_empty() {
        return false;
    }
    ROMAJI_TABLE
        .iter()
        .any(|&(romaji, _)| romaji.len() > lower.len() && romaji.starts_with(lower))
}

/// Consonants that geminate into sokuon (`っ`/`ッ`) when doubled (`kk`, `ss`, `cc`, etc.).
///
/// Explicitly excludes vowels (`a/i/u/e/o`), `n` (`nn` -> `ん`), small-kana prefixes
/// (`l`, `x`), and `y`.
pub fn is_geminatable_consonant(lower: u8) -> bool {
    matches!(
        lower,
        b'b' | b'c'
            | b'd'
            | b'f'
            | b'g'
            | b'h'
            | b'j'
            | b'k'
            | b'm'
            | b'p'
            | b'q'
            | b'r'
            | b's'
            | b't'
            | b'v'
            | b'w'
            | b'z'
    )
}

/// Converts hiragana codepoints (`U+3041..=U+3096`) to katakana (`U+30A1..=U+30F6`).
/// Non-hiragana characters (such as `ー`, `ヵ`, `ヶ`, kanji, punctuation) pass through unchanged.
pub fn hiragana_to_katakana(s: &str) -> String {
    s.chars()
        .map(|ch| {
            let cp = ch as u32;
            if (0x3041..=0x3096).contains(&cp) {
                char::from_u32(cp + 0x0060).unwrap_or(ch)
            } else {
                ch
            }
        })
        .collect()
}

/// Maps ASCII punctuation to Japanese equivalents when punctuation conversion is enabled.
///
/// Note: `'-'` -> `'ー'` is always mapped in romaji input; other punctuation marks
/// follow standard WanaKana/Japanese IME mappings while leaving `'` reserved for `n'`.
pub fn map_punctuation(ch: char, convert_extended_punctuation: bool) -> Option<char> {
    if ch == '-' {
        return Some('ー');
    }
    if !convert_extended_punctuation {
        return None;
    }
    match ch {
        '.' => Some('。'),
        ',' => Some('、'),
        '[' => Some('「'),
        ']' => Some('」'),
        '/' => Some('・'),
        '~' => Some('〜'),
        '!' => Some('！'),
        '?' => Some('？'),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn romaji_table_is_prefix_free_and_unique() {
        for (i, &(a, _)) in ROMAJI_TABLE.iter().enumerate() {
            assert!(!a.is_empty(), "empty romaji entry");
            assert_eq!(a, a.to_ascii_lowercase(), "entry must be lowercase: {a}");
            for (j, &(b, _)) in ROMAJI_TABLE.iter().enumerate() {
                if i == j {
                    continue;
                }
                assert_ne!(a, b, "duplicate romaji entry: {a}");
                assert!(
                    !b.starts_with(a),
                    "romaji table must be prefix-free, but `{a}` is a prefix of `{b}`"
                );
            }
        }
    }

    #[test]
    fn hiragana_to_katakana_preserves_choun_and_small_ka() {
        assert_eq!(hiragana_to_katakana("あいうえおんゔっ"), "アイウエオンヴッ");
        assert_eq!(hiragana_to_katakana("らーめんヵヶ"), "ラーメンヵヶ");
    }
}
