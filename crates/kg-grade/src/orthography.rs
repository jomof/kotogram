//! Pure-Rust Japanese kanji, okurigana, and mixed-script orthography normalization.
//!
//! Shared by `grader.rs`, `diff.rs`, `vocab.rs`, and `kg-core::vocab` so sentence
//! lattice grading, standalone vocabulary grading, and attempt hiragana diffs
//! accept equivalent Japanese spellings (e.g. `子ども` <-> `子供`, `入口` <-> `入り口`,
//! `受付` <-> `受け付け`, `全然` <-> `ぜんぜん`, `友達` <-> `友だち`, kyūjitai/itaiji,
//! and kanji iteration mark `々`) without accepting wrong-kanji homophones or
//! altering contrast near-miss rejection.

use std::collections::{BTreeMap, BTreeSet};

use unicode_normalization::UnicodeNormalization;

/// Soft punctuation ignored during orthography comparison (NFC + whitespace-folded).
const MATCH_IGNORED_PUNCT: &[char] = &[
    '。', '！', '？', '.', '!', '?', '、', ',', '「', '」', '『', '』',
];

/// Returns `true` if `ch` is a CJK kanji or Japanese kanji-iteration character.
pub(crate) fn is_kanji_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2FA1F}'
            | '々'
            | 'ヶ'
            | '〆'
            | '〇'
    )
}

fn is_hiragana_char(ch: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&ch) || ch == 'ー'
}

fn kata_to_hira_char(ch: char) -> char {
    if ('\u{30A1}'..='\u{30F4}').contains(&ch) {
        char::from_u32(ch as u32 - 0x60).unwrap_or(ch)
    } else {
        ch
    }
}

/// Map kyūjitai, itaiji, and CJK Compatibility Ideographs to modern shinjitai.
fn canonicalize_kanji_char(ch: char) -> char {
    match ch {
        '邊' | '邉' => '辺',
        '齊' | '齋' => '斉',
        '澤' => '沢',
        '濱' => '浜',
        '氣' => '気',
        '學' => '学',
        '國' => '国',
        '廣' => '広',
        '萬' => '万',
        '圓' => '円',
        '體' => '体',
        '會' => '会',
        '來' => '来',
        '歸' => '帰',
        '藥' => '薬',
        '讀' => '読',
        '驛' => '駅',
        '顏' => '顔',
        '賣' => '売',
        '變' => '変',
        '實' => '実',
        '寫' => '写',
        '醫' => '医',
        '樂' => '楽',
        '樣' => '様',
        '點' => '点',
        '畫' => '画',
        '發' => '発',
        '眞' => '真',
        '禮' | '礼' => '礼',
        '聲' => '声',
        '傳' => '伝',
        '對' => '対',
        '龍' => '竜',
        '黑' => '黒',
        '齒' => '歯',
        '絲' => '糸',
        '藝' => '芸',
        '櫻' => '桜',
        '亞' => '亜',
        '惡' => '悪',
        '壓' => '圧',
        '爲' => '為',
        '榮' => '栄',
        '鹽' => '塩',
        '歐' => '欧',
        '穩' => '穏',
        '假' => '仮',
        '價' => '価',
        '懷' => '懐',
        '壞' => '壊',
        '擴' => '拡',
        '覺' => '覚',
        '勸' => '勧',
        '卷' => '巻',
        '歡' => '歓',
        '罐' => '缶',
        '關' => '関',
        '陷' => '陥',
        '險' => '険',
        '嚴' => '厳',
        '獻' => '献',
        '縣' => '県',
        '顯' => '顕',
        '驗' => '検',
        '效' => '効',
        '鑛' => '鉱',
        '號' => '号',
        '碎' => '砕',
        '濟' => '済',
        '劑' => '剤',
        '雜' => '雑',
        '參' => '参',
        '慘' => '惨',
        '贊' => '賛',
        '殘' => '残',
        '兒' => '児',
        '辭' => '辞',
        '濕' => '湿',
        '釋' => '釈',
        '壽' => '寿',
        '收' => '収',
        '從' => '従',
        '澁' => '渋',
        '獸' => '獣',
        '縱' => '縦',
        '肅' => '粛',
        '處' => '処',
        '敍' => '叙',
        '獎' => '奨',
        '將' => '将',
        '燒' => '焼',
        '稱' => '称',
        '證' => '証',
        '乘' => '乗',
        '剩' => '剰',
        '壤' => '壌',
        '孃' => '嬢',
        '條' => '条',
        '淨' => '浄',
        '疊' => '畳',
        '讓' => '譲',
        '釀' => '醸',
        '囑' => '嘱',
        '觸' => '触',
        '寢' => '寝',
        '愼' => '慎',
        '晉' => '晋',
        '盡' => '尽',
        '圖' => '図',
        '粹' => '粋',
        '醉' => '酔',
        '隨' => '随',
        '髓' => '髄',
        '數' => '数',
        '樞' => '枢',
        '瀨' => '瀬',
        '靜' => '静',
        '竊' => '窃',
        '攝' => '摂',
        '專' => '専',
        '戰' => '戦',
        '淺' => '浅',
        '潛' => '潜',
        '纖' => '繊',
        '踐' => '践',
        '錢' => '銭',
        '禪' => '禅',
        '雙' => '双',
        '壯' => '壮',
        '搜' => '捜',
        '插' => '挿',
        '巢' => '巣',
        '爭' => '争',
        '瘦' => '痩',
        '總' => '総',
        '莊' => '荘',
        '裝' => '装',
        '騷' => '騒',
        '增' => '増',
        '臟' => '臓',
        '藏' => '蔵',
        '屬' => '属',
        '續' => '続',
        '墮' => '堕',
        '帶' => '帯',
        '滯' => '滞',
        '臺' => '台',
        '瀧' => '滝',
        '擇' => '択',
        '單' => '単',
        '擔' => '担',
        '膽' => '胆',
        '團' => '団',
        '彈' => '弾',
        '斷' => '断',
        '癡' => '痴',
        '遲' => '遅',
        '晝' => '昼',
        '蟲' => '虫',
        '鑄' => '鋳',
        '廳' => '庁',
        '徵' => '徴',
        '聽' => '聴',
        '鎭' => '鎮',
        '遞' => '逓',
        '鐵' => '鉄',
        '轉' => '転',
        '黨' => '党',
        '盜' => '盗',
        '燈' => '灯',
        '當' => '当',
        '獨' => '独',
        '屆' => '届',
        '繩' => '縄',
        '貳' => '弐',
        '腦' => '脳',
        '霸' => '覇',
        '廢' => '廃',
        '拜' => '拝',
        '麥' => '麦',
        '拔' => '抜',
        '蠻' => '蛮',
        '祕' => '秘',
        '拂' => '払',
        '佛' => '仏',
        '竝' => '並',
        '辨' | '瓣' | '辯' => '弁',
        '鋪' => '舗',
        '步' => '歩',
        '穗' => '穂',
        '寶' => '宝',
        '豐' => '豊',
        '沒' => '没',
        '飜' => '翻',
        '滿' => '満',
        '默' => '黙',
        '譯' => '訳',
        '豫' => '予',
        '餘' => '余',
        '與' => '与',
        '譽' => '誉',
        '搖' => '揺',
        '謠' => '謡',
        '賴' => '頼',
        '亂' => '乱',
        '覽' => '覧',
        '兩' => '両',
        '獵' => '猟',
        '綠' => '緑',
        '鄰' => '隣',
        '凜' => '凛',
        '壘' => '塁',
        '淚' => '涙',
        '勵' => '励',
        '隸' => '隷',
        '靈' => '霊',
        '齡' => '齢',
        '戀' => '恋',
        '爐' => '炉',
        '勞' => '労',
        '樓' => '楼',
        '祿' => '禄',
        '灣' => '湾',
        '髙' => '高',
        '﨑' => '崎',
        '神' => '神',
        '社' => '社',
        '祝' => '祝',
        '福' => '福',
        '署' => '祥',
        '海' => '海',
        '漢' => '漢',
        '都' => '都',
        '梅' => '梅',
        '響' => '響',
        '類' => '類',
        '頻' => '頻',
        '晴' => '晴',
        '暑' => '暑',
        '節' => '節',
        '勉' => '勉',
        '勤' => '勤',
        '益' => '益',
        '每' => '毎',
        '舍' => '舎',
        other => other,
    }
}

fn canonicalize_digit_char(ch: char) -> char {
    if ('０'..='９').contains(&ch) {
        char::from_u32(ch as u32 - '０' as u32 + '0' as u32).unwrap_or(ch)
    } else {
        ch
    }
}

/// Canonicalize a surface string for orthography comparison:
/// NFC normalization, whitespace/soft-punctuation stripping, fullwidth digits -> ASCII,
/// kyūjitai/itaiji -> shinjitai, and `々` iteration-mark expansion (`人々` -> `人人`).
pub fn canonicalize_orthography_chars(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_kanji: Option<char> = None;
    for ch in input.nfc() {
        if ch.is_whitespace() || ch == '\u{3000}' || MATCH_IGNORED_PUNCT.contains(&ch) {
            continue;
        }
        if ch == '々' {
            if let Some(pk) = prev_kanji {
                out.push(pk);
                continue;
            }
        }
        let mapped = canonicalize_kanji_char(canonicalize_digit_char(ch));
        out.push(mapped);
        prev_kanji = (is_kanji_char(mapped) && mapped != '々').then_some(mapped);
    }
    out
}

/// Bidirectional kanji-bearing / mixed-script equivalence groups that can safely apply
/// as substring rewrites wherever a kanji-bearing member occurs inside a surface.
/// Every slice has `(canonical_reading, &[equivalent_surfaces...])`.
const KANJI_COMPONENT_GROUPS: &[(&str, &[&str])] = &[
    ("こどもたち", &["子どもたち", "子供たち", "子ども達", "子供達"]),
    ("こども", &["子ども", "子供"]),
    ("ともだち", &["友達", "友だち"]),
    ("ひとたち", &["人たち", "人達"]),
    ("わたしたち", &["私たち", "私達"]),
    ("ぼくたち", &["僕たち", "僕達"]),
    ("おれたち", &["俺たち", "俺達"]),
    ("きみたち", &["君たち", "君達"]),
    ("かのじょたち", &["彼女たち", "彼女達"]),
    ("かれら", &["彼ら", "彼等"]),
    ("がくせいたち", &["学生たち", "学生達"]),
    ("せんせいたち", &["先生たち", "先生達"]),
    ("せいとたち", &["生徒たち", "生徒達"]),
    ("せんしゅたち", &["選手たち", "選手達"]),
    ("へいしたち", &["兵士たち", "兵士達"]),
    ("りょうしたち", &["漁師たち", "漁師達"]),
    ("あさごはん", &["朝ご飯", "朝ごはん", "朝御飯"]),
    ("ひるごはん", &["昼ご飯", "昼ごはん", "昼御飯"]),
    ("ばんごはん", &["晩ご飯", "晩ごはん", "晩御飯"]),
    ("ごはん", &["ご飯", "御飯"]),
    ("ごちそう", &["ご馳走", "御馳走"]),
    ("でいりぐち", &["出入り口", "出入口"]),
    ("いりぐち", &["入り口", "入口", "いり口"]),
    ("うけつけ", &["受け付け", "受付け", "受付"]),
    ("ひっこし", &["引っ越し", "引越し", "引越"]),
    ("ひっこ", &["引っ越", "引越"]),
    ("けがにん", &["怪我人", "けが人"]),
    ("おおやさん", &["大家さん", "大屋さん"]),
    ("みなさま", &["皆様", "皆さま"]),
    ("みなさん", &["皆さん", "みなさん"]),
    ("ひとりぐらし", &["一人暮らし", "独り暮らし", "ひとり暮らし"]),
    ("ひとりごと", &["独り言", "ひとり言"]),
    ("つりばし", &["吊り橋", "つり橋"]),
    ("つけもの", &["漬け物", "漬物"]),
    ("かざりつけ", &["飾り付け", "飾りつけ"]),
    ("かざりつ", &["飾り付", "飾りつ"]),
    ("おもいつ", &["思い付", "思いつ"]),
    ("みつ", &["見付", "見つ"]),
    ("みなお", &["見直", "見なお"]),
    ("きをつ", &["気を付", "気をつ"]),
    ("とりあえず", &["取り敢えず", "取りあえず"]),
    ("いまさら", &["今更", "今さら"]),
    ("ありえる", &["あり得る", "有り得る"]),
    ("ありえない", &["あり得ない", "有り得ない"]),
    ("ありえ", &["あり得", "有り得"]),
    ("おみまい", &["お見舞い", "御見舞い"]),
    ("おみやげ", &["お土産", "御土産"]),
    ("おいわい", &["お祝い", "御祝い"]),
    ("おへんじ", &["お返事", "御返事"]),
    ("おれい", &["お礼", "御礼"]),
    ("おねがい", &["お願い", "御願い"]),
    ("おちゃ", &["お茶", "御茶"]),
    ("おさけ", &["お酒", "御酒"]),
    ("おみず", &["お水", "御水"]),
    ("おゆ", &["お湯", "御湯"]),
    ("おさら", &["お皿", "御皿"]),
    ("おくすり", &["お薬", "御薬"]),
    ("おてあらい", &["お手洗い", "御手洗い"]),
    ("おふろ", &["お風呂", "御風呂"]),
    ("おべんとう", &["お弁当", "御弁当"]),
    ("おてら", &["お寺", "御寺"]),
    ("おしろ", &["お城", "御城"]),
    ("おげんき", &["お元気", "御元気"]),
    ("おなまえ", &["お名前", "御名前"]),
    ("おきゃくさん", &["お客さん", "御客さん"]),
    ("おきゃくさま", &["お客様", "御客様"]),
    ("おこさん", &["お子さん", "御子さん"]),
    ("おともだち", &["お友達", "お友だち", "御友達"]),
    ("おもうしこみ", &["お申し込み", "お申込み", "お申込", "御申し込み"]),
    ("かげつ", &["か月", "ヶ月", "ケ月", "カ月", "箇月"]),
    ("かこく", &["か国", "ヶ国", "ケ国", "カ国", "箇国"]),
    ("かしょ", &["か所", "ヶ所", "ケ所", "カ所", "箇所"]),
    ("いちがつ", &["1月", "一月"]),
    ("にがつ", &["2月", "二月"]),
    ("さんがつ", &["3月", "三月"]),
    ("しがつ", &["4月", "四月"]),
    ("ごがつ", &["5月", "五月"]),
    ("ろくがつ", &["6月", "六月"]),
    ("しちがつ", &["7月", "七月"]),
    ("はちがつ", &["8月", "八月"]),
    ("くがつ", &["9月", "九月"]),
    ("じゅうがつ", &["10月", "十月"]),
    ("じゅういちがつ", &["11月", "十一月"]),
    ("じゅうにがつ", &["12月", "十二月"]),
    ("いっかげつ", &["1か月", "一か月"]),
    ("にかげつ", &["2か月", "二か月"]),
    ("さんかげつ", &["3か月", "三か月"]),
    ("もうしこみ", &["申し込み", "申込み", "申込"]),
    ("しめきり", &["締め切り", "締切り", "締切"]),
    ("うりあげ", &["売り上げ", "売上げ", "売上"]),
    ("うりば", &["売り場", "売場"]),
    ("うりきれ", &["売り切れ", "売切れ", "売切"]),
    ("わりびき", &["割り引き", "割引き", "割引"]),
    ("とりあつかい", &["取り扱い", "取扱い", "取扱"]),
    ("のりかえ", &["乗り換え", "乗換え", "乗換"]),
    ("かしだし", &["貸し出し", "貸出し", "貸出"]),
    ("うちあわせ", &["打ち合わせ", "打合せ", "打合"]),
    ("みおくり", &["見送り", "見送"]),
    ("かいもの", &["買い物", "買物"]),
    ("のみもの", &["飲み物", "飲物"]),
    ("うけとり", &["受け取り", "受取り", "受取"]),
    ("てつづき", &["手続き", "手続"]),
    ("ふりこみ", &["振り込み", "振込み", "振込"]),
    ("とどけで", &["届け出", "届出"]),
    ("もうしで", &["申し出", "申出"]),
    ("とりくみ", &["取り組み", "取組み", "取組"]),
    ("きりかえ", &["切り替え", "切替え", "切替"]),
    ("とりかえ", &["取り替え", "取替え", "取替"]),
    ("かきこみ", &["書き込み", "書込み", "書込"]),
    ("もちこみ", &["持ち込み", "持込み", "持込"]),
    ("みこみ", &["見込み", "見込"]),
    ("たちいり", &["立ち入り", "立入り", "立入"]),
    ("おりかえし", &["折り返し", "折返し", "折返"]),
    ("くみあわせ", &["組み合わせ", "組合せ", "組合"]),
    ("ひきだし", &["引き出し", "引出し", "引出"]),
    ("つめあわせ", &["詰め合わせ", "詰合せ", "詰合"]),
    ("おしいれ", &["押し入れ", "押入れ", "押入"]),
    ("ふきかえ", &["吹き替え", "吹替え", "吹替"]),
    ("ならびかえ", &["並び替え", "並替え", "並替"]),
    ("はなしあい", &["話し合い", "話合い", "話合"]),
    ("つくる", &["作る", "造る"]),
    ("つくった", &["作った", "造った"]),
    ("つくって", &["作って", "造って"]),
    ("つくらない", &["作らない", "造らない"]),
    ("つくります", &["作ります", "造ります"]),
    ("つくりました", &["作りました", "造りました"]),
    ("まっしろ", &["真っ白", "真白"]),
    ("まっくろ", &["真っ黒", "真黒"]),
    ("まっか", &["真っ赤", "真赤"]),
    ("まっさお", &["真っ青", "真青"]),
    ("まっくら", &["真っ暗", "真暗"]),
];

/// Exact-token equivalences that must apply ONLY to whole words / stems (never as
/// blind kana substrings inside unrelated words such as `男ども` containing `こども`).
const WHOLE_WORD_KANJI_GROUPS: &[(&str, &[&str])] = &[
    ("こども", &["子ども", "子供", "こども"]),
    ("こどもたち", &["子どもたち", "子供たち", "子ども達", "子供達", "こどもたち"]),
    ("ともだち", &["友達", "友だち", "ともだち"]),
    ("いりぐち", &["入り口", "入口", "いり口", "いりぐち"]),
    ("でいりぐち", &["出入り口", "出入口", "でいりぐち"]),
    ("うけつけ", &["受け付け", "受付け", "受付", "うけつけ"]),
    ("ひっこし", &["引っ越し", "引越し", "引越", "ひっこし"]),
    ("ごはん", &["ご飯", "御飯", "ごはん"]),
    ("あさごはん", &["朝ご飯", "朝ごはん", "朝御飯", "あさごはん"]),
    ("ひるごはん", &["昼ご飯", "昼ごはん", "昼御飯", "ひるごはん"]),
    ("ばんごはん", &["晩ご飯", "晩ごはん", "晩御飯", "ばんごはん"]),
    ("ごちそう", &["ご馳走", "御馳走", "ごちそう"]),
    ("けがにん", &["怪我人", "けが人", "けがにん"]),
    ("たち", &["達", "たち"]),
];

/// Unambiguous kana-written corpus words paired with their standard kanji spellings.
/// Applied ONLY when the target surface has no conflicting kanji and at whole-word/stem
/// boundaries (or with known trailing particles/copulas).
const SAFE_KANA_TO_KANJI: &[(&str, &[&str])] = &[
    ("ぜんぜん", &["全然"]),
    ("まったく", &["全く"]),
    ("たくさん", &["沢山"]),
    ("きれい", &["綺麗"]),
    ("きれいな", &["綺麗な"]),
    ("きれいに", &["綺麗に"]),
    ("だいじょうぶ", &["大丈夫"]),
    ("ほんとう", &["本当"]),
    ("ほんとうに", &["本当に"]),
    ("いろいろ", &["色色"]),
    ("いろいろな", &["色色な"]),
    ("ときどき", &["時時"]),
    ("ちょうど", &["丁度"]),
    ("ほとんど", &["殆ど"]),
    ("もちろん", &["勿論"]),
    ("だめ", &["駄目"]),
    ("にぎやか", &["賑やか"]),
    ("にぎやかな", &["賑やかな"]),
    ("のんき", &["呑気"]),
    ("すてき", &["素敵"]),
    ("すてきな", &["素敵な"]),
    ("ぜひ", &["是非"]),
    ("すべて", &["全て"]),
    ("なぜ", &["何故"]),
    ("なぜか", &["何故か"]),
    ("なぜなら", &["何故なら"]),
    ("けっこう", &["結構"]),
    ("ずいぶん", &["随分"]),
    ("やはり", &["矢張り"]),
    ("おそらく", &["恐らく"]),
    ("すでに", &["既に"]),
    ("なおさら", &["尚更"]),
    ("さらに", &["更に"]),
    ("または", &["又は"]),
    ("および", &["及び"]),
    ("あるいは", &["或いは"]),
    ("もしくは", &["若しくは"]),
    ("たとえば", &["例えば"]),
    ("ちなみに", &["因みに"]),
    ("すなわち", &["即ち"]),
    ("したがって", &["従って"]),
    ("ただし", &["但し"]),
    ("わずか", &["僅か"]),
    ("わずかに", &["僅かに"]),
    ("ようやく", &["漸く"]),
    ("とうとう", &["到頭"]),
    ("もともと", &["元元"]),
    ("めったに", &["滅多に"]),
    ("せっかく", &["折角"]),
    ("さすが", &["流石"]),
    ("とにかく", &["兎に角"]),
    ("とりあえず", &["取り敢えず", "取りあえず"]),
    ("すぐ", &["直ぐ"]),
    ("すぐに", &["直ぐに"]),
    ("もうすぐ", &["もう直ぐ"]),
    ("いつも", &["何時も"]),
    ("みんな", &["皆"]),
    ("かばん", &["鞄"]),
    ("りんご", &["林檎"]),
    ("みかん", &["蜜柑"]),
    ("たばこ", &["煙草"]),
    ("ふた", &["蓋"]),
    ("うそ", &["嘘"]),
    ("うわさ", &["噂"]),
    ("けが", &["怪我"]),
    ("しっぽ", &["尻尾"]),
    ("おばあちゃん", &["お婆ちゃん"]),
    ("おじいちゃん", &["お爺ちゃん"]),
    ("おばあさん", &["お婆さん"]),
    ("おじいさん", &["お爺さん"]),
    ("おはよう", &["お早う"]),
    ("おはようございます", &["お早うございます"]),
    ("ありがとう", &["有難う"]),
    ("ありがとうございます", &["有難うございます"]),
    ("ありがとうございました", &["有難うございました"]),
    ("すみません", &["済みません"]),
    ("ごめん", &["御免"]),
    ("ごめんなさい", &["御免なさい"]),
    ("ください", &["下さい"]),
    ("くださる", &["下さる"]),
    ("くださった", &["下さった"]),
    ("くださって", &["下さって"]),
    ("くださいます", &["下さいます"]),
    ("くださいませ", &["下さいませ"]),
    ("いただく", &["頂く"]),
    ("いただき", &["頂き"]),
    ("いただいた", &["頂いた"]),
    ("いただいて", &["頂いて"]),
    ("いただきます", &["頂きます"]),
    ("いただきました", &["頂きました"]),
    ("いただけ", &["頂け"]),
    ("いただけない", &["頂けない"]),
    ("いただけません", &["頂けません"]),
    ("おっしゃる", &["仰る"]),
    ("おっしゃい", &["仰い"]),
    ("おっしゃって", &["仰って"]),
    ("おっしゃった", &["仰った"]),
    ("おっしゃいます", &["仰います"]),
    ("ごらん", &["ご覧"]),
    ("ごらんなさい", &["ご覧なさい"]),
    ("できる", &["出来る"]),
    ("でき", &["出来"]),
    ("できた", &["出来た"]),
    ("できて", &["出来て"]),
    ("できない", &["出来ない"]),
    ("できなかった", &["出来なかった"]),
    ("できます", &["出来ます"]),
    ("できました", &["出来ました"]),
    ("できません", &["出来ません"]),
    ("できませんでした", &["出来ませんでした"]),
    ("できれば", &["出来れば"]),
    ("できてる", &["出来てる"]),
    ("できている", &["出来ている"]),
    ("できるだけ", &["出来るだけ"]),
    ("わかる", &["分かる", "解る"]),
    ("わかり", &["分かり", "解り"]),
    ("わかった", &["分かった", "解った"]),
    ("わかって", &["分かって", "解って"]),
    ("わからない", &["分からない", "解らない"]),
    ("わからなかった", &["分からなかった", "解らなかった"]),
    ("わかります", &["分かります", "解ります"]),
    ("わかりました", &["分かりました", "解りました"]),
    ("わかりません", &["分かりません", "解りません"]),
    ("おねがい", &["お願い", "御願い"]),
    ("おねがいします", &["お願いします", "御願いします"]),
    ("おいしい", &["美味しい"]),
    ("おいしく", &["美味しく"]),
    ("おいしかった", &["美味しかった"]),
    ("おいしくない", &["美味しくない"]),
    ("おいしそう", &["美味しそう"]),
    ("うれしい", &["嬉しい"]),
    ("うれしく", &["嬉しく"]),
    ("うれしかった", &["嬉しかった"]),
    ("うれしくて", &["嬉しくて"]),
    ("かわいい", &["可愛い"]),
    ("かわいく", &["可愛く"]),
    ("かわいかった", &["可愛かった"]),
    ("かわいくて", &["可愛くて"]),
    ("すごい", &["凄い"]),
    ("すごく", &["凄く"]),
    ("すごかった", &["凄かった"]),
    ("ひどい", &["酷い"]),
    ("ひどく", &["酷く"]),
    ("ひどかった", &["酷かった"]),
    ("うるさい", &["煩い"]),
    ("うるさく", &["煩く"]),
    ("うるさかった", &["煩かった"]),
    ("うるさくて", &["煩くて"]),
    ("いっぱい", &["一杯"]),
    ("なし", &["無し"]),
    ("ひとりで", &["一人で"]),
    ("ふたり", &["二人"]),
    ("ひとつ", &["一つ"]),
    ("ふたつ", &["二つ"]),
    ("みっつ", &["三つ"]),
    ("よっつ", &["四つ"]),
    ("いつつ", &["五つ"]),
    ("むっつ", &["六つ"]),
    ("ななつ", &["七つ"]),
    ("やっつ", &["八つ"]),
    ("ここのつ", &["九つ"]),
    ("あふれる", &["溢れる"]),
    ("あふれた", &["溢れた"]),
    ("あふれて", &["溢れて"]),
    ("おみやげ", &["お土産", "御土産"]),
    ("おにぎり", &["お握り"]),
    ("おかわり", &["お代わり"]),
    ("だんだん", &["段段"]),
    ("ますます", &["益益"]),
    ("たびたび", &["度度"]),
    ("さまざま", &["様様"]),
    ("さまざまな", &["様様な"]),
    ("さま", &["様"]),
];

const SAFE_TRAILING_SUFFIXES: &[&str] = &[
    "ではありません",
    "じゃありません",
    "ではない",
    "じゃない",
    "でした",
    "だった",
    "ですよ",
    "ですね",
    "ですか",
    "ですよ",
    "だよ",
    "だね",
    "です",
    "から",
    "まで",
    "より",
    "って",
    "そう",
    "が",
    "は",
    "を",
    "に",
    "へ",
    "と",
    "で",
    "も",
    "の",
    "や",
    "か",
    "よ",
    "ね",
    "な",
    "だ",
    "さ",
];

fn expand_safe_kana_surface(kana_canon: &str, out: &mut BTreeSet<String>) {
    for &(kana, kanjis) in SAFE_KANA_TO_KANJI {
        if kana_canon == kana {
            for &k in kanjis {
                out.insert(k.to_owned());
            }
        }
    }
    if kana_canon == "たち" {
        out.insert("達".to_owned());
    }
    // Also support kana word + particle/copula suffix (e.g. `みんなが` -> `皆が`,
    // `たくさんの` -> `沢山の`, `だいじょうぶだよ` -> `大丈夫だよ`).
    for &suf in SAFE_TRAILING_SUFFIXES {
        let Some(stem) = kana_canon.strip_suffix(suf) else {
            continue;
        };
        if stem.chars().count() < 2 || matches!(stem, "なし" | "でき" | "さま") {
            continue;
        }
        for &(kana, kanjis) in SAFE_KANA_TO_KANJI {
            if stem == kana {
                for &k in kanjis {
                    let mut combined = String::with_capacity(k.len() + suf.len());
                    combined.push_str(k);
                    combined.push_str(suf);
                    out.insert(combined);
                }
            }
        }
    }
}

/// Expand `surfaces` into a deduplicated list of canonicalized orthographic surface
/// variants (longest first, ties alphabetical), preserving exact matches while adding
/// mixed kanji/kana, okurigana-group, kyūjitai/itaiji, and safe kana->kanji forms.
pub fn expand_orthography_surfaces(
    surfaces: &[String],
    reading_hint: Option<&str>,
) -> Vec<String> {
    let mut set = BTreeSet::new();
    let has_any_kanji = surfaces.iter().any(|s| s.chars().any(is_kanji_char));

    for surf in surfaces {
        let canon = canonicalize_orthography_chars(surf);
        if canon.is_empty() {
            continue;
        }
        let canon_has_kanji = canon.chars().any(is_kanji_char);
        set.insert(canon.clone());

        if canon.len() <= 24 {
            for &(_, forms) in WHOLE_WORD_KANJI_GROUPS {
                if forms.contains(&canon.as_str()) {
                    for &f in forms {
                        if !f.is_empty() {
                            set.insert(f.to_owned());
                        }
                    }
                }
            }
        }

        if !has_any_kanji && !canon_has_kanji {
            expand_safe_kana_surface(&canon, &mut set);
        }
    }

    if let Some(read) = reading_hint {
        let read_c = canonicalize_orthography_chars(read);
        if !read_c.is_empty() && !read_c.chars().any(is_kanji_char) {
            set.insert(read_c);
        }
    }

    // Apply kanji-bearing component group rewrites iteratively (bounded 2 passes so
    // compounds like `お友達` + `たち` or `子どもたち` expand cleanly).
    const MAX_COMPONENT_VARIANTS: usize = 128;
    for _ in 0..2 {
        if set.len() >= MAX_COMPONENT_VARIANTS {
            break;
        }
        let snapshot: Vec<String> = set
            .iter()
            .filter(|s| s.chars().any(is_kanji_char))
            .cloned()
            .collect();
        if snapshot.is_empty() {
            break;
        }
        let prev_len = set.len();
        for s in &snapshot {
            for &(_, forms) in KANJI_COMPONENT_GROUPS {
                for &src in forms {
                    if src.is_empty() || !s.contains(src) {
                        continue;
                    }
                    for &dst in forms {
                        if dst.is_empty() || dst == src {
                            continue;
                        }
                        let replaced = s.replacen(src, dst, 1);
                        if !replaced.is_empty() {
                            set.insert(replaced);
                        }
                        if set.len() >= MAX_COMPONENT_VARIANTS {
                            break;
                        }
                    }
                    if set.len() >= MAX_COMPONENT_VARIANTS {
                        break;
                    }
                }
                if set.len() >= MAX_COMPONENT_VARIANTS {
                    break;
                }
            }
            if set.len() >= MAX_COMPONENT_VARIANTS {
                break;
            }
        }
        if set.len() == prev_len {
            break;
        }
    }

    let mut out: Vec<String> = set.into_iter().collect();
    out.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    out
}

/// Allowed internal okurigana strings for a kanji `k` between `k` and the next kanji.
fn internal_okurigana_options(k: char) -> &'static [&'static str] {
    match k {
        '入' => &["り", "れ"],
        '出' => &["し"],
        '受' => &["け"],
        '付' => &["け"],
        '引' => &["き", "っ"],
        '越' => &["し"],
        '売' => &["り"],
        '上' => &["げ", "がり", "り"],
        '下' => &["げ", "がり", "り"],
        '申' => &["し"],
        '込' => &["み"],
        '締' => &["め"],
        '切' => &["り", "れ"],
        '漬' => &["け"],
        '割' => &["り"],
        '取' => &["り"],
        '扱' => &["い"],
        '乗' => &["り"],
        '換' | '替' => &["え"],
        '貸' => &["し"],
        '買' => &["い"],
        '飲' => &["み"],
        '食' => &["べ"],
        '打' => &["ち"],
        '合' => &["い", "わせ", "わ"],
        '送' => &["り"],
        '続' => &["き"],
        '振' => &["り"],
        '届' => &["け"],
        '直' => &["し"],
        '書' => &["き"],
        '持' => &["ち"],
        '立' => &["ち", "て"],
        '折' => &["り"],
        '返' => &["し", "り"],
        '組' => &["み"],
        '詰' => &["め"],
        '押' => &["し"],
        '吹' => &["き"],
        '飾' => &["り"],
        '並' => &["び"],
        '話' => &["し"],
        '吊' | '隣' => &["り"],
        '空' => &["き"],
        '荒' => &["れ"],
        '行' => &["き"],
        '積' => &["み"],
        '結' => &["び"],
        '働' | '動' | '聞' | '置' => &["き"],
        '作' => &["り"],
        '使' | '言' | '払' | '迷' | '祝' | '願' | '戦' => &["い"],
        '負' => &["け"],
        '終' => &["わり"],
        '始' => &["まり", "め"],
        '待' => &["ち"],
        '忘' => &["れ"],
        '生' => &["き", "み"],
        '落' => &["ち"],
        '飛' => &["び"],
        '逃' => &["げ"],
        '呼' => &["び"],
        '止' => &["め"],
        '真' => &["っ"],
        '問' => &["い"],
        '渡' => &["し"],
        '歩' => &["き"],
        '走' => &["り"],
        '休' => &["み"],
        '帰' => &["り"],
        '光' => &["り"],
        '差' => &["し"],
        '抜' => &["き", "け"],
        '消' => &["し"],
        '集' => &["め", "まり"],
        '決' => &["め"],
        '進' => &["め"],
        '急' | '騒' | '泳' | '防' => &["ぎ"],
        '遊' | '選' => &["び"],
        '教' | '考' | '答' | '構' | '迎' | '数' | '増' => &["え"],
        '離' | '別' | '倒' => &["れ"],
        _ => &[],
    }
}

/// Allowed trailing nominal okurigana strings on the final kanji of a kun'yomi
/// compound noun, paired with the required kun'yomi `(stem + okurigana)` suffixes on
/// the compound's reading (before any trailing particle).
/// Excludes finite verb endings, `する`-verb stems (`電話し`, `外出し`, `提出し`,
/// `解消し`), and non-okurigana suffixes (`で`, `な`, `の`, `的`) so `申し込み` <-> `申込`
/// never falsely accepts `申し込む`, and `電話` never falsely matches `電話し`.
fn trailing_nominal_okurigana_specs(k: char) -> &'static [(&'static str, &'static [&'static str])] {
    match k {
        '付' => &[("け", &["つけ", "づけ"])],
        '上' => &[("げ", &["あげ"])],
        '下' => &[("げ", &["さげ"])],
        '越' => &[("し", &["こし", "ごし"])],
        '出' => &[("し", &["だし", "ざし"])],
        '返' => &[("し", &["かえし", "がえし"])],
        '直' => &[("し", &["なおし"])],
        '渡' => &[("し", &["わたし"])],
        '貸' => &[("し", &["かし", "がし"])],
        '押' => &[("し", &["おし"])],
        '消' => &[("し", &["けし", "げし"])],
        '込' => &[("み", &["こみ", "ごみ"])],
        '組' => &[("み", &["くみ"])],
        '切' => &[("り", &["きり", "ぎり"]), ("れ", &["きれ", "ぎれ"])],
        '取' => &[("り", &["とり", "どり"])],
        '送' => &[("り", &["おくり"])],
        '帰' => &[("り", &["かえり", "がえり"])],
        '入' => &[("り", &["いり", "はいり"]), ("れ", &["いれ"])],
        '売' => &[("り", &["うり"])],
        '扱' => &[("い", &["あつかい"])],
        '払' => &[("い", &["はらい", "ばらい"])],
        '合' => &[("わせ", &["あわせ"])],
        '換' | '替' => &[("え", &["かえ", "がえ"])],
        '続' => &[("き", &["つづき", "づき"])],
        '引' => &[("き", &["ひき", "びき"])],
        '書' => &[("き", &["かき", "がき"])],
        '行' => &[("き", &["ゆき", "いき"])],
        '詰' => &[("め", &["つめ", "づめ"])],
        _ => &[],
    }
}

fn trailing_nominal_okurigana_reading_matches(
    reading_canon: &str,
    particle_tail: &str,
    required_suffixes: &[&str],
) -> bool {
    let Some(stem_reading) = reading_canon.strip_suffix(particle_tail) else {
        return false;
    };
    required_suffixes
        .iter()
        .any(|suf| stem_reading.ends_with(suf))
}

struct KanjiSkeleton {
    prefix_kana: String,
    kanji: Vec<char>,
    /// Length == kanji.len(); `gaps[i]` is the kana immediately following `kanji[i]`.
    gaps: Vec<String>,
}

fn decompose_kanji_skeleton(canon: &str) -> Option<KanjiSkeleton> {
    let mut prefix_kana = String::new();
    let mut kanji = Vec::new();
    let mut gaps: Vec<String> = Vec::new();

    for ch in canon.chars() {
        if is_kanji_char(ch) {
            kanji.push(ch);
            gaps.push(String::new());
        } else if let Some(last_gap) = gaps.last_mut() {
            last_gap.push(ch);
        } else {
            prefix_kana.push(ch);
        }
    }

    if kanji.len() < 2 {
        return None;
    }
    Some(KanjiSkeleton {
        prefix_kana,
        kanji,
        gaps,
    })
}

/// Check that the sequence of kanji-plus-okurigana segments aligns in order with
/// `reading`, leaving >= 1 kana for each kanji and matching `prefix_kana` / `trailing_kana`.
/// When `require_exact_end` is `true`, the final gap must reach the exact end of `mid`.
fn reading_aligns_with_gaps(
    reading: &str,
    prefix_kana: &str,
    gaps: &[&str],
    trailing_kana: &str,
    require_exact_end: bool,
) -> bool {
    let Some(mid_start) = reading.strip_prefix(prefix_kana) else {
        return false;
    };
    let Some(mid) = mid_start.strip_suffix(trailing_kana) else {
        return false;
    };
    let mid_chars: Vec<char> = mid.chars().collect();
    let mut pos = 0usize;
    let n = gaps.len();

    for (idx, &gap) in gaps.iter().enumerate() {
        // Each kanji needs at least 1 kana before its following okurigana gap.
        pos += 1;
        if pos > mid_chars.len() {
            return false;
        }
        if gap.is_empty() {
            continue;
        }
        let gap_chars: Vec<char> = gap.chars().collect();
        let remaining_kanji = n - 1 - idx;
        let max_start = mid_chars
            .len()
            .saturating_sub(gap_chars.len() + remaining_kanji);
        let mut found = None;
        for start in pos..=max_start {
            if mid_chars[start..start + gap_chars.len()] == gap_chars[..] {
                found = Some(start + gap_chars.len());
                break;
            }
        }
        let Some(next_pos) = found else {
            return false;
        };
        pos = next_pos;
    }
    if require_exact_end {
        pos == mid_chars.len()
    } else {
        pos <= mid_chars.len()
    }
}

/// Returns `true` when `rest` (the remainder of an attempt after a slot whose trailing
/// okurigana was omitted) is at a noun-safe boundary rather than a verb auxiliary or
/// inflection such as `ます`, `ません`, `ました`, `て`, `た`, `ない`, `たい`, or `よう`.
fn is_noun_safe_continuation(rest: &str) -> bool {
    let Some(first) = rest.chars().next() else {
        return true;
    };
    if !is_hiragana_char(first) {
        return true;
    }
    if rest.starts_with("がたい")
        || rest.starts_with("といた")
        || rest.starts_with("とく")
        || rest.starts_with("よう")
    {
        return false;
    }
    const NOUN_SAFE_HIRA_PREFIXES: &[&str] = &[
        "は",
        "が",
        "を",
        "に",
        "へ",
        "と",
        "で",
        "も",
        "の",
        "や",
        "か",
        "よ",
        "ね",
        "だ",
        "です",
        "でした",
        "でしょう",
        "じゃない",
        "じゃありません",
        "から",
        "まで",
        "より",
        "など",
        "なら",
        "なんて",
        "って",
        "だけ",
        "しか",
        "ばかり",
        "ほど",
        "くらい",
        "ぐらい",
        "こそ",
        "さえ",
        "すら",
        "ずつ",
        "たち",
        "ため",
        "ら",
        "ごと",
        "ぶり",
        "っぽい",
        "らしい",
        "みたい",
    ];
    NOUN_SAFE_HIRA_PREFIXES
        .iter()
        .any(|p| rest.starts_with(p))
}

fn cand_omitted_trailing_okurigana(cand: &str, raw_targets: &[String]) -> bool {
    let Some(last) = cand.chars().last() else {
        return false;
    };
    if !is_kanji_char(last) {
        return false;
    }
    let mut has_longer_kanji_kana_target = false;
    for raw in raw_targets {
        let canon = canonicalize_orthography_chars(raw);
        if canon == cand {
            return false;
        }
        if canon.chars().any(is_kanji_char) && canon.chars().last().is_some_and(is_hiragana_char) {
            has_longer_kanji_kana_target = true;
        }
    }
    has_longer_kanji_kana_target
}

fn is_noun_boundary_tail(tail: &str) -> bool {
    matches!(
        tail,
        "" | "は"
            | "が"
            | "を"
            | "に"
            | "へ"
            | "と"
            | "で"
            | "も"
            | "の"
            | "や"
            | "か"
            | "よ"
            | "ね"
            | "だ"
            | "です"
            | "でした"
            | "だった"
            | "だよ"
            | "だね"
            | "ですよ"
            | "ですね"
            | "ですか"
            | "から"
            | "まで"
            | "より"
            | "には"
            | "では"
            | "とは"
            | "にも"
            | "でも"
            | "とも"
            | "への"
            | "での"
            | "との"
            | "からの"
            | "までの"
    )
}

fn match_okurigana_prefix_one(
    haystack_canon: &str,
    target_canon: &str,
    reading_canon: &str,
) -> Option<usize> {
    let t_skel = decompose_kanji_skeleton(target_canon)?;
    let n = t_skel.kanji.len();
    if !haystack_canon.starts_with(&t_skel.prefix_kana) {
        return None;
    }
    let mut pos = t_skel.prefix_kana.len();
    let mut aligned_gaps: Vec<&str> = Vec::with_capacity(n);

    for i in 0..n {
        let k = t_skel.kanji[i];
        let rest = &haystack_canon[pos..];
        let ch = rest.chars().next()?;
        if ch != k {
            return None;
        }
        pos += ch.len_utf8();

        if i + 1 < n {
            let t_gap = t_skel.gaps[i].as_str();
            let rest_after = &haystack_canon[pos..];
            if !t_gap.is_empty() {
                if rest_after.starts_with(t_gap) {
                    pos += t_gap.len();
                    aligned_gaps.push(t_gap);
                } else if internal_okurigana_options(k).contains(&t_gap)
                    && rest_after.starts_with(t_skel.kanji[i + 1])
                {
                    // Learner omitted target's okurigana between kanji.
                    aligned_gaps.push(t_gap);
                } else {
                    return None;
                }
            } else if let Some(&okuri) = internal_okurigana_options(k).iter().find(|&&ok| {
                rest_after
                    .strip_prefix(ok)
                    .is_some_and(|after| after.starts_with(t_skel.kanji[i + 1]))
            }) {
                // Learner inserted valid okurigana between kanji where target omitted it.
                pos += okuri.len();
                aligned_gaps.push(okuri);
            } else {
                aligned_gaps.push("");
            }
        }
    }

    // Match trailing kana after the last kanji `k_last`.
    // Trailing nominal okurigana omission/insertion only applies when the last two kanji
    // form a tight compound (gap is empty or valid okurigana of `k_{n-2}`) and the
    // remainder after okurigana is empty or a noun-attaching particle/copula.
    let k_prev = t_skel.kanji[n - 2];
    let prev_gap = t_skel.gaps[n - 2].as_str();
    let tight_compound_end =
        prev_gap.is_empty() || internal_okurigana_options(k_prev).contains(&prev_gap);

    let k_last = t_skel.kanji[n - 1];
    let t_tail = t_skel.gaps[n - 1].as_str();
    let rest_tail = &haystack_canon[pos..];

    if tight_compound_end {
        // Variant 3: learner inserted nominal okurigana right before `t_tail` (e.g. `受付` -> `受け付け`, `受付は` -> `受け付けは`).
        if is_noun_boundary_tail(t_tail) {
            for &(ok, req_suffixes) in trailing_nominal_okurigana_specs(k_last) {
                if !trailing_nominal_okurigana_reading_matches(
                    reading_canon,
                    t_tail,
                    req_suffixes,
                ) {
                    continue;
                }
                if let Some(after_ok) = rest_tail.strip_prefix(ok) {
                    if after_ok.starts_with(t_tail) {
                        let end = pos + ok.len() + t_tail.len();
                        aligned_gaps.push(ok);
                        if reading_aligns_with_gaps(
                            reading_canon,
                            &t_skel.prefix_kana,
                            &aligned_gaps,
                            t_tail,
                            true,
                        ) {
                            return Some(end);
                        }
                        aligned_gaps.pop();
                    }
                }
            }
        }

        // Variant 2: `t_tail` starts with nominal okurigana that learner omitted (e.g. `申し込み` -> `申込`).
        for &(ok, req_suffixes) in trailing_nominal_okurigana_specs(k_last) {
            if let Some(after_ok) = t_tail.strip_prefix(ok) {
                if is_noun_boundary_tail(after_ok)
                    && rest_tail.starts_with(after_ok)
                    && (!after_ok.is_empty()
                        || is_noun_safe_continuation(&rest_tail[after_ok.len()..]))
                    && trailing_nominal_okurigana_reading_matches(
                        reading_canon,
                        after_ok,
                        req_suffixes,
                    )
                {
                    let end = pos + after_ok.len();
                    aligned_gaps.push("");
                    if reading_aligns_with_gaps(
                        reading_canon,
                        &t_skel.prefix_kana,
                        &aligned_gaps,
                        t_tail,
                        false,
                    ) {
                        return Some(end);
                    }
                    aligned_gaps.pop();
                }
            }
        }
    }

    // Variant 1: exact match of `t_tail` (handles `入口は` <-> `入り口は`, `引っ越しました` <-> `引越しました`).
    if rest_tail.starts_with(t_tail) {
        let end = pos + t_tail.len();
        aligned_gaps.push("");
        if reading_aligns_with_gaps(
            reading_canon,
            &t_skel.prefix_kana,
            &aligned_gaps,
            t_tail,
            false,
        ) {
            return Some(end);
        }
    }

    None
}

/// Match a canonicalized `haystack_canon` prefix against pre-expanded surfaces,
/// falling back to algorithmic kanji-okurigana prefix alignment when `raw_targets`
/// contains a 2+ kanji compound with a kana `reading_hint`.
pub fn match_surface_prefix(
    haystack_canon: &str,
    expanded_surfaces: &[String],
    raw_targets: &[String],
    reading_hint: Option<&str>,
) -> Option<usize> {
    for cand in expanded_surfaces {
        if !cand.is_empty() && haystack_canon.starts_with(cand.as_str()) {
            if cand_omitted_trailing_okurigana(cand, raw_targets)
                && !is_noun_safe_continuation(&haystack_canon[cand.len()..])
            {
                continue;
            }
            return Some(cand.len());
        }
    }
    let read_canon = reading_hint
        .map(canonicalize_orthography_chars)
        .filter(|r| !r.is_empty() && !r.chars().any(is_kanji_char))
        .or_else(|| {
            raw_targets
                .iter()
                .map(|s| canonicalize_orthography_chars(s))
                .find(|s| !s.is_empty() && !s.chars().any(is_kanji_char))
        })?;
    let mut best_len: Option<usize> = None;
    for target in raw_targets {
        let target_c = canonicalize_orthography_chars(target);
        if !target_c.chars().any(is_kanji_char) {
            continue;
        }
        if let Some(len) = match_okurigana_prefix_one(haystack_canon, &target_c, &read_canon) {
            if best_len.is_none_or(|prev| len > prev) {
                best_len = Some(len);
            }
        }
    }
    best_len
}

/// Return all distinct matching byte-prefix lengths of `haystack_canon` against
/// `expanded_surfaces` and algorithmic kanji-okurigana variants (longest first).
pub fn match_surface_prefix_lengths(
    haystack_canon: &str,
    expanded_surfaces: &[String],
    raw_targets: &[String],
    reading_hint: Option<&str>,
) -> Vec<usize> {
    let mut lengths = Vec::new();
    for cand in expanded_surfaces {
        if !cand.is_empty()
            && haystack_canon.starts_with(cand.as_str())
            && !lengths.contains(&cand.len())
        {
            if cand_omitted_trailing_okurigana(cand, raw_targets)
                && !is_noun_safe_continuation(&haystack_canon[cand.len()..])
            {
                continue;
            }
            lengths.push(cand.len());
        }
    }
    let read_canon = reading_hint
        .map(canonicalize_orthography_chars)
        .filter(|r| !r.is_empty() && !r.chars().any(is_kanji_char))
        .or_else(|| {
            raw_targets
                .iter()
                .map(|s| canonicalize_orthography_chars(s))
                .find(|s| !s.is_empty() && !s.chars().any(is_kanji_char))
        });
    if let Some(read_c) = read_canon {
        for target in raw_targets {
            let target_c = canonicalize_orthography_chars(target);
            if !target_c.chars().any(is_kanji_char) {
                continue;
            }
            if let Some(len) = match_okurigana_prefix_one(haystack_canon, &target_c, &read_c) {
                if !lengths.contains(&len) {
                    lengths.push(len);
                }
            }
        }
    }
    lengths.sort_by(|a, b| b.cmp(a));
    lengths
}

/// Exact full-string match of `candidate_canon` against pre-expanded surfaces or
/// algorithmic kanji-okurigana equivalence.
pub fn matches_surface_exact(
    candidate_canon: &str,
    expanded_surfaces: &[String],
    raw_targets: &[String],
    reading_hint: Option<&str>,
) -> bool {
    if candidate_canon.is_empty() {
        return false;
    }
    if expanded_surfaces.iter().any(|s| s == candidate_canon) {
        return true;
    }
    match_surface_prefix(candidate_canon, expanded_surfaces, raw_targets, reading_hint)
        == Some(candidate_canon.len())
}

/// Match a standalone vocabulary input against `accepted_surfaces` / `accepted_readings`.
/// Preserves exact ASCII-lowercase matching for symbolic tokens and strict reading-only
/// matching when `allow_orthography_variants` is `false` (`SurfaceToReading`).
pub fn matches_vocab_surfaces(
    targets: &[String],
    readings: &[String],
    allow_orthography_variants: bool,
    normalized_input_case: &str,
) -> bool {
    let norm_lower = normalized_input_case.to_ascii_lowercase();
    if targets
        .iter()
        .any(|t| crate::normalize_surface(t).to_ascii_lowercase() == norm_lower)
    {
        return true;
    }
    if !allow_orthography_variants {
        return false;
    }
    let candidate_canon = canonicalize_orthography_chars(normalized_input_case);
    if candidate_canon.is_empty() {
        return false;
    }
    let reading_hint = readings
        .iter()
        .map(|r| canonicalize_orthography_chars(r))
        .find(|r| !r.is_empty() && !r.chars().any(is_kanji_char));
    let expanded = expand_orthography_surfaces(targets, reading_hint.as_deref());
    matches_surface_exact(
        &candidate_canon,
        &expanded,
        targets,
        reading_hint.as_deref(),
    )
}

/// Expand lattice/extra reading pairs `(surf, reading)` with equivalent orthographic
/// surface forms (e.g., `子どもたち -> こどもたち` also registers `子供たち -> こどもたち`,
/// `入口 -> いりぐち` also registers `入り口 -> いりぐち`) and populate safe fallback
/// kanji readings (`全然 -> ぜんぜん`, `子供 -> こども`, etc.) without overwriting
/// context-specific lattice readings.
pub fn populate_orthography_readings(pairs: &mut BTreeMap<String, String>) {
    let snapshot: Vec<(String, String)> = pairs
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for (surf, read) in &snapshot {
        let expanded = expand_orthography_surfaces(std::slice::from_ref(surf), Some(read));
        for var in expanded {
            if var.chars().any(is_kanji_char) {
                pairs.entry(var).or_insert_with(|| read.clone());
            }
        }
    }

    // Add group readings and safe kana->kanji readings with `or_insert` so lattice
    // context readings always take precedence over generic fallback readings.
    for &(read, forms) in KANJI_COMPONENT_GROUPS {
        let read_h = to_hiragana_compact(read);
        if read_h.is_empty() || read_h.chars().any(is_kanji_char) {
            continue;
        }
        for &form in forms {
            let form_c = canonicalize_orthography_chars(form);
            if form_c.chars().any(is_kanji_char) {
                pairs.entry(form_c).or_insert_with(|| read_h.clone());
            }
        }
    }
    for &(read, forms) in WHOLE_WORD_KANJI_GROUPS {
        let read_h = to_hiragana_compact(read);
        if read_h.is_empty() || read_h.chars().any(is_kanji_char) {
            continue;
        }
        for &form in forms {
            let form_c = canonicalize_orthography_chars(form);
            if form_c.chars().any(is_kanji_char) {
                pairs.entry(form_c).or_insert_with(|| read_h.clone());
            }
        }
    }
    for &(kana, kanjis) in SAFE_KANA_TO_KANJI {
        let read_h = to_hiragana_compact(kana);
        if read_h.is_empty() || read_h.chars().any(is_kanji_char) {
            continue;
        }
        for &k in kanjis {
            let k_c = canonicalize_orthography_chars(k);
            if k_c.chars().any(is_kanji_char) {
                pairs.entry(k_c).or_insert_with(|| read_h.clone());
            }
        }
    }
    // Safe fallback for `子供`/`子ども` and `友達`/`友だち` even if not in lattice:
    pairs
        .entry("子供".to_owned())
        .or_insert_with(|| "こども".to_owned());
    pairs
        .entry("子ども".to_owned())
        .or_insert_with(|| "こども".to_owned());
    pairs
        .entry("友達".to_owned())
        .or_insert_with(|| "ともだち".to_owned());
    pairs
        .entry("友だち".to_owned())
        .or_insert_with(|| "ともだち".to_owned());
    pairs
        .entry("入口".to_owned())
        .or_insert_with(|| "いりぐち".to_owned());
    pairs
        .entry("入り口".to_owned())
        .or_insert_with(|| "いりぐち".to_owned());
    pairs
        .entry("出入口".to_owned())
        .or_insert_with(|| "でいりぐち".to_owned());
    pairs
        .entry("出入り口".to_owned())
        .or_insert_with(|| "でいりぐち".to_owned());
    pairs
        .entry("受付".to_owned())
        .or_insert_with(|| "うけつけ".to_owned());
    pairs
        .entry("受け付け".to_owned())
        .or_insert_with(|| "うけつけ".to_owned());
    pairs
        .entry("受付け".to_owned())
        .or_insert_with(|| "うけつけ".to_owned());
}

fn to_hiragana_compact(s: &str) -> String {
    canonicalize_orthography_chars(s)
        .chars()
        .map(kata_to_hira_char)
        .filter(|&c| is_hiragana_char(c) || is_kanji_char(c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_kodomo_and_okurigana_variants_bidirectionally() {
        let exp1 = expand_orthography_surfaces(
            &["こどもたち".to_owned(), "子どもたち".to_owned()],
            Some("こどもたち"),
        );
        assert!(exp1.contains(&"子供たち".to_owned()));
        assert!(exp1.contains(&"子供達".to_owned()));
        assert!(exp1.contains(&"子ども達".to_owned()));

        let exp2 = expand_orthography_surfaces(
            &["こどもたち".to_owned(), "子供たち".to_owned()],
            Some("こどもたち"),
        );
        assert!(exp2.contains(&"子どもたち".to_owned()));

        let exp_zenzen = expand_orthography_surfaces(&["ぜんぜん".to_owned()], Some("ぜんぜん"));
        assert!(exp_zenzen.contains(&"全然".to_owned()));
    }

    #[test]
    fn algorithmic_okurigana_prefix_and_exact_matching_handles_compounds_safely() {
        let raw = vec!["いりぐち".to_owned(), "入口".to_owned()];
        let exp = expand_orthography_surfaces(&raw, Some("いりぐち"));
        assert!(matches_surface_exact(
            "入り口",
            &exp,
            &raw,
            Some("いりぐち")
        ));
        assert_eq!(
            match_surface_prefix("入り口はそちら", &exp, &raw, Some("いりぐち")),
            Some("入り口".len())
        );

        let raw_uketsuke = vec!["うけつけ".to_owned(), "受け付け".to_owned()];
        let exp_uketsuke = expand_orthography_surfaces(&raw_uketsuke, Some("うけつけ"));
        assert!(matches_surface_exact(
            "受付",
            &exp_uketsuke,
            &raw_uketsuke,
            Some("うけつけ")
        ));

        // Wrong okurigana / wrong inflection must NOT match.
        let raw_moushikomi = vec!["もうしこみ".to_owned(), "申込".to_owned()];
        let exp_moushikomi = expand_orthography_surfaces(&raw_moushikomi, Some("もうしこみ"));
        assert!(matches_surface_exact(
            "申し込み",
            &exp_moushikomi,
            &raw_moushikomi,
            Some("もうしこみ")
        ));
        assert!(!matches_surface_exact(
            "申し込む",
            &exp_moushikomi,
            &raw_moushikomi,
            Some("もうしこみ")
        ));
    }

    #[test]
    fn rejects_wrong_kanji_homophones() {
        let raw = vec!["あつい".to_owned(), "暑い".to_owned()];
        let exp = expand_orthography_surfaces(&raw, Some("あつい"));
        assert!(!matches_surface_exact("熱い", &exp, &raw, Some("あつい")));
        assert!(!matches_surface_exact("厚い", &exp, &raw, Some("あつい")));
    }

    #[test]
    fn kyujitai_and_iteration_mark_canonicalize_cleanly() {
        assert_eq!(canonicalize_orthography_chars("人々"), "人人");
        assert_eq!(canonicalize_orthography_chars("渡邊"), "渡辺");
        assert_eq!(canonicalize_orthography_chars("氣持"), "気持");
        assert_eq!(canonicalize_orthography_chars("５月"), "5月");
    }

    #[test]
    fn static_tables_are_already_canonical() {
        for &(read, forms) in KANJI_COMPONENT_GROUPS {
            assert_eq!(canonicalize_orthography_chars(read), read);
            for &f in forms {
                assert_eq!(canonicalize_orthography_chars(f), f);
            }
        }
        for &(read, forms) in WHOLE_WORD_KANJI_GROUPS {
            assert_eq!(canonicalize_orthography_chars(read), read);
            for &f in forms {
                assert_eq!(canonicalize_orthography_chars(f), f);
            }
        }
        for &(kana, kanjis) in SAFE_KANA_TO_KANJI {
            assert_eq!(canonicalize_orthography_chars(kana), kana);
            for &k in kanjis {
                assert_eq!(canonicalize_orthography_chars(k), k);
            }
        }
    }
}
