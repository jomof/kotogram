# Kotogram Japanese Morphology Grid Audit Specification

- **Status:** Draft v1 (structural inventory & audit checklist — **not learner-facing prose**)
- **Companion spec:** `docs/spec/lp-schema.md` (`kotogram-lp/v1`)
- **Authorship note:** Contains **only** technical linguistic paradigm specifications, canonical citation headwords/inflections, and audit cell IDs. Zero learner-facing explanations, quiz prompts, or example sentences appear here; all learner prose must be authored by authorized Claude Opus / Fable roles.

---

## 1. Purpose & Canonical Cell ID Scheme

This specification defines the complete structural morphology grid required for the Kotogram edition `G` audit (Crosswalk Item 2 in the project plan). Every productive inflectional rule, irregular paradigm, auxiliary-chain composition, and cross-cutting morphosyntactic contrast is assigned a canonical audit cell ID referenced from `LpNode.morphology_refs`:

```text
morph:<class>:<slot>[:<variant>]
```

- **Productive rules** map to `LpKind::MorphologyRule` (shared across all regular lexemes of `<class>`).
- **Exceptions and class-membership traps** map to `LpKind::LexicalException` (linking back to the regular rule in `confusables` and `co_practice`).
- **UniDic/NINJAL alignment note:** Cells align with `SUW` (Short Unit Word) conjugation classes (`五段`, `上一段`, `下一段`, `カ行変格`, `サ行変格`, `形容詞`, `形状詞`, `助動詞`) and `LUW` (Long Unit Word) multi-morpheme predicates for corpus frequency counting.
- **Audit states (tracked per cell during curation):** `covered` | `split_needed` | `missing` | `exception_missing` | `deferred_v2_archaic`.

---

## 2. Canonical Inflectional Slot Inventory

Maps productive learner-facing grammatical slots to traditional `学校文法` six-stem (`活用形`) and modern descriptive stems:

| Slot ID | Classical Stem (`活用形`) | Primary Function / Attachment |
| :--- | :--- | :--- |
| `dict` | `終止形` / `連体形` | Plain non-past affirmative (conclusive & attributive) |
| `neg_stem` / `nai` | `未然形` (a-row) | Plain non-past negative (`〜ない`, `〜ず`) |
| `masu` / `renyou` | `連用形` (i-row) | Infinitive/conjunctive stem (`〜ます`, `〜たい`, `〜ながら`, `〜やすい`, compounds) |
| `te` | `連用形` (`音便形`) | Conjunctive `〜て` / `〜で` (chaining, aspect, benefactives) |
| `ta` | `連用形` (`音便形`) | Plain past / perfective `〜た` / `〜だ` (also `〜たら`, `〜たり`) |
| `ba` | `仮定形` (e-row) | Conditional `〜ば` |
| `imp` | `命令形` | Plain imperative |
| `vol` | `未然形` (o-row / `意向形`) | Volitional / cohortative `〜(よ)う` |
| `pot` | Derived (e-row / `られる`) | Potential (re-types to `ichidan`) |
| `pass` | Derived (`(ら)れる`) | Passive / spontaneous / honorific (re-types to `ichidan`) |
| `caus` | Derived (`(さ)せる`) | Causative (re-types to `ichidan`) |
| `caus_pass` | Derived (`(さ)せられる` / `される`) | Causative-passive (re-types to `ichidan`) |
| `neg_te` | `未然形` + `ないで` / `なくて` | Negative conjunctive (distinguish `ないで` vs `なくて`!) |
| `neg_past` | `未然形` + `なかった` | Plain past negative |
| `tara` / `tari` | `音便形` + `ら` / `り` | Conditional `〜たら` / representative `〜たり` |
| `zu` | `未然形` + `ず(に)` | Formal/literary negative (`する` → `せず`) |
| `pol_pres` / `pol_neg` / `pol_past` / `pol_neg_past` | `連用形` + `ます` | Polite predicate paradigms (see Section 8) |

---

## 3. Verbs — Godan (`五段`) Complete Ending Grid

### 3.1 Nine Regular Endings & Onbin (`音便`)
> **Granularity note:** Although `godan_w`, `godan_t`, and `godan_r` share `促音便` (`って`/`った`), they MUST remain **separate stem LP families** because their `未然形` (`わ`/`た`/`ら`), `連用形` (`い`/`ち`/`り`), `仮定形` (`え`/`て`/`れ`), and `意向形` (`おう`/`とう`/`ろう`) differ systematically. In particular, `godan_w` (`-う`, historical `ハ`→`ワ` row) takes **`-わ-`** in the negative (`買わない`, never `*買あない`).

| Class ID | Ending | Citation | `nai` (`未然`) | `renyou` (`連用`) | `te` / `ta` (`音便`) | Onbin Type | `ba` | `imp` | `vol` | `pot` | `pass` | `caus` |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `godan_w` | `-う` | `買う` | `買わない` | `買い` | `買って` / `買った` | `促音便` (geminate) | `買えば` | `買え` | `買おう` | `買える` | `買われる` | `買わせる` |
| `godan_t` | `-つ` | `待つ` | `待たない` | `待ち` | `待って` / `待った` | `促音便` (geminate) | `待てば` | `待て` | `待とう` | `待てる` | `待たれる` | `待たせる` |
| `godan_r` | `-る` | `取る` | `取らない` | `取り` | `取って` / `取った` | `促音便` (geminate) | `取れば` | `取れ` | `取ろう` | `取れる` | `取られる` | `取らせる` |
| `godan_k` | `-く` | `書く` | `書かない` | `書き` | `書いて` / `書いた` | `イ音便` (unvoiced) | `書けば` | `書け` | `書こう` | `書ける` | `書かれる` | `書かせる` |
| `godan_g` | `-ぐ` | `泳ぐ` | `泳がない` | `泳ぎ` | `泳いで` / `泳いだ` | `イ音便` (voiced) | `泳げば` | `泳げ` | `泳ごう` | `泳げる` | `泳がれる` | `泳がせる` |
| `godan_s` | `-す` | `話す` | `話さない` | `話し` | `話して` / `話した` | none | `話せば` | `話せ` | `話そう` | `話せる` | `話される` | `話させる` |
| `godan_n` | `-ぬ` | `死ぬ` *(sole modern)* | `死なない` | `死に` | `死んで` / `死んだ` | `撥音便` (nasal) | `死ねば` | `死ね` | `死のう` | `死ねる` | `死なれる` | `死なせる` |
| `godan_b` | `-ぶ` | `遊ぶ` | `遊ばない` | `遊び` | `遊んで` / `遊んだ` | `撥音便` (nasal) | `遊べば` | `遊べ` | `遊ぼう` | `遊べる` | `遊ばれる` | `遊ばせる` |
| `godan_m` | `-む` | `飲む` | `飲まない` | `飲み` | `飲んで` / `飲んだ` | `撥音便` (nasal) | `飲めば` | `飲め` | `飲もう` | `飲める` | `飲まれる` | `飲ませる` |

### 3.2 Godan Causative-Passive (`使役受身`) & Short Form Constraint
| Subclass | Full (`-せられる`) | Short (`-される`) | Constraint / Note |
| :--- | :--- | :--- | :--- |
| `godan_w/t/r/k/g/n/b/m` | `買わせられる`, `飲ませられる` | `買わされる`, `飲まされる` | Both valid; short form predominates in contemporary speech. |
| `godan_s` | `話させられる` | **INVALID** (`*話される` = passive) | Must block short-form contraction; `morph:godan_s:caus_pass` is a distinct LP/exception constraint. |

### 3.3 Godan-r vs. Ichidan Homophonous-Ending Audit List (`LexicalException` / Class Traps)
Verbs ending in `-iru` / `-eru` that inflect as **`godan_r`** (not `ichidan`):
- **Core high-frequency:** `帰る` (vs ichidan `変える`), `切る` (vs `着る`), `知る`, `入る`, `走る`, `要る` (vs `居る`), `減る`, `滑る`, `喋る`, `蹴る`, `限る`, `握る`, `参る`, `焦る`, `散る`, `照る`, `練る` (vs `寝る`), `掘る`, `混じる` (vs `混ぜる`), `湿る`, `茂る`, `罵る`, `契る`, `嘲る`, `遮る`, `覆る`, `蘇る`, `翻る`.
- **Audit requirement:** Homophonous pairs (`かえる`, `きる`, `いる`, `ねる`) carry bidirectional `confusables` links (`relation: homophone`) in `lp-schema.md`.

---

## 4. Verbs — Godan Irregulars & Special Paradigms

| Cell Prefix | Lexeme(s) | Irregular Cell(s) | Required Exception Form(s) | Disallowed Regularized Form |
| :--- | :--- | :--- | :--- | :--- |
| `morph:exc_iku` | `行く` (`いく`/`ゆく`) | `te`, `ta`, `tara`, `tari` | `行って`, `行った`, `行ったら`, `行ったり` (`ゆく` allows `行って` and archaic `行いて`) | `*行いて`, `*行いた` (for `いく`) |
| `morph:exc_aru` | `ある` (`有る`/`在る`) | `nai`, `neg_past`, `neg_ba`, `zu` | `ない`, `なかった`, `なければ`, `あらず` (archaic/literary), polite `ありません`/`ありませんでした` | `*あらない`, `*あらなかった` |
| `morph:exc_tou` | `問う`, `請う`, `厭う` | `te`, `ta`, `tara`, `tari` | `問うて`, `問うた`, `請うて`, `厭うて` (`ウ音便`) | `*問って`, `*請った` (standard) |
| `morph:exc_hon_r` | `いらっしゃる`, `おっしゃる`, `くださる`, `なさる` | `renyou` (before `ます`), `imp`, `te`/`ta` | `いらっしゃいます`, `おっしゃいます`, `くださいます`, `なさいます`; imp `いらっしゃい`, `おっしゃい`, `ください`, `なさい`; `te`: `いらっしゃって` (variant `いらして`), `おっしゃって`, `くださって`, `なさって` (variant `なすって`) | `*いらっしゃります`, `*くだされ` (modern) |
| `morph:exc_gozaru` | `ござる` | `renyou` + defective slots | `ございます`, `ございません`, `ございました`, `ございませんでした`, `ございましょう`, `ございまして`, `ござる` (archaic) | Unmarked plain `*ござらない` in modern standard |
| `morph:exc_kureru` | `くれる` *(ichidan)* | `imp` | `くれ` (colloquial); formal/literary `くれよ` | `*くれろ` |
| `morph:exc_eru` | `得る` *(ichidan)* | `dict` (`終止`/`連体`) | `える` / `うる` (`nai` `えない`, `te` `えて`, `ba` `えれば`/`うれば`) | `*うない` |

---

## 5. Verbs — Ichidan (`一段`) & Irregulars (`サ変` / `カ変`)

### 5.1 Regular Ichidan (`上一段 -iru`, `下一段 -eru`)
| Class ID | Citation | Stem | `nai` | `renyou` | `te` / `ta` | `ba` | `imp` (spoken / written) | `vol` | `pot` | `pass` | `caus` | `caus_pass` |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ichidan_kami` | `見る` | `見-` | `見ない` | `見` | `見て` / `見た` | `見れば` | `見ろ` / `見よ` | `見よう` | `見られる` *(colloq. `見れる`)* | `見られる` | `見させる` | `見させられる` |
| `ichidan_shimo` | `食べる` | `食べ-` | `食べない` | `食べ` | `食べて` / `食べた` | `食べれば` | `食べろ` / `食べよ` | `食べよう` | `食べられる` *(colloq. `食べれる`)* | `食べられる` | `食べさせる` | `食べさせられる` |

- **Syncretism audit:** On ichidan verbs, `-(ら)れる` realizes **potential**, **passive**, **spontaneous**, and **honorific** identically. These MUST be modeled as **distinct LPs** linked via `confusables` (`relation: morphological_syncretism`), disambiguated by argument structure and context.
- **Non-standard colloquial variants:** `ら抜き言葉` (`見れる`, `食べれる`) is attested in spoken CEJC and flagged `nonstandard_colloquial: true` in `register_profile` (rejected when `register_gating == required_exact` on formal/standard prompts; optional `alternate_valid` when casual/unmarked). `さ入れ言葉` (`*行かさせる`, `*読まさせる`) is flagged `negative_invalid` in standard prompts.

### 5.2 Irregular `する` (`サ行変格`) & `来る` (`カ行変格`)
| Class ID | Citation | `nai` | `zu` | `renyou` | `te` / `ta` | `ba` | `imp` | `vol` | `pot` | `pass` | `caus` | `caus_pass` |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `irreg_suru` | `する` | `しない` | `せず(に)` | `し` | `して` / `した` | `すれば` | `しろ` / `せよ` | `しよう` | `できる` *(suppletive)* | `される` | `させる` | `させられる` |
| `irreg_kuru` | `来る` | `こない` | `こず(に)` | `き` | `きて` / `きた` | `くれば` | `こい` | `こよう` | `こられる` *(colloq. `これる`)* | `こられる` | `こさせる` | `こさせられる` |

- **`来る` orthography/reading trap:** The single kanji `来` maps to three readings (`こ`, `き`, `く`) across slots. Must carry a dedicated `LpKind::Orthography` or `LexicalException` audit link (`morph:irreg_kuru:reading_alternation`).
- **Single-kanji `サ変` hybrids (N2–N1 audit):**
  - `morph:hybrid_sahen_s`: `愛する`, `訳する`, `察する`, `達する`, `熱する`, `発する`, `課する`, `関する` — partial shift toward `godan_s` (e.g., `愛さない` alongside `愛しない`, `愛せる`, `愛される`, `愛して`, `愛そう`).
  - `morph:hybrid_zuru_jiru`: `信ずる`↔`信じる`, `論ずる`↔`論じる`, `感ずる`↔`感じる`, `禁ずる`↔`禁じる`, `応ずる`↔`応じる`, `演ずる`↔`演じる`, `通ずる`↔`通じる` — `サ変` (`-ずる`, neg `-ぜず`/`-じない`) vs `上一段` (`-じる`, neg `-じない`). Track `〜ずる` as `formality_medium: formal | literary_written`.
- **Short causative `〜す`:** Spoken/colloquial `食べさす`, `見さす`, `さす` (`godan_s`-like) vs standard `〜させる`; track separately in register audit.

---

## 6. Adjectives — `い`-Adjectives (`形容詞`) & Exceptions

| Slot ID | Regular (`高い`) | Suppletive (`いい` / `よい`) | `ない` (adj) | Note |
| :--- | :--- | :--- | :--- | :--- |
| `dict` / `attr` | `高い` | `いい` / `よい` | `ない` | Only conclusive/attributive permits `いい`. |
| `adv` (`連用`) | `高く` | `よく` | `なく` | Combines with `なる` / `する` / clause verbs. |
| `neg_plain` | `高くない` | `よくない` | *(n/a)* | — |
| `neg_pol_a` | `高くないです` | `よくないです` | *(n/a)* | Standard contemporary spoken polite. |
| `neg_pol_b` | `高くありません` | `よくありません` | *(n/a)* | Slightly more formal polite (`くございません` hyperpolite / `う音便` `高うございます` archaic/formulaic). |
| `past_plain` | `高かった` | `よかった` | `なかった` | — |
| `past_pol` | `高かったです` | `よかったです` | `なかったです` | Note `*高くありました` is ungrammatical in modern standard. |
| `neg_past_plain` | `高くなかった` | `よくなかった` | *(n/a)* | — |
| `neg_past_pol` | `高くなかったです` / `高くありませんでした` | `よくなかったです` / `よくありませんでした` | *(n/a)* | — |
| `te` | `高くて` | `よくて` | `なくて` | Contrast with verbal `V-ないで` (Section 8). |
| `ba` | `高ければ` | `よければ` | `なければ` | Colloq. `高けりゃ` / `なけりゃ` / `なきゃ`. |
| `tara` | `高かったら` | `よかったら` | `なかったら` | — |
| `evid_sou` | `高そう` | **`よさそう`** | **`なさそう`** | **Mandatory `さ`-insertion exception** (`morph:exc_ii_nai:sa_insert`). |
| `excess_sugiru` | `高すぎる` | `よすぎる` | `なさすぎる` | Also `さ`-insertion on `ない`. |
| `vol_conj` | `高かろう` *(literary)* | `よかろう` *(literary)* | `なかろう` *(literary)* | N1/literary; everyday uses `高いだろう` / `高いでしょう`. |
| `nom_sa` / `mi` | `高さ` / `高み` | `よさ` | `なさ` | `〜さ` productive; `〜み` lexically restricted. |

**Additional `い`-adjective audit exceptions:**
- `morph:exc_ii_compounds`: `かっこいい`, `頭がいい`, `仲がいい` inherit `よい` stem (`かっこよかった`, `*かっくなかった`).
- `morph:exc_ooi`: `多い` resists bare neutral attributive modification before nouns (uses `多くのN` or `Nが多い`).
- `morph:exc_rentaishi_hybrid`: `大きい`/`大きな`, `小さい`/`小さな`, `おかしい`/`おかしな` — `-な` forms are strictly attributive (cannot stand as predicates: `*これは大きなだ`).
- `morph:exc_hoshii`: `ほしい` (`i`-adj inflection; requires `が`-marked object; `V-てほしい` optative; third-person `ほしがる` → `godan_r`).
- `morph:exc_arigatou`: `ウ音便` fossilized polite stems (`ありがとうございます`, `おはようございます`, `おめでとうございます`, `よろしゅうございます`).

---

## 7. `な`-Adjectives (`形容動詞`), `の`-Adjectives & Copula Matrix

### 7.1 Copula Paradigm Across 5 Register Tiers
| Slot ID | Plain (`だ`) | Polite (`です`) | Formal Written (`である`) | Formal Spoken (`であります`) | Hyperpolite (`でございます`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pres_aff` | `だ` | `です` | `である` | `であります` | `でございます` |
| `pres_neg` | `ではない` / `じゃない` / `でない` | `ではありません` / `じゃありません` / `ではないです` / `じゃないです` | `ではない` / `にあらず` *(archaic)* | `ではありません` | `ございません` (`ではございません`) |
| `past_aff` | `だった` | `でした` | `であった` | `でありました` | `でございました` |
| `past_neg` | `ではなかった` / `じゃなかった` | `ではありませんでした` / `じゃありませんでした` / `ではなかったです` / `じゃなかったです` | `ではなかった` | `ではありませんでした` | `ではございませんでした` |
| `te` | `で` | `で` *(rarely `でして`)* | `であって` | `でありまして` | `でございまして` |
| `neg_te` | `ではなくて` / `じゃなくて` / `ではなく` / `じゃなく` | *(same)* | `ではなく` / `でなく` | *(same)* | `ではなく` |
| `cond_ba` | `なら(ば)` / `であれば` | `なら` / `でしたら` | `であれば` | `であれば` | `でございましたら` |
| `cond_tara` | `だったら` | `でしたら` | `であったら` | `でありましたら` | `でございましたら` |
| `conj` | `だろう` | `でしょう` | `であろう` | `でありましょう` | `でございましょう` |
| `attr` (`na-adj`) | **`〜な` N** | *(clause-medial stays `な`)* | `〜である` N | `〜である` N | `〜でございます` N *(rare)* |
| `attr` (noun) | **`〜の` N** | *(clause-medial stays `の`)* | `〜である` N | `〜である` N | `〜である` N |
| `adv` (`na-adj`) | `〜に` | — | `〜に` | `〜に` | `〜に` |

### 7.2 Boundary Subclasses
- **`の`-adjectives (`の`形容詞 / `morph:no_adj`):** `本当`, `特別`, `別`, `普通`, `病気`, `最高`, `最低`, `緑`, `永遠` (some alternate `な`/`の` with nuance shift, e.g., `特別な` vs `特別の`, `本当の` vs `*本当な`).
- **`同じ` (`morph:exc_onaji`):** Bare pre-nominal `同じN` (not `*同じなN`), yet `同じな` before `ので`/`のに`/`の`; predicate `同じだ`/`同じです`.
- **Literary `タルト形容動詞` (`morph:taruto_adj`):** `堂々たる`/`堂々と`, `悠々たる`/`悠々と`, `毅然たる`/`毅然と` (N1/formal written).
- **Pre-`ので`/`のに`/`んだ` retention:** `na-adj` and nouns require `な` (`静かなので`, `学生なので`, not `*静かだので`).
- **Pre-`なら`/`らしい`/`かもしれない`/`でしょう`:** `だ` is omitted (`静かかもしれない`, not `*静かだかもしれない`).
- **Pre-`から`/`けれど`/`し`/`と` (quotative):** `だ` is retained in plain form (`静かだから`, `学生だと思う`).

---

## 8. Stacked Auxiliary Chains & Morphotactics

### 8.1 Canonical Right-Headed Order Template
```text
Root Stem
  → [1. Causative -(s)ase-]
  → [2. Passive -(r)are-]          (or Potential -(r)are- / -(e)ru)
  → [3. Aspect/Subsidiary -te iru / oku / shimau / miru / kuru / iku / aru]
  → [4. Benefactive -te ageru / kureru / morau (+ honorifics)]
  → [5. Desiderative -tai / Ease -yasui,-nikui / Excess -sugiru]
  → [6. Polarity -nai / -zu]
  → [7. Politeness -masu / desu]
  → [8. Tense -ta]
  → [9. Modality / Evidentiality -sou / rashii / you / darou / hazu da / ndesu]
  → [10. Clause linker / Sentence-final particle]
```
*(Note: slots 3–4 may recurse via `〜て`, e.g., `V-ておいてあげる`, `V-てみてしまう`; slot 6 `-nai` can also appear inside slot 3/4 as `V-ないでいる` / `V-ないでおく` / `V-ないでください` with different scope.)*

### 8.2 Re-Typing (Class-Flip) Table
When an auxiliary attaches, the derived stem inflects according to the **output class** below — this defines prerequisite edges in `lp-schema.md`:

| Auxiliary / Suffix | Input Attachment | Output Inflection Class | Key Example Chain |
| :--- | :--- | :--- | :--- |
| `-(s)aseru` (causative) | `未然形` | `ichidan` | `食べさせない`, `食べさせて` |
| `-(r)areru` (pass/pot/hon) | `未然形` | `ichidan` | `食べられない`, `食べられて` |
| `-eru` (godan potential) | `e`-row stem | `ichidan` | `書けない`, `書けて` |
| `-tai` (desiderative) | `連用形` | `i`-adjective | `食べたくない`, `食べたかった` |
| `-tagaru` (3p desiderative) | `連用形` | `godan_r` | `食べたがらない`, `食べたがって` |
| `-yasui` / `-nikui` / `-zurai` | `連用形` | `i`-adjective | `読みやすくない` |
| `-sugiru` (excessive) | `連用形` / adj stem | `ichidan` | `食べすぎた`, `高すぎる` |
| `-nai` (negative aux) | `未然形` | `i`-adjective *(except `ないで`)* | `食べなかった`, `食べなくて` vs `食べないで` |
| `-masu` (polite aux) | `連用形` | **special irregular** | `ません`, `ました`, `ませんでした`, `ましょう`, `まして` *(imp `ませ`/`まし` formulaic only; no `*ませば`)* |
| `-sou da` (evidential) | `連用形` / adj stem | `na`-adjective / copula | `降りそうだった`, `よさそうな` |
| `-rashii` (conjecture) | Plain form | `i`-adjective | `雨らしかった` |
| `-you da` / `-mitai da` | Attributive / plain | `na`-adjective / copula | `降ったようだ` |
| `-beki da` (deontic) | `dict` (`する` → `すべき`/`するべき`) | copula | `行くべきではない` |

### 8.3 Permitted vs. Illicit Stack Audit Cases
| Case | Status | Reason / Contrast |
| :--- | :---: | :--- |
| `Caus → Pass` (`食べさせられる`, `飲まされる`) | **Permitted** | Standard causative-passive order. |
| `Pass → Caus` (`*食べられさせる`) | **Illicit** | Passive closes voice before causative cannot re-attach. |
| `Pot + Pass` (`*食べられられる`, `*書けられる`) | **Illicit** | Incompatible voice/modal slots. |
| `godan_s` short `caus_pass` (`*話される` intended caus-pass) | **Illicit** | Collides with passive; must be `話させられる`. |
| `Polite → Neg` (`*食べますない`) | **Illicit** | Must be `食べません` or `食べないです` (different scope/register). |
| `Tense → Polite` (`*食べたます`) | **Illicit** | Must be `食べました`. |
| `Double polite` (`*食べますです`, `*食べましたです`) | **Illicit** | Single addressee-politeness slot per clause (exception: `〜ないです`, `〜んです`). |
| `Neg → Polite-past` (`食べませんでした` vs `食べなかったです`) | **Permitted** | Track both; `ませんでした` is slightly more formal. |
| `V-ないで` vs `V-なくて` | **Distinct LPs** | `ないで`: request (`ください`), accompanied-without, substitution; `なくて`: cause/reason, clause chaining (`なくてはいけない` / `なくてはならない`). |
| `Multi-layer N2/N1 audit` (`食べさせられていなかったのかもしれません`) | **Permitted** | 5+ layers: `stem + caus + pass + aspect + neg + past + nominalizer + epistemic + polite`. Must be covered by compositional prerequisite edges, not a monolithic string. |

---

## 9. Cross-Cutting Non-Inflectional Audit Notes

### 9.1 Particles & Disambiguated Case Roles
Never count raw particle strings as a single LP; every role below is a separate `LpKind::Grammar` obligation (with `lone_fragment_guard: true`):
- **`は` vs `が`:** Topic vs focus/new information; contrastive `は`; exhaustive-listing `が`; subordinate-clause `が` default (vs contrastive `は`); negative-scope `は`; object-of-stative `が` (`わかる`, `できる`, `好き`, `ほしい`, potential verbs).
- **`に`:** Goal/destination, static existence location (`いる`/`ある`), specific point in time, indirect object/recipient, **passive agent**, **causative causee** (transitive base; contrast `を` on intransitive), **transfer source** (`もらう`/`借りる`/`習う` — contrast `から`), purpose (`V-stem/VN + に`), frequency/ratio, result-of-change (`なる`/`する`), evaluator/experiencer (`私には`).
- **`で`:** Dynamic action location, means/instrument/language, cause/reason, material, scope/limit (`全員で`, `百円で`), time-elapsed, copula `て`-form.
- **`を`:** Direct object, traversal/path (`歩く`, `渡る`), departure (`出る`, `降りる`), intransitive-causative causee (`泣かせる`).
- **`から` vs `より` vs `まで` vs `までに`:** Temporal/spatial start, source (institutional/indirect vs `に`), comparative `より`, continuous endpoint `まで` vs deadline `までに`.
- **Compound particles (N3–N1):** `にとって`, `に対して`, `によって`/`による`, `について`, `において`/`における`, `に関して`, `を通じて`/`を通して`, `をめぐって`, `にあたって`, `に際して`, `にかけて`, `に沿って`, `をもとに`, `に基づき`.

### 9.2 Viewpoint & Giving/Receiving (`授受表現`) Matrix
Organized by **empathy / `ウチ` (in-group, speaker-centered) vs. `ソト` (out-group)** and **referent honorification** — also applies directly to `V-て` benefactives:

| Direction (Subject → Other) | Humble (`謙譲`) | Neutral / Plain | Respectful (`尊敬`) | Subject (`が`/`は`) | Other Party Marking |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Speaker/`ウチ` → `ソト` (or `ウチ`) | `さしあげる` | `あげる` *(downward/non-human: `やる`)* | *(n/a)* | Giver | Recipient: **`に`** |
| `ソト` → Speaker/`ウチ` | *(n/a)* | `くれる` | `くださる` | **Giver** *(NOT `に`!)* | Recipient: **`に`** |
| Speaker/`ウチ` ← `ソト` (receive) | `いただく` | `もらう` | *(n/a)* | Recipient | Giver: **`に` / `から`** |

> **Audit bug guard:** Legacy `に (agent・source).yaml` listed `[Giver] に + もらう / くれる`. With `くれる` / `くださる`, the **giver** is the subject (`が`/`は`) and the **recipient** takes `に`. Curated LPs and lattices must enforce this asymmetry.

### 9.3 Aspect (`アスペクト`) — Kindaichi 4-Class Split
`V-ている` meaning depends on lexical aspect class (`Aktionsart`); separate LPs should cover the distinct productive interpretations:

| Kindaichi Class | Citation Examples | Default `V-ている` Reading |
| :--- | :--- | :--- |
| 1. Stative (`状態動詞`) | `ある`, `いる`, `できる`, `要る` | Does not take `〜ている` (`*あっている`, `*いっている` as existence). |
| 2. Activity / Durative (`継続動詞`) | `食べる`, `読む`, `走る`, `話す`, `降る` | Ongoing progressive (plus habitual / experiential). |
| 3. Punctual / Achievement (`瞬間動詞`) | `死ぬ`, `着く`, `結婚する`, `開く`, `知る`, `消える` | **Resultant state** (`死んでいる` = dead; note `知っている` neg = **`知らない`**, not `*知っていない`!). |
| 4. Fourth class (`第四種`) | `聳える`, `優れる`, `似る`, `太る`, `曲がる` *(state)* | Permanent/inherent state (`〜ている` in predicate; `〜た` in attributive, e.g. `優れた`, `似た`). |

- **Additional aspectual auxiliaries:** `V-てある` (requires transitive verb; result of intentional action; `が` or `を` object alternation), `V-ておく` (preparatory/leave-as-is), `V-てしまう` (completion / regret — separate senses!), `V-てくる` / `V-ていく` (deictic & temporal directional), `V-つつある` (formal ongoing change), `V-かける`, `V-はじめる`, `V-だす`, `V-おわる`, `V-つづける`.

### 9.4 Transitivity Pairs (`自他動詞`)
Semi-productive pairs (`開く`/`開ける`, `閉まる`/`閉める`, `出る`/`出す`, `入る`/`入れる`, `落ちる`/`落とす`, `壊れる`/`壊す`, `始まる`/`始める`, `変わる`/`変える`, etc.) are **not** deterministic inflectional rules. Model each member as a `lexeme_sense` LP linked via `confusables` (`relation: transitivity_pair`) and `co_practice` (`paired_drill`), with case-frame (`が` vs `を`) in `evidence_rules`.

### 9.5 Conversational Contractions (`縮約形`)
All contractions below are tagged `formality_medium: casual | intimate` (and re-type to the listed output class so downstream inflection works cleanly):

| Canonical Form | Contracted Form(s) | Output Class | Note |
| :--- | :--- | :--- | :--- |
| `〜ている` / `〜でいる` | `〜てる` / `〜でる` | `ichidan` | `い抜き言葉`; polite `〜てます` also common in speech. |
| `〜ていく` / `〜でいく` | `〜てく` / `〜でく` | `godan_k` (`行く`!) | `te`-form `〜てって`. |
| `〜ておく` / `〜でおく` | `〜とく` / `〜どく` | `godan_k` | `te`-form `〜といて`. |
| `〜てしまう` / `〜でしまう` | `〜ちゃう` / `〜じゃう` | `godan_w` | `te`-form `〜ちゃって` / `〜じゃって`, neg `〜ちゃわない`. |
| `〜ては` / `〜では` | `〜ちゃ` / `〜じゃ` | particle | e.g., `〜ちゃだめ`, `〜じゃいけない`. |
| `〜なければならない` | `〜なきゃ(ならない)` / `〜なくちゃ(ならない)` | `i`-adj / clause | Standalone truncated `〜なきゃ` / `〜なくちゃ`. |
| `〜てあげる` | `〜たげる` | `ichidan` | Very casual spoken. |
| `〜のです` / `〜のだ` | `〜んです` / `〜んだ` | copula | Explanatory; casual copula-drop `〜の`. |
| `〜ているの` | `〜てんの` | — | `ら行撥音化` (`る`/`れ`/`り` → `ん` before `な`/`の`/`ね`, e.g., `わからない` → `わかんない`, `してるの` → `してんの`, `帰れない` → `帰んない`). |
| `〜という` | `〜っていう` / `〜って` / `〜ちゅう` | — | Quotative/definitional; `〜ちゅう` regional/casual. |
| `〜れば` / `〜ければ` | `〜りゃ` / `〜けりゃ` | conditional | Casual conditional contraction (`行かなきゃ`, `高けりゃ`). |
| `〜ではない` / `〜じゃないか` | `〜じゃない` / `〜じゃん` | `i`-adj / SFP | `〜じゃん` casual confirmation. |

### 9.6 Nominalization (`の` vs `こと`) & Orthography Notes
- **Nominalization:** Separate LPs for `の` (perceptual/direct-event predicates, clefts, `のを待つ`/`のを止める`) vs `こと` (speech/thought/propositional predicates, `ことができる`, `ことがある`, `ことにする`, `ことになる`, copula predicate `Nは〜ことだ`, `〜こと` directives), linked in `confusables`.
- **Orthography (`LpKind::Orthography`):** Historical kana particle spellings (`は`→`wa`, `を`→`o`, `へ`→`e`), `じ`/`ぢ` and `ず`/`づ` (`四つ仮名`), long-vowel `おう`/`おお` & `えい`/`ええ`, `連濁` (rendaku) in compounds/counters, and counter `促音便`/`半濁音` alternation (`一本`/`二本`/`三本`/`六本`/`八本`/`十本`, etc. — grouped as a dedicated counter-phonology audit set alongside lexical counter senses).

---

## 10. Edition `G` Audit Checklist (Summary Cell Counts)

| Section | Area | Minimum Audit Obligation |
| :---: | :--- | :--- |
| §3 | Godan 9 endings × core slots (`dict/nai/renyou/te/ta/ba/imp/vol/pot/pass/caus/caus_pass`) | All 9 ending families + `godan_s` caus-pass guard + `-iru/-eru` godan-r trap list |
| §4 | Irregular godan / lexical exceptions | `行く`, `ある`, `問う/請う/厭う`, 4 honorific `-aru` + `ござる`, `くれる`, `得る` |
| §5 | Ichidan + `する` + `来る` + hybrids | Both ichidan rows, `-(ら)れる` 4-way syncretism, `する`, `来る` reading alternation, `-する`/`-ずる` hybrids |
| §6 | `い`-adjectives + exceptions | Full slot row + `いい/よい`, `ない` (`さ`-insert), `大きい/大きな` hybrids, `多い`, `ほしい`, polite asymmetry |
| §7 | `な`/`の`-adj & 5-tier copula | `だ`/`です`/`である`/`であります`/`でございます` + `の`-adj, `同じ`, `タルト`, clause-linker `だ` retention/drop |
| §8 | Auxiliary chains & morphotactics | Class-flip prereq edges, `ないで` vs `なくて`, illicit stack rejections, ≥4-layer chain benchmark |
| §9 | Particles, viewpoint, aspect, contractions, nominalization, orthography | Disambiguated particle roles, 3×3 `授受` matrix, Kindaichi 4-class `ている`, contraction table, `の`/`こと`, counters |

Each legacy disposition batch (starting with Batch 0's 25 stratified files) maps newly created LPs against `morph:*` cell IDs. A ratified edition `G` requires zero unaddressed `missing` or `exception_missing` cells in §3–§9 (archaic/literary cells outside `v1` must be explicitly tagged `deferred_v2_archaic` in the Expansion Register).
