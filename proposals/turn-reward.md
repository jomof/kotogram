# Turn reward: what a finished card shows

**Status:** Approved for implementation (`D50`). `D47` and `D48` approved the design, `D49` chose the speed, flight and sound, and `D50` approved the richer rewards in version 6 of the mock and the build itself.

**The data contract has not changed.** Section 6 is what the blind play-tester (`D46`) already uses. It carries named tiers and ready-made text, never raw numbers, so later SRS tuning can change which tier an item gets without touching the UI.

**Checked against:** `main 60ff6ba` and its 2,583-item pack, by reading the code. The level-up and contract notes were checked again at `bb6d253`. The look, speed and sound were chosen by trying an interactive mock. Nothing is built in the player yet, and the server does not send `turn_reward` yet: only the play-test harness builds it. Numbers marked `[prov]` are starting guesses.

**In short:** when a card closes, each item that got stronger lifts out of the input as a small pill and curves into `Lv N` in 840 ms. One line of text says what changed. A whole answer in one go gets a ring and sparks, an answer in parts gets a softer landing, and a long-term milestone gets a small firework. Items that lapsed get a quiet `は · back soon`. Enter or typing skips the motion.

**What `D49` settled**

| Topic | Decision | Section |
| --- | --- | --- |
| Speed | 840 ms flight, pauses unchanged | 1.1 |
| Launch point | The centre of the typed text in the input | 1.1 |
| Several gains | All of them fly, as a staggered volley | 1.1 |
| Accepted part, card still open | A small silver pill lifts at once | 1.2 |
| Reward size | Three steps: in parts, in one go, long term | 1.3 |
| Sound | Tray clink, off by default | 1.4 |

**What `D50` settled**

| Topic | Decision | Section |
| --- | --- | --- |
| In one go | A bold ring and six sparks | 1.3 |
| Long term | A firework: glow, two rings, 14 sparks, 5 twinkles | 1.3 |
| Level-up on the same card | Both play together | 1.5 |
| Chip labels | Labels that match the sentence ship with the UI | 9 |

## 0. Findings that change the brief

| Assumption | What the code does | What this proposal does |
| --- | --- | --- |
| The answered word can lift out of the sentence | The engine's label for an item is one fixed example form. On `友達は昨日見ました。` the target's label is `食べます`, which the learner never typed | Every pill lifts from the typed text in the input. Labels that match the sentence ship with the UI (section 9, decision 3) |
| A label identifies an item | 178 labels are shared. `に` alone covers 14 items | Accept this for now. Never show the same label twice on one card |
| The harness can output a list called `items` | `items` is in the harness's `FORBIDDEN_KEYS`, so it would raise an error | The list is called `changes` |
| A hint is a lapse | A hint alone does not touch the schedule. `Show answer`, and `Show next part` on the last target part, do | A hint alone shows "No review change." |
| We must detect a reload to explain an earlier miss | Reloads are not in `last_question`. But if a card was completed and still lapsed, the cause was an earlier try or a reveal | Say "an earlier try". It is true with or without a reload |
| `Lv N` can drop when packs grow | The displayed level never goes below its high-water mark. The bar under it can fall to 0%. I did not test whether that mark survives a full replay on a larger pack | Never tie the reward to the bar |
| The result is known the moment a card settles | True when the server grades. When the page grades locally, the server's reply comes later | Play the reward only if the data arrives before the card moves on |
| Hovering `Lv` already holds the card | Only hovering a word does. The `Lv` tooltip opens, but the card still moves on after 700 ms | Make `Lv` hold the card too, or `detail` cannot be read |
| The feedback line has room for a long summary | `#fb` reserves one line. A longer summary pushes the input down | Reserve two lines |
| Full credit is marked on screen | Only 70% and 50% credit are. Full credit shows nothing | Show `In one go` in the same place |
| Gains can be read from `last_question` alone | It does not record which rating was applied, or whether a lapse came from a try or a reveal | Two small added fields, section 6.5 |

### The case that prompted `D47`

The prompt was "Say politely that your friend saw it yesterday." The learner typed `ともだちがみました`, reloaded, then typed `きのうみました` and completed the card.

- In the current pack, `ともだちが` is a known near miss for topic `は`.
- `きのうみました` is an accepted answer that leaves the topic out, so it contains no `は` at all.

So the item that lapses is a supporting one, and it does not appear in the finished sentence. A chip alone would look like a bug. The text has to say an earlier try caused it.

I did not trace how the miss was recorded across the pack change. That belongs to `D46`'s anomaly log.

## 1. Look and feel

Small objects, one short movement, one line of text. The feeling to aim for is coins landing on a tray.

### 1.1 When a card closes

| Time | What happens |
| --- | --- |
| 0 ms | The first pill leaves the input, already moving on its first frame |
| 0–680 ms | It follows a gentle curve into `Lv N` |
| 680 ms | It lands. The badge turns gold and pulses once, for 240–260 ms |
| 680–840 ms | The pill shrinks and fades into the badge |

- **Launch point:** the centre of the typed text inside `#in`, measured just before the input clears. It is not the centre of the box.
- **Every gain flies.** Each item in `changes[]` that is not `back_soon` gets a pill, up to three. They launch at 0, 90 and 180 ms on slightly different curves, so they fan out.
- **Gold and silver:** the primary pill is gold. Supporting pills are smaller, quieter and silver, and pass under the gold one.
- **Landings add up.** Each supporting landing adds a small pulse of its own. `Lv N` stays gold until the volley is over.
- **Pauses do not grow.** The next card opens after 700 ms, or 1,800 ms for a level-up and the two cases in section 2. Pills still in the air finish landing over the next card.
- **Skip:** Enter, typing or `Next` removes every pill, ring and spark, cancels launches still to come and fades the sound.
- **Lapses and no change:** nothing flies. `back_soon` chips stay still below the input.
- **Level-up on the same card:** both play. See section 1.5.
- Use `transform` and `opacity` only. The chips and the text line stay in place, so nothing has to be read while it moves.
- No counters, streaks, shaking or mascots.

### 1.2 When a part is accepted and the card stays open

A small silver pill lifts from the input at once, and the text line says `Placed.`

- The pill shows what the learner typed. `Lv N` gets a brief silver tint, with no pulse and no ring.
- Sound, if on, is one soft `ka-`. There is no `-ching`.
- It means "that part fits". It says nothing about memory, the schedule or long term. If the learner then gives up, nothing has to be taken back.
- `turn_reward` is still absent, because the card is open. The UI draws this from the accepted part alone.

### 1.3 The three steps

Answering in one go earns more, so it should feel like more. The step follows the credit the learner actually earned.

| | Step 1: in parts | Step 2: in one go | Step 3: long term |
| --- | --- | --- | --- |
| Chosen when | Any other primary gain, normally `card` is `clean_partial` | `card` is `one_shot` and the primary item gained | An item has `durable_promoted: true` |
| Credit | 70% score, `Hard` | 100% score, normally `Good`, counts toward long term | The item is now remembered long term |
| Gold pill | Smaller and softer | Full size and richer, with two quick glints | Same as step 2 |
| Mark beside the chips | `70% credit`, as today | `In one go`, in gold | `In one go` |
| Badge pulse | Gentle, 1.06× | Full, 1.12× | Largest, 1.15× |
| Glow | None | None | A warm flash behind `Lv` |
| Rings | None | One, bold | Two, the second 110 ms after the first |
| Sparks | None | Six | 14, in waves of 8 and 6 |
| Twinkles | None | None | Five, 120 to 180 ms after landing |
| Landing sound | 3 bounces, softer | 6 bounces | 8 bounces |
| Pause | 700 ms | 700 ms | 1,800 ms, can be skipped |

- **No new fields.** The UI picks the step from `card`, `role`, `tier` and `durable_promoted`.
- **Step 1 is honest, not a penalty.** Its text is `Complete in parts. Lighter boost for 昨日.` The tooltip adds `Long term needs the whole answer in one go.`
- **`In one go`** is a fixed UI label shown whenever `card` is `one_shot`. It sits where `70% credit` sits today and clears with the chips.
- **Step 2 celebrates how the card was answered. The chip says what it did for memory.** A whole answer repeated the same day still gets step 2, while its chip honestly says `a little stronger`.
- **A card with a miss or help elsewhere** can still have a primary gain (`clean_slot`). It uses step 1 motion, its own text and its own credit mark.
- **One burst per card.** If a supporting item is the one promoted, the firework plays when that pill lands, and the primary lands without a burst.
- **Only supporting items gained, none promoted:** silver pills only, with no burst.

**Step 2 burst.** It starts as the pill lands and lasts 550 ms. The ring is 3 px thick, starts at half size and grows to 1.6× its 52 px width. The six gold sparks are evenly spaced and travel up to 42 px sideways and 30 px up or down.

**Step 3 firework.** It also starts as the pill lands, and is over about 1 second later, inside the 1,800 ms pause.

| Part | Starts | Lasts | Detail |
| --- | --- | --- | --- |
| Glow | 0 ms | 600 ms | 112 px wide and clear in the middle, so `Lv N` stays readable |
| First ring | 0 ms | 650 ms | 3 px thick, grows to 1.9× |
| Second ring | 110 ms | 650 ms | 2 px thick, same centre, grows to 1.5× |
| First wave | 0 ms | 950 ms | 8 sparks, up to 68 px out, then drooping 20 px |
| Second wave | 110 ms | 850 ms | 6 sparks, up to 44 px out, then drooping 14 px |
| Twinkles | 120, 135, 150, 165 and 180 ms | 640 ms | Five small four-pointed stars, 38 to 56 px out |

- Sparks come in three warm tints (gold, pale gold and amber) and five sizes from 4 to 8 px, with uneven reach, so the burst does not look like a perfect circle.
- `Lv` sits just under the card's top edge. Sparks going up fly flatter, so they are not clipped and most of the show falls into the card. Sparks near a side edge are pulled in the same way.

**Why this suits learning.** The useful signal is which Japanese item got stronger, so the word itself is the reward. Particles such as `は` and `に` are easy to use without noticing, and naming them gives them credit. The steps reward recalling the whole sentence, which is the harder and more useful skill. A running coin total would reward volume, and pull attention away from the language.

### 1.4 Sound: Tray clink

Off by default. No `AudioContext` exists until the learner turns sound on.

- **`ka-` at 0 ms:** one crisp clink as each pill leaves.
- **`-ching` on landing:** a quick, uneven rattle, with each bounce sooner and softer than the last. Section 1.3 gives the count.
- **Supporting pills** are quieter: a softer `ka-`, then 1 bounce for `nudged` or 3 for a stronger tier.
- **Lapse or no change:** strict silence.
- **Skip:** everything fades within 20 ms, without a click, and later bounces are cancelled.

How each clink is made:

- Short bursts of filtered white noise at 2.8, 4.6 and 6.8 kHz carry most of the sound.
- Faint metal tones sit under the noise, all at 2.6 kHz or higher, with uneven ratios so no note or chord forms. There is no low tone, because that sounded like a bell.
- Pitch, spacing and decay vary slightly on every bounce, so no two coins match.
- A limiter and a soft ceiling keep a full volley from clipping.

**The control** is a bold pill with a speaker icon and `Sound On` or `Sound Off`. Turning it on plays one `ka-ching`, so the learner can check the volume. The choice is remembered. The header is tight at 320 px, so measure the control there before choosing its place.

Tray clink is the only sound that ships. The mock's sound picker, speed buttons and other test controls stay in the mock.

### 1.5 When the card also levels up

The player already celebrates a level-up. That celebration stays as it is, and the turn reward plays with it.

| Time after the response | Level-up, as today | Turn reward |
| --- | --- | --- |
| 0 ms | 20 sparks, a green highlight and pulse on `Lv`, and the note `Level N` | The first pill leaves the input |
| 680 ms | The note and highlight are still up | The pill lands with its usual ring, sparks or firework |
| 1,800 ms | The next card opens. The note stays | Finished, or the last sparks are fading |
| 2,400 ms | The note and highlight clear | |

- **Pause:** always 1,800 ms, whichever step the card earned. The player already does this.
- **Colour:** the green highlight wins over the gold or silver tint while both apply.
- **Skip:** Enter or typing drops the turn reward's motion and sound at once. The level-up keeps its own timer and finishes over the next card, as today.
- **Sound:** the level-up has none of its own.
- **More than one level:** the note keeps its present wording, `Level 14, up from 12`.
- **Reduced motion:** the green highlight and the note show without moving, for the same 2,400 ms. There is no flight, pulse, ring or spark from either.
- **Keep the two separate in code.** Clearing the turn reward must not clear the level-up's sparks, note or timer.

## 2. Flow and accessibility

**Never in the way**

- The input keeps focus and accepts typing throughout. Nothing waits for an animation to end.
- Any keypress in the input removes the pills at once and does whatever it already does today. Enter and typing already skip the pause after a correct answer.
- Two results need longer to read: a lapse from an earlier try, and the milestone. They use the 1,800 ms pause that a level-up already has, which any typing or Enter also skips (section 9, decision 1).
- **Hovering or focusing `Lv` holds the card**, as hovering a word does today. Leaving it restarts a 700 ms pause. Enter and typing still move on. A pointer already resting on `Lv` when the card closes does not hold it until the pointer moves, so nobody gets stuck.
- Chips clear when the next card opens. A leftover `は · back soon` could hint at the next answer.
- If the data arrives after the card has moved on, show nothing. Pills already in the air may still land.

**Placement.** Chips go in one row below the input. `#fb`, above the input, always reserves two lines, so the longest lapse summary does not move the input. Check this at 320 px. The chip row wraps.

**Reduced motion.** With `prefers-reduced-motion: reduce` there is no flight, glint, glow, ring, spark, twinkle or scaling. Chips appear at once, and the badge changes background for 400 ms. The text and `In one go` still tell the steps apart. Sound, if on, is one, two or three clinks for steps 1, 2 and 3.

**Screen readers**

- `WEB-11` requires one persistent `role="status"` node. That is `#fb`, and this adds no other.
- `summary` replaces the text `Complete.` or `Shown.` in `#fb`, in the same render, so it is announced once.
- The pills are `aria-hidden`. The chip row is a plain list with no live region.
- `In one go` is not announced separately. `Complete.` and `Complete in parts.` already carry the difference.
- Wrap Japanese labels in `lang="ja"` so they are read correctly.

**Colour.** Everything comes from the host theme through the existing `--kg-*` variables, plus three new ones. `--kg-gold` has the same value as today's `--kg-differs`. The other two are the extra spark tints:

```css
--kg-gold: color-mix(in oklab, light-dark(#7a4b00, #f2c063) 70%, var(--kg-fg));
--kg-pale: color-mix(in oklab, var(--kg-gold) 60%, light-dark(var(--kg-bg), var(--kg-fg)));
--kg-amber: color-mix(in oklab, var(--kg-gold) 86%, var(--kg-placed));
```

| Element | Style |
| --- | --- |
| Primary chip (gold) | `--kg-gold` text and border, 14% gold fill over `--kg-bg`, weight 600 |
| Supporting chip (silver) | `--kg-text-2` text, `--kg-hairline` border, no fill, `.875em` |
| Lapse chip | Same as silver, dashed border |
| Flying gold pill | Step 1 as the gold chip but lighter in weight. Steps 2 and 3 use a 22% gold fill |

Every chip also says its result in words, so colour is never the only signal. Check 4.5:1 contrast in light, dark and high-contrast themes.

## 3. What appears

Only items whose schedule changed on this card.

- **Primary:** at most one, always first.
- **Supporting:** at most two. Lapses come first, then the largest gains.
- **The rest:** `+2 more`, as plain text. Never a longer list.
- **Unchanged items:** never listed. If nothing changed, there are no chips and the text line says so.

**Cards built in parts (`D44`).** A clean card finished in pieces earns 70% score and a lighter boost. The screen says both:

```text
Complete in parts. Lighter boost for 昨日.            +14
[昨日 · a little stronger]                    70% credit
```

The level tooltip adds: `Long term needs the whole answer in one go.` This keeps the score, the schedule and the text in agreement without repeating the rule on every card.

The same answer in one go earns the full score and the full boost:

```text
Complete. 昨日 is stronger.                           +20
[昨日 · stronger]                              In one go
```

## 4. Strength tiers

Memory strength grows by multiplication: 1 day, 4 days, 18 days, 90 days. A coin per day would make early wins look worthless and late ones absurd. Four named tiers avoid that.

| `tier` | Chip text | Rule, first match wins |
| --- | --- | --- |
| `durable_mastery` | `long term` | `mastery_after` is `durable` and `mastery_before` is not |
| `nudged` | `a little stronger` | Rating was `Hard`, or stability grew by less than 1.25× `[prov]` |
| `solid` | `solid` | Rating was `Good` and stability is now at least 7 days `[prov]` |
| `stronger` | `stronger` | Any other `Good`, including the first one for a new item |

How each kind of answer lands:

| Answer | Best possible tier |
| --- | --- |
| Whole answer in one go | `durable_mastery` |
| Clean, in parts (`D44`, `Hard`) | `nudged` |
| Supporting grammar credit (`D43`, `Hard`) | `nudged` |
| Supporting vocabulary credit (`D43`, `Good`) | `stronger`. `solid` is lowered to `stronger` |
| Right soon after a hint (`D35`, `Hard`) | `nudged` |

- The 1.25× rule stops a same-day repeat, which barely moves memory, from claiming a real gain.
- An item that lapsed from long term and is restored counts as `durable_mastery` again.
- Vocabulary drills never reach `durable_mastery`, because the engine tracks that only for sentences.
- "Long term" matches the level tooltip, which already says "items remembered long term".

**Level.** The story is "this item got stronger", never "you earned progress toward Lv 17".

- The pill touches the badge but never appears to fill the bar. The bar updates on its own.
- When a new pack raises the total, the bar can drop while the level stays. Show no loss animation. If a note is wanted, use `New items added. Everything you remembered still counts.`
- The contract carries no level fields.

## 5. Lapses

A lapse is scheduling news: this item is coming back soon. It gets a quiet chip and one sentence. No red, no sound, no shaking, no falling numbers. The score never goes down.

| What happened | Text line |
| --- | --- |
| An earlier try missed it, then the card was completed | `Complete. は comes back soon: an earlier try missed it.` |
| Show answer on a sentence | `Shown. は comes back soon.` |
| Show answer on a vocabulary drill, no miss first | `Shown. No review change.` |
| A miss, then Show answer | `Shown. は comes back soon.` |
| Show next part gave the last target part, then the card was completed | `Complete. は comes back soon.` |
| A hint only | `Complete. No review change.` |

For the first row, the tooltip adds: `Your finished answer was right. The schedule keeps the earlier miss.` The green `Complete.` stays, because the answer was right. The chip explains the schedule. Both are true, and the sentence connects them.

If an item drops from long term, say only `back soon`. Do not announce a lost milestone.

## 6. Data contract

One object, `turn_reward`. The play-tester gets exactly this object. The UI shows `summary`, `changes[].text`, `more_supporting` and `detail` word for word.

### 6.1 Schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "turn_reward",
  "type": ["object", "null"],
  "additionalProperties": false,
  "required": ["v", "card", "summary", "detail", "changes", "more_supporting"],
  "properties": {
    "v": { "const": 1 },
    "card": { "enum": ["one_shot", "clean_partial", "assisted", "shown", "moved_on", "set_aside"] },
    "summary": { "type": "string", "minLength": 1, "maxLength": 120 },
    "detail": { "type": ["string", "null"], "maxLength": 120 },
    "changes": {
      "type": "array",
      "maxItems": 3,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["role", "label", "tier", "text", "reason", "durable_promoted"],
        "properties": {
          "role": { "enum": ["primary", "supporting"] },
          "label": { "type": "string", "minLength": 1, "maxLength": 24 },
          "tier": { "enum": ["nudged", "stronger", "solid", "durable_mastery", "back_soon"] },
          "text": { "type": "string" },
          "reason": {
            "enum": [
              "one_shot", "clean_partial", "clean_slot", "implicit_supporting",
              "lapse_this_turn", "lapse_prior_try", "hint_or_reveal"
            ]
          },
          "durable_promoted": { "type": "boolean" }
        }
      }
    },
    "more_supporting": { "type": "integer", "minimum": 0 }
  }
}
```

`text` is always `label`, then ` · `, then the tier's chip text. For `back_soon` that is `back soon`. `durable_promoted` is true exactly when `tier` is `durable_mastery`.

| `reason` | Meaning |
| --- | --- |
| `one_shot` | Gain from a whole answer in one go |
| `clean_partial` | Gain from a clean answer in parts |
| `clean_slot` | Gain on a card that also had a miss or help elsewhere. Should become rare after `D44` |
| `implicit_supporting` | `D43` supporting credit |
| `lapse_prior_try` | An earlier try missed it, and the card was then completed |
| `lapse_this_turn` | A try missed it, and the card closed without a completed answer |
| `hint_or_reveal` | Show answer or Show next part gave it away |

### 6.2 Projection from `last_question`

Run once, after the response that closes the card.

1. **Check it is the right card.** `last_question` stays in place until the next card closes. Use it only if the response closed a card and `last_question.prompt_id` is that card's ID. On a mismatch, return `null` and log it.
2. **Placement checks:** return `null` if `side_effects` contains `Placement turn`. Results during a check would steer the learner.
3. **Set `card`** from `outcome`:

   | `outcome` | `card` |
   | --- | --- |
   | `clean_one_shot` | `one_shot` |
   | `partial` | `clean_partial` |
   | `assisted` | `assisted` |
   | `given_up` | `shown` |
   | `moved_on` | `moved_on` |
   | `abstained` | `set_aside` |

4. **Moved on or set aside:** `changes` is empty. The answer was not shown, so naming the item would give away a card that can return.
5. **Find each item's rating.** Use `srs_rating` if present (section 6.5). Otherwise use `evidence`:

   | `evidence` | Rating |
   | --- | --- |
   | `implicit_hard` | hard |
   | `implicit_good` | good |
   | `unaided_correct`, `vocab_standalone_recall` | hard if `outcome` is `partial`, else good |
   | `unaided_error`, `vocab_standalone_error` | again |
   | anything else | none |

6. **Keep or drop each item:**
   - `again`, and `direction` is not `flat`: a lapse, `tier` is `back_soon`.
   - `hard` or `good`, and `direction` is `up`: a gain, `tier` from section 4.
   - `direction` is `flat`: unchanged, drop.
   - Anything else moved against its evidence. Withhold it from the player and log an anomaly.
   - Also withhold and log any item whose label starts with `lp:` or `st:`. The engine falls back to the raw ID when a label is missing. None are missing today.
7. **Set `role`.** The first `target` is `primary`. Everything else is `supporting`.
8. **Set `reason`.** For gains: `implicit_*` evidence gives `implicit_supporting`, otherwise `card` gives `one_shot`, `clean_partial` or, for any other card, `clean_slot`. For lapses:
   - `lapse_source` is `reveal`: `hint_or_reveal`.
   - `lapse_source` is `try`: `lapse_this_turn` if `card` is `shown`, else `lapse_prior_try`.
   - `lapse_source` is missing: `hint_or_reveal` for a sentence target on a `shown` card, `lapse_this_turn` for anything else on a `shown` card, else `lapse_prior_try`.
9. **Sort:** primary first. Then supporting lapses, then supporting gains by tier: `durable_mastery`, `solid`, `stronger`, `nudged`. Ties keep the engine's order.
10. **Trim:** keep the primary and the first two supporting items with labels not already used. `more_supporting` counts the supporting items left out here. It does not count withheld ones.

### 6.3 `summary` and `detail`

The opening is `Complete in parts.` for `clean_partial`, `Shown.` for `shown`, and `Complete.` for `one_shot` and `assisted`. `L` is the item's label. Use the first row that applies:

| Case | `summary` | `detail` |
| --- | --- | --- |
| `moved_on` | `Moved on.` | null |
| `set_aside` | `Set aside for review.` | null |
| First lapse in `changes` is `lapse_prior_try` | opening + ` L comes back soon: an earlier try missed it.` | `Your finished answer was right. The schedule keeps the earlier miss.` |
| Any other lapse | opening + ` L comes back soon.` | null |
| Any `durable_mastery` | opening + ` L is now remembered long term.` | null |
| First change is `clean_partial` | opening + ` Lighter boost for L.` | `Long term needs the whole answer in one go.` |
| Any other gain, using the first change | opening + ` L is ` + chip text + `.` | null |
| No changes, nothing withheld | opening + ` No review change.` | null |
| No changes, something withheld | opening | null |

### 6.4 What the player must never see

- **Raw numbers:** stability, difficulty, retrievability, due times, intervals, lapse averages, growth ratios.
- **Internal names:** `lp_id`, `prompt_id`, evidence strings, `mastery_before`, `mastery_after`, `side_effects`.
- **Unchanged items,** including `exposed_only`. Do not report how many there were.
- **Withheld items and anomalies.** These go only to the hidden harness log.
- **Anything before the card closes, or about the next card.** While a card is open, leave out the `turn_reward` key entirely.

Build the object from this field list. Never copy `last_question` and delete keys. Then run the existing `sanitize_outbound` check on it.

Only the harness and a server-side projection may read `admin.srs_inspector`. The UI should get `turn_reward` on the response that closes the card.

The harness drops top-level null values. For a placement check, a missing `turn_reward` therefore means the same as `null`. Nulls inside the object stay.

### 6.5 Two fields to add to `affected_lps[]`

| Field | Values | Why |
| --- | --- | --- |
| `srs_rating` | `"again"`, `"hard"`, `"good"`, `null` | `D35` and `D44` can apply `Hard` while the evidence still reads as a clean pass. Without this, a light boost can be shown as a full one |
| `lapse_source` | `"try"`, `"reveal"`, `null` | Separates a missed try from an answer that was shown. If both happened, use `"try"` |

**Best order:** add both with `D44`, then turn on `turn_reward` in `D46`. Before then, the fallbacks above work but can be wrong in three ways:

- A `D35` light boost can show as `stronger` or `solid`.
- A part filled first in a multi-part card can show as `nudged` when it earned a full `Good`.
- Show next part can be described as "an earlier try missed it".

Have the harness log when it uses a fallback, so these are not triaged as engine bugs.

## 7. Worked examples

The stability numbers are inputs, listed to show the rule. They never reach the player.

### 7.1 One go, with supporting credit

Input: `clean_one_shot`. `昨日` target, `Good`, 2.4 to 5.1 days. `が` `implicit_hard`, 0.4530 to 0.5532. `呼びました` `implicit_good`, 1.2661 to 2.3323.

```json
{
  "v": 1,
  "card": "one_shot",
  "summary": "Complete. 昨日 is stronger.",
  "detail": null,
  "changes": [
    { "role": "primary", "label": "昨日", "tier": "stronger", "text": "昨日 · stronger", "reason": "one_shot", "durable_promoted": false },
    { "role": "supporting", "label": "呼びました", "tier": "stronger", "text": "呼びました · stronger", "reason": "implicit_supporting", "durable_promoted": false },
    { "role": "supporting", "label": "が", "tier": "nudged", "text": "が · a little stronger", "reason": "implicit_supporting", "durable_promoted": false }
  ],
  "more_supporting": 0
}
```

On screen: gold `昨日 · stronger`, silver `呼びました · stronger`, silver `が · a little stronger`, and `In one go`. All three fly, `昨日` first, and `昨日` lands with step 2.

### 7.2 Clean, in parts

Input after `D44`: `partial`. `昨日` target, `Hard`, 2.4 to 3.1 days.

```json
{
  "v": 1,
  "card": "clean_partial",
  "summary": "Complete in parts. Lighter boost for 昨日.",
  "detail": "Long term needs the whole answer in one go.",
  "changes": [
    { "role": "primary", "label": "昨日", "tier": "nudged", "text": "昨日 · a little stronger", "reason": "clean_partial", "durable_promoted": false }
  ],
  "more_supporting": 0
}
```

### 7.3 Long-term milestone

Input: `clean_one_shot`. `に` target, `Good`, 12 to 27 days, `learning` to `durable`.

```json
{
  "v": 1,
  "card": "one_shot",
  "summary": "Complete. に is now remembered long term.",
  "detail": null,
  "changes": [
    { "role": "primary", "label": "に", "tier": "durable_mastery", "text": "に · long term", "reason": "one_shot", "durable_promoted": true }
  ],
  "more_supporting": 0
}
```

### 7.4 Miss, then Show answer

Input: a vocabulary drill, `given_up`. `暖かい` target, `vocab_standalone_error`, 3.0 to 0.4 days, direction `down`.

```json
{
  "v": 1,
  "card": "shown",
  "summary": "Shown. 暖かい comes back soon.",
  "detail": null,
  "changes": [
    { "role": "primary", "label": "暖かい", "tier": "back_soon", "text": "暖かい · back soon", "reason": "lapse_this_turn", "durable_promoted": false }
  ],
  "more_supporting": 0
}
```

On screen: one quiet dashed chip. Nothing flies, and the answer stays up until the learner moves on, as today.

### 7.5 Earlier miss, then a right answer

Input: `ともだちがみました`, reload, `きのうみました`. `assisted`. `は` support, `unaided_error`, 6.0 to 0.7 days, direction `down`. This example assumes the target itself did not change.

```json
{
  "v": 1,
  "card": "assisted",
  "summary": "Complete. は comes back soon: an earlier try missed it.",
  "detail": "Your finished answer was right. The schedule keeps the earlier miss.",
  "changes": [
    { "role": "supporting", "label": "は", "tier": "back_soon", "text": "は · back soon", "reason": "lapse_prior_try", "durable_promoted": false }
  ],
  "more_supporting": 0
}
```

There is no primary chip, because the target did not change. That is allowed.

## 8. Tests for `D46`

1. Each example above: the listed input gives exactly this JSON.
2. The key is absent on every open-card response, including rejects and hints.
3. An old `last_question` from the previous card gives `null`.
4. A placement check gives `null`. Moved on gives empty `changes`.
5. A card with only `exposed_only` items gives `No review change.`
6. `unaided_correct` with direction `down` is withheld and logged, and the summary is just `Complete.`
7. Four supporting gains give two chips and `more_supporting: 2`. A supporting lapse is never trimmed in favour of a gain.
8. No output contains `lp:`, `st:` or any key outside the schema.

## 9. Decisions and limits

**Decisions**

1. **Is the longer pause right for an earlier-try lapse and the milestone?** I recommend yes. 700 ms is too short to read the sentence, and any typing or Enter skips it. The cost is about one second when the learner does nothing.
   - **Ratified (`D47a`, `D48`):** **Yes** — reuse the existing 1.8 s pause for earlier-try lapses and durable milestones (Enter or typing still skips it immediately).
2. **Are 1.25× and 7 days right?** Check them against replayed history before the UI ships. If one tier covers most cards, it has stopped meaning anything.
3. **Should labels match the sentence?** Showing `食べます` on a `見ました` card will confuse people. I recommend a per-card label before the UI ships. The contract does not need to change.
   - **Ratified (`D47a`, `D48`), ships with `D50`:** **Yes**. Chip labels that match the actual sentence are part of this build, not a later step. The `D46` contract is unchanged.
4. **Should `に` say which `に`?** A short meaning, such as `に (destination)`, would help. The pack has no short name per item, so this needs content work.

**Settled by `D49`:** sound A (Tray clink), the 840 ms flight, the full volley, the silver pill for an accepted part, and the three steps. See section 1.

**Settled by `D50`:** the bold ring and sparks for step 2, the firework for step 3, and playing the reward together with a level-up. The UI is approved to build now. It does not wait for SRS tuning.

**Still needed for the UI to work:** the server has to send `turn_reward` on the response that closes the card (section 6.4), and the engine should add the two fields in section 6.5, so the fallbacks there are not needed. Neither exists at `bb6d253`. Decisions 2 and 4 are still open. Changing the numbers in decision 2 would change the tiers, not the UI.

**Not in this proposal**

- A choice of sounds, or any test controls, in the real player.
- SRS tuning. It can continue separately behind the section 6 contract.
- Changes to grading, scoring, scheduling or the level formula.
- Daily summaries, streaks, or a history of past rewards.
