// Standalone <kg-play> ES module (zero host-bridge deps, zero external imports).
// Open Shadow DOM + constructed CSSStyleSheet; textContent only; allowlisted rendering.

const CSS = `
:host {
  color-scheme: light dark;
  --kg-bg: var(--background, light-dark(#ffffff, #16181c));
  --kg-fg: var(--foreground, light-dark(#1b1f24, #e9ebef));
  --kg-surface: var(--card, var(--kg-bg));
  --kg-action: var(--primary, light-dark(#1a5fd0, #7db0ff));
  --kg-action-fg: var(--primary-foreground, light-dark(#ffffff, #0b1018));
  --kg-text-2: color-mix(in oklab, var(--kg-fg) 78%, var(--kg-bg));
  --kg-edge: color-mix(in oklab, var(--kg-fg) 62%, var(--kg-bg));
  --kg-hairline: color-mix(in oklab, var(--kg-fg) 20%, var(--kg-bg));
  --kg-placed: color-mix(in oklab, light-dark(#0a6b36, #6fdc9a) 70%, var(--kg-fg));
  --kg-also: color-mix(in oklab, light-dark(#5a36b0, #c4b0ff) 75%, var(--kg-fg));
  --kg-differs: color-mix(in oklab, light-dark(#7a4b00, #f2c063) 70%, var(--kg-fg));
  --kg-gold: var(--kg-differs);
  --kg-gold-bg: color-mix(in oklab, var(--kg-gold) 14%, var(--kg-bg));
  --kg-silver: color-mix(in oklab, var(--kg-gold) 30%, var(--kg-text-2));
  --kg-silver-bg: color-mix(in oklab, var(--kg-silver) 9%, var(--kg-bg));
  --kg-pale: color-mix(in oklab, var(--kg-gold) 60%, light-dark(var(--kg-bg), var(--kg-fg)));
  --kg-amber: color-mix(in oklab, var(--kg-gold) 86%, var(--kg-placed));
  --kg-missing: color-mix(in oklab, light-dark(#b3261e, #ff9d8f) 80%, var(--kg-fg));
  --kg-new-bg: color-mix(in oklab, light-dark(#0a6b36, #6fdc9a) 16%, var(--kg-bg));
  --kg-new-edge: color-mix(in oklab, light-dark(#0a6b36, #6fdc9a) 60%, var(--kg-bg));
  --kg-focus: var(--kg-fg);
  --kg-font: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --kg-font-jp: "Hiragino Sans", "Yu Gothic UI", "Noto Sans JP", "Noto Sans CJK JP", var(--kg-font);
  --kg-size: medium;
  --kg-size-jp: 1.375em;
  display: block;
  container-type: inline-size;
  background: var(--kg-bg);
  color: var(--kg-fg);
  font: 400 var(--kg-size)/1.5 var(--kg-font);
}
:host([data-scheme="light"]) { color-scheme: light; }
:host([data-scheme="dark"]) { color-scheme: dark; }
:host([data-theme="own"]) {
  color-scheme: light dark;
  --kg-bg: light-dark(#ffffff, #16181c);
  --kg-fg: light-dark(#1b1f24, #e9ebef);
  --kg-surface: var(--kg-bg);
  --kg-action: light-dark(#1a5fd0, #7db0ff);
  --kg-action-fg: light-dark(#ffffff, #0b1018);
  --kg-hairline: color-mix(in oklab, var(--kg-fg) 20%, var(--kg-bg));
}
:host([data-surface="bg"]) { --kg-surface: var(--kg-bg); }
:host([data-action-fg="fg"]) button.main,
:host([data-action-fg="fg"]) .sound-btn[aria-pressed="true"] { color: var(--kg-fg); }
:host([data-action-fg="bg"]) button.main,
:host([data-action-fg="bg"]) .sound-btn[aria-pressed="true"] { color: var(--kg-bg); }
*, *::before, *::after { box-sizing: border-box; }
.root {
  all: initial;
  box-sizing: border-box;
  color-scheme: light dark;
  position: relative;
  overflow-x: clip;
  padding: 1em;
  max-width: 704px;
  margin-inline: auto;
  display: grid;
  gap: 1em;
  color: var(--kg-fg);
  background: var(--kg-bg);
  font: 400 var(--kg-size)/1.5 var(--kg-font);
  text-align: start;
  text-transform: none;
  letter-spacing: normal;
  word-spacing: normal;
  white-space: normal;
}
:host([data-scheme="light"]) .root { color-scheme: light; }
:host([data-scheme="dark"]) .root { color-scheme: dark; }
:host([data-theme="own"]) .root { color-scheme: light dark; }
.theme-probe {
  position: absolute;
  top: 0;
  left: 0;
  width: 0;
  height: 0;
  overflow: hidden;
  visibility: hidden;
  pointer-events: none;
}
.bg-probe { background-color: var(--kg-bg); }
.fg-probe { background-color: var(--kg-fg); }
.surface-probe { background-color: var(--kg-surface); }
.action-probe { background-color: var(--kg-action); }
.action-fg-probe { background-color: var(--kg-action-fg); }
.head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: .25em .75em;
  color: var(--kg-text-2);
  font-size: .875em;
}
.meta { display: flex; flex-wrap: wrap; align-items: baseline; gap: .25em 1em; }
.foot {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: flex-end;
  gap: .5em;
  color: var(--kg-text-2);
  font-size: .875em;
}
.sound-btn {
  min-height: max(44px, 2.75em);
  min-width: max(44px, 2.75em);
  display: inline-flex;
  align-items: center;
  gap: .375em;
  padding: .25em .75em;
  font-size: 1em;
  font-weight: 700;
  border: 2px solid currentColor;
  border-radius: 1em;
  white-space: nowrap;
}
.sound-btn svg {
  flex: none;
  width: 1.125em;
  height: 1.125em;
  fill: none;
  stroke: currentColor;
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.sound-btn .cone { fill: currentColor; }
.sound-btn[aria-pressed="false"] .waves,
.sound-btn[aria-pressed="true"] .cross { display: none; }
.sound-btn[aria-pressed="true"] {
  color: var(--kg-action-fg);
  background: var(--kg-action);
  border-color: var(--kg-action);
}
.tally {
  position: relative;
  margin-inline-start: auto;
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  align-items: baseline;
  gap: .25em .5em;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.delta { color: var(--kg-placed); }
.sync-status { font-size: .875em; color: var(--kg-text-2); }
.sync-status[data-sync="saving"] { color: var(--kg-fg); }
.sync-status[data-sync="offline"] { color: var(--kg-differs); }
/* After the label, never inside .level: that is a grid, where a separator would take its own row. */
.sync-status::after { content: "·" / ""; margin-inline-start: .5em; color: var(--kg-text-2); font-size: 1.143em; }
.level {
  position: relative;
  display: inline-grid;
  gap: .125em;
  border-radius: 4px;
  cursor: help;
  transition: color 140ms, background-color 140ms, box-shadow 140ms;
}
.level[data-calm] {
  color: var(--kg-gold);
  background: var(--kg-gold-bg);
  box-shadow: 0 0 0 4px var(--kg-gold-bg);
}
.level[data-calm="light"] {
  color: var(--kg-silver);
  background: var(--kg-silver-bg);
  box-shadow: 0 0 0 4px var(--kg-silver-bg);
}
.level:not([hidden]) + .xp:not([hidden])::before,
.xp:not([hidden]) + .score::before,
.level:not([hidden]) + .xp[hidden] + .score::before { content: "·" / ""; margin-inline-end: .5em; }
.level-bar {
  appearance: none;
  display: block;
  width: 100%;
  min-width: 0;
  height: 3px;
  border: 0;
  border-radius: 2px;
  background: var(--kg-hairline);
  overflow: hidden;
}
.level-bar::-webkit-progress-bar { background: var(--kg-hairline); border-radius: inherit; }
.level-bar::-webkit-progress-value { background: var(--kg-placed); border-radius: inherit; }
.level-bar::-moz-progress-bar { background: var(--kg-placed); border-radius: inherit; }
.tally[data-level-up] .level {
  color: var(--kg-placed);
  font-weight: 600;
  background: var(--kg-new-bg);
  box-shadow: 0 0 0 .25em var(--kg-new-bg), 0 0 .75em .25em var(--kg-new-edge);
  transition: none;
}
/* Hangs under the level so nothing below it moves. Stays rendered when empty: it is a live region. */
.level-up { position: absolute; z-index: 1; top: calc(100% + .5em); right: 0; pointer-events: none; }
.level-up:not(:empty) {
  padding: .125em .75em;
  color: var(--kg-placed);
  background: linear-gradient(var(--kg-new-bg), var(--kg-new-bg)), var(--kg-bg);
  border: 1px solid var(--kg-new-edge);
  border-radius: 1em;
  font-size: 1.143em;
  font-weight: 600;
}
.burst {
  position: absolute;
  z-index: 1;
  inset: 0;
  pointer-events: none;
}
.burst i {
  position: absolute;
  left: 50%;
  top: 50%;
  width: .375em;
  height: .375em;
  border-radius: 1px;
  background: var(--kg-placed);
  opacity: 0;
}
.burst i:nth-child(3n) { background: var(--kg-differs); border-radius: 50%; }
.burst i:nth-child(3n + 1) { background: var(--kg-action); }
.burst i:nth-child(1) { --x: 2.50em; --y: 1.50em; --wait: 0ms; }
.burst i:nth-child(2) { --x: 3.57em; --y: 2.66em; --wait: 40ms; }
.burst i:nth-child(3) { --x: 4.05em; --y: 4.44em; --wait: 80ms; }
.burst i:nth-child(4) { --x: 3.67em; --y: 6.56em; --wait: 120ms; }
.burst i:nth-child(5) { --x: 0.77em; --y: 3.88em; --wait: 160ms; }
.burst i:nth-child(6) { --x: 0.00em; --y: 5.25em; --wait: 0ms; }
.burst i:nth-child(7) { --x: -1.55em; --y: 6.26em; --wait: 40ms; }
.burst i:nth-child(8) { --x: -3.67em; --y: 6.56em; --wait: 80ms; }
.burst i:nth-child(9) { --x: -2.02em; --y: 2.97em; --wait: 120ms; }
.burst i:nth-child(10) { --x: -3.57em; --y: 2.66em; --wait: 160ms; }
.burst i:nth-child(11) { --x: -5.00em; --y: 1.50em; --wait: 0ms; }
.burst i:nth-child(12) { --x: -5.94em; --y: -0.43em; --wait: 40ms; }
.burst i:nth-child(13) { --x: -2.02em; --y: 0.03em; --wait: 80ms; }
.burst i:nth-child(14) { --x: -2.20em; --y: -1.53em; --wait: 120ms; }
.burst i:nth-child(15) { --x: -1.55em; --y: -3.26em; --wait: 160ms; }
.burst i:nth-child(16) { --x: 0.00em; --y: -4.75em; --wait: 0ms; }
.burst i:nth-child(17) { --x: 0.77em; --y: -0.88em; --wait: 40ms; }
.burst i:nth-child(18) { --x: 2.20em; --y: -1.53em; --wait: 80ms; }
.burst i:nth-child(19) { --x: 4.05em; --y: -1.44em; --wait: 120ms; }
.burst i:nth-child(20) { --x: 5.94em; --y: -0.43em; --wait: 160ms; }
h2, p, ul { margin: 0; }
h2 {
  font-size: 1.25em;
  font-weight: 600;
  line-height: 1.35;
  overflow-wrap: anywhere;
}
.scene { color: var(--kg-text-2); overflow-wrap: anywhere; }
.register { color: var(--kg-text-2); }
.register b { color: var(--kg-fg); }
.teach {
  border-block: 1px solid var(--kg-hairline);
  padding-block: .75em;
  display: grid;
  gap: 1em;
  overflow-wrap: anywhere;
}
.teach-ex { display: grid; gap: .125em; }
.ex-label, .ex-reading { color: var(--kg-text-2); }
.ex-label { font-size: .875em; }
.ask { display: grid; gap: .125em; overflow-wrap: anywhere; }
.ask-label { color: var(--kg-text-2); font-size: .875em; }
.ask-text { font-size: 1.25em; font-weight: 600; line-height: 1.35; }
.badge {
  padding: 0 .625em;
  color: var(--kg-fg);
  border: 1px solid var(--kg-edge);
  border-radius: 1em;
}
.badge-new {
  color: var(--kg-placed);
  background: var(--kg-new-bg);
  border-color: var(--kg-new-edge);
  font-weight: 600;
}
.cue { color: var(--kg-text-2); }
.root[data-gated] .fb:empty { min-height: 0; }
.root[data-gated] .fb:empty ~ .actions { margin-top: -1em; }
.support {
  list-style: none;
  padding: 0;
  display: flex;
  flex-wrap: wrap;
  gap: .25em .75em;
  color: var(--kg-text-2);
}
[lang="ja"] {
  font-family: var(--kg-font-jp);
  font-size: var(--kg-size-jp);
  line-height: 1.7;
}
.typed [lang="ja"] {
  font-size: 1.571em;
}
ruby { ruby-align: center; }
rt {
  color: var(--kg-text-2);
  font-size: .55em;
  font-weight: 400;
  line-height: 1.2;
  user-select: none;
}
[lang="ja"]:has(rt),
.teach-exp:has(rt),
.hints li:has(rt),
.alt-note:has(rt),
.fb:has(rt) { line-height: 2; }
h2 .target { font-size: 1.6em; line-height: 1.4; }
h2 .target-reading {
  color: var(--kg-text-2);
  font-size: .9em;
  font-weight: 400;
}
.teach-ex .ex-reading { font-size: .9375em; line-height: 1.5; }
.teach-ex .ex-plain { font-size: 1em; line-height: 1.5; }
.ex-hit {
  font-weight: 600;
  text-decoration: underline 2px var(--kg-edge);
  text-underline-offset: .25em;
}
.sofar {
  border-block: 1px solid var(--kg-hairline);
  padding-block: .75em;
  min-height: 4.5em;
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0;
  overflow-wrap: anywhere;
}
.sofar .more { color: var(--kg-text-2); }
.hint-live:has(> [hidden]) { margin-top: -1em; }
.hints {
  list-style: none;
  padding: 0;
  display: grid;
  gap: .25em;
  color: var(--kg-text-2);
  overflow-wrap: anywhere;
}
.hints li {
  min-width: 0;
  overflow-wrap: anywhere;
}
.hints li [lang="ja"] { color: var(--kg-fg); }
.fb { min-height: 3em; overflow-wrap: anywhere; }
.fb.echo-note { min-height: 1.5em; }
.fb [lang="ja"] { font-size: 1em; line-height: inherit; }
.fb[data-tone="placed"] { color: var(--kg-placed); }
.fb[data-tone="also"] { color: var(--kg-also); }
.also { display: flex; flex-wrap: wrap; align-items: baseline; gap: .375em .5em; }
.also-label { color: var(--kg-text-2); font-size: .875em; margin-inline-end: .25em; }
.also ul { display: contents; list-style: none; }
.also li {
  padding: 0 .5em;
  color: var(--kg-also);
  background: color-mix(in oklab, var(--kg-also) 10%, var(--kg-bg));
  border: 1px solid color-mix(in oklab, var(--kg-also) 55%, var(--kg-bg));
  border-radius: 4px;
  font-size: 1.125em;
  overflow-wrap: anywhere;
}
.also li::before { content: "✓" / ""; margin-inline-end: .375em; font-family: var(--kg-font); font-size: .8em; }
.also li:has(.alt-note) { padding-block: .125em .25em; }
.also li > span[lang="ja"] { font-size: 1em; line-height: inherit; }
.also li .alt-note { font-size: .778em; }
.alt-note [lang="ja"] { font-size: 1em; line-height: inherit; }
.fb[data-tone="differs"] { color: var(--kg-differs); }
.fb[data-tone="note"] { border-inline-start: 3px solid var(--kg-differs); padding-inline-start: .75em; }
.entry { display: grid; gap: .5em; }
input {
  width: 100%;
  min-width: 0;
  min-height: max(44px, 2em);
  padding: .182em .455em;
  color: var(--kg-fg);
  background: var(--kg-surface);
  border: 1px solid var(--kg-edge);
  border-radius: 4px;
}
input[aria-invalid="true"] { border-color: var(--kg-differs); }
.typed {
  color: var(--kg-text-2);
  font-size: .875em;
  min-height: 1.5em;
  overflow-wrap: anywhere;
}
.under { display: flex; flex-wrap: wrap; align-items: flex-start; gap: .375em .75em; }
.under:has(> .typed[hidden] + .chips[hidden] + .credit[hidden]) { display: none; }
.under:has(> .chips:not([hidden])) .typed:empty { display: none; }
.under:has(> .typed:empty) { align-items: start; }
.under .typed { flex: 1; min-width: 0; }
.chips {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: .375em;
  list-style: none;
  padding: 0;
}
.chip {
  padding: .125em .625em;
  border-radius: 1em;
  font-size: .875em;
  line-height: 1.7;
  color: var(--kg-text-2);
  border: 1px solid var(--kg-hairline);
}
.chip [lang="ja"] { font-size: 1.07em; line-height: 1.5; }
.chip.gold, .pill {
  color: var(--kg-gold);
  background: var(--kg-gold-bg);
  border: 1px solid var(--kg-gold);
  font-weight: 600;
}
.chip.gold { font-size: .9375em; }
.chip.soon { border-style: dashed; border-color: var(--kg-edge); }
.chips .rest { font-size: .875em; color: var(--kg-text-2); }
.credit {
  flex: none;
  margin-inline-start: auto;
  color: var(--kg-text-2);
  font-size: .875em;
  line-height: 2;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.credit[data-tone="gold"] { color: var(--kg-gold); font-weight: 600; }
.draft {
  display: grid;
  gap: .25em;
  overflow-wrap: anywhere;
}
.draft-label { color: var(--kg-text-2); font-size: .875em; }
.draft-value {
  padding: .25em .5em;
  color: var(--kg-fg);
  background: var(--kg-surface);
  border: 1px solid var(--kg-edge);
  border-radius: 4px;
  overflow-wrap: anywhere;
  user-select: text;
}
.draft .typed { min-height: 0; }
button {
  font: inherit;
  min-height: max(44px, 2.75em);
  min-width: max(44px, 2.75em);
  padding: .25em .875em;
  border-radius: 4px;
  cursor: pointer;
  color: var(--kg-fg);
  background: transparent;
  border: 1px solid var(--kg-edge);
}
button.main {
  color: var(--kg-action-fg);
  background: var(--kg-action);
  border-color: var(--kg-action);
}
button:disabled {
  cursor: not-allowed;
  opacity: .72;
}
:focus-visible { outline: 3px solid var(--kg-focus); outline-offset: 2px; }
.actions { display: flex; flex-wrap: wrap; gap: .5em; }
.fx { position: absolute; inset: 0; pointer-events: none; z-index: 3; }
.fx > * { position: absolute; left: 0; top: 0; will-change: transform, opacity; }
.pill {
  padding: .125em .75em;
  border-radius: 1em;
  font-size: 1.125em;
  line-height: 1.5;
  white-space: nowrap;
}
.pill [lang="ja"] { font-size: 1em; line-height: 1.5; }
.pill.soft {
  padding: .0625em .625em;
  font-size: .9375em;
  font-weight: 500;
  border-color: color-mix(in oklab, var(--kg-gold) 50%, var(--kg-bg));
}
.pill.rich { overflow: hidden; background: color-mix(in oklab, var(--kg-gold) 22%, var(--kg-bg)); }
.pill.rich::after {
  content: "";
  position: absolute;
  inset: 0 auto 0 0;
  width: 45%;
  background: linear-gradient(100deg, transparent, color-mix(in oklab, light-dark(#ffffff, #fff1cf) 70%, transparent), transparent);
  transform: translateX(-110%);
  animation: kg-glint 280ms ease-in-out 60ms 2;
}
@keyframes kg-glint { to { transform: translateX(240%); } }
.pill.light {
  z-index: -1;
  padding: .0625em .625em;
  font-size: .875em;
  font-weight: 500;
  color: var(--kg-silver);
  background: var(--kg-silver-bg);
  border-color: color-mix(in oklab, var(--kg-silver) 45%, var(--kg-bg));
}
.ring { width: 52px; height: 52px; border: 2px solid var(--kg-gold); border-radius: 50%; opacity: 0; }
.ring.bold { border-width: 3px; }
.spark { width: 6px; height: 6px; border-radius: 50%; background: var(--kg-gold); opacity: 0; }
.spark.s4 { width: 4px; height: 4px; }
.spark.s5 { width: 5px; height: 5px; }
.spark.s6 { width: 6px; height: 6px; }
.spark.s7 { width: 7px; height: 7px; }
.spark.s8 { width: 8px; height: 8px; }
.spark.pale, .pop.pale { background: var(--kg-pale); }
.spark.amber { background: var(--kg-amber); }
.pop {
  width: 11px;
  height: 11px;
  background: var(--kg-gold);
  opacity: 0;
  clip-path: polygon(50% 0, 60% 40%, 100% 50%, 60% 60%, 50% 100%, 40% 60%, 0 50%, 40% 40%);
}
.glow {
  width: 112px;
  height: 112px;
  border-radius: 50%;
  opacity: 0;
  background: radial-gradient(closest-side, color-mix(in oklab, var(--kg-gold) 12%, transparent) 20%, color-mix(in oklab, var(--kg-gold) 55%, transparent) 48%, transparent);
}
.panel {
  border-top: 1px solid var(--kg-hairline);
  padding-top: .75em;
  display: grid;
  gap: .5em;
}
.panel-actions { display: flex; flex-wrap: wrap; gap: .5em; }
.notice {
  border-bottom: 1px solid var(--kg-hairline);
  padding-bottom: .75em;
  color: var(--kg-text-2);
}
.pacing, .offer, .check {
  border-top: 1px solid var(--kg-hairline);
  padding-top: .75em;
  display: grid;
  justify-items: start;
  gap: .5em;
  color: var(--kg-text-2);
  font-size: .875em;
}
.results {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: .25em 1em;
  align-items: baseline;
  margin: 0;
}
.results dt { color: var(--kg-text-2); }
.results dd { margin: 0; min-width: 0; overflow-wrap: anywhere; }
.gloss {
  text-decoration: underline dotted 1.5px var(--kg-edge);
  text-underline-offset: .3em;
  border-radius: 2px;
  cursor: help;
}
.gloss + .gloss { margin-inline-start: .125em; }
[data-tip-anchor] { anchor-name: --kg-tip; }
.tip {
  position: absolute;
  position-anchor: --kg-tip;
  top: anchor(bottom);
  left: max(.5em, anchor(left));
  z-index: 2;
  width: max-content;
  max-width: min(20em, 100% - 1em);
  padding: .375em .75em;
  color: var(--kg-fg);
  background: var(--kg-surface);
  border: 1px solid var(--kg-edge);
  border-radius: 4px;
  font-size: .875em;
  overflow-wrap: anywhere;
}
.tip[data-align="measure"] {
  left: .5em;
  right: auto;
}
.tip[data-align="anchor-end"] {
  left: auto;
  right: max(.5em, anchor(right));
}
.tip[data-align="box-end"] {
  left: auto;
  right: .5em;
}
.tip[data-flip="above"] {
  top: auto;
  bottom: anchor(top);
  margin-bottom: .5em;
}
.tip p + p { color: var(--kg-text-2); }
.tries { list-style: none; padding: 0; }
.tries li:has(.alt-note) + li,
.tries li + li:has(.alt-note) { margin-top: .375em; }
.alt-note {
  color: var(--kg-text-2);
  font-size: .875em;
  line-height: 1.5;
  margin-top: .125em;
}
.tries ins {
  margin-inline: .125em;
  padding-inline: .125em;
  color: var(--kg-missing);
  background: color-mix(in oklab, var(--kg-missing) 12%, var(--kg-bg));
  border-radius: 2px;
  text-decoration: none;
}
.tries del { margin-inline: .125em; color: var(--kg-text-2); text-decoration: line-through 2px; }
.sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}
[hidden] { display: none !important; }
@container (max-width: 352px) {
  .root { padding: .75em; }
}
@media (prefers-reduced-motion: no-preference) {
  .placed-new { animation: kg-in .16s ease-out; }
  .delta { animation: kg-fade .16s ease-out; }
  .level-bar::-webkit-progress-value { transition: width .4s ease-out; }
  .tally[data-level-up] .level { animation: kg-pulse .6s ease-out; }
  .level-up:not(:empty) { animation: kg-in .16s ease-out, kg-out .4s ease-in 2s forwards; }
  .burst i { animation: kg-burst 1.1s cubic-bezier(.15, .6, .4, 1) var(--wait) both; }
}
@media (prefers-reduced-motion: reduce) {
  .burst, .fx { display: none; }
  .level { transition: none; }
}
@keyframes kg-in { from { transform: translateY(-3px); } }
@keyframes kg-fade { from { opacity: 0; } }
@keyframes kg-out { to { opacity: 0; } }
@keyframes kg-pulse { 40% { transform: scale(1.15); } }
@keyframes kg-burst {
  from { opacity: 1; transform: none; }
  60% { opacity: 1; }
  to { opacity: 0; transform: translate(var(--x), var(--y)) rotate(200deg); }
}
@media (forced-colors: active) {
  button.main { border-color: ButtonText; }
  .sound-btn[aria-pressed="true"] { border-color: ButtonText; }
  .level-bar { border: 1px solid CanvasText; height: 5px; }
  .level-bar::-webkit-progress-bar { background: Canvas; }
  .level-bar::-webkit-progress-value { forced-color-adjust: none; background: Highlight; }
  .level-bar::-moz-progress-bar { forced-color-adjust: none; background: Highlight; }
}
`;

// Approved UI chrome copy mapped strictly from server feedback codes.
const FEEDBACK = Object.freeze({
  none: ['', ''],
  disconnected: ['', 'Not connected.'],
  resumed: ['', 'Welcome back. You were partway through this one.'],
  placed: ['placed', 'Placed.'],
  already_placed: ['', 'That part is already in your sentence.'],
  register_differs: ['differs', 'The meaning fits, but this scene asks for a different tone.'],
  register_mix: ['differs', 'That tone does not match what you already placed.'],
  not_matched: ['', 'Not placed. Your text is still here to edit.'],
  fragment: ['', 'Type this together with the word it attaches to.'],
  unfinished: ['', 'Some letters have not turned into kana yet. Nothing was checked.'],
  challenged: ['', 'Set aside for review. It does not count for or against you.'],
  no_more_hints: ['', "That's every hint for now. Show answer is still there."],
  no_content: ['', 'This installation has no approved lessons yet.'],
  no_approved_content: ['', 'This installation has no approved lessons yet.'],
  complete: ['placed', 'Complete.'],
  ACCEPTED_OFF_TARGET: ['also', 'That works too. This question is after another way to say it.'],
  NOOP_OFF_TARGET_REPEAT: ['also', 'You already have that one. Try another way to say it.'],
  shown: ['', 'Shown.'],
  practiced: ['', 'Practiced.'],
  offline: ['', 'Not sent yet. Your text is safe; retrying.'],
  unreachable: ['', "Can't connect right now. Press Keep going to try again."],
  boosted: ['', '5 more new items are ready. They start after this one.'],
  conflict: ['', 'This session continued in another window. Your text is still here.'],
  saved: ['', 'Saved. On to the next one.'],
  check_missed: ['', 'Not matched. This does not change your score.'],
  check_pieces: ['', 'Complete, but in more than one step. The check counts only whole answers.'],
  SLOT_FILLED: ['placed', 'Placed.'],
  NOOP_ALREADY_FILLED: ['', 'That part is already in your sentence.'],
  REJECT_UNMATCHED_TOKEN: ['', 'Not placed. Your text is still here to edit.'],
  // Used only with a written hint, which replaces this text.
  REJECT_CONTRAST_NEAR_MISS: ['note', 'Not placed. Your text is still here to edit.'],
  REJECT_REGISTER_MISMATCH: [
    'differs',
    'The meaning fits, but this scene asks for a different tone.',
  ],
  REJECT_REGISTER_MIX: ['differs', 'That tone does not match what you already placed.'],
  REJECT_ORDERING_VIOLATION: [
    'differs',
    'Those parts are right, but not in that order. Your text is still here to edit.',
  ],
  REJECT_LONE_FRAGMENT: ['', 'Type this together with the word it attaches to.'],
  NOOP_EMPTY_INPUT: ['', ''],
  NOOP_ALREADY_COMPLETED: ['', 'That part is already in your sentence.'],
  NOOP_NO_MORE_HINTS: ['', "That's every hint for now. Show answer is still there."],
  BEGIN_PRACTICE: ['', ''],
  ATTEMPT_COMPLETED: ['placed', 'Complete.'],
  ATTEMPT_GIVEN_UP: ['', 'Shown.'],
  FEEDBACK_ABSTAIN_UNSEEN_ALT: ['', 'Set aside for review. It does not count for or against you.'],
  SESSION_REV_CONFLICT: ['', 'This session continued in another window. Your text is still here.'],
  NO_APPROVED_CONTENT_TICKET_QUEUED: ['', 'This installation has no approved lessons yet.'],
  ACTIVITY_MODE_CHANGED: ['', ''],
  VOCAB_MODE_ACTIVE: ['', ''],
  VOCAB_RECALL_CORRECT: ['placed', 'Complete.'],
  VOCAB_RECALL_ERROR: ['', 'Not placed. Your text is still here to edit.'],
  VOCAB_CONFUSABLE_NEAR_MISS: ['differs', 'Not placed. Your text is still here to edit.'],
  VOCAB_ASSISTED_COMPLETE: ['placed', 'Complete.'],
  VOCAB_ABSTAIN_CHALLENGED: ['', 'Set aside for review. It does not count for or against you.'],
  VOCAB_NO_ELIGIBLE_ITEMS: ['', 'This installation has no approved lessons yet.'],
});

// What a question is after, named by kind only. Never the pattern or word itself.
const FOCUS_COPY = Object.freeze({
  grammar: 'a particular grammar pattern',
  word: 'a particular word',
  phrase: 'a particular phrase',
  form: 'a particular word form',
  tone: 'a particular tone',
});
const FOCUS_BY_KIND = Object.freeze({
  gram: 'grammar', disc: 'grammar', exc: 'grammar', lex: 'word', colloc: 'phrase', morph: 'form', reg: 'tone',
});
const MAX_CUE_STEP = 3;

function focusOf(targetLp) {
  return FOCUS_BY_KIND[/^lp:([a-z]+)\./.exec(targetLp ?? '')?.[1]] ?? '';
}

function focusSentence(focus) {
  return FOCUS_COPY[focus] ? `This question is after ${FOCUS_COPY[focus]}.` : 'This question is after another way to say it.';
}

// Learner-facing names for the server's register values.
const TONE_NAMES = Object.freeze({
  kenjougo: 'humble',
  sonkeigo: 'honorific',
});

// How long a correct answer stays on screen before the next item is dealt.
const COMPLETE_BEAT_MS = 700;
const LEVEL_UP_BEAT_MS = 1800;
// The level-up note outlasts the longer pause, so it can fade over the next item.
const LEVEL_UP_NOTE_MS = 2400;
const SPARK_COUNT = 20;
const MAX_LEVEL = 100;

// Turn reward motion and Tray clink synthesis (D49 / D50, approved v6 at 0.5x speed = 840 ms).
const REWARD_FLIGHT_LAND_MS = 680;
const REWARD_FLIGHT_END_MS = 840;
const REWARD_ARC_STEPS = 24;
const REWARD_ARC_BEND = Object.freeze([0.28, 0.42, 0.14]);
const REWARD_STAGGER_MS = 90;
const REWARD_PULSE_MS = 260;
const REWARD_BURST_MS = 550;
const REWARD_CALM_MS = 400;
const REWARD_EDGE_PX = 8;
const REWARD_LADDER = Object.freeze({
  1: Object.freeze({ pill: 'pill soft', pulse: 1.06, level: 0.7, shimmer: 0.6 }),
  2: Object.freeze({ pill: 'pill rich', pulse: 1.12, level: 1, shimmer: 1 }),
  3: Object.freeze({ pill: 'pill rich', pulse: 1.15, level: 1, shimmer: 1.3 }),
});
const REWARD_SUPPORT_PULSE = 1.04;
const REWARD_WAVES = Object.freeze([
  Object.freeze({ count: 8, turn: 12, reach: 68, drop: 20, delay: 0, ms: 950 }),
  Object.freeze({ count: 6, turn: 38, reach: 44, drop: 14, delay: 110, ms: 850 }),
]);
const REWARD_SPARK_REACH = Object.freeze([1, 0.8, 0.92, 0.74]);
const REWARD_SPARK_SIZE = Object.freeze([7, 5, 6, 4, 8]);
const REWARD_SPARK_TINT = Object.freeze(['spark', 'spark pale', 'spark amber']);
const REWARD_POPS = Object.freeze([
  [20, 50, 120],
  [160, 46, 135],
  [75, 40, 150],
  [120, 56, 165],
  [325, 38, 180],
]);
const AUDIO_MASTER_GAIN = 1.1;
const AUDIO_LEAD_S = 0.005;
const AUDIO_NOISE_S = 1;
const AUDIO_FADE_S = 0.02;
const AUDIO_PREVIEW_GAP_S = 0.28;
const AUDIO_PILL_TUNE = Object.freeze([1, 1.09, 0.95]);
const TRAY_SOUND = Object.freeze({
  noise: Object.freeze([
    ['bandpass', 2800, 4, 0.3, 0.03],
    ['bandpass', 4600, 14, 0.42, 0.045],
    ['bandpass', 6800, 8, 0.38, 0.018],
  ]),
  modes: Object.freeze([
    [2600, 0.07, 0.14],
    [3822, 0.075, 0.12],
    [5538, 0.06, 0.1],
    [7514, 0.04, 0.08],
    [9646, 0.02, 0.06],
  ]),
  spread: 0.06,
  fall: Object.freeze([0.052, 0.82]),
  coins: Object.freeze([3, 6, 8]),
  flicks: 1,
});
const SOUND_PREFS_KEY = 'kotogram:prefs:v1';

const rewardGainsOf = (data) =>
  Array.isArray(data?.changes) ? data.changes.filter((item) => item.tier !== 'back_soon') : [];
const rewardIsMain = (item) => item.role === 'primary';
const rewardStepOf = (data, item) =>
  item.durable_promoted ? 3 : data.card === 'one_shot' && rewardIsMain(item) ? 2 : 1;
const rewardTopStep = (data) => Math.max(0, ...rewardGainsOf(data).map((item) => rewardStepOf(data, item)));
const rewardRingItem = (data) => {
  const top = rewardTopStep(data);
  return top < 2 ? null : rewardGainsOf(data).find((item) => rewardStepOf(data, item) === top) ?? null;
};
const rewardPauseMs = (data) =>
  Array.isArray(data?.changes) &&
  data.changes.some((item) => item.durable_promoted || item.reason === 'lapse_prior_try')
    ? LEVEL_UP_BEAT_MS
    : COMPLETE_BEAT_MS;

// How many extra new items one press of the pace button asks for.
const BOOST_DELTA = 5;

const ANSWER_LABEL = 'Type Japanese or romaji, press Enter';
const ECHO_LABEL = 'Practice once: type the whole answer, press Enter';
const CHECK_ANSWER_LABEL = 'Type the whole answer in Japanese or romaji, press Enter';

const VOCAB_QUIZ_LABELS = Object.freeze({
  meaning_to_surface: 'Vocab: type the word',
  surface_to_reading: 'Vocab: type the reading',
  confusable_disambiguation: 'Vocab: type the word that fits',
});

// Joins the separate pieces of a split pattern such as `お〜ください`.
const TARGET_GAP = '〜';
// Older packs carry only the flattened `example` string: `日本語 (reading) "English"`.
const FLAT_EXAMPLE_RE = /^(.+?) \(([^()]+)\) "(.+)"$/;

const ERR_PARSE = -32700;
const ERR_INVALID_REQUEST = -32600;
const ERR_METHOD_NOT_FOUND = -32601;
const ERR_INVALID_PARAMS = -32602;
const ERR_SESSION_REV_CONFLICT = -32001;
const ERR_IDEMPOTENCY_PAYLOAD_MISMATCH = -32002;
const ERR_UNAUTHORIZED = -32003;
const ERR_BRIDGE_OR_STORE = -32005;
const BACKOFF_SCHEDULE_MS = Object.freeze([500, 1000, 2000, 4000, 8000, 15000]);
const SAVING_LABEL_DELAY_MS = 1000;
const SYNC_COPY = Object.freeze({
  synced: Object.freeze({
    text: 'Saved',
    accessibleText: 'Your answers are saved.',
  }),
  saving: Object.freeze({
    text: 'Saving',
    accessibleText: 'Saving your answers.',
  }),
  offline: Object.freeze({
    text: 'Kept until reconnected',
    accessibleText: 'Your answers are kept here and will be saved when the connection returns.',
    accessibleTextMemoryOnly:
      'Your answers are kept here while this page stays open. They will be saved when the connection returns.',
  }),
});

const FULL_CREDIT_BPS = 10000;
const PARTIAL_CREDIT_BPS = 7000;
const ASSISTED_CREDIT_BPS = 5000;
// Full credit has no entry, so nothing is shown for it.
const CREDIT_COPY = Object.freeze({
  [PARTIAL_CREDIT_BPS]: Object.freeze({
    text: '70% credit',
    accessibleText: 'This question now counts for 70% credit.',
  }),
  [ASSISTED_CREDIT_BPS]: Object.freeze({
    text: '50% credit',
    accessibleText: 'This question now counts for 50% credit.',
  }),
});
const CREDIT_MISS_CODES = new Set([
  'REJECT_UNMATCHED_TOKEN',
  'REJECT_CONTRAST_NEAR_MISS',
  'REJECT_REGISTER_MISMATCH',
  'REJECT_BRANCH_CONFLICT',
  'REJECT_ORDERING_VIOLATION',
  'VOCAB_RECALL_ERROR',
  'VOCAB_CONFUSABLE_NEAR_MISS',
]);
const EXPLAINED_REJECT_CODES = new Set([
  'REJECT_CONTRAST_NEAR_MISS',
  'VOCAB_CONFUSABLE_NEAR_MISS',
  'register_differs',
  'REJECT_REGISTER_MISMATCH',
  'register_mix',
  'REJECT_REGISTER_MIX',
  'REJECT_ORDERING_VIOLATION',
]);
const JP_RUN_RE = /([\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f々]+(?:ー[\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f々]*)*)/g;

function walkGuidance(guidance, open, placed, shown) {
  const placedList = Array.isArray(placed) ? placed : [];
  const fits = (c) =>
    !(c.unless_placed ?? []).some((h) => placedList.includes(h)) &&
    !(c.only_if_placed && !placedList.includes(c.only_if_placed));
  const live = [];
  let next = null;
  if (
    Array.isArray(guidance.lesson?.slots) &&
    guidance.lesson.slots.some((id) => open.has(id)) &&
    fits(guidance.lesson)
  ) {
    if (shown.has('lesson')) live.push({ key: 'lesson', kind: 'lesson', slot_id: null });
    else next = { key: 'lesson', kind: 'lesson', slot_id: null };
  }
  const focus = Array.isArray(guidance.slots)
    ? guidance.slots.find((s) => open.has(s.slot_id))
    : null;
  if (focus && Array.isArray(focus.cues)) {
    const partShown = shown.has(`${focus.slot_id}:part`);
    for (const c of focus.cues) {
      const key = `${focus.slot_id}:${c.kind}`;
      if (shown.has(key)) {
        if (fits(c) && (!partShown || c.kind === 'part')) {
          live.push({ ...c, key, slot_id: focus.slot_id });
        }
      } else if (!next && !partShown && fits(c)) {
        next = { ...c, key, slot_id: focus.slot_id };
      }
    }
  }
  return { live, next };
}

function backoffDelayMs(attemptIndex) {
  if (!Number.isFinite(attemptIndex) || attemptIndex <= 0) {
    return BACKOFF_SCHEDULE_MS[0];
  }
  const idx = Math.floor(attemptIndex);
  const clamped = idx < BACKOFF_SCHEDULE_MS.length ? idx : BACKOFF_SCHEDULE_MS.length - 1;
  return BACKOFF_SCHEDULE_MS[clamped];
}

function sanitizeOutboxItem(item) {
  const out = {
    action_request_id: String(item.action_request_id || ''),
    batch_id: String(item.batch_id || ''),
    card_idx: Number(item.card_idx),
    prompt_id: String(item.prompt_id || ''),
    method: String(item.method || ''),
  };
  if (typeof item.input === 'string') out.input = item.input;
  if (typeof item.kind === 'string') out.kind = item.kind;
  if (typeof item.note === 'string') out.note = item.note;
  if (item.move_on === true) out.move_on = true;
  return out;
}

class BatchOutboxController {
  #sessionId;
  #sessionRev = 0;
  #mode = 'strict_server';
  #placementActive = false;
  #wasmCapable = false;
  #outbox = [];
  #flushInFlight = false;
  #backoffAttempt = 0;
  #offline = false;
  #batchId = null;
  #cards = [];
  #currentIdx = 0;
  #batchDirty = false;
  #batchEpoch = 0;
  #needsPrefetch = false;

  constructor(sessionId) {
    this.#sessionId = String(sessionId);
  }

  get mode() {
    return this.#mode;
  }

  get batchId() {
    return this.#batchId;
  }

  get afterBatchId() {
    return !this.#batchDirty && this.remainingCards() > 0 ? this.#batchId : null;
  }

  get batchDirty() {
    return this.#batchDirty;
  }

  get batchEpoch() {
    return this.#batchEpoch;
  }

  get outboxLength() {
    return this.#outbox.length;
  }

  get flushInFlight() {
    return this.#flushInFlight;
  }

  get syncState() {
    if (this.#offline) return 'offline';
    if (this.#outbox.length > 0 || this.#flushInFlight) return 'saving';
    return 'synced';
  }

  shouldBlockUnload() {
    return this.#outbox.length > 0 || this.#flushInFlight;
  }

  exportPersistableState() {
    return {
      outbox: this.#outbox.map((item) => ({ ...item })),
      lastKnownSessionRev: this.#sessionRev,
    };
  }

  hydrate(persistedState) {
    if (!isPlainObject(persistedState)) return 0;
    if (Array.isArray(persistedState.outbox)) {
      this.#outbox = persistedState.outbox.filter(isPlainObject).map(sanitizeOutboxItem);
    }
    if (Number.isFinite(persistedState.lastKnownSessionRev)) {
      this.#sessionRev = persistedState.lastKnownSessionRev;
    }
    return this.#outbox.length;
  }

  applyResume(resumeResult, hasWasmBridge) {
    if (Number.isFinite(resumeResult.session_rev)) {
      this.#sessionRev = resumeResult.session_rev;
    }
    const recentIds = new Set(
      Array.isArray(resumeResult.recent_action_request_ids)
        ? resumeResult.recent_action_request_ids
        : []
    );
    const before = this.#outbox.length;
    if (recentIds.size > 0) {
      this.#outbox = this.#outbox.filter((item) => !recentIds.has(item.action_request_id));
    }
    const negotiatedWasm =
      resumeResult.client_grading === 'wasm_batch' &&
      resumeResult.wasm_abi === 'v1' &&
      hasWasmBridge === true;
    this.#wasmCapable = negotiatedWasm;
    this.#placementActive =
      resumeResult.placement?.active === true || resumeResult.pacing?.placement_active === true;
    this.#mode = negotiatedWasm && !this.#placementActive ? 'wasm_batch' : 'strict_server';
    this.#batchEpoch += 1;
    return {
      mode: this.#mode,
      pendingOutboxCount: this.#outbox.length,
      dedupedCount: before - this.#outbox.length,
    };
  }

  setBatch(batch) {
    if (Number.isFinite(batch.session_rev)) {
      this.#sessionRev = batch.session_rev;
    }
    this.#batchId = typeof batch.batch_id === 'string' ? batch.batch_id : null;
    this.#cards = Array.isArray(batch.cards) ? batch.cards.slice() : [];
    this.#currentIdx = 0;
    this.#batchDirty = false;
    this.#batchEpoch += 1;
    this.#needsPrefetch = false;
    return this.currentCard();
  }

  currentCard() {
    if (this.#currentIdx < 0 || this.#currentIdx >= this.#cards.length) return null;
    return this.#cards[this.#currentIdx];
  }

  remainingCards() {
    if (this.#currentIdx >= this.#cards.length) return 0;
    return this.#cards.length - this.#currentIdx;
  }

  advanceCard() {
    if (this.#currentIdx < this.#cards.length) {
      this.#currentIdx += 1;
    }
    const remaining = this.remainingCards();
    if (remaining === 0 || this.#batchDirty || remaining <= 1) {
      this.#needsPrefetch = true;
    }
    return {
      card: this.currentCard(),
      remaining,
      needsPrefetch: this.#needsPrefetch && !this.#batchDirty && !this.#placementActive,
    };
  }

  enqueueAction(action) {
    this.#outbox.push(sanitizeOutboxItem(action));
  }

  beginFlush(requestId, sessionRev, maxBatchSize = 64) {
    if (this.#flushInFlight || this.#outbox.length === 0) return null;
    this.#flushInFlight = true;
    this.#sessionRev = sessionRev;
    const count = Math.min(this.#outbox.length, Math.max(1, maxBatchSize));
    const actions = this.#outbox.slice(0, count).map((item) => ({ ...item }));
    return {
      count,
      params: {
        request_id: String(requestId || ''),
        session_rev: sessionRev,
        session_id: this.#sessionId,
        actions,
      },
    };
  }

  commitFlushSuccess(flushResult, flushedCount) {
    const n = Number.isFinite(flushedCount) ? Math.max(0, flushedCount) : 0;
    if (n > 0) this.#outbox.splice(0, n);
    this.#flushInFlight = false;
    this.#backoffAttempt = 0;
    this.#offline = false;
    if (flushResult && Number.isFinite(flushResult.session_rev)) {
      this.#sessionRev = flushResult.session_rev;
    }
    const results = Array.isArray(flushResult?.action_results) ? flushResult.action_results : [];
    const diverged = results.some((r) => r && r.parity_diverged === true);
    if (diverged) {
      this.#discardUnplayedTail(true);
    }
    return {
      remainingOutbox: this.#outbox.length,
      diverged,
    };
  }

  handleFlushError(errorCode) {
    this.#flushInFlight = false;
    if (errorCode === ERR_SESSION_REV_CONFLICT) {
      this.#offline = false;
      this.#backoffAttempt = 0;
      this.#discardUnplayedTail(true);
      return { action: 'resync_resume', delayMs: 0 };
    }
    if (
      errorCode === ERR_INVALID_PARAMS ||
      errorCode === ERR_INVALID_REQUEST ||
      errorCode === ERR_METHOD_NOT_FOUND ||
      errorCode === ERR_PARSE ||
      errorCode === ERR_IDEMPOTENCY_PAYLOAD_MISMATCH
    ) {
      this.#offline = false;
      this.#backoffAttempt = 0;
      this.#outbox = [];
      this.#discardUnplayedTail(true);
      return { action: 'abort_terminal', delayMs: 0 };
    }
    const delayMs = backoffDelayMs(this.#backoffAttempt);
    this.#backoffAttempt += 1;
    this.#offline = true;
    return { action: 'retry_after_backoff', delayMs };
  }

  #discardUnplayedTail(dropAll) {
    if (dropAll || this.#cards.length === 0) {
      this.#cards = [];
      this.#currentIdx = 0;
      this.#batchId = null;
    } else if (this.#currentIdx + 1 < this.#cards.length) {
      this.#cards.length = this.#currentIdx + 1;
    }
    this.#batchDirty = true;
    this.#batchEpoch += 1;
    this.#needsPrefetch = true;
  }

  invalidate(trigger, placementActive = false) {
    if (trigger === 'boost_daily_new') {
      this.#discardUnplayedTail(true);
      return;
    }
    if (trigger === 'placement') {
      this.#placementActive = placementActive;
      this.#discardUnplayedTail(true);
      this.#mode = placementActive ? 'strict_server' : this.#wasmCapable ? 'wasm_batch' : 'strict_server';
      return;
    }
    this.#discardUnplayedTail(false);
  }
}
const FULLWIDTH_ZERO = 0xff10;
const FULLWIDTH_NINE = 0xff19;
const JP_TEXT_RE = /[\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f]/;
const KANJI_RE = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々]/;
// Authored gloss such as `水 (みず)`: written form, then its kana reading.
const GLOSS_RE = /^(\S+?)\s*[(（]([\u3040-\u30ff]+)[)）]$/;
const ASCII_ALPHA_RE = /^[A-Za-z]$/;
const ASCII_UPPER_RE = /^[A-Z]$/;

// Mirror of crates/kg-input/src/table.rs ROMAJI_TABLE (prefix-free, lowercase keys).
const ROMAJI_ENTRIES = Object.freeze([
  ['a', 'あ'], ['i', 'い'], ['u', 'う'], ['e', 'え'], ['o', 'お'],
  ['ka', 'か'], ['ki', 'き'], ['ku', 'く'], ['ke', 'け'], ['ko', 'こ'],
  ['kya', 'きゃ'], ['kyi', 'きぃ'], ['kyu', 'きゅ'], ['kye', 'きぇ'], ['kyo', 'きょ'],
  ['kwa', 'くぁ'], ['kwi', 'くぃ'], ['kwu', 'くぅ'], ['kwe', 'くぇ'], ['kwo', 'くぉ'],
  ['ga', 'が'], ['gi', 'ぎ'], ['gu', 'ぐ'], ['ge', 'げ'], ['go', 'ご'],
  ['gya', 'ぎゃ'], ['gyi', 'ぎぃ'], ['gyu', 'ぎゅ'], ['gye', 'ぎぇ'], ['gyo', 'ぎょ'],
  ['gwa', 'ぐぁ'], ['gwi', 'ぐぃ'], ['gwu', 'ぐぅ'], ['gwe', 'ぐぇ'], ['gwo', 'ぐぉ'],
  ['sa', 'さ'], ['si', 'し'], ['shi', 'し'], ['su', 'す'], ['se', 'せ'], ['so', 'そ'],
  ['sha', 'しゃ'], ['shu', 'しゅ'], ['she', 'しぇ'], ['sho', 'しょ'],
  ['sya', 'しゃ'], ['syi', 'しぃ'], ['syu', 'しゅ'], ['sye', 'しぇ'], ['syo', 'しょ'],
  ['swa', 'すぁ'], ['swi', 'すぃ'], ['swu', 'すぅ'], ['swe', 'すぇ'], ['swo', 'すぉ'],
  ['za', 'ざ'], ['zi', 'じ'], ['zu', 'ず'], ['ze', 'ぜ'], ['zo', 'ぞ'],
  ['zya', 'じゃ'], ['zyi', 'じぃ'], ['zyu', 'じゅ'], ['zye', 'じぇ'], ['zyo', 'じょ'],
  ['ja', 'じゃ'], ['ji', 'じ'], ['ju', 'じゅ'], ['je', 'じぇ'], ['jo', 'じょ'],
  ['jya', 'じゃ'], ['jyi', 'じぃ'], ['jyu', 'じゅ'], ['jye', 'じぇ'], ['jyo', 'じょ'],
  ['ta', 'た'], ['ti', 'ち'], ['tu', 'つ'], ['te', 'て'], ['to', 'と'],
  ['chi', 'ち'], ['tsu', 'つ'],
  ['cha', 'ちゃ'], ['chu', 'ちゅ'], ['che', 'ちぇ'], ['cho', 'ちょ'],
  ['cya', 'ちゃ'], ['cyi', 'ちぃ'], ['cyu', 'ちゅ'], ['cye', 'ちぇ'], ['cyo', 'ちょ'],
  ['tya', 'ちゃ'], ['tyi', 'ちぃ'], ['tyu', 'ちゅ'], ['tye', 'ちぇ'], ['tyo', 'ちょ'],
  ['tsa', 'つぁ'], ['tsi', 'つぃ'], ['tse', 'つぇ'], ['tso', 'つぉ'],
  ['tha', 'てゃ'], ['thi', 'てぃ'], ['thu', 'てゅ'], ['the', 'てぇ'], ['tho', 'てょ'],
  ['twa', 'とぁ'], ['twi', 'とぃ'], ['twu', 'とぅ'], ['twe', 'とぇ'], ['two', 'とぉ'],
  ['tcha', 'っちゃ'], ['tchi', 'っち'], ['tchu', 'っちゅ'], ['tche', 'っちぇ'], ['tcho', 'っちょ'],
  ['da', 'だ'], ['di', 'ぢ'], ['du', 'づ'], ['de', 'で'], ['do', 'ど'],
  ['dzi', 'ぢ'], ['dzu', 'づ'],
  ['dya', 'ぢゃ'], ['dyi', 'ぢぃ'], ['dyu', 'ぢゅ'], ['dye', 'ぢぇ'], ['dyo', 'ぢょ'],
  ['dha', 'でゃ'], ['dhi', 'でぃ'], ['dhu', 'でゅ'], ['dhe', 'でぇ'], ['dho', 'でょ'],
  ['dwa', 'どぁ'], ['dwi', 'どぃ'], ['dwu', 'どぅ'], ['dwe', 'どぇ'], ['dwo', 'どぉ'],
  ['na', 'な'], ['ni', 'に'], ['nu', 'ぬ'], ['ne', 'ね'], ['no', 'の'],
  ['nya', 'にゃ'], ['nyi', 'にぃ'], ['nyu', 'にゅ'], ['nye', 'にぇ'], ['nyo', 'にょ'],
  ['nn', 'ん'],
  ['ha', 'は'], ['hi', 'ひ'], ['hu', 'ふ'], ['he', 'へ'], ['ho', 'ほ'],
  ['hya', 'ひゃ'], ['hyi', 'ひぃ'], ['hyu', 'ひゅ'], ['hye', 'ひぇ'], ['hyo', 'ひょ'],
  ['fa', 'ふぁ'], ['fi', 'ふぃ'], ['fu', 'ふ'], ['fe', 'ふぇ'], ['fo', 'ふぉ'],
  ['fya', 'ふゃ'], ['fyi', 'ふぃ'], ['fyu', 'ふゅ'], ['fye', 'ふぇ'], ['fyo', 'ふょ'],
  ['fwa', 'ふぁ'], ['fwi', 'ふぃ'], ['fwu', 'ふぅ'], ['fwe', 'ふぇ'], ['fwo', 'ふぉ'],
  ['ba', 'ば'], ['bi', 'び'], ['bu', 'ぶ'], ['be', 'べ'], ['bo', 'ぼ'],
  ['bya', 'びゃ'], ['byi', 'びぃ'], ['byu', 'びゅ'], ['bye', 'びぇ'], ['byo', 'びょ'],
  ['pa', 'ぱ'], ['pi', 'ぴ'], ['pu', 'ぷ'], ['pe', 'ぺ'], ['po', 'ぽ'],
  ['pya', 'ぴゃ'], ['pyi', 'ぴぃ'], ['pyu', 'ぴゅ'], ['pye', 'ぴぇ'], ['pyo', 'ぴょ'],
  ['ma', 'ま'], ['mi', 'み'], ['mu', 'む'], ['me', 'め'], ['mo', 'も'],
  ['mya', 'みゃ'], ['myi', 'みぃ'], ['myu', 'みゅ'], ['mye', 'みぇ'], ['myo', 'みょ'],
  ['ya', 'や'], ['yu', 'ゆ'], ['ye', 'いぇ'], ['yo', 'よ'],
  ['ra', 'ら'], ['ri', 'り'], ['ru', 'る'], ['re', 'れ'], ['ro', 'ろ'],
  ['rya', 'りゃ'], ['ryi', 'りぃ'], ['ryu', 'りゅ'], ['rye', 'りぇ'], ['ryo', 'りょ'],
  ['wa', 'わ'], ['wi', 'うぃ'], ['we', 'うぇ'], ['wo', 'を'],
  ['wha', 'うぁ'], ['whi', 'うぃ'], ['whu', 'う'], ['whe', 'うぇ'], ['who', 'うぉ'],
  ['wyi', 'ゐ'], ['wye', 'ゑ'],
  ['va', 'ゔぁ'], ['vi', 'ゔぃ'], ['vu', 'ゔ'], ['ve', 'ゔぇ'], ['vo', 'ゔぉ'],
  ['vya', 'ゔゃ'], ['vyu', 'ゔゅ'], ['vyo', 'ゔょ'],
  ['qa', 'くぁ'], ['qi', 'くぃ'], ['qu', 'く'], ['qe', 'くぇ'], ['qo', 'くぉ'],
  ['xa', 'ぁ'], ['xi', 'ぃ'], ['xu', 'ぅ'], ['xe', 'ぇ'], ['xo', 'ぉ'],
  ['xya', 'ゃ'], ['xyi', 'ぃ'], ['xyu', 'ゅ'], ['xye', 'ぇ'], ['xyo', 'ょ'],
  ['xtu', 'っ'], ['xtsu', 'っ'], ['xwa', 'ゎ'], ['xka', 'ヵ'], ['xke', 'ヶ'],
  ['la', 'ぁ'], ['li', 'ぃ'], ['lu', 'ぅ'], ['le', 'ぇ'], ['lo', 'ぉ'],
  ['lya', 'ゃ'], ['lyi', 'ぃ'], ['lyu', 'ゅ'], ['lye', 'ぇ'], ['lyo', 'ょ'],
  ['ltu', 'っ'], ['ltsu', 'っ'], ['lwa', 'ゎ'], ['lka', 'ヵ'], ['lke', 'ヶ'],
]);

const ROMAJI_MAP = new Map(ROMAJI_ENTRIES);
const ROMAJI_PREFIXES = (() => {
  const set = new Set();
  for (const [romaji] of ROMAJI_ENTRIES) {
    for (let i = 1; i < romaji.length; i += 1) {
      set.add(romaji.slice(0, i));
    }
  }
  return set;
})();
const GEMINATABLE_CONSONANTS = new Set('bcdfghjkmpqrstvwz'.split(''));
const EXTENDED_PUNCT_MAP = new Map([
  ['.', '。'],
  [',', '、'],
  ['[', '「'],
  [']', '」'],
  ['/', '・'],
  ['~', '〜'],
  ['!', '！'],
  ['?', '？'],
]);
const GRAPHEME_SEGMENTER =
  typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function'
    ? new Intl.Segmenter('ja', { granularity: 'grapheme' })
    : null;

function hiraganaToKatakana(text) {
  let out = '';
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    out += cp >= 0x3041 && cp <= 0x3096 ? String.fromCodePoint(cp + 0x0060) : ch;
  }
  return out;
}

function katakanaToHiragana(text) {
  return text.replace(/[\u30a1-\u30f6]/g, (ch) => String.fromCharCode(ch.charCodeAt(0) - 0x60));
}

function mapPunctuation(ch, convertExtended) {
  if (ch === '-') return 'ー';
  if (!convertExtended) return null;
  return EXTENDED_PUNCT_MAP.get(ch) ?? null;
}

function splitGraphemes(text) {
  if (!text) return [];
  if (GRAPHEME_SEGMENTER) {
    return Array.from(GRAPHEME_SEGMENTER.segment(text), (seg) => seg.segment);
  }
  return Array.from(text);
}

function countGraphemes(text) {
  return splitGraphemes(text).length;
}

function popLastGrapheme(text) {
  const parts = splitGraphemes(text);
  if (parts.length === 0) return '';
  parts.pop();
  return parts.join('');
}

function splitTrailingAscii(text) {
  let idx = text.length;
  while (idx > 0 && ASCII_ALPHA_RE.test(text[idx - 1])) {
    idx -= 1;
  }
  return { prefix: text.slice(0, idx), pending: text.slice(idx) };
}

/** Pure-JS mirror of crates/kg-input/src/{lib,table}.rs (zero external dependencies). */
export class KgInputEngine {
  #mode;
  #prevNonKatakana;
  #convertExtendedPunctuation;
  #flushTrailingNOnPaste;
  #committed = '';
  #pendingRomaji = '';
  #imeComposing = false;
  #imePreedit = '';

  constructor(config = {}) {
    const initialMode =
      config.initialMode === 'hiragana' || config.initialMode === 'katakana'
        ? config.initialMode
        : 'auto';
    this.#mode = initialMode;
    this.#prevNonKatakana = initialMode === 'katakana' ? 'auto' : initialMode;
    this.#convertExtendedPunctuation = config.convertExtendedPunctuation !== false;
    this.#flushTrailingNOnPaste = config.flushTrailingNOnPaste !== false;
  }

  get mode() {
    return this.#mode;
  }

  get committed() {
    return this.#committed;
  }

  get pendingRomaji() {
    return this.#pendingRomaji;
  }

  get imePreedit() {
    return this.#imePreedit;
  }

  get isComposing() {
    return this.#imeComposing;
  }

  displayText() {
    return this.#committed + (this.#imeComposing ? this.#imePreedit : this.#pendingRomaji);
  }

  setMode(mode) {
    if (mode !== 'auto' && mode !== 'hiragana' && mode !== 'katakana') return;
    if (mode !== 'katakana') {
      this.#prevNonKatakana = mode;
    }
    this.#mode = mode;
  }

  toggleKatakana() {
    if (this.#mode === 'katakana') {
      this.#mode = this.#prevNonKatakana;
    } else {
      this.#prevNonKatakana = this.#mode;
      this.#mode = 'katakana';
    }
  }

  clear() {
    this.#committed = '';
    this.#pendingRomaji = '';
    this.#imePreedit = '';
    this.#imeComposing = false;
  }

  seed(committed, pendingRomaji = '') {
    this.#committed = committed ? committed.normalize('NFC') : '';
    this.#pendingRomaji = pendingRomaji || '';
    this.#imePreedit = '';
    this.#imeComposing = false;
  }

  pushKey(ch) {
    if (this.#imeComposing || !ch) return;
    this.#processChar(ch);
  }

  backspace() {
    if (this.#imeComposing) {
      this.#imePreedit = popLastGrapheme(this.#imePreedit);
      return;
    }
    if (this.#pendingRomaji.length > 0) {
      this.#pendingRomaji = this.#pendingRomaji.slice(0, -1);
      return;
    }
    this.#committed = popLastGrapheme(this.#committed);
  }

  enter() {
    if (this.#imeComposing) return null;
    this.flushPendingAll();
    const out = this.#committed;
    this.#committed = '';
    return out;
  }

  previewFlushed() {
    if (!this.#pendingRomaji) return this.#committed;
    const pending = this.#pendingRomaji;
    const lower = pending.toLowerCase();
    let tail = '';
    if (lower === 'n') {
      tail = this.#applyScript('ん', pending);
    } else if (lower.startsWith('n')) {
      tail = this.#applyScript('ん', pending[0]) + pending.slice(1);
    } else {
      tail = pending;
    }
    return (this.#committed + tail).normalize('NFC');
  }

  flushPendingAll() {
    if (!this.#pendingRomaji) return;
    const pending = this.#pendingRomaji;
    this.#pendingRomaji = '';
    const lower = pending.toLowerCase();
    if (lower === 'n') {
      this.#pushCommittedNfc(this.#applyScript('ん', pending));
    } else if (lower.startsWith('n')) {
      this.#pushCommittedNfc(this.#applyScript('ん', pending[0]));
      this.#pushCommittedNfc(pending.slice(1));
    } else {
      this.#pushCommittedNfc(pending);
    }
  }

  paste(text) {
    if (!text) return;
    if (this.#imeComposing) {
      const preedit = this.#imePreedit;
      this.#imePreedit = '';
      this.#imeComposing = false;
      if (preedit) {
        this.#pushCommittedNfc(preedit);
      }
    }
    const normalized = text.normalize('NFC');
    for (const ch of normalized) {
      this.#processChar(ch);
    }
    if (this.#flushTrailingNOnPaste && this.#pendingRomaji.toLowerCase() === 'n') {
      this.flushPendingAll();
    }
  }

  compositionStart() {
    this.flushPendingAll();
    this.#imeComposing = true;
    this.#imePreedit = '';
  }

  compositionUpdate(preedit) {
    if (!this.#imeComposing) {
      this.compositionStart();
    }
    this.#imePreedit = preedit ? preedit.normalize('NFC') : '';
  }

  compositionEnd(text) {
    const wasComposing = this.#imeComposing;
    this.#imePreedit = '';
    this.#imeComposing = false;
    if (text) {
      if (!wasComposing) {
        this.flushPendingAll();
      }
      this.#pushCommittedNfc(text);
    }
  }

  compositionCancel() {
    this.#imePreedit = '';
    this.#imeComposing = false;
  }

  #processChar(ch) {
    if (ch === "'") {
      if (this.#pendingRomaji.toLowerCase() === 'n') {
        const pending = this.#pendingRomaji;
        this.#pendingRomaji = '';
        this.#pushCommittedNfc(this.#applyScript('ん', pending));
      } else {
        this.flushPendingAll();
        this.#pushCommittedNfc("'");
      }
      return;
    }

    if (ASCII_ALPHA_RE.test(ch)) {
      this.#pendingRomaji += ch;
      this.#drainPending();
      return;
    }

    this.flushPendingAll();
    const mapped = mapPunctuation(ch, this.#convertExtendedPunctuation);
    this.#pushCommittedNfc(mapped ?? ch);
  }

  #drainPending() {
    while (this.#pendingRomaji.length > 0) {
      const lower = this.#pendingRomaji.toLowerCase();

      const exact = ROMAJI_MAP.get(lower);
      if (exact !== undefined) {
        const raw = this.#pendingRomaji;
        this.#pendingRomaji = '';
        this.#pushCommittedNfc(this.#applyScript(exact, raw));
        return;
      }

      if (ROMAJI_PREFIXES.has(lower)) {
        return;
      }

      if (lower.startsWith('n') && lower.length >= 2) {
        const first = this.#pendingRomaji[0];
        this.#pendingRomaji = this.#pendingRomaji.slice(1);
        this.#pushCommittedNfc(this.#applyScript('ん', first));
        continue;
      }

      if (lower.length >= 2 && lower[0] === lower[1] && GEMINATABLE_CONSONANTS.has(lower[0])) {
        const pairUpper =
          ASCII_UPPER_RE.test(this.#pendingRomaji[0]) && ASCII_UPPER_RE.test(this.#pendingRomaji[1]);
        this.#pendingRomaji = this.#pendingRomaji.slice(1);
        const sokuon =
          this.#mode === 'katakana' || (this.#mode === 'auto' && pairUpper) ? 'ッ' : 'っ';
        this.#pushCommittedNfc(sokuon);
        continue;
      }

      const literal = this.#pendingRomaji[0];
      this.#pendingRomaji = this.#pendingRomaji.slice(1);
      this.#pushCommittedNfc(literal);
    }
  }

  #applyScript(hiragana, rawToken) {
    let toKatakana = false;
    if (this.#mode === 'katakana') {
      toKatakana = true;
    } else if (this.#mode === 'auto') {
      let sawAlpha = false;
      let allUpper = true;
      for (const c of rawToken) {
        if (ASCII_ALPHA_RE.test(c)) {
          sawAlpha = true;
          if (!ASCII_UPPER_RE.test(c)) {
            allUpper = false;
            break;
          }
        }
      }
      toKatakana = sawAlpha && allUpper;
    }
    return toKatakana ? hiraganaToKatakana(hiragana) : hiragana;
  }

  #pushCommittedNfc(text) {
    if (!text) return;
    if (/^[\x00-\x7f]+$/.test(text)) {
      this.#committed += text;
      return;
    }
    this.#committed = (this.#committed + text).normalize('NFC');
  }
}

let sharedSheet = null;
let colorCtx = null;

function getSharedSheet() {
  if (!sharedSheet) {
    sharedSheet = new CSSStyleSheet();
    sharedSheet.replaceSync(CSS);
  }
  return sharedSheet;
}

function getColorContext() {
  if (!colorCtx && typeof document !== 'undefined') {
    const canvas = document.createElement('canvas');
    canvas.width = 1;
    canvas.height = 1;
    colorCtx = canvas.getContext('2d', { willReadFrequently: true });
  }
  return colorCtx;
}

function parseColorRgba(color) {
  if (typeof color !== 'string' || !color.trim()) return null;
  const ctx = getColorContext();
  if (!ctx) return null;
  ctx.clearRect(0, 0, 1, 1);
  ctx.fillStyle = '#010203';
  const sentinelA = ctx.fillStyle;
  ctx.fillStyle = color;
  if (ctx.fillStyle === sentinelA) {
    ctx.fillStyle = '#040506';
    const sentinelB = ctx.fillStyle;
    ctx.fillStyle = color;
    if (ctx.fillStyle === sentinelB) return null;
  }
  ctx.fillRect(0, 0, 1, 1);
  const data = ctx.getImageData(0, 0, 1, 1).data;
  return [data[0], data[1], data[2], data[3] / 255];
}

function channelLinear(value) {
  const s = value / 255;
  return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
}

function rgbaLuminance(rgba) {
  return (
    0.2126 * channelLinear(rgba[0]) +
    0.7152 * channelLinear(rgba[1]) +
    0.0722 * channelLinear(rgba[2])
  );
}

function compositeRgba(fg, bg) {
  const a = fg[3];
  return [
    fg[0] * a + bg[0] * (1 - a),
    fg[1] * a + bg[1] * (1 - a),
    fg[2] * a + bg[2] * (1 - a),
    1,
  ];
}

/** Computes WCAG 2.x relative luminance for any browser-resolved CSS color. */
export function luminance(color) {
  const rgba = parseColorRgba(color);
  return rgba ? rgbaLuminance(rgba) : 0;
}

/** Computes WCAG 2.x contrast ratio between two relative luminance values. */
export function contrastRatio(lumA, lumB) {
  return (Math.max(lumA, lumB) + 0.05) / (Math.min(lumA, lumB) + 0.05);
}

function newUuid() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
    return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
  }
  throw new Error('Secure random source unavailable for request_id');
}

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function extractPlacedFragments(source) {
  if (!isPlainObject(source)) return null;
  const raw = Array.isArray(source.placed_fragments)
    ? source.placed_fragments
    : Array.isArray(source.placed)
      ? source.placed
      : null;
  if (!raw) return null;
  const out = [];
  for (const item of raw) {
    if (typeof item === 'string' && item.length > 0) {
      out.push(item);
    } else if (isPlainObject(item) && typeof item.display === 'string' && item.display.length > 0) {
      out.push(item.display);
    }
  }
  return out;
}

function extractCollapsedPartial(source) {
  if (!isPlainObject(source)) return null;
  if (typeof source.collapsed_partial === 'string' && source.collapsed_partial.length > 0) {
    return source.collapsed_partial;
  }
  return null;
}

function splitCollapsedPartial(text) {
  if (!text) return [];
  const parts = [];
  let idx = 0;
  while (idx < text.length) {
    const pos = text.indexOf('___', idx);
    if (pos === -1) {
      parts.push({ gap: false, text: text.slice(idx) });
      break;
    }
    if (pos > idx) {
      parts.push({ gap: false, text: text.slice(idx, pos) });
    }
    parts.push({ gap: true, text: '___' });
    idx = pos + 3;
  }
  return parts;
}

/** Returns validated `{ text, reading }` segments, or null when the server sent no usable ruby. */
function normalizeRuby(raw) {
  if (!Array.isArray(raw) || raw.length === 0) return null;
  const out = [];
  for (const seg of raw) {
    if (!isPlainObject(seg) || typeof seg.text !== 'string') return null;
    if (!seg.text) continue;
    const reading = typeof seg.reading === 'string' ? seg.reading.trim() : '';
    out.push({ text: seg.text, reading: reading === seg.text ? '' : reading });
  }
  return out.length > 0 ? out : null;
}

function rubyText(segments) {
  return segments.map((seg) => seg.text).join('');
}

function hasReading(segments) {
  return Array.isArray(segments) && segments.some((seg) => seg.reading);
}

/**
 * Pairs each placed fragment with its ruby. The two texts can differ: a fragment is often plain
 * kana (`あした`) whose ruby carries the kanji spelling (明日/あした).
 */
function extractPlacedRuby(source) {
  if (!isPlainObject(source)) return null;
  const { placed_fragments: fragments, placed_fragments_ruby: rubies } = source;
  if (!Array.isArray(fragments) || !Array.isArray(rubies)) return null;
  if (fragments.length !== rubies.length) return null;
  return fragments
    .map((fragment, index) => ({ text: fragment, segments: normalizeRuby(rubies[index]) }))
    .filter(({ text, segments }) => typeof text === 'string' && text && segments);
}

/** Matches `nearMissHint` against a prefetched card's `near_miss_hints` + `near_miss_hints_ruby`. */
function findNearMissHintRuby(card, nearMissHint) {
  const hintText = typeof nearMissHint === 'string' ? nearMissHint.trim() : '';
  if (
    !hintText ||
    !isPlainObject(card?.near_miss_hints) ||
    !isPlainObject(card?.near_miss_hints_ruby)
  ) {
    return null;
  }
  for (const [slotId, bySurface] of Object.entries(card.near_miss_hints)) {
    const rubyBySurface = card.near_miss_hints_ruby[slotId];
    if (!isPlainObject(bySurface) || !isPlainObject(rubyBySurface)) continue;
    for (const [surface, rawHint] of Object.entries(bySurface)) {
      if (typeof rawHint !== 'string' || rawHint.trim() !== hintText) continue;
      const ruby = normalizeRuby(rubyBySurface[surface]);
      if (ruby && hasReading(ruby) && rubyText(ruby).trim() === hintText) {
        return ruby;
      }
    }
  }
  return null;
}

/** Resolves `{ note, noteRuby }` for an off-target key against a prefetched batch card. */
function findOffTargetNote(card, key) {
  if (!key || !isPlainObject(card?.off_target_notes)) return null;
  const rubies = isPlainObject(card.off_target_notes_ruby) ? card.off_target_notes_ruby : null;
  const readFor = (matchedKey) => {
    const raw = card.off_target_notes[matchedKey];
    const note = typeof raw === 'string' ? raw.trim() : '';
    if (!note) return null;
    const ruby = rubies ? normalizeRuby(rubies[matchedKey]) : null;
    const noteRuby = ruby && hasReading(ruby) && rubyText(ruby).trim() === note ? ruby : null;
    return { note, noteRuby };
  };
  const direct = readFor(key);
  if (direct) return direct;
  if (key.startsWith('part:') || !Array.isArray(card.lattice?.slots)) return null;
  const target = card.target_lp;
  let bestFragLen = 0;
  let bestKey = '';
  for (const slot of card.lattice.slots) {
    if (!Array.isArray(slot?.realizations)) continue;
    for (const r of slot.realizations) {
      if (!r?.is_alternate_only || (Array.isArray(r.probed_lps) && r.probed_lps.includes(target))) continue;
      const frag = typeof r.canonical_display === 'string' ? stripJpPunctuation(r.canonical_display) : '';
      if (!frag || frag.length <= bestFragLen || !key.includes(frag)) continue;
      const partKey = `part:${frag}`;
      if (typeof card.off_target_notes[partKey] === 'string') {
        bestFragLen = frag.length;
        bestKey = partKey;
      }
    }
  }
  return bestKey ? readFor(bestKey) : null;
}

/** Cuts `text` out of `segments`, or returns null when it is absent or would split a reading. */
function sliceRuby(segments, text) {
  const from = rubyText(segments).indexOf(text);
  return from === -1 ? null : cutRuby(segments, from, from + text.length);
}

/** Cuts characters `from` to `to` out of `segments`, or returns null if that would split a reading. */
function cutRuby(segments, from, to) {
  const out = [];
  let pos = 0;
  for (const seg of segments) {
    const end = pos + seg.text.length;
    if (end > from && pos < to) {
      const piece = seg.text.slice(Math.max(0, from - pos), to - pos);
      if (seg.reading && piece !== seg.text) return null;
      out.push({ text: piece, reading: seg.reading });
    }
    pos = end;
  }
  return out;
}

/**
 * Splits a closed answer into `{ ruby, notes }` words, where `notes` are the lines of the word's
 * tooltip. Returns null unless the server's glosses spell out exactly the answer in `segments`.
 */
function extractGlossWords(rawGlosses, segments) {
  if (!Array.isArray(rawGlosses)) return null;
  const parts = rawGlosses.filter((part) => isPlainObject(part) && typeof part.surface === 'string');
  if (parts.map((part) => part.surface).join('') !== rubyText(segments)) return null;
  let pos = 0;
  return parts.map((part) => {
    const from = pos;
    pos += part.surface.length;
    const reading = trimmedField(part, 'reading');
    const forms = Array.isArray(part.form_glosses) ? part.form_glosses : [];
    return {
      ruby:
        cutRuby(segments, from, pos) ??
        parseGloss(`${part.surface} (${reading})`) ?? [{ text: part.surface, reading: '' }],
      notes: [part.gloss, ...forms]
        .filter((note) => typeof note === 'string' && note.trim() && !note.includes('lp:'))
        .map((note) => note.trim().replace(/\.$/, '')),
    };
  });
}

/**
 * True when `text`, found in the answer's reading, starts or stops partway through a word. A try at
 * part of a sentence can be lined up that way, and then its edge says nothing about what is missing.
 */
function cutsWord(text, rawGlosses) {
  if (!text || !Array.isArray(rawGlosses)) return false;
  const words = rawGlosses
    .filter(isPlainObject)
    .map((part) => katakanaToHiragana(stripJpPunctuation(trimmedField(part, 'reading') || trimmedField(part, 'surface'))));
  const from = words.join('').indexOf(text);
  if (from === -1) return false;
  const edges = new Set([0]);
  let pos = 0;
  for (const word of words) edges.add((pos += word.length));
  return !edges.has(from) || !edges.has(from + text.length);
}

/** Reads the learner's earlier tries as `{ text, ops }`; `ops` is null when a diff would not help. */
function extractTries(result) {
  if (Array.isArray(result.attempt_diffs) && result.attempt_diffs.length > 0) {
    return result.attempt_diffs
      .filter((diff) => isPlainObject(diff) && trimmedField(diff, 'raw_input'))
      .map((diff) => {
        const ops = diff.show_diff === true && Array.isArray(diff.diff_ops) ? diff.diff_ops : [];
        const steps = ops.filter(isPlainObject).map((step) => ({
          same: step.op === 'equal' ? String(step.text ?? '') : '',
          extra: String((step.op === 'delete' ? step.text : step.tried) ?? ''),
          missing: String((step.op === 'insert' ? step.text : step.expected) ?? ''),
        }));
        if (diff.is_partial === true && cutsWord(trimmedField(diff, 'aligned_target'), result.answer_glosses)) {
          for (const edge of [steps.at(0), steps.at(-1)]) {
            if (edge?.extra) edge.missing = '';
          }
        }
        const differs = steps.some((step) => step.extra || step.missing);
        return { text: trimmedField(diff, 'raw_input'), ops: differs ? steps : null };
      });
  }
  if (!Array.isArray(result.tried_attempts)) return [];
  return result.tried_attempts
    .filter((text) => typeof text === 'string' && text.trim())
    .map((text) => ({ text: text.trim(), ops: null }));
}

/** Joins closure labels into one row, taking furigana from ruby already sent for this item. */
function labelRow(label, names, known) {
  const ruby = [];
  for (const name of names) {
    if (ruby.length > 0) ruby.push({ text: ', ', reading: '' });
    const match = known.map((segments) => sliceRuby(segments, name)).find(Boolean);
    ruby.push(...(match ?? [{ text: name, reading: '' }]));
  }
  return { label, ruby };
}

/** Replaces every placed fragment found in `text` with its ruby; anything else stays plain. */
function annotatePlaced(text, placedRuby) {
  const known = [...placedRuby].sort((a, b) => b.text.length - a.text.length);
  const out = [];
  let plainFrom = 0;
  let pos = 0;
  const flushPlain = () => {
    if (pos > plainFrom) out.push({ text: text.slice(plainFrom, pos), reading: '' });
  };
  while (pos < text.length) {
    const match = known.find((run) => text.startsWith(run.text, pos));
    if (match) {
      flushPlain();
      out.push(...match.segments);
      pos += match.text.length;
      plainFrom = pos;
    } else {
      pos += 1;
    }
  }
  flushPlain();
  return out;
}

/** Splits `飲む (のむ)` into 飲/の + む, or returns null when `entry` is not a kanji gloss. */
function parseGloss(entry) {
  const parts = GLOSS_RE.exec(entry.trim());
  if (!parts || !KANJI_RE.test(parts[1])) return null;
  let [, base, reading] = parts;
  let head = '';
  let tail = '';
  while (base.length > 1 && reading.length > 1 && base[0] === reading[0]) {
    head += base[0];
    base = base.slice(1);
    reading = reading.slice(1);
  }
  while (base.length > 1 && reading.length > 1 && base.at(-1) === reading.at(-1)) {
    tail = base.at(-1) + tail;
    base = base.slice(0, -1);
    reading = reading.slice(0, -1);
  }
  return [
    { text: head, reading: '' },
    { text: base, reading },
    { text: tail, reading: '' },
  ].filter((seg) => seg.text);
}

function toneName(register) {
  return TONE_NAMES[register] ?? register;
}

function registerMismatchText(expected, detected) {
  if (expected === 'polite' && (detected === 'casual' || detected === 'plain')) {
    return "That's casual — try the polite form here.";
  }
  if ((expected === 'casual' || expected === 'plain') && detected === 'polite') {
    return `That's polite — try the ${expected} form here.`;
  }
  if (!expected) return '';
  const name = toneName(expected);
  const article = name === 'honorific' ? 'an' : 'a';
  return `The meaning fits, but this scene asks for ${article} ${name} tone.`;
}

function extractRegister(prompt) {
  if (!isPlainObject(prompt)) return '';
  if (typeof prompt.register === 'string' && prompt.register.trim()) {
    return toneName(prompt.register.trim());
  }
  if (typeof prompt.required_register === 'string' && prompt.required_register.trim()) {
    return toneName(prompt.required_register.trim());
  }
  if (Object.prototype.hasOwnProperty.call(prompt, 'required_register') && prompt.required_register === null) {
    return 'your choice';
  }
  return '';
}

function extractPromptText(prompt) {
  if (!isPlainObject(prompt)) return '';
  for (const key of ['prompt', 'cue_text', 'cue', 'prompt_token', 'cue_code']) {
    if (typeof prompt[key] === 'string' && prompt[key].trim()) {
      return prompt[key];
    }
  }
  return '';
}

function trimmedField(source, key) {
  return typeof source[key] === 'string' ? source[key].trim() : '';
}

function extractHintCuesAndRubies(rawCues, rawRubies) {
  if (!Array.isArray(rawCues)) return { hints: [], rubies: [] };
  const alignedRubies = Array.isArray(rawRubies) && rawRubies.length === rawCues.length;
  const hints = [];
  const rubies = [];
  for (let i = 0; i < rawCues.length; i += 1) {
    const raw = rawCues[i];
    if (typeof raw !== 'string' || !raw.trim()) continue;
    const segs = alignedRubies ? normalizeRuby(rawRubies[i]) : null;
    hints.push(raw);
    rubies.push(segs && rubyText(segs).trim() === raw.trim() ? segs : null);
  }
  return { hints, rubies };
}

function extractTeaching(teaching) {
  const card = {
    explanation: trimmedField(teaching, 'explanation'),
    explanationRuby: normalizeRuby(teaching.explanation_ruby),
    targetSurface: trimmedField(teaching, 'target_surface'),
    targetReading: trimmedField(teaching, 'target_reading'),
    exampleTargetSurface: trimmedField(teaching, 'example_target_surface'),
    exampleJa: trimmedField(teaching, 'example_ja'),
    exampleReading: trimmedField(teaching, 'example_reading'),
    exampleEn: trimmedField(teaching, 'example_en'),
    targetRuby: normalizeRuby(teaching.target_ruby),
    exampleRuby: normalizeRuby(teaching.example_ruby),
    examplePlain: '',
  };
  if (!card.exampleJa) {
    const flat = trimmedField(teaching, 'example');
    const parts = FLAT_EXAMPLE_RE.exec(flat);
    if (parts && JP_TEXT_RE.test(parts[1])) {
      [, card.exampleJa, card.exampleReading, card.exampleEn] = parts;
    } else {
      card.examplePlain = flat;
    }
  }
  if (stripJpPunctuation(card.exampleJa) === stripJpPunctuation(card.exampleReading)) {
    card.exampleReading = '';
  }
  return Object.values(card).some(Boolean) ? card : null;
}

function stripJpPunctuation(text) {
  return text.replace(/[\s、。！？!?]/g, '');
}

/** Ignores script, width, case, spaces and punctuation. `ー` is a letter, so it still counts. */
function normalizeEcho(text) {
  return katakanaToHiragana(text.normalize('NFKC'))
    .toLowerCase()
    .replace(/[\p{P}\p{S}\p{Z}\s]/gu, '');
}

/**
 * Lists what the learner may type to repeat a shown answer. Each target is a list of segments, and
 * each segment a list of spellings, so kanji and kana can be mixed. Returns null when the answer
 * cannot be typed in kana, because romaji input could then never match it.
 */
function extractEchoTargets(result, requiredRegister) {
  const targets = [];
  const add = (segments) => {
    const target = segments.map((spellings) => spellings.map(normalizeEcho));
    if (target.some((spellings) => spellings.some(Boolean))) targets.push(target);
  };
  const ruby = normalizeRuby(result.answer_ruby);
  if (ruby) add(ruby.map(({ text, reading }) => (reading ? [text, reading] : [text])));
  add([[trimmedField(result, 'accepted_answer')]]);
  add([[trimmedField(result, 'canonical_reading')]]);
  const typable = targets.some((target) =>
    target.every((spellings) => spellings.some((spelling) => /^[ぁ-ゖゝゞー0-9]*$/.test(spelling)))
  );
  if (!typable) return null;
  for (const alt of Array.isArray(result.sentence_alternatives) ? result.sentence_alternatives : []) {
    if (!isPlainObject(alt) || alt.is_alternate_only === true || !Array.isArray(alt.accepted_surfaces)) continue;
    if (alt.register && requiredRegister && alt.register !== requiredRegister) continue;
    for (const surface of alt.accepted_surfaces) {
      if (typeof surface === 'string') add([[surface]]);
    }
  }
  return targets;
}

/** Returns whether normalized `typed` is all of `target`, and how much of its start agrees. */
function matchEcho(target, typed) {
  let ends = new Set([0]);
  let reach = 0;
  for (const spellings of target) {
    const next = new Set();
    for (const start of ends) {
      for (const spelling of spellings) {
        let length = 0;
        while (length < spelling.length && spelling[length] === typed[start + length]) length += 1;
        reach = Math.max(reach, start + length);
        if (length === spelling.length) next.add(start + length);
      }
    }
    ends = next;
  }
  return { done: ends.has(typed.length), reach };
}

/** Returns the longest start of `raw` that normalizes to at most `length` characters. */
function echoPrefix(raw, length) {
  let out = '';
  for (const grapheme of splitGraphemes(raw)) {
    if (normalizeEcho(out + grapheme).length > length) break;
    out += grapheme;
  }
  return out.replace(/[\p{P}\p{Z}\s]+$/u, '');
}

/**
 * Splits `sentence` into `{ text, hit }` runs marking where `target` appears. When a target piece
 * also occurs elsewhere in the sentence its position is ambiguous, so nothing is marked.
 */
function splitTargetRuns(sentence, target) {
  const plain = [{ text: sentence, hit: false }];
  const pieces = target.split(TARGET_GAP).filter(Boolean);
  if (pieces.length === 0) return plain;
  for (const piece of pieces) {
    const expected = pieces.filter((other) => other === piece).length;
    if (sentence.split(piece).length - 1 !== expected) return plain;
  }
  const runs = [];
  let pos = 0;
  for (const piece of pieces) {
    const at = sentence.indexOf(piece, pos);
    if (at === -1) return plain;
    if (at > pos) runs.push({ text: sentence.slice(pos, at), hit: false });
    runs.push({ text: piece, hit: true });
    pos = at + piece.length;
  }
  if (pos < sentence.length) runs.push({ text: sentence.slice(pos), hit: false });
  return runs;
}

function extractOpaquePromptRef(prompt, fallback) {
  if (!isPlainObject(prompt)) return fallback;
  if (typeof prompt.turn_id === 'string' && prompt.turn_id.trim()) {
    return { key: 'turn_id', value: prompt.turn_id.trim() };
  }
  if (typeof prompt.prompt_id === 'string' && prompt.prompt_id.trim()) {
    return { key: 'prompt_id', value: prompt.prompt_id.trim() };
  }
  return fallback;
}

function extractServerFeedbackCode(result) {
  if (!isPlainObject(result)) return null;
  if (typeof result.last_feedback?.code === 'string' && result.last_feedback.code) {
    return result.last_feedback.code;
  }
  if (typeof result.view?.last_feedback?.code === 'string' && result.view.last_feedback.code) {
    return result.view.last_feedback.code;
  }
  if (typeof result.feedback_code === 'string' && result.feedback_code) {
    return result.feedback_code;
  }
  if (typeof result.view?.feedback_code === 'string' && result.view.feedback_code) {
    return result.view.feedback_code;
  }
  if (isPlainObject(result.feedback) && typeof result.feedback.code === 'string' && result.feedback.code) {
    return result.feedback.code;
  }
  if (typeof result.feedback === 'string' && result.feedback) {
    return result.feedback;
  }
  return null;
}

function extractClosureResults(result, knownRuby) {
  const rows = [];
  if (!isPlainObject(result)) return rows;
  const answer =
    typeof result.accepted_answer === 'string' && result.accepted_answer.trim()
      ? result.accepted_answer.trim()
      : typeof result.completed_sentence === 'string' && result.completed_sentence.trim()
        ? result.completed_sentence.trim()
        : '';
  if (answer) {
    const ruby = normalizeRuby(result.answer_ruby) ?? [{ text: answer, reading: '' }];
    rows.push({ label: 'One way to say it', isAnswer: true, ruby, words: extractGlossWords(result.answer_glosses, ruby) });
  }
  const tries = extractTries(result);
  if (tries.length > 0) rows.push({ label: 'You tried', tries });
  if (Array.isArray(result.results)) {
    for (const pair of result.results) {
      if (Array.isArray(pair) && pair.length >= 2) {
        const label = String(pair[0] ?? '').trim();
        const value = String(pair[1] ?? '').trim();
        if (label && value) rows.push({ label, value });
      }
    }
    return rows;
  }
  const evidence =
    Array.isArray(result.closure_evidence) && result.closure_evidence.length > 0
      ? result.closure_evidence
      : Array.isArray(result.recorded_evidence)
        ? result.recorded_evidence
        : null;
  if (evidence) {
    const firstTry = [];
    const withHelp = [];
    const setAside = [];
    for (const rec of evidence) {
      // A record without a learner-facing label has only an internal ID, which is never shown.
      const name = isPlainObject(rec) ? trimmedField(rec, 'label') : '';
      if (!name || name.startsWith('lp:')) continue;
      if (rec.kind === 'unaided_correct' || rec.kind === 'vocab_standalone_recall') {
        firstTry.push(name);
      } else if (
        rec.kind === 'assisted_or_hint' ||
        rec.kind === 'unaided_error' ||
        rec.kind === 'vocab_standalone_assisted' ||
        rec.kind === 'vocab_standalone_error'
      ) {
        withHelp.push(name);
      } else if (rec.kind === 'abstain_unseen_alt' || rec.kind === 'vocab_standalone_abstain') {
        setAside.push(name);
      }
    }
    if (firstTry.length > 0) rows.push(labelRow('First try', firstTry, knownRuby));
    if (withHelp.length > 0) rows.push(labelRow('With help', withHelp, knownRuby));
    if (setAside.length > 0) rows.push(labelRow('Set aside', setAside, knownRuby));
  }
  return rows;
}

function nextReviewText(ms) {
  if (!Number.isFinite(ms)) return '';
  const minutes = Math.round(ms / 60000);
  if (minutes < 1) return ' Next review soon.';
  if (minutes < 60) return ` Next review in about ${minutes}m.`;
  const hours = Math.round(minutes / 60);
  if (hours < 48) return ` Next review in about ${hours}h.`;
  return ` Next review in about ${Math.round(hours / 24)} days.`;
}

/** Explains why familiar items are coming up once the day's new items are used up. */
function pacingText(pacing) {
  const done = Number(pacing.new_introduced_today);
  const cap = Number(pacing.daily_new_cap);
  const why =
    cap > 0 && done >= cap
      ? `Today's new-item goal is done (${done}/${cap}) — reviewing recent items.`
      : 'No new items right now — reviewing recent items.';
  return why + nextReviewText(pacing.next_due_in_ms);
}

/** Says what a finished or ended check changed, using only the server's own count. */
function checkSummaryText(run) {
  const lead = run.reason === 'user_exit' ? 'Check ended.' : 'Check finished.';
  const count = Number(run.placed_count);
  if (!(count > 0)) return `${lead} Nothing moved ahead, so lessons continue as before.`;
  return count === 1
    ? `${lead} 1 item moved ahead. It will come up as practice, without a lesson first.`
    : `${lead} ${count} items moved ahead. They will come up as practice, without a lesson first.`;
}

/** Says how far the next level is, then how much of the course has stuck. */
function levelNotes(level) {
  const { level: now, durable_count: held, total_edition_lps: total } = level;
  const notes = [];
  if (now < MAX_LEVEL) {
    if (Number.isFinite(level.xp_to_next_level)) {
      notes.push(`${Number(level.xp_to_next_level).toLocaleString('en-US')} xp to next level`);
    }
  } else if (held >= total) {
    notes.push(level.edition_ratified === true ? 'Edition complete' : 'Preview complete');
  } else {
    notes.push('Top level reached');
  }
  if (total > 0 && Number.isFinite(held)) notes.push(`${held} of ${total} items remembered long term`);
  return notes;
}

function menuDigitFromKey(key) {
  if (typeof key !== 'string' || key.length !== 1) return null;
  const code = key.charCodeAt(0);
  if (code >= 0x31 && code <= 0x39) return code - 0x30;
  if (code > FULLWIDTH_ZERO && code <= FULLWIDTH_NINE) return code - FULLWIDTH_ZERO;
  return null;
}

export class KgPlay extends HTMLElement {
  #root;
  #n = {};
  #mo = null;
  #transport = null;
  #sessionId;
  #sessionRev = 0;
  #rpcId = 1;
  #connectionGen = 0;
  #readyEmitted = false;
  #phase = 'disconnected';
  #activityChannel = 'sentence_production';
  #vocabQuizKind = '';
  #kind = 'practice';
  #reteach = false;
  #index = null;
  #about = null;
  // Score, delta and pacing are only ever copied from server replies.
  #score = null;
  #scoreDelta = 0;
  #pacing = null;
  // The last reply that carried level fields, or null for an older server.
  #level = null;
  // The note on screen just after a level-up; empty otherwise.
  #levelUpText = '';
  #levelUpTimer = null;
  // The element the tooltip describes, and the tooltip lines for each element that has some.
  #tipAnchor = null;
  #tipNotes = new WeakMap();
  // The last request that changed state, kept so its reply can be asked for again if it was lost.
  #lastSent = null;
  // A check is the server's placement run. `#checkTurn` describes the item on screen, which can
  // outlast the run: the last question stays up after the check has finished.
  #checkActive = false;
  #checkTurn = false;
  #checkQuestion = 0;
  #checkMax = 0;
  // Check summary. It stays up through the first item after the check.
  #notice = '';
  #noticeIsNew = false;
  #promptText = '';
  #sceneText = '';
  #registerText = '';
  #requiredRegister = '';
  // English cue shown under the Teach card; empty when an older pack withholds it until practice.
  #askText = '';
  #teaching = null;
  #support = [];
  #promptRef = null;
  #placed = [];
  #placedRuby = [];
  #collapsedPartial = '';
  #newlyPlacedIndex = -1;
  #newlyPlacedText = '';
  #hints = [];
  #hintRubies = [];
  #results = [];
  // The finished sentence split into words with tooltips, or null when it has none.
  #sofarWords = null;
  #feedbackCode = 'disconnected';
  #feedbackTextOverride = '';
  #feedbackRubyOverride = null;
  #typed = '';
  #preservedDraft = '';
  #preservedDraftTyped = '';
  // Spellings that finish the ungraded repeat after `Show answer`, or null when none is asked for.
  #echoTargets = null;
  #missCount = 0;
  // Basis points this question can still earn, or null when a resumed question does not say.
  #creditBps = null;
  // Correct answers that did not use what this question is after, and how far the cues have gone.
  #offTarget = [];
  #closedAltNotes = null;
  #cueStep = 0;
  #focus = '';
  #hintsConfirmed = false;
  #hintsExhausted = false;
  #hintNext = '';
  #shownCues = new Set();
  #lastRejectedInput = '';
  #canChallenge = false;
  #inFlight = false;
  #composing = false;
  #retryState = null;
  #openPanel = null;
  // True from a correct answer until the next item arrives, or until advancing is cancelled.
  #advancing = false;
  #advanceTimer = null;
  #turnReward = null;
  #turnRewardRendered = false;
  #closedAtMs = 0;
  #closedCardSeq = 0;
  #pendingRewardTarget = null;
  #fxTimers = new Set();
  #fxAnimations = new Set();
  #tintTimer = 0;
  #ruler = null;
  #soundOn = false;
  #soundPrefLoaded = false;
  #audio = null;
  #audioVoices = new Set();
  #rngState = 0x6d2b79f5;
  #liveKeys = new Map();
  #inputEngine = new KgInputEngine();
  #engineActive = false;
  #committedRaw = [];
  #wasmBridge = null;
  #outboxStore = null;
  #outboxCtrl;
  #outboxMemoryOnly = false;
  #activeBatchCard = null;
  #cardBatchMeta = null;
  #cardHistory = [];
  // The placed parts only, so a check for off-target answers is not swayed by misses or hints.
  #cardPieces = [];
  #cardTriedAttempts = [];
  #cardVocabHadError = false;
  #cardVocabHintsUsed = 0;
  #queuedBatch = null;
  #prefetchPromise = null;
  #flushTimer = null;
  #activeFlushPromise = null;
  #savingDelayTimer = null;
  #savingVisible = false;
  #wasOffline = false;
  #syncedSrActive = false;
  #onDocumentKeydown = (event) => this.#handleDocumentKeydown(event);
  #onWindowResize = () => this.#hideTip();
  #onBeforeUnload = (event) => {
    if (this.#outboxCtrl?.shouldBlockUnload()) {
      event.preventDefault();
      event.returnValue = '';
    }
  };

  static get observedAttributes() {
    return ['echo', 'session-id'];
  }

  constructor() {
    super();
    this.#sessionId = newUuid();
    this.#outboxCtrl = new BatchOutboxController(this.#sessionId);
    this.#root = this.attachShadow({ mode: 'open' });
    this.#root.adoptedStyleSheets = [getSharedSheet()];
    this.#build();
    this.#render();
  }

  get wasmBridge() {
    return this.#wasmBridge;
  }

  set wasmBridge(bridge) {
    this.#wasmBridge = isPlainObject(bridge) && bridge.abi === 'v1' ? bridge : null;
  }

  get outboxStore() {
    return this.#outboxStore;
  }

  set outboxStore(store) {
    this.#outboxStore = isPlainObject(store) ? store : null;
    if (this.#outboxStore == null) {
      this.#outboxMemoryOnly = true;
    }
  }

  get gradingMode() {
    return this.#outboxCtrl.mode;
  }

  get transport() {
    return this.#transport;
  }

  set transport(fn) {
    this.#connectionGen += 1;
    const gen = this.#connectionGen;
    this.#cancelAdvance();
    this.#clearFlushTimers();
    this.#queuedBatch = null;
    this.#prefetchPromise = null;
    this.#inFlight = false;
    this.#retryState = null;
    this.#openPanel = null;
    this.#readyEmitted = false;

    if (typeof fn !== 'function') {
      this.#transport = null;
      this.#resetDisconnected();
      return;
    }

    this.#transport = fn;
    if (this.isConnected) {
      void this.#bootstrap(gen);
    }
  }

  get sessionId() {
    return this.#sessionId;
  }

  /** Explains the check and offers to start it. Does nothing unless `data-can-check` is set. */
  openCheck() {
    if (this.#canOpenCheck() && !this.#hasPendingFinalize()) this.#openCheckPanel();
  }

  attributeChangedCallback(name, _oldValue, newValue) {
    if (name === 'echo') {
      this.#renderTyped();
      this.#renderDraft();
    } else if (name === 'session-id') {
      const trimmed = typeof newValue === 'string' ? newValue.trim() : '';
      if (trimmed && trimmed !== this.#sessionId) {
        this.#sessionId = trimmed;
        this.#sessionRev = 0;
        this.#retryState = null;
        this.#cancelAdvance();
        if (this.#transport && this.isConnected) {
          this.#connectionGen += 1;
          this.#queuedBatch = null;
          this.#prefetchPromise = null;
          this.#inFlight = false;
          void this.#bootstrap(this.#connectionGen);
        }
      }
    }
  }

  connectedCallback() {
    const attrSession = (this.getAttribute('session-id') || '').trim();
    if (attrSession) {
      this.#sessionId = attrSession;
    }
    this.syncTheme();
    this.#mo = new MutationObserver(() => this.syncTheme());
    this.#mo.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['style', 'class', 'data-theme'],
    });
    this.#mo.observe(this, {
      attributes: true,
      attributeFilter: ['style', 'class'],
    });
    document.addEventListener('keydown', this.#onDocumentKeydown);
    window.addEventListener('resize', this.#onWindowResize);
    window.addEventListener('beforeunload', this.#onBeforeUnload);
    if (this.#transport && this.#phase === 'disconnected') {
      this.#connectionGen += 1;
      void this.#bootstrap(this.#connectionGen);
    }
  }

  disconnectedCallback() {
    document.removeEventListener('keydown', this.#onDocumentKeydown);
    window.removeEventListener('resize', this.#onWindowResize);
    window.removeEventListener('beforeunload', this.#onBeforeUnload);
    this.#mo?.disconnect();
    this.#mo = null;
    this.#connectionGen += 1;
    this.#cancelAdvance();
    this.#clearMotion();
    this.#clearFlushTimers();
    this.#clearLevelUp();
    // The reply to a request sent before this point is ignored, so nothing else clears busy.
    this.#setBusy(false);
    this.#render();
  }

  /** Synchronizes host tokens with paired fallback and >= 4.5:1 text/surface/action contrast. */
  syncTheme() {
    if (!this.isConnected) return;
    const cs = getComputedStyle(this);
    const bgRaw = cs.getPropertyValue('--background').trim();
    const fgRaw = cs.getPropertyValue('--foreground').trim();

    if (!bgRaw || !fgRaw) {
      this.#applyOwnTheme();
      return;
    }

    this.dataset.theme = 'host';
    delete this.dataset.scheme;
    delete this.dataset.surface;
    delete this.dataset.actionFg;

    // Probe inner shadow elements via non-inherited background-color so outer `*`
    // cannot poison readings and invalid custom properties become IACVT transparent.
    const bgRgba = parseColorRgba(getComputedStyle(this.#n.bgProbe).backgroundColor);
    const fgRgba = parseColorRgba(getComputedStyle(this.#n.fgProbe).backgroundColor);
    if (!bgRgba || !fgRgba || bgRgba[3] === 0 || fgRgba[3] === 0) {
      this.#applyOwnTheme();
      return;
    }

    const effFg = fgRgba[3] < 1 ? compositeRgba(fgRgba, bgRgba) : fgRgba;
    const bgLum = rgbaLuminance(bgRgba);
    const fgLum = rgbaLuminance(effFg);
    if (contrastRatio(bgLum, fgLum) < 4.5) {
      this.#applyOwnTheme();
      return;
    }

    this.dataset.scheme = bgLum > 0.18 ? 'light' : 'dark';

    const surfaceRgba = parseColorRgba(getComputedStyle(this.#n.surfaceProbe).backgroundColor);
    if (!surfaceRgba || surfaceRgba[3] === 0) {
      this.dataset.surface = 'bg';
    } else {
      const effSurface = surfaceRgba[3] < 1 ? compositeRgba(surfaceRgba, bgRgba) : surfaceRgba;
      const effFgOnSurface = fgRgba[3] < 1 ? compositeRgba(fgRgba, effSurface) : fgRgba;
      if (contrastRatio(rgbaLuminance(effSurface), rgbaLuminance(effFgOnSurface)) < 4.5) {
        this.dataset.surface = 'bg';
      }
    }

    const actionBgRgba = parseColorRgba(getComputedStyle(this.#n.actionProbe).backgroundColor);
    const actionFgRgba = parseColorRgba(getComputedStyle(this.#n.actionFgProbe).backgroundColor);
    if (actionBgRgba && actionBgRgba[3] > 0) {
      const effActionBg =
        actionBgRgba[3] < 1 ? compositeRgba(actionBgRgba, bgRgba) : actionBgRgba;
      const actionBgLum = rgbaLuminance(effActionBg);
      const actionFgLum =
        actionFgRgba && actionFgRgba[3] > 0
          ? rgbaLuminance(
              actionFgRgba[3] < 1 ? compositeRgba(actionFgRgba, effActionBg) : actionFgRgba
            )
          : null;
      if (actionFgLum === null || contrastRatio(actionBgLum, actionFgLum) < 4.5) {
        const fgContrast = contrastRatio(actionBgLum, fgLum);
        const bgContrast = contrastRatio(actionBgLum, bgLum);
        this.dataset.actionFg = fgContrast >= bgContrast ? 'fg' : 'bg';
      }
    }
    this.#mo?.takeRecords();
  }

  #applyOwnTheme() {
    this.dataset.theme = 'own';
    delete this.dataset.scheme;
    delete this.dataset.surface;
    delete this.dataset.actionFg;
    this.#mo?.takeRecords();
  }

  #el(tag, props = {}, ...kids) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (key in node) {
        node[key] = value;
      } else {
        node.setAttribute(key, value);
      }
    }
    node.append(...kids);
    return node;
  }

  #build() {
    const n = this.#n;
    const el = this.#el.bind(this);

    n.bgProbe = el('span', { className: 'theme-probe bg-probe', 'aria-hidden': 'true' });
    n.fgProbe = el('span', { className: 'theme-probe fg-probe', 'aria-hidden': 'true' });
    n.surfaceProbe = el('span', { className: 'theme-probe surface-probe', 'aria-hidden': 'true' });
    n.actionProbe = el('span', { className: 'theme-probe action-probe', 'aria-hidden': 'true' });
    n.actionFgProbe = el('span', {
      className: 'theme-probe action-fg-probe',
      'aria-hidden': 'true',
    });
    n.kind = el('span');
    n.channel = el('span', { className: 'channel' });
    n.count = el('span');
    n.meta = el('div', { className: 'meta' }, n.kind, n.channel, n.count);
    const svgNs = 'http://www.w3.org/2000/svg';
    const svgEl = (tag, attrs) => {
      const node =
        typeof document.createElementNS === 'function'
          ? document.createElementNS(svgNs, tag)
          : document.createElement(tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      return node;
    };
    const speakerIcon = svgEl('svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true' });
    speakerIcon.append(
      svgEl('path', { class: 'cone', d: 'M4 9.5v5h3.5L12 18.5v-13L7.5 9.5z' }),
      svgEl('path', { class: 'waves', d: 'M15.5 9a4.2 4.2 0 0 1 0 6M18.3 6.2a8.2 8.2 0 0 1 0 11.6' }),
      svgEl('path', { class: 'cross', d: 'M16 9.5l5 5M21 9.5l-5 5' })
    );
    n.soundState = el('span', { 'aria-hidden': 'true', textContent: 'Off' });
    n.sound = el(
      'button',
      { type: 'button', className: 'sound-btn', part: 'sound', 'aria-pressed': 'false' },
      speakerIcon,
      el('span', { textContent: 'Sound' }),
      n.soundState
    );
    n.delta = el('span', { className: 'delta' });
    n.levelText = el('span');
    n.levelBar = el('progress', { className: 'level-bar', max: 10000, value: 0, 'aria-hidden': 'true' });
    n.burst = el('span', { className: 'burst', 'aria-hidden': 'true', hidden: true });
    n.level = el(
      'span',
      { className: 'level', role: 'progressbar', tabIndex: -1, 'aria-label': 'Level' },
      n.levelText,
      n.levelBar,
      n.burst
    );
    n.xp = el('span', { className: 'xp', hidden: true });
    n.score = el('span', { className: 'score' });
    n.levelUp = el('span', { className: 'level-up', 'aria-live': 'polite' });
    n.syncVis = el('span', { className: 'sync-text', 'aria-hidden': 'true' });
    n.syncSr = el('span', { className: 'sr' });
    n.sync = el(
      'span',
      { className: 'sync-status', part: 'sync', 'aria-live': 'polite', hidden: true },
      n.syncVis,
      n.syncSr
    );
    n.tally = el('div', { className: 'tally', part: 'score' }, n.sync, n.delta, n.level, n.xp, n.score, n.levelUp);
    n.tip = el('div', { id: 'tip', className: 'tip', role: 'tooltip', hidden: true });
    n.head = el('div', { className: 'head' }, n.meta, n.tally);
    n.foot = el('div', { className: 'foot' }, n.sound);
    n.notice = el('p', { className: 'notice', part: 'notice', 'aria-live': 'polite' });
    // Focus stays in the input between items, so new prompts are announced from these nodes.
    n.prompt = el('h2', { id: 'prompt', part: 'prompt', 'aria-live': 'polite' });
    n.ask = el('div', { className: 'ask', part: 'ask', 'aria-live': 'polite' });
    n.scene = el('p', { className: 'scene' });
    n.register = el('p', { className: 'register', part: 'register' });
    n.teachExp = el('p', { className: 'teach-exp' });
    n.teachEx = el('div', { className: 'teach-ex' });
    n.teach = el('div', { className: 'teach', part: 'teach' }, n.teachExp, n.teachEx);
    n.cue = el('p', {
      id: 'cue',
      className: 'cue',
      textContent: "Read the note, then press Practice or Enter. You'll type your answer in romaji.",
    });
    n.support = el('ul', { className: 'support', part: 'support' });
    n.sofar = el('div', {
      className: 'sofar',
      part: 'sofar',
      role: 'group',
      'aria-label': 'Your sentence so far',
    });
    n.hints = el('ul', { className: 'hints', 'aria-label': 'Hint' });
    n.hintLive = el('div', { className: 'hint-live', 'aria-live': 'polite' }, n.hints);
    n.alsoList = el('ul', { 'aria-labelledby': 'also-label' });
    n.also = el(
      'div',
      { className: 'also', part: 'also', hidden: true },
      el('p', { id: 'also-label', className: 'also-label', textContent: 'Also works' }),
      n.alsoList
    );
    // Persistent live region node: never replaced so screen readers observe updates.
    n.fb = el('p', {
      id: 'fb',
      className: 'fb',
      part: 'feedback',
      role: 'status',
      'aria-live': 'polite',
    });
    n.input = el('input', {
      id: 'in',
      part: 'input',
      type: 'text',
      autocomplete: 'off',
      spellcheck: false,
      lang: 'ja',
      autocapitalize: 'none',
      enterkeyhint: 'send',
      autocorrect: 'off',
      'aria-describedby': 'typed',
    });
    n.typed = el('p', { id: 'typed', className: 'typed' });
    n.chips = el('ul', { className: 'chips', part: 'chips', 'aria-label': 'What changed', hidden: true });
    n.credit = el('span', { className: 'credit', part: 'credit', 'aria-hidden': 'true', hidden: true });
    n.under = el('div', { className: 'under' }, n.typed, n.chips, n.credit);
    // Stays rendered when empty: it is a live region.
    n.creditSr = el('span', { className: 'sr credit-sr', 'aria-live': 'polite' });
    n.echoNote = el('p', { className: 'fb echo-note', 'aria-live': 'polite', hidden: true });
    n.label = el('label', { htmlFor: 'in', textContent: ANSWER_LABEL });
    n.entry = el(
      'div',
      { className: 'entry' },
      n.label,
      n.input,
      n.under,
      n.echoNote,
      n.creditSr
    );
    n.draft = el('div', { className: 'draft', hidden: true });
    n.results = el('dl', { className: 'results' });
    n.next = el('button', { type: 'button', className: 'main', textContent: 'Next' });
    n.resume = el('button', { type: 'button', className: 'main', textContent: 'Keep going' });
    n.hint = el('button', { type: 'button', textContent: 'Hint' });
    n.show = el('button', { type: 'button', textContent: 'Show answer' });
    n.moveOn = el('button', { type: 'button', textContent: 'Move on', hidden: true });
    n.challenge = el('button', { type: 'button', textContent: 'My answer is valid' });
    n.actions = el(
      'div',
      { className: 'actions', part: 'actions' },
      n.next,
      n.resume,
      n.hint,
      n.show,
      n.moveOn,
      n.challenge
    );
    n.panel = el('div', { className: 'panel', role: 'region', 'aria-label': 'Options' });
    n.pacingNote = el('p', { id: 'pacing-note' });
    n.boost = el('button', {
      type: 'button',
      textContent: `Learn ${BOOST_DELTA} more new items`,
      'aria-describedby': 'pacing-note',
    });
    n.pacing = el('div', { className: 'pacing', part: 'pacing' }, n.pacingNote, n.boost);
    n.checkExit = el('button', {
      type: 'button',
      textContent: 'End check',
      'aria-describedby': 'check-note',
    });
    n.check = el(
      'div',
      { className: 'check', part: 'check' },
      el('p', {
        id: 'check-note',
        textContent: 'No hints in a check. If you end it early, what you have shown so far still counts.',
      }),
      n.checkExit
    );
    n.offerNote = el('p', { id: 'offer-note', 'aria-live': 'polite' });
    n.offerStart = el('button', {
      type: 'button',
      textContent: 'Start check',
      'aria-describedby': 'offer-note',
    });
    n.offerDismiss = el('button', { type: 'button', textContent: 'Not now' });
    n.offer = el(
      'div',
      { className: 'offer', part: 'offer' },
      n.offerNote,
      el('div', { className: 'panel-actions' }, n.offerStart, n.offerDismiss)
    );
    n.fx = el('div', { className: 'fx', 'aria-hidden': 'true' });
    n.section = el(
      'section',
      { className: 'root', 'aria-labelledby': 'prompt' },
      n.bgProbe,
      n.fgProbe,
      n.surfaceProbe,
      n.actionProbe,
      n.actionFgProbe,
      n.head,
      n.notice,
      n.prompt,
      n.teach,
      n.ask,
      n.scene,
      n.register,
      n.support,
      n.cue,
      n.sofar,
      n.also,
      n.hintLive,
      n.fb,
      n.draft,
      n.results,
      n.entry,
      n.actions,
      n.panel,
      n.check,
      n.offer,
      n.pacing,
      n.foot,
      n.tip,
      n.fx
    );
    this.#root.append(n.section);

    n.sound.addEventListener('click', () => this.#toggleSound());
    for (const type of ['click', 'keydown']) {
      n.section.addEventListener(type, () => this.#wakeAudio(), true);
    }

    // `pointermove`, unlike `pointerover`, does not fire when a word appears under a resting pointer.
    n.section.addEventListener('pointermove', (event) => {
      if (!n.tip.contains(event.target)) this.#updateTip(event.target);
    });
    n.section.addEventListener('pointerleave', () => this.#updateTip(null));
    n.section.addEventListener('focusin', (event) => this.#updateTip(event.target));
    n.section.addEventListener('focusout', () => this.#hideTip());
    n.section.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && this.#tipAnchor) {
        this.#hideTip();
      } else if (event.key === 'Enter' && !event.repeat && event.target.closest('.gloss, .level')) {
        this.#clearMotion();
        this.#advanceNow();
      }
    });

    n.next.addEventListener('click', () => {
      this.#clearMotion();
      void this.#handleNext(true);
    });
    n.resume.addEventListener('click', () => void this.#handleResumeClick());
    n.hint.addEventListener('click', () => void this.#handleHintRequest());
    n.show.addEventListener('click', () => void this.#handleGiveUp());
    n.moveOn.addEventListener('click', () => void this.#handleMoveOn());
    n.challenge.addEventListener('click', () => this.#openChallengePanel());
    n.boost.addEventListener('click', () => void this.#handleBoost());
    n.checkExit.addEventListener('click', () => void this.#handleExitCheck());
    n.offerStart.addEventListener('click', () => {
      if (this.#isPartway()) this.#openCheckPanel();
      else void this.#handleStartCheck();
    });
    n.offerDismiss.addEventListener('click', () => void this.#handleDismissOffer());
    // A held Enter must not click through a card the learner has not seen yet.
    n.actions.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && event.repeat) event.preventDefault();
    });

    n.input.addEventListener('compositionstart', () => {
      this.#composing = true;
      this.#clearMotion();
      this.#advanceNow();
    });
    n.input.addEventListener('compositionend', () => {
      this.#composing = false;
      this.#syncEngineVerbatim(n.input.value);
      this.#typed = '';
      this.#renderTyped();
    });
    n.input.addEventListener('paste', (event) => {
      this.#clearMotion();
      this.#setEchoNote('');
      this.#handlePasteEvent(event);
      this.#advanceNow();
    });
    n.input.addEventListener('input', (event) => {
      this.#clearMotion();
      if (this.#openPanel === 'menu') {
        this.#openPanel = null;
        this.#renderPanel();
      }
      this.#setEchoNote('');
      this.#handleInputEvent(event);
      this.#advanceNow();
    });
    n.input.addEventListener('keydown', (event) => {
      if (['Shift', 'Control', 'Alt', 'Meta', 'Tab'].includes(event.key)) return;
      if (event.key === 'Enter' && event.repeat) return;
      if (this.#advancing || event.key !== 'Enter') this.#clearMotion();
      if (event.key !== 'Enter') return;
      if (this.#composing || event.isComposing || event.keyCode === 229 || event.repeat) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      event.preventDefault();
      if (this.#advancing) {
        this.#clearMotion();
        this.#advanceNow();
        return;
      }
      if (this.#echoTargets) {
        this.#checkEcho();
        return;
      }
      if (!this.#canAnswer()) return;
      if (!n.input.value.trim()) {
        if (this.#inFlight) return;
        if (this.#hasPendingFinalize()) {
          void this.#submitAnswer();
          return;
        }
        if (this.#openPanel === 'menu') {
          this.#closePanel(true);
        } else {
          this.#openPanel = 'menu';
          this.#renderPanel(true);
        }
        return;
      }
      void this.#submitAnswer();
    });

    n.panel.addEventListener('keydown', (event) => {
      if (event.ctrlKey || event.metaKey || event.altKey || event.isComposing || event.keyCode === 229) {
        return;
      }
      if (event.key === 'Escape') {
        event.preventDefault();
        this.#closePanel(true);
        return;
      }
      const digit = menuDigitFromKey(event.key);
      if (digit === null) return;
      const buttons = n.panel.querySelectorAll('button');
      const target = buttons[digit - 1];
      if (target && !target.disabled) {
        event.preventDefault();
        target.click();
      }
    });
  }

  #resetInputEngine() {
    this.#inputEngine.clear();
    this.#engineActive = false;
    this.#committedRaw = [];
  }

  #syncEngineVerbatim(value) {
    this.#inputEngine.seed(value || '', '');
    this.#engineActive = Boolean(value);
    this.#committedRaw = [];
  }

  #currentRawRomaji() {
    const raw =
      this.#committedRaw.map((unit) => unit.raw).join('') + this.#inputEngine.pendingRomaji;
    return /[A-Za-z]/.test(raw) ? raw : '';
  }

  #syncTypedFromEngine() {
    const raw = this.#currentRawRomaji();
    this.#typed = raw;
    this.#renderTyped();
  }

  #pushKeyIntoEngine(ch) {
    const prevCommitted = this.#inputEngine.committed;
    const prevG = countGraphemes(prevCommitted);
    const prevPending = this.#inputEngine.pendingRomaji;
    this.#inputEngine.pushKey(ch);
    const newCommitted = this.#inputEngine.committed;
    const newPending = this.#inputEngine.pendingRomaji;
    if (newCommitted !== prevCommitted) {
      const stream = prevPending + ch;
      const consumedLen = Math.max(0, stream.length - newPending.length);
      const consumed = stream.slice(0, consumedLen);
      const deltaG = countGraphemes(newCommitted) - prevG;
      if (deltaG > 0) {
        this.#committedRaw.push({ raw: consumed, graphemes: deltaG });
      } else if (this.#committedRaw.length > 0) {
        this.#committedRaw[this.#committedRaw.length - 1].raw += consumed;
      } else {
        this.#committedRaw.push({ raw: consumed, graphemes: Math.max(1, countGraphemes(newCommitted)) });
      }
    }
  }

  #backspaceEngine() {
    const hadPending = this.#inputEngine.pendingRomaji.length > 0;
    this.#inputEngine.backspace();
    if (!hadPending && this.#committedRaw.length > 0) {
      const top = this.#committedRaw[this.#committedRaw.length - 1];
      top.graphemes -= 1;
      if (top.graphemes <= 0) {
        this.#committedRaw.pop();
      }
    }
    if (!this.#inputEngine.displayText()) {
      this.#committedRaw = [];
    }
  }

  #flushTrailingNInEngine() {
    if (this.#inputEngine.pendingRomaji.toLowerCase() !== 'n') return;
    const pending = this.#inputEngine.pendingRomaji;
    this.#inputEngine.flushPendingAll();
    this.#committedRaw.push({ raw: pending, graphemes: 1 });
  }

  #handleInputEvent(event) {
    if (
      this.#composing ||
      event.isComposing ||
      event.inputType === 'insertCompositionText' ||
      event.inputType === 'insertFromComposition' ||
      event.inputType === 'deleteCompositionText'
    ) {
      return;
    }

    const inp = this.#n.input;
    const val = inp.value;
    if (!val) {
      this.#resetInputEngine();
      this.#typed = '';
      this.#renderTyped();
      return;
    }

    const start = inp.selectionStart ?? val.length;
    const end = inp.selectionEnd ?? val.length;
    const prevDisplay = this.#inputEngine.displayText();

    if (
      (event.inputType === 'insertText' || event.inputType === 'insertReplacementText') &&
      typeof event.data === 'string' &&
      event.data.length > 0
    ) {
      if (start === val.length && end === val.length) {
        const prefix = val.slice(0, val.length - event.data.length);
        if (prefix === prevDisplay && (this.#engineActive || prefix.length === 0)) {
          this.#engineActive = true;
          for (const ch of event.data) {
            this.#pushKeyIntoEngine(ch);
          }
          const nextVal = this.#inputEngine.displayText();
          if (inp.value !== nextVal) {
            inp.value = nextVal;
            inp.setSelectionRange(nextVal.length, nextVal.length);
          }
          this.#syncTypedFromEngine();
          return;
        }
      }

      const beforeStart = Math.max(0, start - event.data.length);
      const before = val.slice(0, beforeStart);
      const after = val.slice(end);
      const { prefix, pending } = splitTrailingAscii(before);
      const eng = new KgInputEngine({ initialMode: this.#inputEngine.mode });
      eng.seed(prefix, pending);
      for (const ch of event.data) {
        eng.pushKey(ch);
      }
      const left = eng.displayText();
      const nextVal = left + after;
      if (inp.value !== nextVal) {
        inp.value = nextVal;
        inp.setSelectionRange(left.length, left.length);
      }
      if (after.length === 0) {
        this.#inputEngine = eng;
        this.#engineActive = true;
        this.#committedRaw = [];
        if (!prefix && /[A-Za-z]/.test(pending + event.data)) {
          const gCount = countGraphemes(eng.committed);
          if (gCount > 0) {
            const consumed = (pending + event.data).slice(
              0,
              Math.max(0, pending.length + event.data.length - eng.pendingRomaji.length)
            );
            this.#committedRaw.push({ raw: consumed, graphemes: gCount });
          }
        }
      } else {
        this.#syncEngineVerbatim(nextVal);
      }
      this.#syncTypedFromEngine();
      return;
    }

    if (
      event.inputType === 'deleteContentBackward' &&
      start === val.length &&
      end === val.length &&
      this.#engineActive &&
      val.length < prevDisplay.length &&
      prevDisplay.startsWith(val)
    ) {
      this.#backspaceEngine();
      const nextVal = this.#inputEngine.displayText();
      if (inp.value !== nextVal) {
        inp.value = nextVal;
        inp.setSelectionRange(nextVal.length, nextVal.length);
      }
      this.#syncTypedFromEngine();
      return;
    }

    this.#syncEngineVerbatim(val);
    this.#typed = '';
    this.#renderTyped();
  }

  #handlePasteEvent(event) {
    if (this.#composing) return;
    const text = event.clipboardData?.getData('text/plain');
    if (typeof text !== 'string') return;
    event.preventDefault();
    if (this.#openPanel === 'menu') {
      this.#openPanel = null;
      this.#renderPanel();
    }
    if (!text) return;

    const inp = this.#n.input;
    const val = inp.value;
    const start = inp.selectionStart ?? val.length;
    const end = inp.selectionEnd ?? val.length;
    if (
      start === val.length &&
      end === val.length &&
      (this.#engineActive || val.length === 0) &&
      val === this.#inputEngine.displayText()
    ) {
      this.#engineActive = true;
      const prevG = countGraphemes(this.#inputEngine.committed);
      const prevPending = this.#inputEngine.pendingRomaji;
      this.#inputEngine.paste(text);
      const nextVal = this.#inputEngine.displayText();
      inp.value = nextVal;
      inp.setSelectionRange(nextVal.length, nextVal.length);
      const deltaG = countGraphemes(this.#inputEngine.committed) - prevG;
      const stream = prevPending + text;
      const consumed = stream.slice(0, Math.max(0, stream.length - this.#inputEngine.pendingRomaji.length));
      if (deltaG > 0) {
        this.#committedRaw.push({ raw: consumed, graphemes: deltaG });
      } else if (this.#committedRaw.length > 0 && consumed) {
        this.#committedRaw[this.#committedRaw.length - 1].raw += consumed;
      }
      this.#syncTypedFromEngine();
      return;
    }

    const before = val.slice(0, start);
    const after = val.slice(end);
    const { prefix, pending } = splitTrailingAscii(before);
    const eng = new KgInputEngine({ initialMode: this.#inputEngine.mode });
    eng.seed(prefix, pending);
    eng.paste(text);
    const left = eng.displayText();
    const nextVal = left + after;
    inp.value = nextVal;
    inp.setSelectionRange(left.length, left.length);
    if (after.length === 0) {
      this.#inputEngine = eng;
      this.#engineActive = true;
      this.#committedRaw = [];
      if (!before && /[A-Za-z]/.test(text) && countGraphemes(eng.committed) > 0) {
        const consumed = text.slice(0, Math.max(0, text.length - eng.pendingRomaji.length));
        this.#committedRaw.push({ raw: consumed, graphemes: countGraphemes(eng.committed) });
      }
    } else {
      this.#syncEngineVerbatim(nextVal);
    }
    this.#syncTypedFromEngine();
  }

  #resetDisconnected() {
    this.#endEcho();
    this.#cancelAdvance();
    this.#clearMotion();
    this.#turnReward = null;
    this.#turnRewardRendered = false;
    this.#pendingRewardTarget = null;
    this.#closedAltNotes = null;
    this.#clearFlushTimers();
    this.#outboxCtrl = new BatchOutboxController(this.#sessionId);
    this.#activeBatchCard = null;
    this.#cardBatchMeta = null;
    this.#cardHistory = [];
    this.#cardPieces = [];
    this.#cardTriedAttempts = [];
    this.#cardVocabHadError = false;
    this.#cardVocabHintsUsed = 0;
    this.#queuedBatch = null;
    this.#prefetchPromise = null;
    this.#savingVisible = false;
    this.#wasOffline = false;
    this.#syncedSrActive = false;
    this.#phase = 'disconnected';
    this.#score = null;
    this.#scoreDelta = 0;
    this.#pacing = null;
    this.#level = null;
    this.#clearLevelUp();
    this.#checkActive = false;
    this.#checkTurn = false;
    this.#notice = '';
    this.#activityChannel = 'sentence_production';
    this.#vocabQuizKind = '';
    this.#promptText = '';
    this.#sceneText = '';
    this.#registerText = '';
    this.#requiredRegister = '';
    this.#askText = '';
    this.#teaching = null;
    this.#support = [];
    this.#promptRef = null;
    this.#placed = [];
    this.#placedRuby = [];
    this.#collapsedPartial = '';
    this.#newlyPlacedIndex = -1;
    this.#newlyPlacedText = '';
    this.#hints = [];
    this.#hintRubies = [];
    this.#hintNext = '';
    this.#shownCues.clear();
    this.#results = [];
    this.#sofarWords = null;
    this.#setFeedback('disconnected');
    this.#typed = '';
    this.#preservedDraft = '';
    this.#preservedDraftTyped = '';
    this.#missCount = 0;
    this.#creditBps = null;
    this.#hintsExhausted = false;
    this.#lastRejectedInput = '';
    this.#canChallenge = false;
    this.#openPanel = null;
    this.#n.input.value = '';
    this.#resetInputEngine();
    this.#render();
  }

  /** True while the learner can type an answer, including straight from a Teach card. */
  #canAnswer() {
    return this.#phase === 'working' || (this.#phase === 'teaching' && this.#askText !== '');
  }

  /** True when leaving the current item would lose something the learner has entered. */
  #isPartway() {
    return (
      this.#canAnswer() &&
      (this.#placed.length > 0 ||
        this.#collapsedPartial.replaceAll('___', '').trim() !== '' ||
        this.#composing ||
        this.#n.input.value !== '')
    );
  }

  /** Puts focus on the main control after a pressed button was disabled or removed. */
  #focusCurrent() {
    if (this.#root.activeElement !== null || this.#phase === 'disconnected') return;
    if (this.#canAnswer() || this.#echoTargets) {
      this.#n.input.focus();
    } else if (this.#phase === 'complete') {
      this.#n.next.focus();
    } else {
      this.#n.resume.focus();
    }
  }

  #clearFeedbackOverride() {
    this.#feedbackTextOverride = '';
    this.#feedbackRubyOverride = null;
  }

  #setFeedback(code, text = '', ruby = null) {
    this.#feedbackCode = code;
    this.#feedbackTextOverride = text;
    this.#feedbackRubyOverride = ruby;
  }

  #hasPendingFinalize() {
    return this.#retryState?.method === 'attempt.submit' && this.#retryState.key === 'finalize';
  }

  #startAdvance(compare = false, rewardPause = COMPLETE_BEAT_MS) {
    this.#cancelAdvance();
    this.#advancing = true;
    const ms = Math.max(
      this.#levelUpText || compare ? LEVEL_UP_BEAT_MS : COMPLETE_BEAT_MS,
      rewardPause
    );
    this.#scheduleAdvance(ms);
  }

  #scheduleAdvance(delay) {
    clearTimeout(this.#advanceTimer);
    this.#advanceTimer = setTimeout(() => {
      // Leave focus alone if the learner moved elsewhere on the page during the pause.
      this.#advanceNow(this.#root.activeElement !== null);
    }, delay);
  }

  /** Shows the tooltip for `target`, or else for the focused word, or else hides it. */
  #updateTip(target) {
    const anchor = [target, this.#root.activeElement]
      .map((node) => node?.closest?.('.gloss, .level'))
      .find((node) => node && this.#tipNotes.has(node));
    if (!anchor) {
      this.#hideTip();
    } else if (anchor !== this.#tipAnchor) {
      this.#hideTip();
      this.#tipAnchor = anchor;
      // Reading a word or Lv holds the finished sentence; Enter and typing still move on.
      if (this.#advancing && anchor.matches('.gloss, .level')) clearTimeout(this.#advanceTimer);
      this.#placeTip();
    }
  }

  #hideTip() {
    const anchor = this.#tipAnchor;
    if (!anchor) return;
    anchor.removeAttribute('data-tip-anchor');
    this.#tipAnchor = null;
    this.#n.tip.hidden = true;
    this.#n.tip.removeAttribute('data-align');
    this.#n.tip.removeAttribute('data-flip');
    if (this.#advancing && anchor.isConnected && anchor.matches('.gloss, .level')) {
      this.#scheduleAdvance(COMPLETE_BEAT_MS);
    }
  }

  /** Puts the tooltip under its word, or above when there is no room, and inside the player. */
  #placeTip() {
    const { tip, section } = this.#n;
    const notes = this.#tipNotes.get(this.#tipAnchor);
    this.#tipAnchor.setAttribute('data-tip-anchor', '');
    tip.replaceChildren(...notes.map((note) => this.#el('p', { textContent: note })));
    tip.dataset.align = 'measure';
    tip.removeAttribute('data-flip');
    tip.hidden = false;
    const box = section.getBoundingClientRect();
    const word = this.#tipAnchor.getClientRects()[0];
    if (!word) {
      tip.removeAttribute('data-align');
      return;
    }
    const furigana = Math.max(
      0,
      ...[...this.#tipAnchor.querySelectorAll('rt')].map((rt) => word.top - rt.getBoundingClientRect().top)
    );
    const { width, height } = tip.getBoundingClientRect();
    const margin = 8;
    if (word.left - box.left + width + margin <= box.width) {
      tip.removeAttribute('data-align');
    } else if (word.right - box.left - width >= margin) {
      tip.dataset.align = 'anchor-end';
    } else {
      tip.dataset.align = 'box-end';
    }
    if (word.bottom + height > window.innerHeight && word.top - furigana - height >= 0) {
      tip.dataset.flip = 'above';
    }
  }

  /** Marks a level-up without blocking: the note and sparks take no input and clear themselves. */
  #celebrateLevel(from, to) {
    this.#clearLevelUp();
    this.#levelUpText = to - from > 1 ? `Level ${to}, up from ${from}` : `Level ${to}`;
    this.#levelUpTimer = setTimeout(() => {
      this.#clearLevelUp();
      this.#renderLevel();
    }, LEVEL_UP_NOTE_MS);
  }

  #clearLevelUp() {
    clearTimeout(this.#levelUpTimer);
    this.#levelUpText = '';
    this.#n.burst.hidden = true;
    this.#n.burst.replaceChildren();
  }

  /** Throws sparks out of the level badge. Style rules hide them under reduced motion. */
  #launchSparks() {
    const { burst, level } = this.#n;
    if (level.getClientRects().length === 0) return;
    burst.replaceChildren(...Array.from({ length: SPARK_COUNT }, () => this.#el('i')));
    burst.hidden = false;
  }

  #renderLevel() {
    const n = this.#n;
    const level = this.#level;
    const hasXp = level !== null && Number.isFinite(level.xp);
    n.level.hidden = level === null;
    n.xp.hidden = !hasXp;
    n.xp.textContent = hasXp ? `${Number(level.xp).toLocaleString('en-US')} Xp` : '';
    // A tab stop only on a finished item, so Tab still goes straight to the input on an open one.
    n.level.tabIndex = this.#phase === 'complete' ? 0 : -1;
    if (level) {
      const bps = level.level >= MAX_LEVEL ? 10000 : Math.max(0, Math.min(10000, Number(level.level_progress_bps) || 0));
      const percent = bps / 100;
      const notes = levelNotes(level);
      if (this.#phase === 'complete' && this.#turnReward?.detail) {
        notes.push(this.#turnReward.detail);
      }
      n.levelText.textContent = `Lv ${level.level}`;
      n.levelBar.value = bps;
      n.level.setAttribute('aria-valuenow', String(Math.floor(percent)));
      n.level.setAttribute('aria-valuetext', [`Level ${level.level}`, ...notes].join('. '));
      this.#tipNotes.set(n.level, notes);
    }
    n.tally.toggleAttribute('data-level-up', this.#levelUpText !== '');
    this.#renderLive(n.levelUp, this.#levelUpText, () => (this.#levelUpText ? [this.#levelUpText] : []));
    if (this.#levelUpText && n.burst.hidden) this.#launchSparks();
  }

  #advanceNow(focusInput = true) {
    if (!this.#advancing || this.#inFlight) return;
    void this.#handleNext(focusInput);
  }

  #cancelAdvance() {
    clearTimeout(this.#advanceTimer);
    this.#advanceTimer = null;
    this.#advancing = false;
  }

  #emit(name) {
    this.dispatchEvent(new CustomEvent(name, { bubbles: true, composed: true, detail: {} }));
  }

  #setBusy(busy) {
    this.#inFlight = busy;
    this.#n.section.setAttribute('aria-busy', busy ? 'true' : 'false');
    this.#renderActionStates();
  }

  #requestIdFor(method, key) {
    if (
      this.#retryState &&
      this.#retryState.method === method &&
      this.#retryState.sessionRev === this.#sessionRev &&
      this.#retryState.key === key
    ) {
      return this.#retryState.requestId;
    }
    const requestId = newUuid();
    this.#retryState = { method, sessionRev: this.#sessionRev, key, requestId };
    return requestId;
  }

  async #rpc(method, params, gen) {
    const transport = this.#transport;
    if (typeof transport !== 'function') {
      throw new Error('Not connected.');
    }
    const request = {
      jsonrpc: '2.0',
      id: this.#rpcId++,
      method,
      params,
    };
    if (params.request_id) this.#lastSent = { method, params };
    const response = await transport(request);
    if (gen !== this.#connectionGen) {
      return { stale: true };
    }
    if (!isPlainObject(response)) {
      throw new Error('Invalid response');
    }
    return { stale: false, response };
  }

  #clearFlushTimers() {
    clearTimeout(this.#flushTimer);
    this.#flushTimer = null;
    clearTimeout(this.#savingDelayTimer);
    this.#savingDelayTimer = null;
  }

  #hasValidWasmBridge() {
    return (
      this.#wasmBridge !== null &&
      this.#wasmBridge.abi === 'v1' &&
      typeof this.#wasmBridge.gradeCard === 'function' &&
      typeof this.#wasmBridge.gradeVocab === 'function' &&
      typeof this.#wasmBridge.diffAttempts === 'function'
    );
  }

  #outboxScopeKey() {
    return `kotogram:outbox:v1:${this.#sessionId}`;
  }

  async #persistOutbox() {
    if (!this.#outboxStore || typeof this.#outboxStore.save !== 'function') {
      this.#outboxMemoryOnly = true;
      return false;
    }
    try {
      const saved = await this.#outboxStore.save(
        this.#outboxScopeKey(),
        this.#outboxCtrl.exportPersistableState()
      );
      if (saved === null) {
        this.#outboxMemoryOnly = true;
        return false;
      }
      this.#outboxMemoryOnly = false;
      return true;
    } catch {
      this.#outboxMemoryOnly = true;
      return false;
    }
  }

  #renderSyncStatus() {
    const n = this.#n;
    const show = this.#phase !== 'disconnected' && this.#outboxCtrl.mode === 'wasm_batch';
    n.sync.hidden = !show;
    if (!show) {
      clearTimeout(this.#savingDelayTimer);
      this.#savingDelayTimer = null;
      this.#savingVisible = false;
      this.#syncedSrActive = false;
      delete n.sync.dataset.sync;
      n.syncVis.textContent = '';
      this.#renderLive(n.syncSr, 'hidden', () => []);
      return;
    }
    const rawState = this.#outboxCtrl.syncState;
    let displayState = 'synced';
    let visText = SYNC_COPY.synced.text;
    let srText = '';
    if (rawState === 'offline') {
      clearTimeout(this.#savingDelayTimer);
      this.#savingDelayTimer = null;
      this.#savingVisible = false;
      this.#wasOffline = true;
      this.#syncedSrActive = false;
      displayState = 'offline';
      visText = SYNC_COPY.offline.text;
      srText = this.#outboxMemoryOnly
        ? SYNC_COPY.offline.accessibleTextMemoryOnly
        : SYNC_COPY.offline.accessibleText;
    } else if (rawState === 'saving') {
      if (!this.#savingVisible && !this.#savingDelayTimer) {
        const gen = this.#connectionGen;
        this.#savingDelayTimer = setTimeout(() => {
          this.#savingDelayTimer = null;
          if (gen === this.#connectionGen && this.#outboxCtrl.syncState === 'saving') {
            this.#savingVisible = true;
            this.#renderSyncStatus();
          }
        }, SAVING_LABEL_DELAY_MS);
      }
      if (this.#savingVisible) {
        this.#syncedSrActive = false;
        displayState = 'saving';
        visText = SYNC_COPY.saving.text;
        srText = SYNC_COPY.saving.accessibleText;
      } else if (this.#syncedSrActive) {
        srText = SYNC_COPY.synced.accessibleText;
      }
    } else {
      clearTimeout(this.#savingDelayTimer);
      this.#savingDelayTimer = null;
      this.#savingVisible = false;
      if (this.#wasOffline) {
        this.#wasOffline = false;
        this.#syncedSrActive = true;
      }
      if (this.#syncedSrActive) {
        srText = SYNC_COPY.synced.accessibleText;
      }
    }
    n.sync.dataset.sync = displayState;
    n.syncVis.textContent = visText;
    this.#renderLive(n.syncSr, `${displayState}:${srText}`, () => (srText ? [srText] : []));
  }

  #renderServerProgressHead() {
    const n = this.#n;
    n.tally.hidden = this.#score === null;
    n.score.textContent = this.#score === null ? '' : `Score ${Number(this.#score).toLocaleString('en-US')}`;
    n.head.hidden =
      this.#phase === 'disconnected' ||
      this.#phase === 'paused' ||
      (n.meta.hidden && n.tally.hidden);
    this.#renderLevel();
    this.#renderSyncStatus();
  }

  #resumeParams() {
    return this.#hasValidWasmBridge()
      ? {
          session_id: this.#sessionId,
          client_capabilities: {
            client_grading: 'wasm_batch',
            wasm_abi: 'v1',
            max_batch_size: 5,
          },
        }
      : { session_id: this.#sessionId };
  }

  #scheduleFlush(delayMs = 0) {
    if (this.#outboxCtrl.outboxLength === 0 || !this.#transport) return;
    if (this.#activeFlushPromise) return;
    clearTimeout(this.#flushTimer);
    const gen = this.#connectionGen;
    this.#flushTimer = setTimeout(() => {
      this.#flushTimer = null;
      if (gen === this.#connectionGen) {
        void this.#runFlushLoop(gen);
      }
    }, Math.max(0, delayMs));
    this.#renderSyncStatus();
  }

  async #runFlushLoop(gen) {
    if (this.#activeFlushPromise) {
      return this.#activeFlushPromise;
    }
    let retryDelayMs = null;
    const task = (async () => {
      let conflictResyncs = 0;
      while (gen === this.#connectionGen && this.#transport && this.#outboxCtrl.outboxLength > 0) {
        const reqId = newUuid();
        const batch = this.#outboxCtrl.beginFlush(reqId, this.#sessionRev);
        if (!batch) break;
        this.#renderSyncStatus();
        try {
          const outcome = await this.#rpc('session.flush_batch', batch.params, gen);
          if (outcome.stale) return false;
          const { response } = outcome;
          if (response.error) {
            if (response.error.code === ERR_UNAUTHORIZED) {
              this.#resetDisconnected();
              return false;
            }
            const step = this.#outboxCtrl.handleFlushError(response.error.code);
            if (step.action === 'abort_terminal') {
              this.#queuedBatch = null;
              this.#activeBatchCard = null;
              this.#cardBatchMeta = null;
              await this.#persistOutbox();
              if (gen !== this.#connectionGen) return false;
              const resyncOk = await this.#resyncForFlush(gen);
              this.#renderSyncStatus();
              return resyncOk && this.#outboxCtrl.outboxLength === 0;
            }
            if (step.action === 'resync_resume' && conflictResyncs < 3) {
              conflictResyncs += 1;
              this.#queuedBatch = null;
              const resyncOk = await this.#resyncForFlush(gen);
              if (resyncOk) continue;
            }
            this.#renderSyncStatus();
            retryDelayMs = step.delayMs ?? 500;
            return false;
          }
          const result = isPlainObject(response.result) ? response.result : {};
          if (Number.isFinite(result.session_rev)) {
            this.#sessionRev = result.session_rev;
          }
          const ack = this.#outboxCtrl.commitFlushSuccess(result, batch.count);
          if (ack.diverged) {
            this.#queuedBatch = null;
          }
          await this.#persistOutbox();
          if (gen !== this.#connectionGen) return false;
          const hadLevelUp = Boolean(this.#levelUpText);
          this.#syncProgress(result);
          this.#applyFlushTurnReward(result, !hadLevelUp && Boolean(this.#levelUpText));
          this.#renderServerProgressHead();
        } catch {
          if (gen !== this.#connectionGen) return false;
          const step = this.#outboxCtrl.handleFlushError(ERR_BRIDGE_OR_STORE);
          this.#renderSyncStatus();
          retryDelayMs = step.delayMs ?? 500;
          return false;
        }
      }
      this.#renderSyncStatus();
      return this.#outboxCtrl.outboxLength === 0;
    })();
    this.#activeFlushPromise = task;
    try {
      return await task;
    } finally {
      if (this.#activeFlushPromise === task) {
        this.#activeFlushPromise = null;
      }
      if (retryDelayMs !== null && gen === this.#connectionGen) {
        this.#scheduleFlush(retryDelayMs);
      }
    }
  }

  async #resyncForFlush(gen) {
    try {
      const outcome = await this.#rpc('session.resume', this.#resumeParams(), gen);
      if (outcome.stale || outcome.response.error) return false;
      const result = isPlainObject(outcome.response.result) ? outcome.response.result : {};
      if (Number.isFinite(result.session_rev)) {
        this.#sessionRev = result.session_rev;
      }
      this.#outboxCtrl.applyResume(result, this.#hasValidWasmBridge());
      await this.#persistOutbox();
      this.#syncProgress(result);
      return true;
    } catch {
      return false;
    }
  }

  async #flushOutboxBarrier(gen) {
    clearTimeout(this.#flushTimer);
    this.#flushTimer = null;
    if (this.#activeFlushPromise) {
      const ok = await this.#activeFlushPromise;
      if (!ok || gen !== this.#connectionGen) return false;
    }
    if (this.#outboxCtrl.outboxLength === 0) return true;
    return this.#runFlushLoop(gen);
  }

  async #prefetchNextBatch(gen) {
    if (this.#prefetchPromise) {
      return this.#prefetchPromise;
    }
    if (
      this.#queuedBatch !== null ||
      this.#outboxCtrl.mode !== 'wasm_batch' ||
      this.#outboxCtrl.batchDirty ||
      !this.#transport
    ) {
      return;
    }
    const ctrl = this.#outboxCtrl;
    const afterBatchId = ctrl.afterBatchId;
    const epochBefore = ctrl.batchEpoch;
    const task = (async () => {
      try {
        const flushed = await this.#flushOutboxBarrier(gen);
        if (
          !flushed ||
          gen !== this.#connectionGen ||
          this.#outboxCtrl !== ctrl ||
          ctrl.mode !== 'wasm_batch' ||
          ctrl.batchDirty ||
          ctrl.batchEpoch !== epochBefore
        ) {
          return;
        }
        const params = {
          request_id: newUuid(),
          session_rev: this.#sessionRev,
          session_id: this.#sessionId,
          count: 4,
        };
        if (afterBatchId) params.after_batch_id = afterBatchId;
        const outcome = await this.#rpc('session.prefetch_batch', params, gen);
        if (outcome.stale || outcome.response.error || this.#outboxCtrl !== ctrl) return;
        const result = isPlainObject(outcome.response.result) ? outcome.response.result : {};
        if (Number.isFinite(result.session_rev) && result.session_rev > this.#sessionRev) {
          this.#sessionRev = result.session_rev;
        }
        this.#syncProgress(result);
        if (
          ctrl.mode !== 'wasm_batch' ||
          ctrl.batchDirty ||
          ctrl.batchEpoch !== epochBefore
        ) {
          return;
        }
        if (Array.isArray(result.cards) && result.cards.length > 0) {
          let cards = result.cards.slice();
          while (
            cards.length > 0 &&
            this.#activeBatchCard &&
            this.#cardMatchesActive(cards[0], this.#activeBatchCard)
          ) {
            cards.shift();
          }
          if (cards.length > 0) {
            this.#queuedBatch = { ...result, cards };
          }
        }
      } catch {
        // Background prefetch failure is non-fatal; #handleNext retries synchronously when needed.
      } finally {
        if (this.#prefetchPromise === task) {
          this.#prefetchPromise = null;
        }
      }
    })();
    this.#prefetchPromise = task;
    return task;
  }

  #cardMatchesActive(card, activeCard) {
    if (!card || !activeCard) return false;
    if (
      typeof card.prompt_id === 'string' &&
      card.prompt_id !== '' &&
      card.prompt_id === activeCard.prompt_id
    ) {
      return true;
    }
    const cardLp = card.lp_id || card.target_lp || null;
    const activeLp = activeCard.lp_id || activeCard.target_lp || null;
    return Boolean(cardLp && activeLp && cardLp === activeLp);
  }

  #invalidateTail(trigger, placementActive = false) {
    this.#queuedBatch = null;
    this.#outboxCtrl.invalidate(trigger, placementActive);
  }

  #extraReadingsForCard(card) {
    if (!isPlainObject(card?.slot_ruby)) return [];
    const out = [];
    for (const [surface, segs] of Object.entries(card.slot_ruby)) {
      if (!Array.isArray(segs)) continue;
      const reading = segs.map((s) => (s.reading && s.reading.trim()) || s.text || '').join('');
      if (surface && reading && reading !== surface) {
        out.push([surface, reading]);
      }
    }
    return out;
  }

  #placedRubyForCard(card, placed) {
    if (!isPlainObject(card?.slot_ruby) || !Array.isArray(placed)) return null;
    return placed.map((frag) => {
      const segs = card.slot_ruby[frag];
      return Array.isArray(segs) && segs.length > 0 ? segs : [{ text: frag, reading: '' }];
    });
  }

  #recordTriedAttempt(rawInput, normalizedInput) {
    const raw = (rawInput || '').trim();
    if (!raw) return;
    const norm = (normalizedInput || raw).trim();
    if (this.#cardTriedAttempts.some((a) => a.raw_input === raw && a.normalized_input === norm)) return;
    this.#cardTriedAttempts.push({ raw_input: raw, normalized_input: norm });
    if (this.#cardTriedAttempts.length > 5) {
      this.#cardTriedAttempts.shift();
    }
  }

  #buildAttemptDiffs(card) {
    if (!this.#cardTriedAttempts.length || !this.#hasValidWasmBridge()) return [];
    try {
      if (card.activity_channel === 'vocab_standalone') {
        const vocabTargets = [
          ...(Array.isArray(card.vocab_spec?.accepted_readings) ? card.vocab_spec.accepted_readings : []),
          ...(Array.isArray(card.vocab_spec?.accepted_surfaces) ? card.vocab_spec.accepted_surfaces : []),
        ];
        const res = this.#wasmBridge.diffAttempts({
          vocab_targets: vocabTargets,
          attempts: this.#cardTriedAttempts,
        });
        return Array.isArray(res?.attempt_diffs) ? res.attempt_diffs : [];
      }
      const res = this.#wasmBridge.diffAttempts({
        lattice: card.lattice,
        slot_host_partials: Array.isArray(card.slot_host_partials) ? card.slot_host_partials : [],
        sentence_alternatives: Array.isArray(card.sentence_alternatives)
          ? card.sentence_alternatives
          : [],
        extra_readings: this.#extraReadingsForCard(card),
        attempts: this.#cardTriedAttempts,
      });
      return Array.isArray(res?.attempt_diffs) ? res.attempt_diffs : [];
    } catch {
      return [];
    }
  }

  #openBatchCard(card, { keepTyped = false } = {}) {
    this.#turnReward = null;
    this.#turnRewardRendered = false;
    this.#pendingRewardTarget = null;
    this.#activeBatchCard = card;
    this.#cardBatchMeta = {
      batchId: this.#outboxCtrl.batchId,
      cardIdx: card.card_idx,
      promptId: card.prompt_id,
    };
    this.#cardHistory = [];
    this.#cardPieces = [];
    this.#cardTriedAttempts = [];
    this.#cardVocabHadError = false;
    this.#cardVocabHintsUsed = 0;
    this.#shownCues.clear();

    const typedAhead = keepTyped && (this.#composing || this.#n.input.value !== '');
    if (!typedAhead) {
      this.#n.input.value = '';
      this.#resetInputEngine();
    }

    const isTeach = card.deal_mode === 'teach';
    const isVocab = card.activity_channel === 'vocab_standalone';
    const initialWalk = !isVocab && card.deal_mode !== 'placement' ? this.#lookAhead() : null;
    const synthResult = {
      activity_channel: card.activity_channel,
      vocab_quiz_kind: card.vocab_quiz_kind,
      deal_mode: card.deal_mode,
      reteach: card.reteach === true,
      stage: isTeach && !isVocab ? 'teaching' : 'practice',
      kind: isTeach ? 'new' : card.deal_mode === 'review' ? 'review' : 'practice',
    };
    const promptObj = isVocab
      ? {
          prompt_id: card.prompt_id,
          prompt_token: card.prompt_token,
          activity_channel: 'vocab_standalone',
          vocab_quiz_kind: card.vocab_quiz_kind,
          deal_mode: card.deal_mode,
          reteach: card.reteach === true,
          scaffolded: card.scaffolded === true,
          status: 'in_progress',
          stage: 'practice',
          placed_fragments: [],
          collapsed_partial: '___',
          hint_cues: [],
          hints_exhausted: !Array.isArray(card.hints) || card.hints.length === 0,
        }
      : {
          prompt_id: card.prompt_id,
          prompt: card.prompt,
          activity_channel: 'sentence_production',
          deal_mode: card.deal_mode,
          reteach: card.reteach === true,
          scaffolded: card.scaffolded === true,
          required_register: card.required_register ?? null,
          status: isTeach ? 'teaching' : 'in_progress',
          stage: isTeach ? 'teaching' : 'practice',
          teaching: isPlainObject(card.teaching) ? card.teaching : null,
          support: Array.isArray(card.support) ? card.support : [],
          placed_fragments: [],
          collapsed_partial: '___',
          hint_cues: [],
          hints_exhausted: initialWalk ? initialWalk.next === null : false,
          hint_next: initialWalk?.next?.kind === 'part' ? 'part' : '',
        };
    this.#applyNewPrompt(synthResult, promptObj, 'none');
    if (typedAhead && !this.#composing) this.#syncTypedFromEngine();
  }

  async #bootstrap(gen) {
    if (this.#inFlight) return;
    this.#setBusy(true);
    let needsResumeAfterFlush = false;
    try {
      this.#outboxCtrl = new BatchOutboxController(this.#sessionId);
      this.#activeBatchCard = null;
      this.#cardBatchMeta = null;
      this.#queuedBatch = null;
      this.#prefetchPromise = null;
      if (this.#outboxStore && typeof this.#outboxStore.load === 'function') {
        try {
          const saved = await this.#outboxStore.load(this.#outboxScopeKey());
          if (gen !== this.#connectionGen) return;
          if (saved) this.#outboxCtrl.hydrate(saved);
          if (!this.#soundPrefLoaded) {
            this.#soundPrefLoaded = true;
            const prefs = await this.#outboxStore.load(SOUND_PREFS_KEY);
            if (gen !== this.#connectionGen) return;
            if (prefs && prefs.soundOn === true && !this.#soundOn) {
              this.#soundOn = true;
              this.#renderSoundButton();
            }
          }
          this.#outboxMemoryOnly = false;
        } catch {
          if (gen !== this.#connectionGen) return;
          this.#outboxMemoryOnly = true;
        }
      } else {
        this.#outboxMemoryOnly = true;
      }

      const hasBridge = this.#hasValidWasmBridge();
      const resumeParams = this.#resumeParams();

      const outcome = await this.#rpc('session.resume', resumeParams, gen);
      if (outcome.stale) return;
      const { response } = outcome;
      if (response.error) {
        if (response.error.code === ERR_UNAUTHORIZED) {
          this.#resetDisconnected();
          return;
        }
        this.#pauseOffline();
        return;
      }
      let result = isPlainObject(response.result) ? response.result : {};
      if (Number.isFinite(result.session_rev)) {
        this.#sessionRev = result.session_rev;
      }
      const resumeInfo = this.#outboxCtrl.applyResume(result, hasBridge);
      if (resumeInfo.dedupedCount > 0) {
        await this.#persistOutbox();
        if (gen !== this.#connectionGen) return;
      }
      this.#syncActivityMeta(result, null);
      this.#syncProgress(result);

      if (resumeInfo.pendingOutboxCount > 0) {
        const flushed = await this.#flushOutboxBarrier(gen);
        if (gen !== this.#connectionGen) return;
        if (!flushed) {
          this.#pauseOffline();
          return;
        }
        needsResumeAfterFlush = true;
      }

      if (needsResumeAfterFlush) {
        const postFlush = await this.#rpc('session.resume', resumeParams, gen);
        if (postFlush.stale) return;
        if (postFlush.response.error) {
          this.#pauseOffline();
          return;
        }
        result = isPlainObject(postFlush.response.result) ? postFlush.response.result : {};
        if (Number.isFinite(result.session_rev)) {
          this.#sessionRev = result.session_rev;
        }
        this.#outboxCtrl.applyResume(result, hasBridge);
        this.#syncActivityMeta(result, null);
        this.#syncProgress(result);
      }

      const active = isPlainObject(result.active_prompt)
        ? result.active_prompt
        : isPlainObject(result.view?.active_prompt)
          ? result.view.active_prompt
          : null;
      if (active) {
        this.#applyNewPrompt(result, active, 'resumed');
        this.#emitReadyOnce();
        return;
      }
    } catch {
      if (gen !== this.#connectionGen) return;
      this.#pauseOffline();
      return;
    } finally {
      if (gen === this.#connectionGen) {
        this.#setBusy(false);
      }
    }
    await this.#handleNext(false);
  }

  #emitReadyOnce() {
    if (!this.#readyEmitted) {
      this.#readyEmitted = true;
      this.#emit('kg-ready');
    }
  }

  #syncProgress(result) {
    if (Number.isFinite(result.score)) this.#score = result.score;
    if (isPlainObject(result.pacing)) this.#pacing = result.pacing;
    if (Number.isFinite(result.level)) {
      const {
        level,
        level_progress_bps,
        xp,
        xp_to_next_level,
        durable_count,
        total_edition_lps,
        edition_ratified,
      } = result;
      this.#level = {
        level,
        level_progress_bps,
        xp,
        xp_to_next_level,
        durable_count,
        total_edition_lps,
        edition_ratified,
      };
      if (result.leveled_up === true && Number.isFinite(result.previous_level)) {
        this.#celebrateLevel(result.previous_level, result.level);
      }
    }
    if (isPlainObject(result.placement)) {
      this.#checkActive = result.placement.active === true;
      if (result.placement.completed === true) {
        this.#notice = checkSummaryText(result.placement);
        this.#noticeIsNew = true;
        if (!this.#checkActive) {
          this.#outboxCtrl.invalidate('placement', false);
        }
      }
    } else if (typeof result.pacing?.placement_active === 'boolean') {
      this.#checkActive = result.pacing.placement_active;
    }
  }

  #isOnline() {
    return this.#phase !== 'disconnected' && this.#phase !== 'paused';
  }

  #showsOffer() {
    return (
      this.#isOnline() &&
      !this.#checkActive &&
      !this.#checkTurn &&
      this.#pacing?.placement_offer === true
    );
  }

  /** Older servers do not report `placement_active`, and get no way to start a check. */
  #canOpenCheck() {
    return (
      this.#isOnline() &&
      !this.#checkActive &&
      !this.#checkTurn &&
      !this.#notice &&
      !this.#showsOffer() &&
      typeof this.#pacing?.placement_active === 'boolean'
    );
  }

  #showsPacing() {
    return (
      this.#isOnline() &&
      this.#pacing?.early_consolidation === true &&
      this.#pacing.daily_new_cap_reached === true
    );
  }

  #syncActivityMeta(result, prompt) {
    const channel =
      (isPlainObject(prompt) &&
        typeof prompt.activity_channel === 'string' &&
        prompt.activity_channel) ||
      (isPlainObject(result) &&
        typeof result.activity_channel === 'string' &&
        result.activity_channel) ||
      '';
    if (channel === 'sentence_production' || channel === 'vocab_standalone') {
      this.#activityChannel = channel;
    }
    const quizKind =
      (isPlainObject(prompt) &&
        typeof prompt.vocab_quiz_kind === 'string' &&
        prompt.vocab_quiz_kind) ||
      (isPlainObject(result) &&
        typeof result.vocab_quiz_kind === 'string' &&
        result.vocab_quiz_kind) ||
      '';
    if (channel === 'sentence_production') {
      this.#vocabQuizKind = '';
    } else if (quizKind) {
      this.#vocabQuizKind = quizKind;
    }
  }

  #applyNewPrompt(result, prompt, feedbackCode) {
    this.#endEcho();
    this.#turnReward = null;
    this.#turnRewardRendered = false;
    this.#pendingRewardTarget = null;
    this.#syncActivityMeta(result, prompt);
    this.#syncProgress(result);
    this.#scoreDelta = 0;
    const dealMode = prompt.deal_mode || result.deal_mode || '';
    this.#checkTurn = dealMode === 'placement';
    if (this.#checkTurn) {
      const spent = Number(result.placement?.turns_spent);
      const max = Number(result.placement?.max_turns);
      this.#checkQuestion = Number.isFinite(spent) ? spent + 1 : 0;
      this.#checkMax = Number.isFinite(max) ? max : 0;
    }
    if (!this.#noticeIsNew) this.#notice = '';
    this.#noticeIsNew = false;
    const isTeaching =
      !this.#checkTurn &&
      (prompt.status === 'teaching' || prompt.stage === 'teaching' || result.stage === 'teaching') &&
      isPlainObject(prompt.teaching);
    // The card also comes back when a lesson is resumed after its first try, past the Teach stage.
    const teaching = !this.#checkTurn ? (prompt.teaching ?? result.teaching) : null;
    this.#teaching = isPlainObject(teaching) ? extractTeaching(teaching) : null;
    this.#reteach = (prompt.reteach ?? result.reteach) === true;
    this.#cancelAdvance();
    this.#phase = isTeaching ? 'teaching' : 'working';
    this.#askText = isTeaching || this.#teaching ? trimmedField(prompt, 'prompt') : '';
    this.#openPanel = null;
    this.#retryState = null;
    this.#missCount = 0;
    this.#resetOffTarget(this.#checkTurn ? null : prompt.off_target);
    this.#creditBps = this.#initialCredit(prompt, isTeaching || feedbackCode === 'none');
    this.#hintsExhausted = prompt.hints_exhausted === true;
    this.#hintNext = !this.#checkTurn && prompt.hint_next === 'part' ? 'part' : '';
    this.#lastRejectedInput = '';
    this.#canChallenge = false;
    this.#results = [];
    this.#sofarWords = null;
    this.#newlyPlacedIndex = -1;
    this.#newlyPlacedText = '';
    this.#typed = typeof result.typed === 'string' ? result.typed : '';
    this.#preservedDraft = '';
    this.#preservedDraftTyped = '';
    if (this.#checkTurn) {
      this.#kind = 'check';
    } else if (this.#teaching || isTeaching || result.kind === 'new' || dealMode === 'teach') {
      this.#kind = 'new';
    } else if (result.kind === 'review' || dealMode === 'review') {
      this.#kind = 'review';
    } else {
      this.#kind = 'practice';
    }
    this.#index = Number.isFinite(result.index) ? result.index : null;
    this.#about = Number.isFinite(result.about) ? result.about : null;
    this.#promptText = extractPromptText(prompt);
    this.#sceneText = typeof prompt.scene === 'string' ? prompt.scene.trim() : '';
    this.#registerText = extractRegister(prompt);
    this.#requiredRegister = trimmedField(prompt, 'required_register');
    const support = isTeaching ? prompt.teaching.support : (prompt.support ?? teaching?.support);
    this.#support =
      !this.#checkTurn && Array.isArray(support)
        ? support.filter((s) => typeof s === 'string' && s.trim())
        : [];
    this.#promptRef = extractOpaquePromptRef(prompt, extractOpaquePromptRef(result, null));
    this.#placed = extractPlacedFragments(prompt) ?? extractPlacedFragments(result) ?? [];
    this.#placedRuby = extractPlacedRuby(prompt) ?? extractPlacedRuby(result) ?? [];
    this.#collapsedPartial =
      extractCollapsedPartial(prompt) ?? extractCollapsedPartial(result) ?? '';
    const extractedHints = this.#checkTurn
      ? { hints: [], rubies: [] }
      : extractHintCuesAndRubies(prompt.hint_cues, prompt.hint_cues_ruby);
    this.#hints = extractedHints.hints;
    this.#hintRubies = extractedHints.rubies;
    const partway =
      this.#placed.length > 0 || this.#collapsedPartial.replaceAll('___', '').trim() !== '';
    this.#setFeedback(feedbackCode === 'resumed' && !partway ? 'none' : feedbackCode);
    this.#render();
  }

  /**
   * Lets Enter reach the player before anything has focus, as on first load, without taking focus
   * from the host page. A page with several players stays focus-driven so one key moves one player.
   */
  #handleDocumentKeydown(event) {
    if (event.key !== 'Enter' || (this.#phase !== 'teaching' && !this.#canAnswer())) return;
    if (event.defaultPrevented || event.repeat || event.isComposing || event.keyCode === 229) return;
    if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    const focused = document.activeElement;
    if (focused && focused !== document.body && focused !== document.documentElement) return;
    if (document.querySelectorAll('kg-play').length !== 1) return;
    event.preventDefault();
    if (this.#canAnswer()) {
      this.#n.input.focus();
    } else {
      void this.#handleBeginPractice();
    }
  }

  async #handleBeginPractice() {
    if (this.#inFlight || !this.#transport || this.#phase !== 'teaching') return;
    this.#preservedDraft = '';
    this.#preservedDraftTyped = '';
    this.#renderDraft();

    if (this.#outboxCtrl.mode === 'wasm_batch' && this.#activeBatchCard && this.#cardBatchMeta) {
      const meta = this.#cardBatchMeta;
      this.#cardHistory.push({ kind: 'submit', input: '' });
      this.#outboxCtrl.enqueueAction({
        action_request_id: newUuid(),
        batch_id: meta.batchId,
        card_idx: meta.cardIdx,
        prompt_id: meta.promptId,
        method: 'attempt.submit',
      });
      this.#phase = 'working';
      this.#render();
      this.#n.input.focus();
      void this.#persistOutbox();
      this.#scheduleFlush(0);
      return;
    }

    const gen = this.#connectionGen;
    const requestId = this.#requestIdFor('attempt.submit', 'begin');
    this.#setBusy(true);
    let needsBootstrap = false;
    try {
      const outcome = await this.#rpc(
        'attempt.submit',
        {
          request_id: requestId,
          session_rev: this.#sessionRev,
          session_id: this.#sessionId,
        },
        gen
      );
      if (outcome.stale) return;
      const { response } = outcome;
      if (response.error) {
        await this.#handleRpcError(response.error, gen);
        return;
      }
      this.#retryState = null;
      const result = isPlainObject(response.result) ? response.result : {};
      if (Number.isFinite(result.session_rev)) {
        this.#sessionRev = result.session_rev;
      }
      this.#syncActivityMeta(result, null);
      this.#syncProgress(result);
      const prompt = isPlainObject(result.prompt)
        ? result.prompt
        : isPlainObject(result.active_prompt)
          ? result.active_prompt
          : null;
      if (prompt) {
        this.#n.input.value = '';
        this.#resetInputEngine();
        this.#applyNewPrompt(result, prompt, 'none');
        this.#n.input.focus();
      } else {
        needsBootstrap = true;
      }
    } catch {
      if (gen !== this.#connectionGen) return;
      this.#setFeedback('offline');
      this.#render();
    } finally {
      if (gen === this.#connectionGen) {
        this.#setBusy(false);
      }
    }
    if (needsBootstrap && gen === this.#connectionGen) {
      await this.#bootstrap(gen);
    }
  }

  async #handleNext(focusInput) {
    if (this.#inFlight || !this.#transport) return;
    clearTimeout(this.#advanceTimer);
    this.#endEcho();
    // Anything typed after a correct answer is the start of the next one, so it is kept.
    const keepTyped = this.#advancing;
    if (this.#preservedDraft || this.#preservedDraftTyped) {
      this.#preservedDraft = '';
      this.#preservedDraftTyped = '';
      this.#n.input.value = '';
      this.#resetInputEngine();
      this.#typed = '';
      this.#renderDraft();
    }
    const gen = this.#connectionGen;

    if (this.#outboxCtrl.mode === 'wasm_batch') {
      this.#cancelAdvance();
      if (this.#activeBatchCard) {
        const adv = this.#outboxCtrl.advanceCard();
        if (adv.card) {
          this.#openBatchCard(adv.card, { keepTyped });
          this.#emitReadyOnce();
          if (focusInput) {
            if (this.#canAnswer()) this.#n.input.focus();
            else this.#n.resume.focus();
          }
          if (adv.needsPrefetch) {
            void this.#prefetchNextBatch(gen);
          }
          return;
        }
      }
      const prevActiveCard = this.#activeBatchCard;
      this.#activeBatchCard = null;
      this.#cardBatchMeta = null;
      if (!this.#queuedBatch && this.#prefetchPromise) {
        this.#setBusy(true);
        try {
          await this.#prefetchPromise;
        } finally {
          if (gen === this.#connectionGen) {
            this.#setBusy(false);
          }
        }
        if (gen !== this.#connectionGen) return;
      }
      if (this.#outboxCtrl.mode === 'wasm_batch') {
        if (
          this.#queuedBatch &&
          Array.isArray(this.#queuedBatch.cards) &&
          this.#queuedBatch.cards.length > 0
        ) {
          const nextBatch = this.#queuedBatch;
          this.#queuedBatch = null;
          let cards = nextBatch.cards.slice();
          while (
            cards.length > 0 &&
            prevActiveCard &&
            this.#cardMatchesActive(cards[0], prevActiveCard)
          ) {
            cards.shift();
          }
          if (cards.length > 0) {
            const firstCard = this.#outboxCtrl.setBatch({ ...nextBatch, cards });
            if (firstCard) {
              this.#openBatchCard(firstCard, { keepTyped });
              this.#emitReadyOnce();
              if (focusInput) {
                if (this.#canAnswer()) this.#n.input.focus();
                else this.#n.resume.focus();
              }
              return;
            }
          }
        }
        this.#setBusy(true);
        let fallbackToSessionNext = false;
        try {
          const flushed = await this.#flushOutboxBarrier(gen);
          if (gen !== this.#connectionGen) return;
          if (!flushed) {
            this.#setFeedback('offline');
            this.#render();
            if (focusInput && this.#phase === 'complete') this.#n.next.focus();
            return;
          }
          const fetchBatch = async (afterBatchId) => {
            const params = {
              request_id: this.#requestIdFor('session.prefetch_batch', afterBatchId || ''),
              session_rev: this.#sessionRev,
              session_id: this.#sessionId,
              count: 4,
            };
            if (afterBatchId) params.after_batch_id = afterBatchId;
            return this.#rpc('session.prefetch_batch', params, gen);
          };
          let afterBatchId = this.#outboxCtrl.afterBatchId;
          let outcome = await fetchBatch(afterBatchId);
          if (outcome.stale) return;
          if (outcome.response.error) {
            await this.#handleRpcError(outcome.response.error, gen);
            return;
          }
          this.#retryState = null;
          let result = isPlainObject(outcome.response.result) ? outcome.response.result : {};
          if (Number.isFinite(result.session_rev)) {
            this.#sessionRev = result.session_rev;
          }
          this.#syncProgress(result);
          let cards = Array.isArray(result.cards) ? result.cards : [];
          let zeroContent =
            result.status === 'misconfigured_zero_content' ||
            result.status === 'no_approved_content';
          if (cards.length === 0 && !zeroContent && afterBatchId) {
            this.#invalidateTail('boost_daily_new');
            const retryFlushed = await this.#flushOutboxBarrier(gen);
            if (gen !== this.#connectionGen) return;
            if (!retryFlushed) {
              this.#setFeedback('offline');
              this.#render();
              if (focusInput && this.#phase === 'complete') this.#n.next.focus();
              return;
            }
            afterBatchId = null;
            outcome = await fetchBatch(null);
            if (outcome.stale) return;
            if (outcome.response.error) {
              await this.#handleRpcError(outcome.response.error, gen);
              return;
            }
            this.#retryState = null;
            result = isPlainObject(outcome.response.result) ? outcome.response.result : {};
            if (Number.isFinite(result.session_rev)) {
              this.#sessionRev = result.session_rev;
            }
            this.#syncProgress(result);
            cards = Array.isArray(result.cards) ? result.cards : [];
            zeroContent =
              result.status === 'misconfigured_zero_content' ||
              result.status === 'no_approved_content';
          }
          if (cards.length > 0) {
            const firstCard = this.#outboxCtrl.setBatch(result);
            this.#openBatchCard(firstCard, { keepTyped });
            this.#emitReadyOnce();
            if (focusInput) {
              if (this.#canAnswer()) this.#n.input.focus();
              else this.#n.resume.focus();
            }
          } else if (zeroContent) {
            this.#teaching = null;
            this.#phase = 'complete';
            this.#setFeedback('no_content');
            this.#results = [];
            this.#sofarWords = null;
            this.#render();
            if (focusInput) this.#n.next.focus();
            this.#emitReadyOnce();
          } else {
            this.#invalidateTail('boost_daily_new');
            fallbackToSessionNext = true;
          }
        } catch {
          if (gen !== this.#connectionGen) return;
          if (this.#phase === 'disconnected') {
            this.#pauseOffline();
            return;
          }
          this.#setFeedback('offline');
          this.#render();
          if (focusInput && this.#phase === 'complete') this.#n.next.focus();
        } finally {
          if (gen === this.#connectionGen) {
            this.#setBusy(false);
          }
        }
        if (!fallbackToSessionNext) return;
      }
    }

    const requestId = this.#requestIdFor('session.next', '');
    let checkRanOut = false;
    this.#setBusy(true);
    try {
      const outcome = await this.#rpc(
        'session.next',
        {
          request_id: requestId,
          session_rev: this.#sessionRev,
          session_id: this.#sessionId,
          mode: 'practice',
        },
        gen
      );
      if (outcome.stale) return;
      const wasAdvancing = this.#advancing;
      this.#cancelAdvance();
      const { response } = outcome;
      if (response.error) {
        await this.#handleRpcError(response.error, gen);
        if (gen !== this.#connectionGen) return;
        if (wasAdvancing && focusInput && this.#phase === 'complete') {
          this.#setBusy(false);
          this.#n.next.focus();
        }
        return;
      }
      this.#retryState = null;
      const result = isPlainObject(response.result) ? response.result : {};
      if (Number.isFinite(result.session_rev)) {
        this.#sessionRev = result.session_rev;
      }
      this.#syncActivityMeta(result, null);
      this.#syncProgress(result);
      const prompt = isPlainObject(result.prompt)
        ? result.prompt
        : isPlainObject(result.active_prompt)
          ? result.active_prompt
          : isPlainObject(result.view?.active_prompt)
            ? result.view.active_prompt
            : null;
      if (prompt) {
        const typedAhead = keepTyped && (this.#composing || this.#n.input.value !== '');
        if (!typedAhead) {
          this.#n.input.value = '';
          this.#resetInputEngine();
        }
        this.#applyNewPrompt(result, prompt, 'none');
        if (typedAhead && !this.#composing) this.#syncTypedFromEngine();
        this.#emitReadyOnce();
        if (focusInput) {
          if (this.#canAnswer()) {
            this.#n.input.focus();
          } else {
            this.#n.resume.focus();
          }
        }
      } else if (result.status === 'placement_completed') {
        this.#leaveTurn();
        checkRanOut = true;
      } else {
        const zeroContent =
          result.status === 'misconfigured_zero_content' ||
          result.status === 'no_approved_content';
        this.#teaching = null;
        this.#phase = 'complete';
        this.#setFeedback(zeroContent ? 'no_content' : 'unreachable');
        this.#results = [];
        this.#sofarWords = null;
        this.#render();
        if (focusInput) this.#n.next.focus();
        this.#emitReadyOnce();
      }
    } catch {
      if (gen !== this.#connectionGen) return;
      const wasAdvancing = this.#advancing;
      this.#cancelAdvance();
      if (this.#phase === 'disconnected') {
        this.#pauseOffline();
        return;
      }
      this.#setFeedback('offline');
      this.#render();
      if (wasAdvancing && focusInput) {
        this.#setBusy(false);
        this.#n.next.focus();
      }
    } finally {
      if (gen === this.#connectionGen) {
        this.#setBusy(false);
      }
    }
    if (checkRanOut && gen === this.#connectionGen) await this.#handleNext(focusInput);
  }

  /** Returns the typed text, turning a trailing `n` into `ん`. */
  #readInput() {
    let rawInput = this.#n.input.value;
    if (this.#engineActive && rawInput === this.#inputEngine.displayText() && this.#inputEngine.pendingRomaji) {
      if (this.#inputEngine.pendingRomaji.toLowerCase() === 'n') {
        this.#flushTrailingNInEngine();
        rawInput = this.#inputEngine.displayText();
        this.#n.input.value = rawInput;
        this.#syncTypedFromEngine();
      } else {
        rawInput = this.#inputEngine.previewFlushed();
      }
    }
    return rawInput.trim();
  }

  #setEchoNote(text, mismatch = false) {
    const { echoNote, input } = this.#n;
    echoNote.textContent = text;
    echoNote.dataset.tone = mismatch ? 'differs' : '';
    if (mismatch) input.setAttribute('aria-invalid', 'true');
    else input.removeAttribute('aria-invalid');
  }

  #clearInput() {
    this.#n.input.value = '';
    this.#resetInputEngine();
    this.#typed = '';
  }

  #endEcho() {
    if (!this.#echoTargets) return;
    this.#echoTargets = null;
    this.#clearInput();
    this.#setEchoNote('');
  }

  /** Checks the repeat on this page only: it sends nothing, records nothing and earns nothing. */
  #checkEcho() {
    if (this.#inFlight) return;
    const raw = this.#readInput();
    const typed = normalizeEcho(raw);
    if (!typed) {
      this.#setEchoNote('Type the answer above, or press Skip.');
      return;
    }
    const tries = this.#echoTargets.map((target) => matchEcho(target, typed));
    if (tries.some(({ done }) => done)) {
      this.#endEcho();
      this.#openPanel = null;
      this.#setFeedback('practiced');
      this.#render();
      this.#n.next.focus();
      return;
    }
    const reach = Math.max(...tries.map((one) => one.reach));
    if (reach === typed.length) {
      this.#setEchoNote('Good so far. Keep going to the end.');
      return;
    }
    const good = echoPrefix(raw, reach);
    this.#setEchoNote(
      good
        ? `Matches up to ${good}. Check the rest.`
        : 'Not the same yet. Compare it with the answer above.',
      true
    );
  }

  async #submitAnswer() {
    if (this.#inFlight || !this.#transport || !this.#canAnswer()) return;
    if (this.#hasPendingFinalize()) {
      await this.#finalizeSubmit(this.#connectionGen);
      return;
    }
    const trimmed = this.#readInput();
    if (!trimmed) return;

    this.#openPanel = null;

    if (
      this.#outboxCtrl.mode === 'wasm_batch' &&
      this.#activeBatchCard &&
      this.#cardBatchMeta &&
      this.#hasValidWasmBridge()
    ) {
      const card = this.#activeBatchCard;
      const meta = this.#cardBatchMeta;
      const isVocab = card.activity_channel === 'vocab_standalone';
      let synthResult;
      if (isVocab) {
        const res = this.#wasmBridge.gradeVocab({
          vocab_spec: card.vocab_spec,
          raw_input: trimmed,
          had_error: this.#cardVocabHadError,
          hints_used: this.#cardVocabHintsUsed,
          is_symbolic: card.fixture_kind === 'symbolic_fixture',
        });
        if (res.feedback_code !== 'unfinished' && res.feedback_code !== 'NOOP_EMPTY_INPUT' && !res.accepted) {
          if (res.feedback_code !== 'REJECT_LONE_FRAGMENT') this.#cardVocabHadError = true;
          this.#recordTriedAttempt(trimmed, res.normalized_input || trimmed);
          this.#invalidateTail('miss');
        }
        synthResult = {
          accepted: res.accepted,
          completed: res.completed,
          feedback_code: res.feedback_code,
          typed: res.typed,
          score_delta: res.score_delta,
        };
        if (res.completed) {
          synthResult.accepted_answer = card.accepted_answer;
          synthResult.answer_ruby = card.answer_ruby;
          synthResult.answer_glosses = card.answer_glosses;
          synthResult.canonical_reading = card.canonical_reading;
          const diffs = this.#buildAttemptDiffs(card);
          if (diffs.length > 0) synthResult.attempt_diffs = diffs;
        }
      } else {
        const res = this.#wasmBridge.gradeCard({
          lattice: card.lattice,
          slot_host_partials: Array.isArray(card.slot_host_partials) ? card.slot_host_partials : [],
          sentence_alternatives: Array.isArray(card.sentence_alternatives)
            ? card.sentence_alternatives
            : [],
          near_miss_hints: isPlainObject(card.near_miss_hints) ? card.near_miss_hints : {},
          deal_mode: card.deal_mode || 'practice',
          srs_update_eligible: card.srs_update_eligible !== false,
          in_teach_card: this.#phase === 'teaching',
          convert_romaji: card.fixture_kind !== 'symbolic_fixture',
          history: this.#cardHistory,
          action: { kind: 'submit', input: trimmed },
        });
        const offKey = this.#offTargetKey(card, res, trimmed);
        if (offKey) {
          const repeat = this.#offTarget.some(({ key }) => key === offKey);
          if (!repeat) {
            this.#outboxCtrl.enqueueAction({
              action_request_id: newUuid(),
              batch_id: meta.batchId,
              card_idx: meta.cardIdx,
              prompt_id: meta.promptId,
              method: 'attempt.submit',
              input: trimmed,
            });
          }
          const offText = this.#formatCompletedOffTargetText(
            card,
            res,
            trimmed,
            this.#placed.length > 0
          );
          // The answer is left out of the grading history, so the question stays as it was.
          this.#applyAttemptResult(
            {
              accepted: !repeat,
              duplicate_noop: repeat,
              completed: false,
              feedback_code: repeat ? 'NOOP_OFF_TARGET_REPEAT' : 'ACCEPTED_OFF_TARGET',
              placed_fragments: this.#placed,
              collapsed_partial: this.#collapsedPartial,
              off_target: {
                answers: [...this.#offTarget, ...(repeat ? [] : [{ text: offText, key: offKey }])],
                cue_step: this.#cueStep + (repeat ? 0 : 1),
                focus: focusOf(card.target_lp),
              },
            },
            trimmed
          );
          if (this.#cueStep >= 2) this.#invalidateTail('off_target');
          void this.#persistOutbox();
          this.#scheduleFlush(0);
          return;
        }
        if (res.feedback_code !== 'unfinished') {
          this.#cardHistory.push({ kind: 'submit', input: trimmed });
          if (res.accepted) this.#cardPieces.push({ kind: 'submit', input: trimmed });
          if (
            !res.completed &&
            !res.accepted &&
            !res.duplicate_noop &&
            res.feedback_code !== 'NOOP_EMPTY_INPUT'
          ) {
            this.#recordTriedAttempt(trimmed, res.typed || trimmed);
            this.#invalidateTail('miss');
          }
        }
        synthResult = {
          accepted: res.accepted,
          duplicate_noop: res.duplicate_noop,
          completed: res.completed,
          given_up: res.given_up,
          status: res.status,
          feedback_code: res.feedback_code,
          placed_fragments: res.placed_fragments,
          collapsed_partial: res.collapsed_partial,
          completed_sentence: res.completed_sentence,
          more_needed: res.more_needed,
          ready_to_submit: res.ready_to_submit,
          required_register: res.required_register,
          locked_register: res.locked_register,
          expected_register: res.expected_register,
          detected_register: res.detected_register,
          near_miss_hint: res.near_miss_hint,
          typed: res.typed,
          hints_used: res.hints_used,
          score_delta: res.score_delta,
        };
        const nearMissHintRuby = findNearMissHintRuby(card, res.near_miss_hint);
        if (nearMissHintRuby) synthResult.near_miss_hint_ruby = nearMissHintRuby;
        const placedRuby = this.#placedRubyForCard(card, res.placed_fragments);
        if (placedRuby) synthResult.placed_fragments_ruby = placedRuby;
        if (res.completed) {
          synthResult.accepted_answer = card.accepted_answer;
          const canonRuby = normalizeRuby(card.answer_ruby);
          let altRuby = null;
          if (placedRuby && placedRuby.length > 0 && canonRuby) {
            const flat = placedRuby.flat();
            const punct = trimmedField(card.lattice, 'terminal_punctuation');
            if (punct && !rubyText(flat).endsWith(punct)) {
              flat.push({ text: punct, reading: '' });
            }
            if (stripJpPunctuation(rubyText(flat)) !== stripJpPunctuation(rubyText(canonRuby))) {
              altRuby = flat;
            }
          }
          synthResult.answer_ruby = altRuby ?? card.answer_ruby;
          synthResult.answer_glosses = altRuby ? [] : card.answer_glosses;
          const diffs = this.#buildAttemptDiffs(card);
          if (diffs.length > 0) synthResult.attempt_diffs = diffs;
        }
      }
      this.#outboxCtrl.enqueueAction({
        action_request_id: newUuid(),
        batch_id: meta.batchId,
        card_idx: meta.cardIdx,
        prompt_id: meta.promptId,
        method: 'attempt.submit',
        input: trimmed,
      });
      this.#applyAttemptResult(synthResult, trimmed);
      void this.#persistOutbox();
      this.#scheduleFlush(0);
      return;
    }

    const gen = this.#connectionGen;
    const requestId = this.#requestIdFor('attempt.submit', `input:${trimmed}`);
    this.#setBusy(true);
    let shouldFinalize = false;
    try {
      const outcome = await this.#rpc(
        'attempt.submit',
        {
          request_id: requestId,
          session_rev: this.#sessionRev,
          session_id: this.#sessionId,
          input: trimmed,
        },
        gen
      );
      if (outcome.stale) return;
      const { response } = outcome;
      if (response.error) {
        await this.#handleRpcError(response.error, gen);
        return;
      }
      this.#retryState = null;
      const result = isPlainObject(response.result) ? response.result : {};
      shouldFinalize = this.#applyAttemptResult(result, trimmed);
    } catch {
      if (gen !== this.#connectionGen) return;
      this.#setFeedback('offline');
      this.#render();
      this.#n.input.focus();
    } finally {
      if (gen === this.#connectionGen) {
        this.#setBusy(false);
      }
    }
    if (shouldFinalize && gen === this.#connectionGen) {
      await this.#finalizeSubmit(gen);
    }
  }

  #formatCompletedOffTargetText(card, res, trimmed, hadPriorPlaced) {
    if (!res.completed) return `${trimmed}…`;
    if (!hadPriorPlaced) return trimmed;
    const placed = Array.isArray(res.placed_fragments) ? res.placed_fragments : [];
    const placedRuby = this.#placedRubyForCard(card, placed);
    if (placedRuby && placedRuby.length > 0) {
      const text = placedRuby.map((segs) => rubyText(segs)).join('').trim();
      if (text) return text;
    }
    if (placed.length > 0) {
      const text = placed.join('').trim();
      if (text) return text;
    }
    if (typeof res.collapsed_partial === 'string' && !res.collapsed_partial.includes('___')) {
      const text = res.collapsed_partial.trim();
      if (text) return text;
    }
    if (typeof res.completed_sentence === 'string' && res.completed_sentence.trim()) {
      return res.completed_sentence.trim();
    }
    return trimmed;
  }

  #resetOffTarget(sent) {
    const answers = isPlainObject(sent) && Array.isArray(sent.answers) ? sent.answers : [];
    this.#offTarget = answers
      .map((one) => (typeof one === 'string' ? { text: one, key: one } : one))
      .filter((one) => isPlainObject(one) && typeof one.text === 'string' && one.text.trim());
    this.#closedAltNotes = null;
    this.#cueStep = this.#offTarget.length > 0 ? Math.min(MAX_CUE_STEP, Number(sent.cue_step) || 1) : 0;
    this.#focus = this.#offTarget.length > 0 ? trimmedField(sent, 'focus') : '';
  }

  /**
   * Returns a key for the answer when it is correct Japanese that does not use this question's target,
   * else ''. Two spellings of one answer share a key. Graded without the misses and hints so far, which
   * change the evidence but not what the answer says.
   */
  #offTargetKey(card, res, input) {
    const target = card.target_lp;
    if (!target || this.#checkTurn || res.accepted !== true || res.duplicate_noop === true) return '';
    const clean = this.#wasmBridge.gradeCard({
      lattice: card.lattice,
      slot_host_partials: Array.isArray(card.slot_host_partials) ? card.slot_host_partials : [],
      sentence_alternatives: Array.isArray(card.sentence_alternatives) ? card.sentence_alternatives : [],
      near_miss_hints: {},
      deal_mode: 'practice',
      srs_update_eligible: true,
      in_teach_card: false,
      convert_romaji: card.fixture_kind !== 'symbolic_fixture',
      history: this.#cardPieces,
      action: { kind: 'submit', input },
    });
    if (clean.completed) {
      const kind = clean.damped_evidence?.[target];
      if (kind === 'unaided_correct' || kind === 'assisted_or_hint') return '';
      return stripJpPunctuation(clean.collapsed_partial);
    }
    // A part that would fill the target's own place with something else.
    const before = [...this.#placed];
    const added = (res.placed_fragments ?? []).filter((frag) => {
      const at = before.indexOf(frag);
      if (at === -1) return true;
      before.splice(at, 1);
      return false;
    });
    const { slots, lp_bindings: bindings = [] } = card.lattice;
    const takesTargetPlace = slots.some((slot) => {
      const holdsTarget =
        slot.realizations.some((r) => !r.is_alternate_only && !r.is_contrast_near_miss && r.probed_lps.includes(target)) ||
        bindings.some((b) => b.lp_id === target && b.required_slots.includes(slot.id));
      return (
        holdsTarget &&
        slot.realizations.some(
          (r) => r.is_alternate_only && !r.probed_lps.includes(target) && added.includes(r.canonical_display)
        )
      );
    });
    return takesTargetPlace ? `part:${stripJpPunctuation(added.join(''))}` : '';
  }

  /** What to say after a correct answer that missed the target, one step further each time. */
  #offTargetText() {
    if (this.#cueStep <= 1) return this.#teaching ? 'That works too. Now try the one in this lesson.' : '';
    if (this.#cueStep === 2) return `That works too. ${focusSentence(this.#focus)}`;
    const hintLabel = this.#hintNext === 'part' ? 'Show next part' : 'Hint';
    return this.#hintsExhausted
      ? 'That works too. Show answer can help, or you can move on.'
      : `That works too. ${hintLabel} and Show answer can help, or you can move on.`;
  }

  /** Closes a question that has a correct answer without the target. The answer is not revealed. */
  async #handleMoveOn() {
    if (this.#inFlight || !this.#transport || !this.#canAnswer() || this.#offTarget.length === 0) return;
    this.#openPanel = null;
    if (this.#outboxCtrl.mode === 'wasm_batch' && this.#activeBatchCard && this.#cardBatchMeta) {
      const meta = this.#cardBatchMeta;
      this.#invalidateTail('off_target');
      this.#outboxCtrl.enqueueAction({
        action_request_id: newUuid(),
        batch_id: meta.batchId,
        card_idx: meta.cardIdx,
        prompt_id: meta.promptId,
        method: 'session.give_up',
        move_on: true,
      });
      void this.#persistOutbox();
      this.#scheduleFlush(0);
    } else {
      const gen = this.#connectionGen;
      const requestId = this.#requestIdFor('session.give_up', 'move_on');
      this.#setBusy(true);
      try {
        const outcome = await this.#rpc(
          'session.give_up',
          { request_id: requestId, session_rev: this.#sessionRev, session_id: this.#sessionId, move_on: true },
          gen
        );
        if (outcome.stale) return;
        if (outcome.response.error) {
          await this.#handleRpcError(outcome.response.error, gen);
          return;
        }
        this.#retryState = null;
        const result = isPlainObject(outcome.response.result) ? outcome.response.result : {};
        if (Number.isFinite(result.session_rev)) this.#sessionRev = result.session_rev;
        this.#syncProgress(result);
      } catch {
        if (gen !== this.#connectionGen) return;
        this.#setFeedback('offline');
        this.#render();
        return;
      } finally {
        if (gen === this.#connectionGen) this.#setBusy(false);
      }
    }
    this.#emit('kg-item-closed');
    this.#n.input.value = '';
    this.#resetInputEngine();
    this.#leaveTurn();
    this.#notice = 'That one will come back soon.';
    this.#noticeIsNew = true;
    await this.#handleNext(true);
  }

  #applyAttemptResult(result, submittedInput) {
    const launchPoint = this.#typedPoint();
    this.#syncProgress(result);
    if (Number.isFinite(result.session_rev)) {
      this.#sessionRev = result.session_rev;
    }
    this.#promptRef = extractOpaquePromptRef(result, this.#promptRef);
    const active = isPlainObject(result.active_prompt)
      ? result.active_prompt
      : isPlainObject(result.view?.active_prompt)
        ? result.view.active_prompt
        : null;
    if (active) {
      const updatedPrompt = extractPromptText(active);
      if (updatedPrompt) this.#promptText = updatedPrompt;
      this.#promptRef = extractOpaquePromptRef(active, this.#promptRef);
    }

    // Any graded answer leaves the Teach stage; the card itself stays up for the rest of the turn.
    if (
      this.#phase === 'teaching' &&
      result.status !== 'teaching' &&
      result.stage !== 'teaching'
    ) {
      this.#phase = 'working';
    }

    this.#placedRuby = extractPlacedRuby(active) ?? extractPlacedRuby(result) ?? this.#placedRuby;
    const serverPlaced = extractPlacedFragments(active) ?? extractPlacedFragments(result);
    const prevPlaced = this.#placed;
    const prevLen = prevPlaced.length;
    if (serverPlaced !== null) {
      this.#placed = serverPlaced;
      this.#newlyPlacedIndex = serverPlaced.length > prevLen ? serverPlaced.length - 1 : -1;
      if (serverPlaced.length > prevLen) {
        const added = serverPlaced.find((frag) => !prevPlaced.includes(frag));
        this.#newlyPlacedText = added ?? serverPlaced[serverPlaced.length - 1];
      } else {
        this.#newlyPlacedText = '';
      }
    } else if (result.accepted === true && result.duplicate_noop !== true) {
      this.#placed = [...this.#placed, submittedInput];
      this.#newlyPlacedIndex = this.#placed.length - 1;
      this.#newlyPlacedText = submittedInput;
    } else {
      this.#newlyPlacedIndex = -1;
      this.#newlyPlacedText = '';
    }
    const serverCollapsed = extractCollapsedPartial(active) ?? extractCollapsedPartial(result);
    if (serverCollapsed !== null) {
      this.#collapsedPartial = serverCollapsed;
    } else if (serverPlaced !== null || (result.accepted === true && result.duplicate_noop !== true)) {
      this.#collapsedPartial = '';
    }

    const liveRawRomaji =
      this.#engineActive && this.#n.input.value === this.#inputEngine.displayText()
        ? this.#currentRawRomaji()
        : '';
    if (liveRawRomaji) {
      this.#typed = liveRawRomaji;
    } else if (typeof result.typed === 'string') {
      this.#typed = result.typed;
    }

    const rawServerCode = extractServerFeedbackCode(result);
    this.#lowerCreditAfterAttempt(result, rawServerCode);
    const serverCode =
      rawServerCode === 'REJECT_BRANCH_CONFLICT'
        ? typeof result.locked_register === 'string' && result.locked_register.trim()
          ? 'REJECT_REGISTER_MIX'
          : 'not_matched'
        : rawServerCode;
    const nearMissHint =
      serverCode === 'REJECT_CONTRAST_NEAR_MISS' ? trimmedField(result, 'near_miss_hint') : '';

    let code = serverCode && Object.prototype.hasOwnProperty.call(FEEDBACK, serverCode) ? serverCode : '';
    if (code === 'REJECT_CONTRAST_NEAR_MISS' && !nearMissHint) code = 'not_matched';
    if (!code) {
      if (result.duplicate_noop === true) {
        code = 'already_placed';
      } else if (result.accepted === true) {
        code = 'placed';
      } else if (result.completed === true) {
        code = 'complete';
      } else if (result.given_up === true) {
        code = 'shown';
      } else if (result.accepted === false) {
        code = 'not_matched';
      } else {
        code = 'none';
      }
    }

    const isReject =
      code === 'not_matched' ||
      code === 'REJECT_UNMATCHED_TOKEN' ||
      code === 'REJECT_CONTRAST_NEAR_MISS' ||
      code === 'REJECT_ORDERING_VIOLATION' ||
      code === 'VOCAB_RECALL_ERROR' ||
      code === 'VOCAB_CONFUSABLE_NEAR_MISS' ||
      code === 'register_differs' ||
      code === 'REJECT_REGISTER_MISMATCH' ||
      code === 'register_mix' ||
      code === 'REJECT_REGISTER_MIX';

    const closing =
      result.completed === true ||
      result.given_up === true ||
      result.phase === 'complete' ||
      result.closed === true;
    if (!closing && !this.#checkTurn) {
      if (Array.isArray(result.hint_cues)) {
        const extracted = extractHintCuesAndRubies(result.hint_cues, result.hint_cues_ruby);
        this.#hints = extracted.hints;
        this.#hintRubies = extracted.rubies;
        this.#hintsExhausted = result.hints_exhausted === true;
        this.#hintNext = result.hint_next === 'part' ? 'part' : '';
      } else if (
        this.#outboxCtrl.mode === 'wasm_batch' &&
        isPlainObject(this.#activeBatchCard?.guidance)
      ) {
        this.#applyGuidanceView(this.#lookAhead());
      }
    }

    if (isPlainObject(result.off_target)) this.#resetOffTarget(result.off_target);
    else if ((isReject || code === 'REJECT_LONE_FRAGMENT' || code === 'fragment') && this.#offTarget.length > 0) {
      this.#cueStep = Math.min(MAX_CUE_STEP, this.#cueStep + 1);
    }

    if (code === 'ACCEPTED_OFF_TARGET' || code === 'NOOP_OFF_TARGET_REPEAT') {
      this.#n.input.value = '';
      this.#resetInputEngine();
      this.#typed = '';
      this.#lastRejectedInput = '';
      this.#canChallenge = false;
      this.#feedbackTextOverride = code === 'ACCEPTED_OFF_TARGET' ? this.#offTargetText() : '';
      this.#feedbackRubyOverride = null;
    } else if (result.accepted === true || code === 'placed' || code === 'SLOT_FILLED') {
      this.#n.input.value = '';
      this.#resetInputEngine();
      this.#typed = '';
      this.#lastRejectedInput = '';
      this.#canChallenge = false;
      this.#clearFeedbackOverride();
    } else if (isReject) {
      this.#lastRejectedInput = submittedInput;
      this.#canChallenge = true;
      this.#missCount += 1;
      if (nearMissHint) {
        const hintRuby = normalizeRuby(result.near_miss_hint_ruby);
        this.#feedbackTextOverride = nearMissHint;
        this.#feedbackRubyOverride =
          hintRuby && hasReading(hintRuby) && rubyText(hintRuby).trim() === nearMissHint
            ? hintRuby
            : null;
      } else if (this.#missCount >= 3 && (code === 'not_matched' || code === 'REJECT_UNMATCHED_TOKEN')) {
        this.#feedbackTextOverride = this.#hintsExhausted
          ? 'Not placed. Your text is still here to edit. Show answer is there if you want it.'
          : this.#hintNext === 'part'
            ? 'Not placed. Your text is still here to edit. Show next part can help.'
            : 'Not placed. Your text is still here to edit. Hint can help with the next part.';
        this.#feedbackRubyOverride = null;
      } else if (this.#offTarget.length > 0 && (code === 'not_matched' || code === 'REJECT_UNMATCHED_TOKEN')) {
        this.#feedbackTextOverride = `Not placed. Your text is still here to edit. ${focusSentence(this.#focus)}`;
        this.#feedbackRubyOverride = null;
      } else if (code === 'register_differs' || code === 'REJECT_REGISTER_MISMATCH') {
        this.#feedbackTextOverride = registerMismatchText(
          trimmedField(result, 'expected_register') ||
            trimmedField(result, 'required_register') ||
            this.#requiredRegister,
          trimmedField(result, 'detected_register')
        );
        this.#feedbackRubyOverride = null;
      } else {
        this.#clearFeedbackOverride();
      }
    } else {
      this.#clearFeedbackOverride();
    }

    if (
      result.completed === true ||
      result.given_up === true ||
      result.phase === 'complete' ||
      result.closed === true
    ) {
      this.#feedbackCode = code;
      this.#enterComplete(
        result,
        result.given_up === true ? 'shown' : 'complete',
        submittedInput,
        launchPoint
      );
      return false;
    }

    const deferFeedback = result.ready_to_submit === true;
    if (!deferFeedback) {
      this.#feedbackCode = code;
    }

    this.#render({ updateFeedback: !deferFeedback });
    if (!deferFeedback) {
      this.#n.input.focus();
      if (
        !this.#checkTurn &&
        (result.accepted === true || code === 'placed' || code === 'SLOT_FILLED') &&
        code !== 'ACCEPTED_OFF_TARGET' &&
        code !== 'BEGIN_PRACTICE'
      ) {
        this.#playAcceptedPart(submittedInput || this.#newlyPlacedText, launchPoint);
      }
    }
    return deferFeedback;
  }

  async #finalizeSubmit(gen) {
    if (this.#inFlight || !this.#transport) return;
    const requestId = this.#requestIdFor('attempt.submit', 'finalize');
    this.#setBusy(true);
    try {
      const outcome = await this.#rpc(
        'attempt.submit',
        {
          request_id: requestId,
          session_rev: this.#sessionRev,
          session_id: this.#sessionId,
        },
        gen
      );
      if (outcome.stale) return;
      const { response } = outcome;
      if (response.error) {
        await this.#handleRpcError(response.error, gen);
        return;
      }
      this.#retryState = null;
      const result = isPlainObject(response.result) ? response.result : {};
      if (Number.isFinite(result.session_rev)) {
        this.#sessionRev = result.session_rev;
      }
      this.#syncActivityMeta(result, null);
      this.#syncProgress(result);
      if (result.completed === true || result.phase === 'complete') {
        this.#enterComplete(result, 'complete');
      } else {
        const serverCode = extractServerFeedbackCode(result);
        this.#setFeedback(
          serverCode && Object.prototype.hasOwnProperty.call(FEEDBACK, serverCode)
            ? serverCode
            : 'placed'
        );
        this.#render();
        this.#n.input.focus();
      }
    } catch {
      if (gen !== this.#connectionGen) return;
      this.#setFeedback('offline');
      this.#render();
      this.#n.input.focus();
    } finally {
      if (gen === this.#connectionGen) {
        this.#setBusy(false);
      }
    }
  }

  #enterComplete(result, closedAs, submittedInput = '', launchPoint = null) {
    const wasComplete = this.#phase === 'complete';
    // A check closes a question on its first wrong answer, and also marks down a sentence that was
    // finished in pieces, so `completed` alone does not mean the answer was right.
    const notPassed = this.#checkTurn && closedAs === 'complete' && result.accepted !== true;
    const partial = extractCollapsedPartial(result) ?? '';
    const missed = notPassed && (partial === '' || partial.includes('___'));
    const feedbackCode = missed ? 'check_missed' : notPassed ? 'check_pieces' : closedAs;
    this.#scoreDelta = Number.isFinite(result.score_delta) ? result.score_delta : 0;
    this.#inFlight = false;
    this.#n.section.setAttribute('aria-busy', 'false');
    this.#phase = 'complete';
    this.#openPanel = null;
    const reward =
      closedAs !== 'challenged' && !this.#checkTurn && isPlainObject(result.turn_reward)
        ? result.turn_reward
        : null;
    this.#turnReward = reward;
    this.#turnRewardRendered = false;
    this.#closedAtMs = Date.now();
    this.#closedCardSeq += 1;
    if (
      closedAs !== 'challenged' &&
      !this.#checkTurn &&
      !reward &&
      this.#outboxCtrl.mode === 'wasm_batch' &&
      this.#cardBatchMeta
    ) {
      this.#pendingRewardTarget = {
        seq: this.#closedCardSeq,
        batchId: this.#cardBatchMeta.batchId,
        cardIdx: this.#cardBatchMeta.cardIdx,
        promptId: this.#cardBatchMeta.promptId,
        from: launchPoint,
        closedAt: this.#closedAtMs,
      };
    } else {
      this.#pendingRewardTarget = null;
    }
    // Only a correct answer moves on by itself; `Shown.` waits so the answer can be read.
    const autoAdvance = feedbackCode === 'complete';
    const compare = this.#offTarget.length > 0;
    if (autoAdvance) {
      this.#n.input.value = '';
      this.#resetInputEngine();
      this.#typed = '';
      this.#startAdvance(compare, reward ? rewardPauseMs(reward) : COMPLETE_BEAT_MS);
    }
    this.#setFeedback(feedbackCode, autoAdvance && compare ? "That's the one." : '');
    this.#preservedDraft = missed ? submittedInput : '';
    this.#preservedDraftTyped = '';
    const doneCollapsed = extractCollapsedPartial(result);
    if (doneCollapsed !== null) {
      this.#collapsedPartial = doneCollapsed;
    }
    this.#placed = extractPlacedFragments(result) ?? this.#placed;
    this.#placedRuby = extractPlacedRuby(result) ?? this.#placedRuby;
    this.#newlyPlacedIndex = -1;
    this.#newlyPlacedText = '';
    if (!this.#teaching && !this.#checkTurn && isPlainObject(result.teaching)) {
      this.#teaching = extractTeaching(result.teaching);
      this.#askText = this.#promptText;
    }
    // Glosses describe the listed answer, so they fit only a sentence that matches it.
    const answerRuby = normalizeRuby(result.answer_ruby);
    const words = answerRuby && extractGlossWords(result.answer_glosses, answerRuby);
    const sentence = this.#collapsedPartial || this.#placed.join('');
    const finished = rubyText(annotatePlaced(sentence, this.#placedRuby));
    const matches = stripJpPunctuation(finished) === stripJpPunctuation(rubyText(answerRuby ?? []));
    this.#sofarWords = matches ? words : null;
    const knownRuby = [
      this.#teaching?.targetRuby,
      normalizeRuby(result.answer_ruby),
      ...this.#placedRuby.map(({ segments }) => segments),
    ].filter(Boolean);
    // After a miss `completed_sentence` is only the part that was placed, not an answer.
    const closure = missed
      ? {
          ...result,
          completed_sentence: '',
          accepted_answer:
            trimmedField(result, 'accepted_answer') ||
            rubyText(normalizeRuby(result.answer_ruby) ?? []) ||
            trimmedField(result, 'canonical_display'),
        }
      : result;
    this.#results = extractClosureResults(closure, knownRuby);
    if (compare && this.#results[0]?.label === 'One way to say it') {
      const showAltNotes = closedAs === 'shown' || (closedAs === 'complete' && !notPassed);
      const serverNotes =
        showAltNotes && Array.isArray(result.off_target_notes) ? result.off_target_notes : null;
      const batchCard =
        showAltNotes && !serverNotes && this.#outboxCtrl.mode === 'wasm_batch'
          ? this.#activeBatchCard
          : null;
      const words = this.#offTarget.map(({ text, key }, idx) => {
        if (!showAltNotes) return { text, ops: null };
        if (serverNotes) {
          const entry =
            (isPlainObject(serverNotes[idx]) && serverNotes[idx].text === text
              ? serverNotes[idx]
              : null) ?? serverNotes.find((e) => isPlainObject(e) && e.text === text);
          const note =
            isPlainObject(entry) && typeof entry.note === 'string' ? entry.note.trim() : '';
          const rawRuby = note ? normalizeRuby(entry.note_ruby) : null;
          const noteRuby =
            rawRuby && hasReading(rawRuby) && rubyText(rawRuby).trim() === note ? rawRuby : null;
          return {
            text,
            ops: null,
            ...(note ? { note } : {}),
            ...(noteRuby ? { noteRuby } : {}),
          };
        }
        if (batchCard) {
          const resolved = findOffTargetNote(batchCard, key);
          if (resolved) {
            return {
              text,
              ops: null,
              note: resolved.note,
              ...(resolved.noteRuby ? { noteRuby: resolved.noteRuby } : {}),
            };
          }
        }
        return { text, ops: null };
      });
      this.#results[0].label = 'What it was after';
      this.#results.splice(1, 0, { label: 'Also works', tries: words });
      this.#closedAltNotes = showAltNotes ? words : null;
    } else {
      this.#closedAltNotes = null;
    }
    // The miss is already recorded. A check measures what is known, so it does not drill.
    this.#endEcho();
    if (closedAs === 'shown' && !this.#checkTurn) {
      this.#echoTargets = extractEchoTargets(result, this.#requiredRegister);
      if (this.#echoTargets) this.#clearInput();
    }
    this.#render();
    if (reward && !wasComplete) {
      this.#playTurnReward(reward, launchPoint ?? this.#typedPoint());
    }
    if (autoAdvance || this.#echoTargets) {
      this.#n.input.focus();
    } else {
      this.#n.next.focus();
    }
    if (!wasComplete) {
      this.#emit('kg-item-closed');
    }
  }

  #lookAhead() {
    const card = this.#activeBatchCard;
    if (!card || !isPlainObject(card.guidance) || !this.#hasValidWasmBridge()) return null;
    const res = this.#wasmBridge.gradeCard({
      lattice: card.lattice,
      slot_host_partials: Array.isArray(card.slot_host_partials) ? card.slot_host_partials : [],
      sentence_alternatives: Array.isArray(card.sentence_alternatives)
        ? card.sentence_alternatives
        : [],
      near_miss_hints: {},
      deal_mode: card.deal_mode || 'practice',
      srs_update_eligible: card.srs_update_eligible !== false,
      in_teach_card: false,
      convert_romaji: card.fixture_kind !== 'symbolic_fixture',
      history: this.#cardHistory,
      action: { kind: 'challenge_unseen_alt' },
    });
    const open = new Set(res.adjudication_ticket?.open_slots ?? []);
    return walkGuidance(card.guidance, open, res.placed_fragments, this.#shownCues);
  }

  #applyGuidanceView(walk) {
    if (!walk) return;
    const card = this.#activeBatchCard;
    const hintObjs = Array.isArray(card?.hints) ? card.hints : [];
    const lessonHint = hintObjs[0];
    const rawCues = [];
    const rawRubies = [];
    for (const item of walk.live) {
      if (item.kind === 'lesson') {
        rawCues.push(isPlainObject(lessonHint) ? lessonHint.text : lessonHint);
        rawRubies.push(isPlainObject(lessonHint) ? lessonHint.ruby : null);
      } else {
        rawCues.push(item.text);
        rawRubies.push(item.ruby ?? null);
      }
    }
    const extracted = extractHintCuesAndRubies(rawCues, rawRubies);
    this.#hints = extracted.hints;
    this.#hintRubies = extracted.rubies;
    this.#hintsExhausted = walk.next === null;
    this.#hintNext = walk.next?.kind === 'part' ? 'part' : '';
  }

  #hintLabel() {
    return this.#hintNext === 'part' || this.#hints.some((c) => c.startsWith('Type this next: '))
      ? 'Show next part'
      : 'Hint';
  }

  #keepRejectedExplanation() {
    return (
      EXPLAINED_REJECT_CODES.has(this.#feedbackCode) &&
      Boolean(this.#lastRejectedInput) &&
      this.#n.input.value.trim() === this.#lastRejectedInput
    );
  }

  async #handleHintRequest() {
    if (this.#inFlight || !this.#transport || !this.#canAnswer() || this.#hintsExhausted) {
      return;
    }
    if (this.#checkTurn) return;
    // With the Teach card up the turn already counts as "with help", so there is nothing to confirm.
    if (!this.#hintsConfirmed && !this.#teaching) {
      this.#openPanel = 'hint-confirm';
      this.#renderPanel(true);
      return;
    }
    await this.#sendHint();
  }

  async #sendHint() {
    if (this.#inFlight || !this.#transport || !this.#canAnswer()) return;
    this.#openPanel = null;

    if (
      this.#outboxCtrl.mode === 'wasm_batch' &&
      this.#activeBatchCard &&
      this.#cardBatchMeta &&
      this.#hasValidWasmBridge()
    ) {
      const card = this.#activeBatchCard;
      const meta = this.#cardBatchMeta;
      if (this.#phase === 'teaching') {
        this.#cardHistory.push({ kind: 'submit', input: '' });
        this.#outboxCtrl.enqueueAction({
          action_request_id: newUuid(),
          batch_id: meta.batchId,
          card_idx: meta.cardIdx,
          prompt_id: meta.promptId,
          method: 'attempt.submit',
        });
        this.#phase = 'working';
      }
      if (card.activity_channel === 'vocab_standalone') {
        const cues = Array.isArray(card.hints) ? card.hints : [];
        if (this.#cardVocabHintsUsed < cues.length) {
          const cue = String(cues[this.#cardVocabHintsUsed] || '').trim();
          this.#cardVocabHintsUsed += 1;
          this.#lowerCredit(ASSISTED_CREDIT_BPS);
          if (cue) {
            this.#hints = [...this.#hints, cue];
            this.#hintRubies = [...this.#hintRubies, null];
          }
          this.#hintsExhausted = this.#cardVocabHintsUsed >= cues.length;
          if (!this.#keepRejectedExplanation()) this.#setFeedback('none');
        } else {
          this.#hintsExhausted = true;
          this.#setFeedback('no_more_hints');
          this.#render();
          this.#n.input.focus();
          return;
        }
      } else if (isPlainObject(card.guidance)) {
        const walkBefore = this.#lookAhead();
        if (!walkBefore?.next) {
          this.#hintsExhausted = true;
          this.#hintNext = '';
          this.#setFeedback('no_more_hints');
          this.#render();
          this.#n.input.focus();
          return;
        }
        const slotIds = walkBefore.next.slot_id ? [walkBefore.next.slot_id] : [];
        const res = this.#wasmBridge.gradeCard({
          lattice: card.lattice,
          slot_host_partials: Array.isArray(card.slot_host_partials) ? card.slot_host_partials : [],
          sentence_alternatives: Array.isArray(card.sentence_alternatives)
            ? card.sentence_alternatives
            : [],
          near_miss_hints: isPlainObject(card.near_miss_hints) ? card.near_miss_hints : {},
          deal_mode: card.deal_mode || 'practice',
          srs_update_eligible: card.srs_update_eligible !== false,
          in_teach_card: false,
          convert_romaji: card.fixture_kind !== 'symbolic_fixture',
          history: this.#cardHistory,
          action: { kind: 'hint', slot_ids: slotIds },
        });
        this.#cardHistory.push({ kind: 'hint', slot_ids: slotIds });
        this.#shownCues.add(walkBefore.next.key);
        if (res.accepted) this.#lowerCredit(ASSISTED_CREDIT_BPS);
        this.#applyGuidanceView(this.#lookAhead());
        if (!this.#keepRejectedExplanation()) this.#setFeedback('none');
      } else {
        const hintObjs = Array.isArray(card.hints) ? card.hints : [];
        if (hintObjs.length > 0 && this.#hints.length === 0) {
          const res = this.#wasmBridge.gradeCard({
            lattice: card.lattice,
            slot_host_partials: Array.isArray(card.slot_host_partials) ? card.slot_host_partials : [],
            sentence_alternatives: Array.isArray(card.sentence_alternatives)
              ? card.sentence_alternatives
              : [],
            near_miss_hints: isPlainObject(card.near_miss_hints) ? card.near_miss_hints : {},
            deal_mode: card.deal_mode || 'practice',
            srs_update_eligible: card.srs_update_eligible !== false,
            in_teach_card: false,
            convert_romaji: card.fixture_kind !== 'symbolic_fixture',
            history: this.#cardHistory,
            action: { kind: 'hint', slot_ids: [] },
          });
          this.#cardHistory.push({ kind: 'hint', slot_ids: [] });
          if (res.accepted) this.#lowerCredit(ASSISTED_CREDIT_BPS);
          if (res.accepted) {
            const rawCues = hintObjs.map((h) => (isPlainObject(h) ? h.text : h));
            const rawRubies = hintObjs.map((h) => (isPlainObject(h) ? h.ruby : null));
            const extracted = extractHintCuesAndRubies(rawCues, rawRubies);
            this.#hints = extracted.hints;
            this.#hintRubies = extracted.rubies;
            this.#hintsExhausted = true;
            if (!this.#keepRejectedExplanation()) this.#setFeedback('none');
          } else {
            this.#hintsExhausted = true;
            this.#setFeedback('no_more_hints');
          }
        } else {
          this.#hintsExhausted = true;
          this.#setFeedback('no_more_hints');
          this.#render();
          this.#n.input.focus();
          return;
        }
      }
      this.#invalidateTail('hint');
      this.#outboxCtrl.enqueueAction({
        action_request_id: newUuid(),
        batch_id: meta.batchId,
        card_idx: meta.cardIdx,
        prompt_id: meta.promptId,
        method: 'session.hint',
      });
      this.#render();
      this.#n.input.focus();
      void this.#persistOutbox();
      this.#scheduleFlush(0);
      return;
    }

    const gen = this.#connectionGen;
    this.#setBusy(true);
    try {
      if (this.#phase === 'teaching' && !(await this.#leaveTeachStage(gen))) return;
      const requestId = this.#requestIdFor('session.hint', String(this.#hints.length));
      const outcome = await this.#rpc(
        'session.hint',
        {
          request_id: requestId,
          session_rev: this.#sessionRev,
          session_id: this.#sessionId,
        },
        gen
      );
      if (outcome.stale) return;
      const { response } = outcome;
      if (response.error) {
        await this.#handleRpcError(response.error, gen);
        return;
      }
      this.#retryState = null;
      const result = isPlainObject(response.result) ? response.result : {};
      if (Number.isFinite(result.session_rev)) {
        this.#sessionRev = result.session_rev;
      }
      this.#syncActivityMeta(result, null);
      this.#syncProgress(result);
      if (result.hint_applied === true) this.#lowerCredit(ASSISTED_CREDIT_BPS);
      const hintCode = extractServerFeedbackCode(result);
      const noMoreHints =
        hintCode === 'NOOP_NO_MORE_HINTS' ||
        hintCode === 'NO_MORE_HINTS' ||
        result.cue_code === 'NO_MORE_HINTS' ||
        result.hint_applied === false;
      const cues = Array.isArray(result.hint_cues)
        ? result.hint_cues
        : Array.isArray(result.active_prompt?.hint_cues)
          ? result.active_prompt.hint_cues
          : null;
      const cueRubies = Array.isArray(result.hint_cues_ruby)
        ? result.hint_cues_ruby
        : Array.isArray(result.active_prompt?.hint_cues_ruby)
          ? result.active_prompt.hint_cues_ruby
          : null;
      this.#hintNext = result.hint_next === 'part' ? 'part' : '';
      if (noMoreHints) {
        if (cues) {
          const extracted = extractHintCuesAndRubies(cues, cueRubies);
          this.#hints = extracted.hints;
          this.#hintRubies = extracted.rubies;
        }
        this.#hintsExhausted = true;
        this.#setFeedback('no_more_hints');
      } else if (cues) {
        const extracted = extractHintCuesAndRubies(cues, cueRubies);
        this.#hints = extracted.hints;
        this.#hintRubies = extracted.rubies;
        this.#hintsExhausted = result.hints_exhausted === true;
        if (!this.#keepRejectedExplanation()) this.#setFeedback('none');
      } else if (typeof result.hint_text === 'string' && result.hint_text.trim()) {
        const hintText = result.hint_text.trim();
        const hintRuby = normalizeRuby(result.hint_ruby);
        this.#hints = [...this.#hints, hintText];
        this.#hintRubies = [
          ...this.#hintRubies,
          hintRuby && rubyText(hintRuby).trim() === hintText ? hintRuby : null,
        ];
        this.#hintsExhausted = result.hints_exhausted === true;
        if (!this.#keepRejectedExplanation()) this.#setFeedback('none');
      } else if (Number.isFinite(result.hint_level)) {
        const label = `Hint ${Number(result.hint_level)}`;
        this.#hints = [...this.#hints, label];
        this.#hintRubies = [...this.#hintRubies, null];
        if (!this.#keepRejectedExplanation()) this.#setFeedback('none');
      }
      this.#render();
      this.#n.input.focus();
    } catch {
      if (gen !== this.#connectionGen) return;
      this.#setFeedback('offline');
      this.#render();
    } finally {
      if (gen === this.#connectionGen) {
        this.#setBusy(false);
      }
    }
  }

  /** The server gives hints only after practice begins; the card and any typed text stay put. */
  async #leaveTeachStage(gen) {
    const requestId = this.#requestIdFor('attempt.submit', 'begin');
    const outcome = await this.#rpc(
      'attempt.submit',
      {
        request_id: requestId,
        session_rev: this.#sessionRev,
        session_id: this.#sessionId,
      },
      gen
    );
    if (outcome.stale) return false;
    const { response } = outcome;
    if (response.error) {
      await this.#handleRpcError(response.error, gen);
      return false;
    }
    this.#retryState = null;
    if (Number.isFinite(response.result?.session_rev)) {
      this.#sessionRev = response.result.session_rev;
    }
    this.#phase = 'working';
    return true;
  }

  async #handleGiveUp() {
    if (this.#inFlight || !this.#transport || !this.#canAnswer()) return;
    this.#openPanel = null;

    if (
      this.#outboxCtrl.mode === 'wasm_batch' &&
      this.#activeBatchCard &&
      this.#cardBatchMeta &&
      this.#hasValidWasmBridge()
    ) {
      const card = this.#activeBatchCard;
      const meta = this.#cardBatchMeta;
      let synthResult;
      if (card.activity_channel === 'vocab_standalone') {
        synthResult = {
          accepted: false,
          completed: true,
          given_up: true,
          status: 'given_up',
          feedback_code: 'ATTEMPT_GIVEN_UP',
          score_delta: 0,
          accepted_answer: card.accepted_answer,
          answer_ruby: card.answer_ruby,
          answer_glosses: card.answer_glosses,
          canonical_reading: card.canonical_reading,
        };
      } else {
        const res = this.#wasmBridge.gradeCard({
          lattice: card.lattice,
          slot_host_partials: Array.isArray(card.slot_host_partials) ? card.slot_host_partials : [],
          sentence_alternatives: Array.isArray(card.sentence_alternatives)
            ? card.sentence_alternatives
            : [],
          near_miss_hints: isPlainObject(card.near_miss_hints) ? card.near_miss_hints : {},
          deal_mode: card.deal_mode || 'practice',
          srs_update_eligible: card.srs_update_eligible !== false,
          in_teach_card: this.#phase === 'teaching',
          convert_romaji: card.fixture_kind !== 'symbolic_fixture',
          history: this.#cardHistory,
          action: { kind: 'give_up', answer_revealed: true },
        });
        this.#cardHistory.push({ kind: 'give_up', answer_revealed: true });
        synthResult = {
          accepted: false,
          completed: true,
          given_up: true,
          status: 'given_up',
          feedback_code: 'ATTEMPT_GIVEN_UP',
          placed_fragments: res.placed_fragments,
          collapsed_partial: res.collapsed_partial,
          completed_sentence: res.completed_sentence,
          score_delta: 0,
          accepted_answer: card.accepted_answer,
          answer_ruby: card.answer_ruby,
          answer_glosses: card.answer_glosses,
          sentence_alternatives: card.sentence_alternatives,
        };
        const nearMissHintRuby = findNearMissHintRuby(card, res.near_miss_hint);
        if (nearMissHintRuby) synthResult.near_miss_hint_ruby = nearMissHintRuby;
        const placedRuby = this.#placedRubyForCard(card, res.placed_fragments);
        if (placedRuby) synthResult.placed_fragments_ruby = placedRuby;
      }
      const diffs = this.#buildAttemptDiffs(card);
      if (diffs.length > 0) synthResult.attempt_diffs = diffs;

      this.#invalidateTail('give_up');
      this.#outboxCtrl.enqueueAction({
        action_request_id: newUuid(),
        batch_id: meta.batchId,
        card_idx: meta.cardIdx,
        prompt_id: meta.promptId,
        method: 'session.give_up',
      });
      this.#enterComplete(synthResult, 'shown');
      void this.#persistOutbox();
      this.#scheduleFlush(0);
      return;
    }

    const gen = this.#connectionGen;
    const requestId = this.#requestIdFor('session.give_up', '');
    this.#setBusy(true);
    try {
      const outcome = await this.#rpc(
        'session.give_up',
        {
          request_id: requestId,
          session_rev: this.#sessionRev,
          session_id: this.#sessionId,
        },
        gen
      );
      if (outcome.stale) return;
      const { response } = outcome;
      if (response.error) {
        await this.#handleRpcError(response.error, gen);
        return;
      }
      this.#retryState = null;
      const result = isPlainObject(response.result) ? response.result : {};
      if (Number.isFinite(result.session_rev)) {
        this.#sessionRev = result.session_rev;
      }
      this.#syncActivityMeta(result, null);
      this.#syncProgress(result);
      this.#enterComplete(result, 'shown');
    } catch {
      if (gen !== this.#connectionGen) return;
      this.#setFeedback('offline');
      this.#render();
    } finally {
      if (gen === this.#connectionGen) {
        this.#setBusy(false);
      }
    }
  }

  /** Raises today's new-item limit, then deals from it unless that would drop work in progress. */
  async #handleBoost() {
    if (this.#inFlight || this.#advancing || !this.#transport || !this.#showsPacing()) return;
    this.#openPanel = null;
    const gen = this.#connectionGen;
    if (this.#outboxCtrl.mode === 'wasm_batch') {
      this.#setBusy(true);
      const flushed = await this.#flushOutboxBarrier(gen);
      if (gen !== this.#connectionGen) return;
      if (!flushed) {
        this.#setBusy(false);
        this.#setFeedback('offline');
        this.#render();
        return;
      }
      this.#invalidateTail('boost_daily_new');
    }
    const requestId = this.#requestIdFor('profile.boost_daily_new', String(BOOST_DELTA));
    this.#setBusy(true);
    let boosted = false;
    try {
      const outcome = await this.#rpc(
        'profile.boost_daily_new',
        {
          request_id: requestId,
          session_rev: this.#sessionRev,
          session_id: this.#sessionId,
          delta: BOOST_DELTA,
        },
        gen
      );
      if (outcome.stale) return;
      const { response } = outcome;
      if (response.error) {
        await this.#handleRpcError(response.error, gen);
      } else {
        this.#retryState = null;
        const result = isPlainObject(response.result) ? response.result : {};
        if (Number.isFinite(result.session_rev)) {
          this.#sessionRev = result.session_rev;
        }
        this.#syncProgress(result);
        boosted = true;
      }
    } catch {
      if (gen !== this.#connectionGen) return;
      this.#setFeedback('offline');
      this.#render();
    } finally {
      if (gen === this.#connectionGen) {
        this.#setBusy(false);
      }
    }
    if (gen !== this.#connectionGen) return;
    if (boosted) {
      if (this.#isPartway()) {
        this.#setFeedback('boosted');
        this.#render();
      } else {
        await this.#handleNext(true);
        if (gen !== this.#connectionGen) return;
      }
    }
    // The pressed button was disabled while busy, which drops focus.
    if (this.#root.activeElement !== null) return;
    if (!boosted && this.#showsPacing()) {
      this.#n.boost.focus();
    } else {
      this.#focusCurrent();
    }
  }

  #openCheckPanel() {
    if (this.#inFlight || this.#advancing) return;
    this.#openPanel = 'check-confirm';
    this.#renderPanel(true);
  }

  /** Sends one check request. Returns its result, or null once any failure has been shown. */
  async #sendCheck(method, requestId, extra = {}) {
    this.#openPanel = null;
    this.#renderPanel();
    const gen = this.#connectionGen;
    this.#setBusy(true);
    try {
      const outcome = await this.#rpc(
        method,
        {
          request_id: requestId,
          session_rev: this.#sessionRev,
          session_id: this.#sessionId,
          ...extra,
        },
        gen
      );
      if (outcome.stale) return null;
      const { response } = outcome;
      if (response.error) {
        // The server asks for this only when a repeat could follow a lot of practice.
        if (String(response.error.message ?? '').includes('confirm_rerun')) {
          this.#retryState = null;
          this.#openPanel = 'check-rerun';
        } else {
          await this.#handleRpcError(response.error, gen);
        }
        return null;
      }
      this.#retryState = null;
      const result = isPlainObject(response.result) ? response.result : {};
      if (Number.isFinite(result.session_rev)) {
        this.#sessionRev = result.session_rev;
      }
      return result;
    } catch {
      if (gen !== this.#connectionGen) return null;
      this.#setFeedback('offline');
      this.#render();
      return null;
    } finally {
      if (gen === this.#connectionGen) {
        this.#setBusy(false);
      }
    }
  }

  async #handleStartCheck(rerun = false) {
    if (this.#inFlight || this.#advancing || !this.#transport || this.#checkActive) return;
    const gen = this.#connectionGen;
    if (this.#outboxCtrl.mode === 'wasm_batch') {
      this.#setBusy(true);
      const flushed = await this.#flushOutboxBarrier(gen);
      if (gen !== this.#connectionGen) return;
      if (!flushed) {
        this.#setBusy(false);
        this.#setFeedback('offline');
        this.#render();
        this.#focusCurrent();
        return;
      }
      this.#invalidateTail('placement', true);
      this.#activeBatchCard = null;
      this.#cardBatchMeta = null;
    }
    const requestId = this.#requestIdFor('placement.start', rerun ? 'rerun' : '');
    const result = await this.#sendCheck(
      'placement.start',
      requestId,
      rerun ? { confirm_rerun: true } : {}
    );
    if (gen !== this.#connectionGen) return;
    if (!result) {
      if (this.#openPanel === 'check-rerun') this.#renderPanel(true);
      else this.#focusCurrent();
      return;
    }
    this.#n.input.value = '';
    this.#resetInputEngine();
    if (isPlainObject(result.prompt)) {
      this.#applyNewPrompt(result, result.prompt, 'none');
      this.#n.input.focus();
      return;
    }
    this.#syncProgress(result);
    this.#leaveTurn();
    await this.#handleNext(true);
    if (gen === this.#connectionGen) this.#focusCurrent();
  }

  async #handleExitCheck() {
    if (this.#inFlight || this.#advancing || !this.#transport || !this.#checkActive) return;
    const gen = this.#connectionGen;
    const requestId = this.#requestIdFor('placement.exit', '');
    const result = await this.#sendCheck('placement.exit', requestId);
    if (gen !== this.#connectionGen) return;
    if (result) {
      this.#invalidateTail('placement', false);
      this.#activeBatchCard = null;
      this.#cardBatchMeta = null;
      this.#syncProgress(result);
      this.#n.input.value = '';
      this.#resetInputEngine();
      this.#leaveTurn();
      await this.#handleNext(true);
      if (gen !== this.#connectionGen) return;
    }
    this.#focusCurrent();
  }

  async #handleDismissOffer() {
    if (this.#inFlight || this.#advancing || !this.#transport || !this.#showsOffer()) return;
    const gen = this.#connectionGen;
    const requestId = this.#requestIdFor('placement.dismiss_offer', '');
    const result = await this.#sendCheck('placement.dismiss_offer', requestId);
    if (gen !== this.#connectionGen) return;
    if (result) {
      // The daily-goal note belongs to the item on screen, so only the offer is taken from this reply.
      this.#pacing = { ...this.#pacing, placement_offer: false };
      this.#render();
    }
    this.#focusCurrent();
  }

  /** The server has closed the item. If the next one fails to load, `Next` can retry. */
  #leaveTurn(feedbackCode = 'none') {
    this.#endEcho();
    this.#turnReward = null;
    this.#turnRewardRendered = false;
    this.#pendingRewardTarget = null;
    this.#checkTurn = false;
    this.#phase = 'complete';
    this.#resetOffTarget(null);
    this.#promptText = '';
    this.#sceneText = '';
    this.#registerText = '';
    this.#askText = '';
    this.#teaching = null;
    this.#support = [];
    this.#hints = [];
    this.#hintRubies = [];
    this.#hintNext = '';
    this.#shownCues.clear();
    this.#scoreDelta = 0;
    this.#placed = [];
    this.#placedRuby = [];
    this.#collapsedPartial = '';
    this.#results = [];
    this.#sofarWords = null;
    this.#canChallenge = false;
    this.#setFeedback(feedbackCode);
    this.#render();
  }

  /**
   * Shows the result of an answer whose reply was lost after the server had closed the item. The
   * server answers a repeated `request_id` with the original reply and grades nothing twice.
   * Returns false when the item was closed by something else.
   */
  async #recoverClosedTurn(gen) {
    const sent = this.#lastSent;
    if (sent?.method !== 'attempt.submit' && sent?.method !== 'session.give_up') return false;
    let outcome;
    try {
      outcome = await this.#rpc(sent.method, sent.params, gen);
    } catch {
      return false;
    }
    if (outcome.stale) return false;
    const result = isPlainObject(outcome.response.result) ? outcome.response.result : {};
    if (result.completed !== true && result.given_up !== true) return false;
    const currentRev = this.#sessionRev;
    this.#applyAttemptResult(result, sent.params.input ?? '');
    this.#sessionRev = currentRev;
    return true;
  }

  #openChallengePanel() {
    if (this.#inFlight || !this.#canChallenge || !this.#lastRejectedInput || !this.#promptRef) return;
    this.#openPanel = 'challenge-confirm';
    this.#renderPanel(true);
  }

  async #sendChallenge(shareWithReviewer) {
    if (this.#inFlight || !this.#transport || !this.#promptRef) return;
    this.#openPanel = null;
    this.#endEcho();
    const gen = this.#connectionGen;
    const disputed = this.#lastRejectedInput;

    if (
      this.#outboxCtrl.mode === 'wasm_batch' &&
      this.#activeBatchCard &&
      this.#cardBatchMeta
    ) {
      const card = this.#activeBatchCard;
      const meta = this.#cardBatchMeta;
      const action = {
        action_request_id: newUuid(),
        batch_id: meta.batchId,
        card_idx: meta.cardIdx,
        prompt_id: meta.promptId,
        method: 'feedback.submit',
        kind: 'unseen_alt_challenge',
      };
      if (shareWithReviewer && disputed) {
        action.note = disputed;
      }
      this.#invalidateTail('unseen_alt_challenge');
      this.#outboxCtrl.enqueueAction(action);
      this.#canChallenge = false;
      this.#lastRejectedInput = '';
      this.#n.input.value = '';
      this.#resetInputEngine();
      this.#typed = '';
      const synthResult = {
        abstained: true,
        score_delta: 0,
        accepted_answer: card.accepted_answer,
        answer_ruby: card.answer_ruby,
        answer_glosses: card.answer_glosses,
        canonical_reading: card.canonical_reading,
      };
      const diffs = this.#buildAttemptDiffs(card);
      if (diffs.length > 0) synthResult.attempt_diffs = diffs;
      this.#enterComplete(synthResult, 'challenged');
      void this.#persistOutbox();
      this.#scheduleFlush(0);
      return;
    }

    const key = `${shareWithReviewer ? 'share' : 'private'}:${disputed}`;
    const requestId = this.#requestIdFor('feedback.submit', key);
    const params = {
      request_id: requestId,
      session_rev: this.#sessionRev,
      session_id: this.#sessionId,
      [this.#promptRef.key]: this.#promptRef.value,
      kind: 'unseen_alt_challenge',
    };
    if (shareWithReviewer && disputed) {
      params.note = disputed;
    }
    this.#setBusy(true);
    try {
      const outcome = await this.#rpc('feedback.submit', params, gen);
      if (outcome.stale) return;
      const { response } = outcome;
      if (response.error) {
        await this.#handleRpcError(response.error, gen);
        return;
      }
      this.#retryState = null;
      this.#inFlight = false;
      this.#n.section.setAttribute('aria-busy', 'false');
      const result = isPlainObject(response.result) ? response.result : {};
      if (Number.isFinite(result.session_rev)) {
        this.#sessionRev = result.session_rev;
      }
      this.#syncActivityMeta(result, null);
      this.#syncProgress(result);
      this.#canChallenge = false;
      this.#lastRejectedInput = '';
      if (result.abstained === true) {
        this.#n.input.value = '';
        this.#resetInputEngine();
        this.#typed = '';
        this.#enterComplete(result, 'challenged');
      } else {
        this.#setFeedback('challenged');
        this.#render();
        if (this.#phase === 'complete') {
          this.#n.next.focus();
        } else {
          this.#n.input.focus();
        }
      }
    } catch {
      if (gen !== this.#connectionGen) return;
      this.#setFeedback('offline');
      this.#render();
    } finally {
      if (gen === this.#connectionGen) {
        this.#setBusy(false);
      }
    }
  }

  /** Waits for the learner to reconnect. Focus moves only if it was already inside the player. */
  #pauseOffline() {
    const hadFocus = this.#root.activeElement !== null;
    const alreadyPaused = this.#phase === 'paused';
    this.#openPanel = null;
    this.#phase = 'paused';
    this.#setFeedback('unreachable');
    this.#render();
    this.#setBusy(false);
    if (hadFocus) this.#n.resume.focus();
    if (!alreadyPaused) this.#emit('kg-paused');
  }

  async #handleResumeClick() {
    if (!this.#transport || this.#inFlight) return;
    if (this.#phase === 'teaching') {
      await this.#handleBeginPractice();
      return;
    }
    this.#connectionGen += 1;
    await this.#bootstrap(this.#connectionGen);
    if (this.#canAnswer()) {
      this.#n.input.focus();
    } else if (this.#phase === 'teaching' || this.#phase === 'paused') {
      this.#n.resume.focus();
    }
  }

  async #handleRpcError(error, gen) {
    // Recovery keeps unsent answers, and a repeat is not one.
    this.#endEcho();
    if (error.code === ERR_UNAUTHORIZED) {
      this.#resetDisconnected();
      return;
    }
    if (error.code === ERR_SESSION_REV_CONFLICT) {
      // Reload server state without discarding the learner's input buffer or auto-resending.
      this.#retryState = null;
      this.#hintsExhausted = false;
      const wasComplete = this.#phase === 'complete';
      const preservedBuffer = this.#n.input.value;
      const preservedTyped = this.#typed;
      let moveOn = false;
      this.#setFeedback('conflict');
      try {
        const resync = await this.#rpc('session.resume', this.#resumeParams(), gen);
        if (resync.stale) return;
        const result = isPlainObject(resync.response?.result) ? resync.response.result : null;
        if (result && Number.isFinite(result.session_rev)) {
          this.#sessionRev = result.session_rev;
          const resumeInfo = this.#outboxCtrl.applyResume(result, this.#hasValidWasmBridge());
          if (resumeInfo.dedupedCount > 0) {
            await this.#persistOutbox();
            if (gen !== this.#connectionGen) return;
          }
          this.#syncProgress(result);
          const active = isPlainObject(result.active_prompt) ? result.active_prompt : null;
          if (active) {
            this.#applyNewPrompt(result, active, 'conflict');
          } else {
            if (!wasComplete && (await this.#recoverClosedTurn(gen))) return;
            if (gen !== this.#connectionGen) return;
            // Unsent text waits for the learner to copy it; with none, nothing is left to read here.
            moveOn = !wasComplete && !preservedBuffer.trim();
            this.#leaveTurn(moveOn ? 'none' : 'conflict');
          }
        }
      } catch {
        if (gen !== this.#connectionGen) return;
      }
      this.#n.input.value = preservedBuffer;
      this.#typed = preservedTyped;
      const hasPreservedDraft = !this.#canAnswer() && preservedBuffer.trim().length > 0;
      this.#preservedDraft = hasPreservedDraft ? preservedBuffer : '';
      this.#preservedDraftTyped = hasPreservedDraft ? preservedTyped : '';
      this.#inFlight = false;
      this.#n.section.setAttribute('aria-busy', 'false');
      if (moveOn) this.#startAdvance();
      this.#render();
      if (this.#canAnswer() || moveOn) {
        this.#n.input.focus();
      } else if (this.#phase === 'complete') {
        this.#n.next.focus();
      } else if (this.#phase === 'teaching') {
        this.#n.resume.focus();
      }
      return;
    }
    if (error.code === ERR_BRIDGE_OR_STORE) {
      // A timed-out RPC may still have committed on `kg rpc`; resync `session_rev` cleanly.
      const prevRev = this.#sessionRev;
      const wasComplete = this.#phase === 'complete';
      const prevPlacedLen = this.#placed.length;
      const prevCollapsed = this.#collapsedPartial;
      const preservedBuffer = this.#n.input.value;
      const preservedTyped = this.#typed;
      this.#setFeedback('offline');
      let committed = false;
      let acceptedInput = false;
      try {
        const resync = await this.#rpc('session.resume', this.#resumeParams(), gen);
        if (resync.stale) return;
        if (resync.response?.error?.code === ERR_UNAUTHORIZED) {
          this.#resetDisconnected();
          return;
        }
        const result = isPlainObject(resync.response?.result) ? resync.response.result : null;
        if (result && Number.isFinite(result.session_rev)) {
          this.#sessionRev = result.session_rev;
          const resumeInfo = this.#outboxCtrl.applyResume(result, this.#hasValidWasmBridge());
          if (resumeInfo.dedupedCount > 0) {
            await this.#persistOutbox();
            if (gen !== this.#connectionGen) return;
          }
          this.#syncProgress(result);
          if (result.session_rev !== prevRev) {
            committed = true;
            this.#retryState = null;
            this.#hintsExhausted = false;
            const active = isPlainObject(result.active_prompt)
              ? result.active_prompt
              : isPlainObject(result.view?.active_prompt)
                ? result.view.active_prompt
                : null;
            if (active) {
              this.#applyNewPrompt(result, active, 'resumed');
              acceptedInput =
                this.#placed.length > prevPlacedLen || this.#collapsedPartial !== prevCollapsed;
            } else {
              if (!wasComplete && (await this.#recoverClosedTurn(gen))) return;
              if (gen !== this.#connectionGen) return;
              this.#leaveTurn(wasComplete ? 'none' : 'saved');
              acceptedInput = !wasComplete;
            }
          }
        }
      } catch {
        if (gen !== this.#connectionGen) return;
      }
      if (acceptedInput) {
        this.#n.input.value = '';
        this.#resetInputEngine();
        this.#typed = '';
        this.#preservedDraft = '';
        this.#preservedDraftTyped = '';
      } else {
        this.#n.input.value = preservedBuffer;
        this.#typed = preservedTyped;
        if (committed) {
          const hasPreservedDraft =
            !this.#canAnswer() && this.#phase !== 'complete' && preservedBuffer.trim().length > 0;
          this.#preservedDraft = hasPreservedDraft ? preservedBuffer : '';
          this.#preservedDraftTyped = hasPreservedDraft ? preservedTyped : '';
        }
      }
      this.#inFlight = false;
      this.#n.section.setAttribute('aria-busy', 'false');
      if (this.#feedbackCode === 'saved') this.#startAdvance();
      this.#render();
      if (committed && !wasComplete && this.#phase === 'complete') {
        this.#emit('kg-item-closed');
      }
      if (this.#advancing) {
        this.#n.input.focus();
        return;
      }
      if (this.#canAnswer()) {
        this.#n.input.focus();
      } else if (this.#phase === 'complete') {
        this.#n.next.focus();
      } else if (this.#phase === 'teaching') {
        this.#n.resume.focus();
      }
      return;
    }
    this.#setFeedback('offline');
    this.#render();
  }

  #closePanel(restoreFocus) {
    this.#openPanel = null;
    this.#renderPanel(false);
    if (!restoreFocus) return;
    if (this.#canAnswer() || this.#echoTargets) {
      this.#n.input.focus();
    } else if (this.#phase === 'teaching') {
      this.#n.resume.focus();
    } else if (this.#phase === 'complete') {
      this.#n.next.focus();
    }
  }

  #renderTyped() {
    const hideEcho = this.getAttribute('echo') === 'kana';
    this.#n.typed.hidden = hideEcho;
    if (hideEcho || !this.#typed) {
      this.#n.typed.replaceChildren();
      return;
    }
    if (JP_TEXT_RE.test(this.#typed)) {
      this.#n.typed.replaceChildren('Typed: ', this.#el('span', { lang: 'ja', textContent: this.#typed }));
    } else {
      this.#n.typed.replaceChildren(`Typed: ${this.#typed}`);
    }
  }

  #initialCredit(prompt, isFresh) {
    const sent = prompt.current_credit_bps;
    if (sent === FULL_CREDIT_BPS || Object.hasOwn(CREDIT_COPY, String(sent))) return sent;
    if (Number(prompt.hints_used) > 0) return ASSISTED_CREDIT_BPS;
    return isFresh ? FULL_CREDIT_BPS : null;
  }

  /** Credit only goes down. From an unknown start, only the lowest tier is certain. */
  #lowerCredit(bps) {
    if (this.#creditBps === null) {
      if (bps === ASSISTED_CREDIT_BPS) this.#creditBps = bps;
      return;
    }
    this.#creditBps = Math.min(this.#creditBps, bps);
  }

  #lowerCreditAfterAttempt(result, serverCode) {
    if (result.completed === true || result.given_up === true || result.ready_to_submit === true) return;
    if (CREDIT_MISS_CODES.has(serverCode)) {
      this.#lowerCredit(ASSISTED_CREDIT_BPS);
      return;
    }
    if (this.#activityChannel === 'vocab_standalone') return;
    const symbolic =
      result.symbolic_fixture === true || this.#activeBatchCard?.fixture_kind === 'symbolic_fixture';
    if (serverCode === 'SLOT_FILLED' || (serverCode === 'REJECT_LONE_FRAGMENT' && !symbolic)) {
      this.#lowerCredit(PARTIAL_CREDIT_BPS);
    }
  }

  #renderCredit() {
    const { credit, creditSr } = this.#n;
    const reward = this.#phase === 'complete' ? this.#turnReward : null;
    if (reward && !this.#checkTurn) {
      if (reward.card === 'one_shot') {
        credit.hidden = false;
        credit.textContent = 'In one go';
        credit.dataset.tone = 'gold';
      } else if (reward.card === 'clean_partial') {
        credit.hidden = false;
        credit.textContent = CREDIT_COPY[PARTIAL_CREDIT_BPS].text;
        delete credit.dataset.tone;
      } else {
        credit.hidden = true;
        credit.textContent = '';
        delete credit.dataset.tone;
      }
      this.#renderLive(creditSr, '', () => []);
      return;
    }
    delete credit.dataset.tone;
    const open = !this.#checkTurn && (this.#canAnswer() || this.#advancing);
    const copy = open ? CREDIT_COPY[this.#creditBps] : undefined;
    credit.hidden = !copy;
    credit.textContent = copy ? copy.text : '';
    this.#renderLive(creditSr, copy ? copy.text : '', () => (copy ? [copy.accessibleText] : []));
  }

  #withLabelNodes(text, labelsOrLabel) {
    const raw = Array.isArray(labelsOrLabel) ? labelsOrLabel : [labelsOrLabel];
    const labels = [...new Set(raw.filter(Boolean))].sort((a, b) => b.length - a.length);
    if (!labels.length || !text) return [text];
    const out = [];
    let pos = 0;
    while (pos < text.length) {
      let bestAt = -1;
      let bestLabel = '';
      for (const label of labels) {
        const at = text.indexOf(label, pos);
        if (at >= 0 && (bestAt < 0 || at < bestAt)) {
          bestAt = at;
          bestLabel = label;
        }
      }
      if (bestAt < 0) {
        out.push(text.slice(pos));
        break;
      }
      if (bestAt > pos) out.push(text.slice(pos, bestAt));
      out.push(this.#el('span', { lang: 'ja', textContent: bestLabel }));
      pos = bestAt + bestLabel.length;
    }
    return out;
  }

  #renderChips() {
    const { chips } = this.#n;
    const reward = this.#phase === 'complete' ? this.#turnReward : null;
    const items = Array.isArray(reward?.changes) ? reward.changes : [];
    const more = Number(reward?.more_supporting) || 0;
    const show = !this.#checkTurn && reward !== null && (items.length > 0 || more > 0);
    chips.hidden = !show;
    if (!show) {
      chips.replaceChildren();
      this.#turnRewardRendered = false;
      return;
    }
    const animateIn = !this.#turnRewardRendered && !this.#isReduced();
    this.#turnRewardRendered = true;
    const nodes = items.map((item) => {
      const kind = item.tier === 'back_soon' ? 'soon' : rewardIsMain(item) ? 'gold' : '';
      return this.#el('li', { className: `chip ${kind}`.trim() }, ...this.#withLabelNodes(item.text, item.label));
    });
    if (more > 0) {
      nodes.push(this.#el('li', { className: 'rest', textContent: `+${more} more` }));
    }
    chips.replaceChildren(...nodes);
    if (animateIn) {
      for (const chip of chips.children) {
        if (!chip.classList.contains('gold')) {
          this.#animate(chip, [{ opacity: 0 }, { opacity: 1 }], { duration: 160, delay: 80, fill: 'backwards' });
        }
      }
    }
  }

  #isReduced() {
    return typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  #laterFx(ms, run) {
    const id = setTimeout(() => {
      this.#fxTimers.delete(id);
      run();
    }, ms);
    this.#fxTimers.add(id);
    return id;
  }

  #animate(node, frames, options) {
    if (typeof node?.animate !== 'function') {
      if (options.remove) node.remove?.();
      return null;
    }
    const animation = node.animate(frames, options);
    this.#fxAnimations.add(animation);
    animation.onfinish = () => {
      if (options.remove) node.remove();
      this.#fxAnimations.delete(animation);
    };
    return animation;
  }

  #clearMotion() {
    for (const id of this.#fxTimers) clearTimeout(id);
    this.#fxTimers.clear();
    this.#tintTimer = 0;
    this.#dropSound();
    for (const animation of this.#fxAnimations) animation.cancel();
    this.#fxAnimations.clear();
    this.#n.fx?.replaceChildren();
    this.#n.level?.removeAttribute('data-calm');
  }

  #nextRand() {
    let x = this.#rngState | 0 || 0x6d2b79f5;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.#rngState = x;
    return (x >>> 0) / 4294967296;
  }

  #vary(amount) {
    return 1 + (this.#nextRand() * 2 - 1) * amount;
  }

  #audioOut() {
    return this.#audio && this.#audio.ctx.state === 'running' ? this.#audio : null;
  }

  #openBus(audio) {
    audio.bus = audio.ctx.createGain();
    audio.bus.connect(audio.out);
  }

  #dropSound() {
    const audio = this.#audio;
    if (!audio || !this.#audioVoices.size) return;
    const now = audio.ctx.currentTime;
    audio.bus.gain.setValueAtTime(1, now);
    audio.bus.gain.linearRampToValueAtTime(0, now + AUDIO_FADE_S);
    for (const source of this.#audioVoices) {
      try {
        source.stop(now + AUDIO_FADE_S);
      } catch {}
    }
    this.#audioVoices.clear();
    this.#openBus(audio);
  }

  #startVoice(source, envelope, at, seconds, offset) {
    this.#audioVoices.add(source);
    source.onended = () => {
      this.#audioVoices.delete(source);
      try {
        envelope.disconnect();
      } catch {}
    };
    if (offset === undefined) source.start(at);
    else source.start(at, offset);
    source.stop(at + seconds + 0.004);
  }

  #strike(ctx, at, level, seconds, attack = 0.0006) {
    const envelope = ctx.createGain();
    envelope.gain.value = 0;
    envelope.gain.setValueAtTime(0, at);
    envelope.gain.linearRampToValueAtTime(level, at + attack);
    envelope.gain.exponentialRampToValueAtTime(Math.max(0.0001, level * 0.01), at + seconds);
    envelope.gain.linearRampToValueAtTime(0, at + seconds + 0.003);
    return envelope;
  }

  #hiss(audio, at, [type, frequency, q, level, seconds]) {
    const { ctx, bus, noise } = audio;
    const source = ctx.createBufferSource();
    const filter = ctx.createBiquadFilter();
    const half = ctx.sampleRate / 2;
    const width = type === 'bandpass' ? (Math.PI / 2) * frequency / q : half - frequency;
    const envelope = this.#strike(ctx, at, level * Math.sqrt(half / Math.max(1, width)), seconds);
    source.buffer = noise;
    filter.type = type;
    filter.Q.value = q;
    filter.frequency.setValueAtTime(frequency, at);
    source.connect(filter).connect(envelope).connect(bus);
    this.#startVoice(source, envelope, at, seconds, this.#nextRand() * AUDIO_NOISE_S / 2);
  }

  #clack(audio, at, level, tune = 1) {
    const pitch = tune * this.#vary(TRAY_SOUND.spread);
    for (const [type, frequency, q, share, seconds] of TRAY_SOUND.noise) {
      this.#hiss(audio, at, [type, frequency * pitch, q, share * level, seconds * this.#vary(0.15)]);
    }
    for (const [frequency, share, seconds] of TRAY_SOUND.modes) {
      const osc = audio.ctx.createOscillator();
      const envelope = this.#strike(audio.ctx, at, share * level, seconds);
      osc.frequency.value = frequency * pitch;
      osc.connect(envelope).connect(audio.bus);
      this.#startVoice(osc, envelope, at, seconds);
    }
  }

  #playKa(level = 1, { tune = 1, flicks } = {}) {
    if (!this.#soundOn) return;
    const audio = this.#audioOut();
    if (!audio) return;
    const at = audio.ctx.currentTime + AUDIO_LEAD_S;
    const count = flicks || TRAY_SOUND.flicks;
    for (let i = 0; i < count; i += 1) {
      this.#clack(audio, at + i * 0.024, level * (i ? 0.7 : 0.85), tune * (i ? 1.18 : 1.08));
    }
  }

  #playChing(coins, { level = 1, tune = 1, delay = 0 } = {}) {
    if (!this.#soundOn) return;
    const audio = this.#audioOut();
    if (!audio) return;
    let at = audio.ctx.currentTime + AUDIO_LEAD_S + delay;
    let [gap, shrink] = TRAY_SOUND.fall;
    for (let i = 0; i < coins; i += 1) {
      this.#clack(audio, at, level * 0.88 ** i * (i ? this.#vary(0.2) : 1), tune);
      at += gap * this.#vary(0.22);
      gap *= shrink;
    }
  }

  #playLanding(step, delay = 0) {
    const { level } = REWARD_LADDER[step];
    this.#playChing(TRAY_SOUND.coins[step - 1], { level, delay });
  }

  #openAudio() {
    const Context = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!Context) return null;
    if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
      const buf = new Uint32Array(1);
      crypto.getRandomValues(buf);
      if (buf[0] !== 0) this.#rngState = buf[0];
    }
    const ctx = new Context({ latencyHint: 'interactive' });
    const out = ctx.createGain();
    out.gain.value = AUDIO_MASTER_GAIN;
    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -10;
    limiter.knee.value = 8;
    limiter.ratio.value = 6;
    limiter.attack.value = 0.002;
    limiter.release.value = 0.08;
    const halve = ctx.createGain();
    halve.gain.value = 0.5;
    const ceiling = ctx.createWaveShaper();
    ceiling.curve = Float32Array.from({ length: 2049 }, (_, i) => 0.96 * Math.tanh(((i / 1024 - 1) * 2) / 0.96));
    out.connect(limiter).connect(halve).connect(ceiling).connect(ctx.destination);
    const noise = ctx.createBuffer(1, Math.floor(ctx.sampleRate * AUDIO_NOISE_S), ctx.sampleRate);
    const data = noise.getChannelData(0);
    for (let i = 0; i < data.length; i += 1) data[i] = this.#nextRand() * 2 - 1;
    const audio = { ctx, out, noise };
    this.#openBus(audio);
    return audio;
  }

  #renderSoundButton() {
    const { sound, soundState } = this.#n;
    if (!sound || !soundState) return;
    sound.setAttribute('aria-pressed', String(this.#soundOn));
    soundState.textContent = this.#soundOn ? 'On' : 'Off';
  }

  #saveSoundPref() {
    if (!this.#outboxStore || typeof this.#outboxStore.save !== 'function') return;
    void this.#outboxStore.save(SOUND_PREFS_KEY, { soundOn: this.#soundOn }).catch(() => {});
  }

  #previewSound() {
    const audio = this.#audio;
    if (!audio) return;
    const asked = performance.now();
    audio.ctx
      .resume()
      .then(() => {
        if (this.#audio !== audio || performance.now() - asked > 1000) return;
        this.#dropSound();
        this.#playKa();
        this.#playLanding(2, AUDIO_PREVIEW_GAP_S);
      })
      .catch(() => {});
  }

  #toggleSound() {
    if (this.#soundOn) {
      const audio = this.#audio;
      this.#dropSound();
      this.#soundOn = false;
      this.#audio = null;
      this.#audioVoices.clear();
      this.#renderSoundButton();
      this.#saveSoundPref();
      if (audio) setTimeout(() => void audio.ctx.close?.(), AUDIO_FADE_S * 1000 + 40);
      return;
    }
    this.#soundOn = true;
    const audio = this.#openAudio();
    this.#audio = audio;
    this.#renderSoundButton();
    this.#saveSoundPref();
    if (audio) this.#previewSound();
  }

  #wakeAudio() {
    if (!this.#soundOn) return;
    if (!this.#audio) {
      this.#audio = this.#openAudio();
    }
    if (this.#audio && this.#audio.ctx.state !== 'running') {
      this.#audio.ctx.resume().catch(() => {});
    }
  }

  #centerOf(node) {
    const { section } = this.#n;
    if (!node?.getClientRects?.().length || !section?.getClientRects?.().length) return null;
    const box = section.getBoundingClientRect();
    const rect = node.getBoundingClientRect();
    return {
      x: rect.left + rect.width / 2 - box.left - section.clientLeft,
      y: rect.top + rect.height / 2 - box.top - section.clientTop,
    };
  }

  #typedPoint() {
    const { input, section } = this.#n;
    if (!input?.getClientRects?.().length || !section?.getClientRects?.().length) return null;
    const style = getComputedStyle(input);
    const px = (name) => parseFloat(style[name]) || 0;
    if (!this.#ruler && typeof document !== 'undefined') {
      this.#ruler = document.createElement('canvas').getContext('2d');
    }
    const box = section.getBoundingClientRect();
    const rect = input.getBoundingClientRect();
    const left = rect.left + px('borderLeftWidth') + px('paddingLeft');
    const right = rect.right - px('borderRightWidth') - px('paddingRight');
    const clamp = (x) => Math.min(right, Math.max(left, x));
    const start = left - input.scrollLeft;
    let textWidth = 0;
    if (this.#ruler && input.value) {
      this.#ruler.font = `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
      textWidth = this.#ruler.measureText(input.value).width;
    }
    const end = start + textWidth;
    return {
      x: (clamp(start) + clamp(end)) / 2 - box.left - section.clientLeft,
      y: rect.top + rect.height / 2 - box.top - section.clientTop,
    };
  }

  #placeFx(node) {
    this.#n.fx.append(node);
    return node;
  }

  #arcFrames(from, to, halfWidth, bend) {
    const { section } = this.#n;
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const side = dx < 0 ? -1 : 1;
    const edge = halfWidth + 6;
    const maxW = Math.max(edge, section.clientWidth - edge);
    const bendX = Math.min(maxW, Math.max(edge, from.x + dx / 2 + dy * bend * side)) - from.x;
    const bendY = Math.max(dy, dy / 2 - dx * bend * side);
    const landing = REWARD_FLIGHT_LAND_MS / REWARD_FLIGHT_END_MS;
    const frames = [];
    for (let i = 0; i <= REWARD_ARC_STEPS; i += 1) {
      const t = i / REWARD_ARC_STEPS;
      const p = (Math.sin((t * Math.PI) / 2) ** 2 + 1 - (1 - t) ** 2) / 2;
      const x = 2 * (1 - p) * p * bendX + p * p * dx;
      const y = 2 * (1 - p) * p * bendY + p * p * dy;
      const scale = t < 0.2 ? 0.94 + 0.5 * t : 1.04 - (0.24 * (t - 0.2)) / 0.8;
      frames.push({
        offset: t * landing,
        transform: `translate(${(from.x + x).toFixed(2)}px, ${(from.y + y).toFixed(2)}px) translate(-50%, -50%) scale(${scale.toFixed(3)})`,
        opacity: 1,
      });
    }
    frames.push({
      offset: 1,
      transform: `translate(${(from.x + dx).toFixed(2)}px, ${(from.y + dy).toFixed(2)}px) translate(-50%, -50%) scale(.7)`,
      opacity: 0,
    });
    return frames;
  }

  #launchPill(label, from, className, bend, onLand) {
    const to = this.#centerOf(this.#n.level);
    if (!from || !to) return;
    const pill = this.#placeFx(
      this.#el('span', { className }, this.#el('span', { lang: 'ja', textContent: label }))
    );
    const frames = this.#arcFrames(from, to, (pill.offsetWidth || 40) / 2, bend);
    this.#animate(pill, frames, { duration: REWARD_FLIGHT_END_MS, fill: 'forwards', remove: true });
    this.#laterFx(REWARD_FLIGHT_LAND_MS, onLand);
  }

  #tintLevel(tone) {
    const { level } = this.#n;
    if (!level) return;
    if (level.dataset.calm !== 'gold') level.dataset.calm = tone;
    clearTimeout(this.#tintTimer);
    this.#fxTimers.delete(this.#tintTimer);
    this.#tintTimer = this.#laterFx(REWARD_CALM_MS, () => level.removeAttribute('data-calm'));
  }

  #pulseLevel(scale) {
    this.#animate(
      this.#n.level,
      [
        { transform: 'scale(1)', easing: 'ease-out' },
        { transform: `scale(${scale})`, offset: 0.4, easing: 'ease-in-out' },
        { transform: 'scale(1)' },
      ],
      { duration: REWARD_PULSE_MS, composite: 'add' }
    );
  }

  #ringFx(at, className, scale, options) {
    const base = `translate(${at.x.toFixed(2)}px, ${at.y.toFixed(2)}px) translate(-50%, -50%)`;
    this.#animate(
      this.#placeFx(this.#el('span', { className })),
      [
        { transform: `${base} scale(.5)`, opacity: 1 },
        { transform: `${base} scale(${scale})`, opacity: 0 },
      ],
      { easing: 'ease-out', remove: true, ...options }
    );
  }

  #aimFx(at, degrees, distance, reach) {
    const angle = (degrees * Math.PI) / 180;
    const x = Math.cos(angle) * distance;
    const y = Math.sin(angle) * distance;
    const fit = (room) => Math.min(1, Math.max(0, room - REWARD_EDGE_PX) / reach);
    return {
      x: x * fit(x < 0 ? at.x : this.#n.section.clientWidth - at.x),
      y: y < 0 ? y * fit(at.y) : y,
    };
  }

  #sparkFrames(at, { x, y }, drop) {
    return Array.from({ length: 11 }, (_, i) => {
      const t = i / 10;
      const out = 0.3 + 0.7 * (1 - (1 - t) ** 3);
      const sx = at.x + x * out;
      const sy = at.y + y * out + drop * t * t;
      return {
        offset: t,
        transform: `translate(${sx.toFixed(2)}px, ${sy.toFixed(2)}px) translate(-50%, -50%) scale(${(1 - 0.6 * t * t).toFixed(3)})`,
        opacity: Number(Math.min(1, (1 - t) / 0.4).toFixed(3)),
      };
    });
  }

  #fireworkFx(at) {
    const base = `translate(${at.x.toFixed(2)}px, ${at.y.toFixed(2)}px) translate(-50%, -50%)`;
    this.#animate(
      this.#placeFx(this.#el('span', { className: 'glow' })),
      [
        { transform: `${base} scale(.4)`, opacity: 0 },
        { transform: `${base} scale(1)`, opacity: 1, offset: 0.25 },
        { transform: `${base} scale(1.25)`, opacity: 0 },
      ],
      { duration: 600, easing: 'ease-out', remove: true }
    );
    this.#ringFx(at, 'ring bold', 1.9, { duration: 650 });
    this.#ringFx(at, 'ring', 1.5, { duration: 650, delay: 110 });
    let nth = 0;
    for (const { count, turn, reach, drop, delay, ms } of REWARD_WAVES) {
      for (let i = 0; i < count; i += 1, nth += 1) {
        const sizeClass = `s${REWARD_SPARK_SIZE[nth % REWARD_SPARK_SIZE.length]}`;
        const tintClass = REWARD_SPARK_TINT[nth % REWARD_SPARK_TINT.length];
        const spark = this.#placeFx(this.#el('span', { className: `${tintClass} ${sizeClass}` }));
        const target = this.#aimFx(
          at,
          turn + (i * 360) / count,
          reach * REWARD_SPARK_REACH[i % REWARD_SPARK_REACH.length],
          reach
        );
        this.#animate(spark, this.#sparkFrames(at, target, drop), { duration: ms, delay, remove: true });
      }
    }
    REWARD_POPS.forEach(([degrees, distance, delay], i) => {
      const { x, y } = this.#aimFx(at, degrees, distance, distance);
      const move = `translate(${(at.x + x).toFixed(2)}px, ${(at.y + y + 6).toFixed(2)}px) translate(-50%, -50%)`;
      this.#animate(
        this.#placeFx(this.#el('span', { className: i % 2 ? 'pop pale' : 'pop' })),
        [
          { transform: `${move} scale(0)`, opacity: 0 },
          { transform: `${move} scale(1.1) rotate(20deg)`, opacity: 1, offset: 0.25 },
          { transform: `${move} scale(.5) rotate(35deg)`, opacity: 0.35, offset: 0.5 },
          { transform: `${move} scale(.9) rotate(50deg)`, opacity: 1, offset: 0.7 },
          { transform: `${move} scale(0) rotate(70deg)`, opacity: 0 },
        ],
        { duration: 640, delay, remove: true }
      );
    });
  }

  #burstFx(at, step) {
    if (!at) return;
    if (step === 3) {
      this.#fireworkFx(at);
      return;
    }
    this.#ringFx(at, 'ring bold', 1.6, { duration: REWARD_BURST_MS });
    for (let i = 0; i < 6; i += 1) {
      const angle = ((i * 60 + 30) * Math.PI) / 180;
      const x = Math.cos(angle) * 42;
      const y = Math.sin(angle) * 30;
      this.#animate(
        this.#placeFx(this.#el('span', { className: 'spark' })),
        [
          {
            transform: `translate(${(at.x + x * 0.35).toFixed(2)}px, ${(at.y + y * 0.35).toFixed(2)}px) translate(-50%, -50%) scale(1)`,
            opacity: 1,
          },
          { opacity: 1, offset: 0.5 },
          {
            transform: `translate(${(at.x + x).toFixed(2)}px, ${(at.y + y).toFixed(2)}px) translate(-50%, -50%) scale(.5)`,
            opacity: 0,
          },
        ],
        { duration: REWARD_BURST_MS, easing: 'ease-out', remove: true }
      );
    }
  }

  #flyOne(data, item, from, i) {
    const main = rewardIsMain(item);
    const step = rewardStepOf(data, item);
    const tune = AUDIO_PILL_TUNE[i % AUDIO_PILL_TUNE.length];
    this.#playKa(main ? 1 : 0.5, { tune });
    this.#launchPill(
      item.label,
      from,
      main ? REWARD_LADDER[step].pill : 'pill light',
      REWARD_ARC_BEND[i % REWARD_ARC_BEND.length],
      () => {
        if (main || step === 3) this.#playLanding(step);
        else this.#playChing(item.tier === 'nudged' ? 1 : 3, { level: item.tier === 'nudged' ? 0.4 : 0.55, tune });
        if (item === rewardRingItem(data)) this.#burstFx(this.#centerOf(this.#n.level), step);
        this.#tintLevel(main || step === 3 ? 'gold' : 'light');
        this.#pulseLevel(main || step === 3 ? REWARD_LADDER[step].pulse : REWARD_SUPPORT_PULSE);
      }
    );
  }

  #playAcceptedPart(label, from) {
    const text = (label || '').trim();
    if (!text) return;
    if (this.#isReduced() || !from || !this.#centerOf(this.#n.level)) {
      this.#playKa(0.6, { flicks: 1 });
      this.#tintLevel('light');
      return;
    }
    this.#playKa(0.6, { flicks: 1 });
    this.#launchPill(text, from, 'pill light', REWARD_ARC_BEND[0], () => this.#tintLevel('light'));
  }

  #playTurnReward(data, from) {
    const gains = rewardGainsOf(data);
    if (!gains.length) return;
    if (this.#isReduced()) {
      this.#tintLevel('gold');
      this.#playChing(rewardTopStep(data), { level: 0.8 });
      return;
    }
    const launchFrom = from ?? this.#centerOf(this.#n.input) ?? this.#centerOf(this.#n.sofar);
    if (!launchFrom || !this.#centerOf(this.#n.level)) return;
    gains.forEach((item, i) => {
      if (i === 0) this.#flyOne(data, item, launchFrom, i);
      else this.#laterFx(i * REWARD_STAGGER_MS, () => this.#flyOne(data, item, launchFrom, i));
    });
  }

  #applyFlushTurnReward(flushResult, flushedLevelUp = false) {
    const target = this.#pendingRewardTarget;
    if (!target || this.#phase !== 'complete') return;
    const results = Array.isArray(flushResult?.action_results) ? flushResult.action_results : [];
    const matched = results.find(
      (r) =>
        r &&
        r.skipped_duplicate !== true &&
        r.batch_id === target.batchId &&
        r.card_idx === target.cardIdx &&
        r.prompt_id === target.promptId &&
        isPlainObject(r.view) &&
        r.view.turn_reward !== undefined
    );
    const reward = isPlainObject(matched?.view?.turn_reward) ? matched.view.turn_reward : null;
    const wantLongPause =
      flushedLevelUp ||
      (!this.#levelUpText && reward !== null && rewardPauseMs(reward) > COMPLETE_BEAT_MS);
    if (
      this.#advancing &&
      wantLongPause &&
      !this.#offTarget.length &&
      !this.#tipAnchor?.matches('.gloss, .level')
    ) {
      const elapsed = Math.max(0, Date.now() - target.closedAt);
      const remaining = Math.max(0, LEVEL_UP_BEAT_MS - elapsed);
      this.#scheduleAdvance(remaining);
    }
    if (!matched) return;
    this.#pendingRewardTarget = null;
    if (!reward) return;
    this.#turnReward = reward;
    this.#turnRewardRendered = false;
    this.#render({ updateFeedback: this.#feedbackCode !== 'practiced' });
    this.#playTurnReward(reward, target.from);
  }

  #renderDraft() {
    const showDraft =
      !this.#canAnswer() &&
      this.#phase !== 'disconnected' &&
      this.#phase !== 'paused' &&
      Boolean(this.#preservedDraft);
    this.#n.draft.hidden = !showDraft;
    if (!showDraft) {
      this.#n.draft.replaceChildren();
      return;
    }
    const el = this.#el.bind(this);
    const valueProps = { className: 'draft-value', textContent: this.#preservedDraft };
    if (JP_TEXT_RE.test(this.#preservedDraft)) {
      valueProps.lang = 'ja';
    }
    const kids = [
      el('p', { className: 'draft-label', textContent: 'Your answer: ' }),
      el('p', valueProps),
    ];
    const hideEcho = this.getAttribute('echo') === 'kana';
    if (
      !hideEcho &&
      this.#preservedDraftTyped &&
      this.#preservedDraftTyped !== this.#preservedDraft
    ) {
      const typedNode = JP_TEXT_RE.test(this.#preservedDraftTyped)
        ? el(
            'p',
            { className: 'typed' },
            'Typed: ',
            el('span', { lang: 'ja', textContent: this.#preservedDraftTyped })
          )
        : el('p', { className: 'typed', textContent: `Typed: ${this.#preservedDraftTyped}` });
      kids.push(typedNode);
    }
    this.#n.draft.replaceChildren(...kids);
  }

  #renderActionStates() {
    const busy = this.#inFlight || this.#advancing;
    this.#n.next.disabled = busy;
    this.#n.resume.disabled = busy;
    this.#n.hint.disabled = busy || this.#hintsExhausted;
    this.#n.show.disabled = busy;
    this.#n.moveOn.disabled = busy;
    this.#n.challenge.disabled = busy;
    // Boosting would drop the saved request ID that a pending finalize must reuse.
    const locked = busy || this.#hasPendingFinalize();
    this.#n.boost.disabled = locked;
    this.#n.checkExit.disabled = locked;
    this.#n.offerStart.disabled = locked;
    this.#n.offerDismiss.disabled = locked;
  }

  #renderPanel(focusFirst = false) {
    const panel = this.#n.panel;
    const el = this.#el.bind(this);
    if (!this.#openPanel) {
      panel.hidden = true;
      panel.replaceChildren();
      return;
    }
    panel.hidden = false;

    if (this.#openPanel === 'menu') {
      const canHint = this.#canAnswer() && !this.#hintsExhausted;
      const canShow = this.#canAnswer();
      const canChallenge = this.#canChallenge && Boolean(this.#lastRejectedInput) && Boolean(this.#promptRef);
      const bHint = el('button', {
        type: 'button',
        textContent: this.#hintLabel(),
        disabled: !canHint,
      });
      const bShow = el('button', { type: 'button', textContent: 'Show answer', disabled: !canShow });
      const bValid = el('button', {
        type: 'button',
        textContent: 'My answer is valid',
        disabled: !canChallenge,
      });
      const bBack = el('button', { type: 'button', textContent: 'Go back' });
      bHint.addEventListener('click', () => void this.#handleHintRequest());
      bShow.addEventListener('click', () => void this.#handleGiveUp());
      bValid.addEventListener('click', () => this.#openChallengePanel());
      bBack.addEventListener('click', () => this.#closePanel(true));
      if (this.#checkTurn) bShow.textContent = "I don't know this";
      const choices = this.#checkTurn ? [bShow, bBack] : [bHint, bShow, bValid, bBack];
      panel.replaceChildren(el('div', { className: 'panel-actions' }, ...choices));
    } else if (this.#openPanel === 'check-confirm') {
      const kids = [
        el('p', {
          textContent:
            'Answer up to 20 questions without hints or notes. What you already know moves ahead, so new lessons can start further on.',
        }),
        el('p', {
          textContent:
            'Type each answer whole, in one go. Your score does not change, and you can end the check at any time.',
        }),
      ];
      if (this.#isPartway()) {
        kids.push(el('p', { textContent: 'The item you are on now will be set aside.' }));
      }
      const bStart = el('button', { type: 'button', className: 'main', textContent: 'Start check' });
      const bBack = el('button', { type: 'button', textContent: 'Go back' });
      bStart.addEventListener('click', () => void this.#handleStartCheck());
      bBack.addEventListener('click', () => this.#closePanel(true));
      panel.replaceChildren(...kids, el('div', { className: 'panel-actions' }, bStart, bBack));
    } else if (this.#openPanel === 'check-rerun') {
      const msg = el('p', {
        textContent:
          'You have done this check before and have practised since. Doing it again keeps everything you have practised.',
      });
      const bAgain = el('button', { type: 'button', className: 'main', textContent: 'Check again' });
      const bBack = el('button', { type: 'button', textContent: 'Go back' });
      bAgain.addEventListener('click', () => void this.#handleStartCheck(true));
      bBack.addEventListener('click', () => this.#closePanel(true));
      panel.replaceChildren(msg, el('div', { className: 'panel-actions' }, bAgain, bBack));
    } else if (this.#openPanel === 'hint-confirm') {
      const msg = el('p', {
        textContent:
          this.#creditBps === ASSISTED_CREDIT_BPS
            ? 'Using it marks the missing part as "with help". This question stays at 50% credit.'
            : 'Using it marks the missing part as "with help". This question will then count for 50% credit.',
      });
      const bConfirm = el('button', {
        type: 'button',
        className: 'main',
        textContent: this.#hintNext === 'part' ? 'Show next part' : 'Show hint',
      });
      const bBack = el('button', { type: 'button', textContent: 'Go back' });
      bConfirm.addEventListener('click', () => {
        this.#hintsConfirmed = true;
        void this.#sendHint();
      });
      bBack.addEventListener('click', () => this.#closePanel(true));
      panel.replaceChildren(msg, el('div', { className: 'panel-actions' }, bConfirm, bBack));
    } else if (this.#openPanel === 'challenge-confirm') {
      const answerLine = el(
        'p',
        {},
        'Your answer: ',
        el('span', { lang: 'ja', textContent: this.#lastRejectedInput })
      );
      const q = el('p', {
        textContent: 'Set it aside for review? It will not count for or against you.',
      });
      const privacy = el('p', {
        textContent: 'Your text stays private unless you let a reviewer read it.',
      });
      const bShare = el('button', {
        type: 'button',
        textContent: 'Set aside and let a reviewer read this text',
      });
      const bPriv = el('button', {
        type: 'button',
        textContent: 'Set aside and keep it private',
      });
      const bKeep = el('button', { type: 'button', textContent: 'Keep trying' });
      bShare.addEventListener('click', () => void this.#sendChallenge(true));
      bPriv.addEventListener('click', () => void this.#sendChallenge(false));
      bKeep.addEventListener('click', () => this.#closePanel(true));
      panel.replaceChildren(
        answerLine,
        q,
        privacy,
        el('div', { className: 'panel-actions' }, bShare, bPriv, bKeep)
      );
    }

    if (focusFirst) {
      const first = panel.querySelector('button:not(:disabled)') || panel.querySelector('button');
      first?.focus();
    }
  }

  /**
   * Builds nodes for `segments`, wrapping kanji in <ruby>. `hits` marks the character ranges of a
   * highlighted target, which may start or end inside a segment.
   */
  #rubyNodes(segments, hits = []) {
    const el = this.#el.bind(this);
    const out = [];
    let openHit = null;
    let pos = 0;
    const isHit = (index) => hits.some(([from, to]) => index >= from && index < to);
    const splitByHit = (text, base) => {
      const runs = [];
      for (let i = 0; i < text.length; i += 1) {
        const hit = isHit(base + i);
        const last = runs[runs.length - 1];
        if (last && last.hit === hit) last.text += text[i];
        else runs.push({ text: text[i], hit });
      }
      return runs;
    };
    const place = (node, hit) => {
      if (!hit) {
        openHit = null;
        out.push(node);
        return;
      }
      if (!openHit) {
        openHit = el('span', { className: 'ex-hit' });
        out.push(openHit);
      }
      openHit.append(node);
    };
    for (const seg of segments) {
      const runs = splitByHit(seg.text, pos);
      pos += seg.text.length;
      if (!seg.reading) {
        for (const run of runs) place(run.text, run.hit);
        continue;
      }
      const rt = el('rt', { textContent: seg.reading });
      if (runs.length === 1) {
        place(el('ruby', {}, seg.text, rt), runs[0].hit);
        continue;
      }
      const base = runs.map((run) =>
        run.hit ? el('span', { className: 'ex-hit', textContent: run.text }) : run.text
      );
      place(el('ruby', {}, ...base, rt), false);
    }
    return out;
  }

  /** Builds nodes for a closed answer, giving each explained word a tooltip and a place in tab order. */
  #wordNodes(words) {
    return words.flatMap(({ ruby, notes }) => {
      const nodes = this.#rubyNodes(ruby);
      if (notes.length === 0) return nodes;
      const word = this.#el(
        'span',
        { className: 'gloss', tabIndex: 0, 'aria-describedby': 'tip' },
        ...nodes
      );
      this.#tipNotes.set(word, notes);
      return [word];
    });
  }

  /**
   * Builds one earlier try. Missing kana get a `+` and extra kana a line through them, so the marks
   * do not depend on color; screen readers get the same thing in words.
   */
  #tryNode({ text, ops, note, noteRuby }) {
    const el = this.#el.bind(this);
    const said = (value) =>
      el('span', { textContent: value, ...(JP_TEXT_RE.test(value) ? { lang: 'ja' } : {}) });
    if (!ops) {
      if (!note) return el('li', {}, said(text));
      return el(
        'li',
        {},
        said(text),
        el('p', { className: 'alt-note' }, ...this.#cueNodes(note, noteRuby ?? null))
      );
    }
    const marked = ops.flatMap(({ same, extra, missing }) => [
      ...(same ? [same] : []),
      ...(extra ? [el('del', { textContent: extra })] : []),
      ...(missing ? [el('ins', { textContent: `+${missing}` })] : []),
    ]);
    const spoken = [said(text), '.'];
    for (const { extra, missing } of ops) {
      if (extra) spoken.push(' Extra: ', said(extra), '.');
      if (missing) spoken.push(' Missing: ', said(missing), '.');
    }
    return el(
      'li',
      {},
      el('span', { lang: 'ja', 'aria-hidden': 'true' }, ...marked),
      el('span', { className: 'sr' }, ...spoken)
    );
  }

  #cueNodes(cue, ruby) {
    const el = this.#el.bind(this);
    const wrapRuns = (text) => {
      if (!JP_TEXT_RE.test(text)) return [text];
      const out = [];
      let last = 0;
      for (const m of text.matchAll(JP_RUN_RE)) {
        if (m.index > last) out.push(text.slice(last, m.index));
        out.push(el('span', { lang: 'ja', textContent: m[0] }));
        last = m.index + m[0].length;
      }
      if (last < text.length) out.push(text.slice(last));
      return out.length > 0 ? out : [text];
    };
    if (!ruby) return wrapRuns(cue);
    const nodes = this.#rubyNodes(ruby);
    const out = [];
    let jpBuf = [];
    const flushJp = () => {
      if (jpBuf.length > 0) {
        out.push(el('span', { lang: 'ja' }, ...jpBuf));
        jpBuf = [];
      }
    };
    for (const node of nodes) {
      if (typeof node === 'string') {
        let last = 0;
        for (const m of node.matchAll(JP_RUN_RE)) {
          if (m.index > last) {
            flushJp();
            out.push(node.slice(last, m.index));
          }
          jpBuf.push(m[0]);
          last = m.index + m[0].length;
        }
        if (last < node.length) {
          flushJp();
          out.push(node.slice(last));
        }
      } else {
        jpBuf.push(node);
      }
    }
    flushJp();
    return out;
  }

  #syncHintList(hints, hintRubies) {
    const list = this.#n.hints;
    const counts = new Map();
    const entries = hints.map((cue, idx) => {
      const ruby = hintRubies[idx] ?? null;
      const baseKey = JSON.stringify([cue, ruby]);
      const occ = (counts.get(baseKey) ?? 0) + 1;
      counts.set(baseKey, occ);
      return { key: `${occ}:${baseKey}`, cue, ruby };
    });
    const wanted = new Set(entries.map((e) => e.key));
    const byKey = new Map();
    for (const child of Array.from(list.children)) {
      const k = child.dataset?.hintKey;
      if (k && wanted.has(k)) {
        byKey.set(k, child);
      } else {
        child.remove();
      }
    }
    for (let i = 0; i < entries.length; i += 1) {
      const { key, cue, ruby } = entries[i];
      const ref = list.children[i] ?? null;
      const existing = byKey.get(key);
      if (existing) {
        if (existing !== ref) list.insertBefore(existing, ref);
      } else {
        const li = this.#el('li', {}, ...this.#cueNodes(cue, ruby));
        li.dataset.hintKey = key;
        list.insertBefore(li, ref);
      }
    }
  }

  /** Fills an aria-live node only when its content changed, so re-renders are not re-announced. */
  #renderLive(node, key, build) {
    if (this.#liveKeys.get(node) === key) return;
    this.#liveKeys.set(node, key);
    node.replaceChildren(...build());
  }

  #renderHeading(heading, card) {
    const el = this.#el.bind(this);
    if (!card?.targetSurface) {
      this.#renderLive(this.#n.prompt, `text:${heading}`, () => [heading]);
      return;
    }
    const ruby = card.targetRuby ?? [{ text: card.targetSurface, reading: '' }];
    this.#renderLive(this.#n.prompt, `card:${JSON.stringify([ruby, card.targetReading])}`, () => {
      const kids = [el('span', { className: 'target', lang: 'ja' }, ...this.#rubyNodes(ruby))];
      if (!hasReading(ruby) && card.targetReading && card.targetReading !== card.targetSurface) {
        kids.push(
          ' ',
          el('span', { className: 'target-reading', lang: 'ja', textContent: card.targetReading })
        );
      }
      return kids;
    });
  }

  #renderExample(card) {
    const el = this.#el.bind(this);
    const kids = [];
    if (card.exampleJa) {
      const ruby = card.exampleRuby ?? [{ text: card.exampleJa, reading: '' }];
      const highlightSurface = card.exampleTargetSurface || card.targetSurface;
      const hits = [];
      let pos = 0;
      for (const run of splitTargetRuns(rubyText(ruby), highlightSurface)) {
        if (run.hit) hits.push([pos, pos + run.text.length]);
        pos += run.text.length;
      }
      kids.push(el('p', { className: 'ex-ja', lang: 'ja' }, ...this.#rubyNodes(ruby, hits)));
      if (card.exampleReading && !hasReading(ruby)) {
        kids.push(el('p', { className: 'ex-reading', lang: 'ja', textContent: card.exampleReading }));
      }
      if (card.exampleEn) {
        kids.push(el('p', { className: 'ex-en', textContent: card.exampleEn }));
      }
    } else if (card.examplePlain) {
      const props = { className: 'ex-plain', textContent: card.examplePlain };
      if (JP_TEXT_RE.test(card.examplePlain)) props.lang = 'ja';
      kids.push(el('p', props));
    }
    this.#n.teachEx.hidden = kids.length === 0;
    if (kids.length > 0) {
      kids.unshift(el('p', { className: 'ex-label', textContent: 'Example' }));
    }
    this.#n.teachEx.replaceChildren(...kids);
  }

  #render({ updateFeedback = true } = {}) {
    const n = this.#n;
    const el = this.#el.bind(this);
    const disconnected = this.#phase === 'disconnected';
    const paused = this.#phase === 'paused';
    const teaching = this.#phase === 'teaching';
    const complete = this.#phase === 'complete';
    const advancing = this.#advancing;
    // A correct answer keeps the item on screen until the next one replaces it.
    const showItem = this.#canAnswer() || advancing;
    const gated = teaching && !this.#canAnswer();
    // The note stays up on `Shown.` too, which is when it is most worth rereading.
    const card = disconnected || paused ? null : this.#teaching;

    const check = this.#checkTurn;
    const kindLabel = check
      ? 'Check'
      : this.#kind === 'new'
        ? this.#reteach
          ? 'Another look'
          : 'New'
        : this.#kind === 'review'
          ? 'Review'
          : 'Practice';
    const countLabel = check
      ? this.#checkQuestion > 0 && this.#checkMax > 0
        ? `Question ${this.#checkQuestion} of up to ${this.#checkMax}`
        : ''
      : this.#index !== null && this.#about !== null
        ? `${Number(this.#index)} of about ${Number(this.#about)}`
        : '';
    const promptHeading = disconnected || paused ? 'Kotogram' : this.#promptText || 'Kotogram';
    const duplicateTeachHeading =
      teaching &&
      !this.#teaching?.targetSurface &&
      promptHeading.trim().toLowerCase() === kindLabel.trim().toLowerCase();

    n.section.dataset.phase = this.#phase;
    n.section.toggleAttribute('data-gated', gated);
    n.section.dataset.activityChannel = this.#activityChannel;
    n.meta.hidden = disconnected || paused || (duplicateTeachHeading && !countLabel);
    n.kind.textContent = duplicateTeachHeading ? '' : kindLabel;
    const isLesson = card !== null && !duplicateTeachHeading;
    n.kind.className =
      isLesson && this.#kind === 'new' && !this.#reteach
        ? 'badge badge-new'
        : check || isLesson
          ? 'badge'
          : '';
    const isVocabTurn = this.#activityChannel === 'vocab_standalone';
    n.channel.hidden = !isVocabTurn;
    n.channel.textContent = isVocabTurn
      ? (VOCAB_QUIZ_LABELS[this.#vocabQuizKind] ?? 'Vocab')
      : '';
    n.count.textContent = countLabel;
    n.count.hidden = !countLabel;
    n.tally.hidden = this.#score === null;
    n.score.textContent = this.#score === null ? '' : `Score ${Number(this.#score).toLocaleString('en-US')}`;
    n.delta.hidden = !(complete && this.#scoreDelta > 0);
    n.delta.textContent = n.delta.hidden ? '' : `+${this.#scoreDelta}`;
    n.head.hidden = disconnected || paused || (n.meta.hidden && n.tally.hidden);
    n.foot.hidden = disconnected || paused;
    this.#renderLevel();

    const notice = this.#isOnline() ? this.#notice : '';
    n.notice.hidden = !notice;
    this.#renderLive(n.notice, notice, () => (notice ? [notice] : []));

    this.#renderHeading(promptHeading, card);
    // Without a target to head the card, the cue is already the heading.
    const ask = card?.targetSurface ? this.#askText : '';
    n.ask.hidden = !ask;
    this.#renderLive(n.ask, ask, () =>
      ask
        ? [
            el('p', { className: 'ask-label', textContent: 'Your turn' }),
            el('p', { className: 'ask-text', textContent: ask }),
          ]
        : []
    );
    n.ask.querySelector('.ask-label')?.toggleAttribute('hidden', complete && !advancing);
    n.scene.hidden = disconnected || paused || !this.#sceneText;
    n.scene.textContent = this.#sceneText;

    n.register.hidden = disconnected || paused || !this.#registerText;
    if (!n.register.hidden) {
      n.register.replaceChildren('Tone: ', el('b', { textContent: this.#registerText }));
    } else {
      n.register.replaceChildren();
    }

    n.teach.hidden = !card;
    if (card) {
      n.teachExp.hidden = !card.explanation;
      if (
        card.explanation &&
        card.explanationRuby &&
        rubyText(card.explanationRuby).trim() === card.explanation
      ) {
        n.teachExp.replaceChildren(...this.#rubyNodes(card.explanationRuby));
      } else {
        n.teachExp.textContent = card.explanation;
      }
      this.#renderExample(card);
    } else {
      n.teachExp.textContent = '';
      n.teachEx.replaceChildren();
    }
    n.cue.hidden = !gated;

    // These readings belong to the question, so they appear only alongside it.
    n.support.hidden = !showItem || this.#support.length === 0;
    if (!n.support.hidden) {
      n.support.replaceChildren(
        ...this.#support.map((entry) => {
          const ruby = parseGloss(entry) ?? [{ text: entry, reading: '' }];
          return el('li', { lang: 'ja' }, ...this.#rubyNodes(ruby));
        })
      );
    } else {
      n.support.replaceChildren();
    }

    // A missed check question shows the learner's answer and a correct one instead.
    const missed = check && complete && this.#feedbackCode === 'check_missed';
    const display = this.#collapsedPartial
      ? this.#collapsedPartial
      : showItem && !advancing
        ? this.#placed.length > 0
          ? `${this.#placed.join('')}___`
          : '___'
        : this.#placed.join('');
    // A closed item with nothing placed has no sentence to show, only a blank.
    const blank = complete && !display.replaceAll('___', '').trim();
    n.sofar.hidden = disconnected || paused || gated || missed || blank;
    if (!n.sofar.hidden && complete && this.#sofarWords) {
      n.sofar.replaceChildren(el('span', { lang: 'ja' }, ...this.#wordNodes(this.#sofarWords)));
    } else if (!n.sofar.hidden) {
      const segments = splitCollapsedPartial(display);
      const chips = [];
      let textSegIdx = 0;
      for (const seg of segments) {
        if (seg.gap) {
          chips.push(el('span', { className: 'more', textContent: '___' }));
        } else {
          const isNew =
            this.#newlyPlacedText !== ''
              ? seg.text.includes(this.#newlyPlacedText)
              : textSegIdx === this.#newlyPlacedIndex;
          chips.push(
            el(
              'span',
              { lang: 'ja', className: isNew ? 'placed-new' : '' },
              ...this.#rubyNodes(annotatePlaced(seg.text, this.#placedRuby))
            )
          );
          textSegIdx += 1;
        }
      }
      n.sofar.replaceChildren(...chips);
    } else {
      n.sofar.replaceChildren();
    }

    n.hints.hidden = disconnected || paused || gated || this.#hints.length === 0;
    const hints = n.hints.hidden ? [] : this.#hints;
    const hintRubies = n.hints.hidden ? [] : this.#hintRubies;
    this.#syncHintList(hints, hintRubies);

    // Once the answer is shown, these move into the results.
    n.also.hidden = !showItem || this.#offTarget.length === 0;
    const alsoEntries =
      complete && !this.#canAnswer() && this.#closedAltNotes ? this.#closedAltNotes : this.#offTarget;
    this.#renderLive(n.alsoList, JSON.stringify(alsoEntries), () =>
      alsoEntries.map(({ text, note, noteRuby }) =>
        note
          ? el(
              'li',
              {},
              el('span', { lang: 'ja', textContent: text }),
              el('p', { className: 'alt-note' }, ...this.#cueNodes(note, noteRuby ?? null))
            )
          : el('li', { lang: 'ja', textContent: text })
      )
    );

    if (updateFeedback) {
      const [tone, defaultText] = FEEDBACK[this.#feedbackCode] ?? FEEDBACK.none;
      const useReward =
        complete &&
        this.#turnReward &&
        !this.#checkTurn &&
        (this.#feedbackCode === 'complete' ||
          this.#feedbackCode === 'shown' ||
          this.#feedbackCode === 'moved_on');
      if (useReward) {
        const reward = this.#turnReward;
        n.fb.dataset.tone =
          reward.card === 'shown' || reward.card === 'moved_on' || reward.card === 'set_aside'
            ? ''
            : 'placed';
        const changeLabels = Array.isArray(reward.changes) ? reward.changes.map((c) => c.label) : [];
        n.fb.replaceChildren(...this.#withLabelNodes(reward.summary, changeLabels));
      } else {
        n.fb.dataset.tone = tone;
        if (this.#feedbackRubyOverride) {
          n.fb.replaceChildren(...this.#rubyNodes(this.#feedbackRubyOverride));
        } else {
          n.fb.textContent = this.#feedbackTextOverride || defaultText;
        }
      }
    }

    const echoing = complete && this.#echoTargets !== null;
    const hasUnderContent =
      complete &&
      this.#turnReward &&
      !this.#checkTurn &&
      ((this.#turnReward.changes?.length ?? 0) > 0 ||
        (this.#turnReward.more_supporting ?? 0) > 0 ||
        this.#turnReward.card === 'one_shot' ||
        this.#turnReward.card === 'clean_partial');
    n.entry.hidden = !showItem && !echoing && !hasUnderContent;
    n.label.hidden = !showItem && !echoing;
    n.input.hidden = !showItem && !echoing;
    n.label.textContent = echoing ? ECHO_LABEL : check ? CHECK_ANSWER_LABEL : ANSWER_LABEL;
    n.input.setAttribute('aria-describedby', echoing ? 'answer typed' : 'typed');
    n.echoNote.hidden = !echoing;
    this.#renderTyped();
    this.#renderChips();
    this.#renderCredit();
    this.#renderDraft();

    n.results.hidden = !complete || advancing || this.#results.length === 0;
    if (!n.results.hidden) {
      n.results.replaceChildren(
        ...this.#results.flatMap((row) => [
          el('dt', { textContent: row.label }),
          row.tries
            ? el('dd', {}, el('ul', { className: 'tries' }, ...row.tries.map((one) => this.#tryNode(one))))
            : row.ruby
              ? el(
                  'dd',
                  {
                    ...(JP_TEXT_RE.test(rubyText(row.ruby)) ? { lang: 'ja' } : {}),
                    ...(row.isAnswer ? { id: 'answer' } : {}),
                  },
                  ...(row.words ? this.#wordNodes(row.words) : this.#rubyNodes(row.ruby))
                )
              : el('dd', { textContent: row.value }),
        ])
      );
    } else {
      n.results.replaceChildren();
    }

    n.actions.hidden = disconnected;
    n.next.hidden = !complete || advancing;
    n.next.textContent = echoing ? 'Skip' : 'Next';
    n.next.classList.toggle('main', !echoing);
    n.resume.hidden = !paused && !gated;
    n.resume.textContent = gated ? 'Practice' : 'Keep going';
    if (gated) {
      n.resume.setAttribute('aria-describedby', 'cue');
    } else {
      n.resume.removeAttribute('aria-describedby');
    }
    n.hint.hidden = !showItem || check;
    n.hint.textContent = this.#hintLabel();
    n.show.hidden = !showItem;
    n.show.textContent = check ? "I don't know this" : 'Show answer';
    n.moveOn.hidden = !showItem || check || this.#offTarget.length === 0;
    n.challenge.hidden =
      check ||
      disconnected || paused || !this.#canChallenge || !this.#lastRejectedInput || !this.#promptRef;

    n.pacing.hidden = !this.#showsPacing();
    n.pacingNote.textContent = n.pacing.hidden ? '' : pacingText(this.#pacing);
    n.check.hidden = !this.#isOnline() || !this.#checkActive;
    const offer = this.#showsOffer()
      ? 'These are coming easily. A short check, up to 20 questions with no hints, can skip what you already know.'
      : '';
    n.offer.hidden = !offer;
    this.#renderLive(n.offerNote, offer, () => (offer ? [offer] : []));
    // The host page shows its own way into a check while this is set. A custom element may not
    // gain attributes in its constructor, which also renders.
    if (this.isConnected) this.toggleAttribute('data-can-check', this.#canOpenCheck());

    this.#renderActionStates();
    this.#renderSyncStatus();
    this.#renderPanel(false);
    if (this.#tipAnchor?.matches('.level') && !n.level.hidden && !n.head.hidden) this.#placeTip();
    else if (this.#tipAnchor && !this.#tipAnchor.isConnected) this.#hideTip();
  }
}

if (typeof customElements !== 'undefined' && !customElements.get('kg-play')) {
  customElements.define('kg-play', KgPlay);
}
