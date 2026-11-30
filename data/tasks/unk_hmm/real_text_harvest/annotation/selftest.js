// Execute the annotator's inline script in a stubbed DOM and exercise its real logic.
// Static checks miss things like the reference I broke when restoring goldFor, so this runs
// the shipped code path: span index, goldFor reconstruction, tsv export.
const fs = require("fs");
const vm = require("vm");
const path = require("path");

const dir = __dirname;
const html = fs.readFileSync(path.join(dir, "index.html"), "utf8");
const block = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];

function fakeEl(tag) {
  const el = {
    tag, children: [], style: {}, dataset: {}, _cls: new Set(),
    set className(v) { this._cls = new Set(String(v).split(/\s+/).filter(Boolean)); },
    get className() { return [...this._cls].join(" "); },
    textContent: "", _html: "",
    set innerHTML(v) { this._html = v; }, get innerHTML() { return this._html; },
    appendChild(c) { this.children.push(c); return c; },
    append(...cs) { this.children.push(...cs); },
    querySelector(sel) { return sel.includes("clearf") ? fakeEl("button") : null; },
    querySelectorAll() { return []; },
    addEventListener() {}, scrollIntoView() {}, focus() {},
    get offsetWidth() { return 100; },
  };
  Object.defineProperty(el, "value", { set(v) { el._v = v; }, get() { return el._v; } });
  return el;
}

const storage = {};
const ctx = {
  console,
  window: {},
  localStorage: { getItem: (k) => storage[k] ?? null, setItem: (k, v) => { storage[k] = v; }, removeItem: (k) => { delete storage[k]; } },
  document: {
    createElement: fakeEl,
    getElementById: () => fakeEl("div"),
    querySelectorAll: () => [],
    addEventListener: () => {},
  },
  URL: { createObjectURL: () => "blob:x", revokeObjectURL: () => {} },
  Blob: function () {},
  confirm: () => true,
  CSS: { escape: (s) => s },
  navigator: { clipboard: { writeText: async () => {} } },
};
ctx.window = ctx;
vm.createContext(ctx);

// data.js assigns window.HMM_DATA; the page expects it already loaded.
vm.runInContext(fs.readFileSync(path.join(dir, "data.js"), "utf8"), ctx);
// Top-level const/let live in the script's lexical scope, not on the global object, so
// re-export what the test needs from inside the same script evaluation.
vm.runInContext(
  block + "\n;globalThis.__x = { state, spanIndex, goldFor, tsv, manual, strong, D, manualSpans };",
  ctx,
  { filename: "annotator.js" },
);
const X = ctx.__x;
ctx.state = X.state;
ctx.spanIndex = X.spanIndex;
ctx.goldFor = X.goldFor;
ctx.tsv = X.tsv;

const D = X.D;
console.log("loaded rows:", D.rows.length, "manual spans declared:", D.manualSpans.length);

// 1) Every manual row's disputed spans must be present in the span index.
const index = X.spanIndex;
console.log("spanIndex size:", [...index.keys()].length);

// 2) goldFor: undecided -> pending; accept -> merged; reject -> split back to base components.
const row = D.rows.find((r) => r.suggestion === "manual");
console.log("\nsample row:", row.text.slice(0, 24), "| plugin:", row.plugin.join(" "));
console.log("disputed:", row.spans.map((s) => `${s.span}<-${s.components.join("/")}`).join("  "));

ctx.state.spans = {};
let g = ctx.goldFor(row);
console.log("undecided  -> pending:", g.pending.join(","), "| tokens:", g.tokens.join(" "));

for (const s of row.spans) ctx.state.spans[s.span] = "accept";
g = ctx.goldFor(row);
console.log("all accept -> pending:", g.pending.length, "| tokens:", g.tokens.join(" "));

for (const s of row.spans) ctx.state.spans[s.span] = "reject";
g = ctx.goldFor(row);
console.log("all reject -> tokens:", g.tokens.join(" "));
console.log("all reject == base ?", g.tokens.join(" ") === row.base.join(" "));

// 3) Custom override wins over span decisions.
ctx.state.rows[row.id] = "自定义 分词 结果";
g = ctx.goldFor(row);
console.log("custom     -> tokens:", g.tokens.join(" "), "| custom flag:", g.custom);
delete ctx.state.rows[row.id];

// 4) tsv(): accept every manual span -> all 36 manual rows become gold.
for (const s of D.manualSpans) ctx.state.spans[s] = "accept";
const text = ctx.tsv();
const lines = text.trim().split("\n");
console.log("\ntsv after accepting all manual spans:", lines.length, "rows");
for (const line of lines.slice(0, 3)) console.log("  " + line);

// 5) A span shared by many rows must flip all of them consistently.
const hot = "好的";
for (const s of D.manualSpans) delete ctx.state.spans[s];
ctx.state.spans[hot] = "reject";
const affected = D.rows.filter((r) => r.spans.some((s) => s.span === hot));
console.log(`\nreject "${hot}" touches ${affected.length} rows`);
for (const r of affected) {
  const out = ctx.goldFor(r);
  const merged = out.tokens.includes(hot);
  console.log(`  ${r.text.slice(0, 18)} -> ${merged ? "STILL MERGED (bad)" : "split ok"} | ${out.pending.length ? "pending:" + out.pending.join(",") : "resolved"}`);
}

// 6) Global invariant: rejecting every span must reproduce the base segmentation for every
// manual row, which is what makes "copy base_dict" a safe bulk answer.
for (const s of D.manualSpans) ctx.state.spans[s] = "reject";
let mismatch = 0;
for (const r of X.manual) {
  const out = ctx.goldFor(r);
  if (out.pending.length) { console.log("  UNEXPECTED pending:", r.text, out.pending); mismatch++; }
  else if (out.tokens.join(" ") !== r.base.join(" ")) {
    console.log(`  MISMATCH ${r.text.slice(0, 20)}\n    got  ${out.tokens.join(" ")}\n    base ${r.base.join(" ")}`);
    mismatch++;
  }
}
console.log(`\nreject-all == base for all ${X.manual.length} manual rows: ${mismatch === 0 ? "PASS" : "FAIL (" + mismatch + ")"}`);

// 7) Nothing is emitted while spans stay undecided.
for (const s of D.manualSpans) delete ctx.state.spans[s];
for (const r of X.strong) delete X.state.auto[r.id];
console.log("clean state tsv rows (must be 0):", ctx.tsv().trim() ? ctx.tsv().trim().split("\n").length : 0);
console.log("confirmedRowCount with nothing decided:", ctx.confirmedRowCount(), "of", ctx.totalTargets());
