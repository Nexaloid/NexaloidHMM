# NexaloidHMM

BMES HMM training data, evaluation tools, release artifact, and optional Nexaloid CandidateProvider plugin for unknown-word recovery.

This repository is intentionally small. Runtime bindings, package publishing, and the main tokenizer core stay in `Nexaloid`.

**English** · [中文](README.zh-CN.md)

## Layout

```text
data/tasks/unk_hmm/     training data, heldout cases, model, lexicon, metrics
data/releases/hmm/      exported runtime artifact and manifest
tools/                  train, evaluate, quality gate, export, synthesis helpers
plugins/                optional Zig HMM lattice plugin source
include/                Nexaloid plugin ABI header
```

## Verify Current Artifact

```powershell
python tools/check_hmm_quality.py
python tools/export_nxhmm.py
python tools/check_nxhmm.py
```

Expected current artifact:

```text
path   data/releases/hmm/bmes_hmm_wordhub_lattice.nxhmm
sha256 2e2050050dd8dd541de7533c478b5e02b07251ff4ecda284eb3353fc27312dab
```

Sync into a sibling `Nexaloid` checkout:

```powershell
python tools/sync_nxhmm_to_nexaloid.py --nexaloid-dir ..\Nexaloid
```

## Release

CI verifies that the checked-in training assets can rebuild and validate the `.nxhmm` release artifact.

Use the `Release HMM Artifact` workflow to publish the current `.nxhmm`, checksum, and manifest to a GitHub release. To also open a sync PR against `Nexaloid`, set:

```text
sync_repo=Nexaloid/Nexaloid
NEXALOID_SYNC_TOKEN=<token with target repo push + PR access>
```

## Rebuild Model

```powershell
python tools/train_bmes_hmm.py --train data/tasks/unk_hmm/train_wordhub.txt --out data/tasks/unk_hmm/bmes_hmm_wordhub.json
python tools/check_hmm_quality.py
python tools/export_nxhmm.py
python tools/check_nxhmm.py
```

## Optional Synthetic Data

The Sogou + DeepSeek synthetic data script is included, but it depends on local WordHub data and `DEEPSEEK_API_KEY`.

```powershell
python tools/synthesize_sogou_hmm_data.py --wordhub G:\WordHub --limit 3000 --batch-size 20 --base-url https://api.deepseek.com
python tools/build_unk_hmm_training.py --wordhub G:\WordHub
```

The default training builder only uses the current high-confidence slice of synthetic rows.

## Build Plugin

```powershell
zig build-lib -dynamic -lc --name nexaloid_plugin_hmm_lattice plugins/hmm_lattice_plugin.zig
```

Load the resulting plugin from Nexaloid with:

```json
{"artifact":"data/releases/hmm/bmes_hmm_wordhub_lattice.nxhmm","hmm_score":-14.0,"lexicon_score":-5.0,"thread_safe":true}
```

Pass JSON rather than the bare artifact path. `thread_safe` can only be declared in the config,
and a plugin loaded without it forces the core's batch path to stay serialized (measured
1.45x slower on an 8-thread batch). `Nexaloid/tools/hmm_thread_safe_benchmark.py` reproduces that
measurement. The Python and Node bindings generate this config from `manifest["runtime"]`.

## Plugin Runtime Behavior

The plugin keeps its candidates conservative so it cannot override evidence that already exists:

- `lexicon_score` (default `-5.0`) scores lexicon-backed candidates. It stays above the per-character unknown fallback (-10) but below ordinary dictionary words, so a hint cannot split or outrank a longer base-dictionary entry.
- `max_unknown_len` (default: the artifact's header value, currently `2`) caps HMM-only tokens. Longer decodes are dropped instead of merging several known words.
- A plugin candidate may not replace a base-dictionary word with the same span, and may not cut through or sit inside a multi-character base word. Spans that fully contain base words are still allowed, so entity-style superspans keep working.

## Two Different Quality Numbers

This repository historically reported one number, and it was not the runtime one. They are
now separated and both are machine-produced:

| block | decoder | 400-case WordHub heldout |
|---|---|---|
| `manifest["quality"]` | Python lexicon-lattice DP (`tools/eval_bmes_hmm_lattice.py`) | `400/400`, token F1 `1.0000` |
| `manifest["runtime_plugin_baseline"]` | shipped `hmm_lattice` plugin + real core (`Nexaloid/tools/hmm_runtime_baseline.py`) | `332/400`, token F1 `0.9409` |
| same, without the plugin | base dictionary only | `273/400`, token F1 `0.8839` |

An earlier revision of this README claimed the runtime plugin scored `0.9592` / `360-400`.
That number does not reproduce against the current build and should be treated as wrong; the
measured value is `0.9409` / `332-400`.

Regenerate the runtime block from the sibling checkout (it needs the built core and `zig`):

```powershell
python ..\Nexaloid\tools\hmm_runtime_baseline.py
python tools\export_nxhmm.py   # embeds the baseline into the manifest
python tools\check_nxhmm.py    # fails if the baseline is stale for this artifact or eval set
```

**Known evaluation weakness, now measured instead of assumed.** `check_nxhmm.py` reports
`heldout_lexicon_overlap`, currently `0.9826`: 1 755 of 1 786 expected words in
`eval_wordhub.tsv` ship inside the artifact's own lexicon, and 369 of 400 cases (92.25 %) are
fully coverable by dictionary lookup alone. That is why the runtime channel attribution reads
`+0.0000` on this set — it is circularity, not a dead decoder.

Measure the decoder honestly with lexicon dropout, which keeps the gold labels and removes those
words from the lexicon at decode time:

```powershell
python tools\eval_hmm_dropout.py --rates 0.5 1 --seeds 3
python ..\Nexaloid\tools\hmm_runtime_baseline.py --scores -14 --lexicon-dropout 1
```

Measured 2026-11-30, with every droppable gold word dropped:

| measurement | result |
|---|---|
| Python lattice token F1 | `0.7775` (`166/400` exact) |
| 2-character recovery | `0.9894` (1497/1513) |
| recovery above `max_unknown_len` | `0` for every length (3+ chars) |
| runtime plugin, lexicon channel only | `273/400`, token F1 `0.8851` |
| runtime plugin, with the BMES channel | `296/400`, token F1 `0.9048` |
| runtime BMES marginal | **+23 exact cases, +0.0198 token F1** |

Two conclusions were drawn here on 2026-11-30 morning; the first one was **wrong** and is
corrected below, kept visible because it shows exactly how this evaluation misleads.

1. ~~The decoder works.~~ The `+23 exact cases` here measured recovery of words that a
   **dictionary** had previously certified, because `eval_wordhub.tsv` inherits its
   segmentation from the same WordHub slices as the lexicon. Against human judgement the sign
   flips - see "Real text, judged by a person" below.
2. `max_unknown_len = 2` is a hard ceiling. 223 of 479 droppable gold words (46.6 %) are longer
   than 2 characters and score `0/N` every time. This part stands: it is a property of the
   decoder constraints, not of the labels.

## Real Text, Judged by a Person

36 real review sentences were hand-adjudicated (`data/tasks/unk_hmm/eval_real.tsv`; 34 score, 2
dropped because the source text contains a literal space that `text<TAB>word word` cannot
represent). Measured against that gold:

| configuration | exact | token F1 |
|---|---:|---:|
| base dictionary only, no plugin | **23 / 34 usable (23/36 overall)** | **0.9538** |
| shipped plugin, lexicon channel only | 19 / 36 | 0.9374 |
| shipped plugin, BMES channel only | 14 / 36 | 0.8972 |
| shipped plugin, both channels | **7 / 36** | **0.8761** |
| Python lattice decoder (the `1.0000` gate) | 1 / 34 | 0.6259 |
| Python pure Viterbi | 1 / 34 | 0.4137 |

**The HMM plugin is a net regression on real text.** It makes the segmentation worse than doing
nothing: `-16` exact sentences and `-0.078` token F1, with a BMES channel marginal of
`-0.0613`. Both channels hurt independently, and together they hurt more. `check_nxhmm.py` prints
this as `REGRESSION` on every run.

Two supporting facts from the same annotation:

- Lexicon overlap on real text is **0.4481**, and **0 of 34** sentences are answerable by
  dictionary lookup alone - versus 98.26 % overlap and 92.25 % fully-covered on the WordHub
  heldout. The old eval set was not measuring the same thing at all.
- Of the 42 distinct spans the plugin proposed in this queue, the annotator **accepted 13 and
  rejected 29** (61 % of merges refused). `好的` alone was rejected in 8 sentences. The plugin
  over-merges: it joins adjective + 的, adverb + adjective (`又薄`, `又贵`, `还慢`, `太次`),
  verb + object (`多买`, `发鞋`), and splits brand names (`芬怡` -> `的芬`/`怡就`).

Internal consistency check: the annotator's "gold equals base" count (23/36) and "gold equals
plugin" count (7/36) reproduce, independently, the `without_plugin` and `runtime_plugin` exact
counts measured by loading the actual binary. The two pipelines agree exactly.

### What this changes

`min_real_token_f1` is a **ratchet** (0.60, measured 0.6259), not a target; the 0.90 target is
recorded as `GATES["real_token_f1_target"]` and is currently unmet. Do not quote
`quality.lattice_heldout` `1.0000` or `0.9409` as accuracy on real Chinese.

The concrete fixes this points at, in the order the evidence suggests:

1. `lexicon_score = -5.0` is too permissive - the lexicon channel is what merges `好的`, and it
   alone costs 4 exact sentences.
2. `hmm_score = -14.0` merges adverb-adjective and verb-object pairs; the BMES channel alone
   costs 9. A margin requirement, rather than a flat score, is what the 61 % rejection rate asks for.
3. `max_unknown_len` should **not** be raised until 1 and 2 are fixed; raising it would amplify a
   decoder that is already over-merging.


`check_hmm_quality.py` fails if dropout token F1 falls under `0.75` or 2-character recovery under
`0.95`, so the non-dictionary half of the model is now guarded.

## Real-Text Harvest

`Nexaloid/tools/hmm_real_text_harvest.py` samples real review sentences (jd + dianping, 36 336
after filtering, 400 sampled) and writes two assets under `data/tasks/unk_hmm/real_text_harvest/`:

- `auto_consistent.tsv` — 334 sentences where the base dictionary and the HMM-loaded tokenizer
  agree. Usable as a real-text regression floor immediately, with no annotation.
- `review_pending.tsv` — 66 sentences (16.5 %) where the plugin changed the segmentation, each
  novel span attributed to `lexicon` or `hmm`. This is the human labeling queue.

It deliberately does not invent gold labels. The queue already separates genuine wins
(`太差`, `穿上`, `货到`) from over-merges (`号国`), which is what `max_unknown_len` tuning
needs before it can move.

`Nexaloid/tools/hmm_real_text_agreement.py`, registered in the Python regression suite, locks the
334 agreement lines in: if the plugin starts changing real prose it previously left alone, that
gate fails today, before anyone labels anything.

### Labeling workflow (done 2026-11-30, 36 rows in `eval_real.tsv`)

Adjudicating the queue in a TSV is slow, so `tools/make_annotator.py` renders it into an
offline page at `data/tasks/unk_hmm/real_text_harvest/annotation/index.html` (plain HTML +
generated `data.js`, opens from `file://`, no server, no build). The decision is a click on the
contested token: accept keeps the merge, reject expands it into the base tokens recorded under
that span, and one click applies to every sentence sharing the span. Progress persists in
`localStorage`; export emits only confirmed rows. `annotation/selftest.js` runs the page's real
code in a stubbed DOM and asserts the invariants, including that rejecting every span reproduces
the base segmentation on all 36 rows.

Regenerate and re-check after re-harvesting:

```powershell
python ..\Nexaloid\tools\hmm_review_sheet.py      # rank spans by corpus evidence, rebuild template
python tools\make_annotator.py                   # rebuild annotation/data.js
python tools\check_gold_file.py                  # validate a saved gold file, recover verdicts
python ..\Nexaloid\tools\hmm_runtime_baseline.py --cases ..\NexaloidHMM\data\tasks\unk_hmm\eval_real.tsv --scores -14 --out data\releases\hmm\runtime_real_baseline.json
python tools\export_nxhmm.py
python tools\check_nxhmm.py                      # prints REGRESSION while the plugin trails base
```

`tools/check_gold_file.py` validates a returned annotation before anything scores it: it checks
each gold line reconstructs its source text, reports how many rows equal `base`, how many equal
`plugin`, how many are genuinely custom, and recovers the per-span accept/reject verdicts so the
decision behind the labels is visible instead of buried in tokens.

`labeled_cases` deliberately refuses rows that cannot reconstruct their text. A source sentence
containing a literal space cannot be expressed in `text<TAB>word word` at all, and because every
metric here derives offsets by accumulating token lengths, one lost space would shift every
following span and corrupt the whole score rather than the single row. 2 of the 36 annotated rows
were dropped for exactly that reason.



