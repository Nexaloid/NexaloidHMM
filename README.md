# NexaloidHMM

BMES HMM training data, evaluation tools, release artifact, and optional Nexaloid CandidateProvider plugin for unknown-word recovery.

This repository is intentionally small. Runtime bindings, package publishing, and the main tokenizer core stay in `Nexaloid`.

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

Two conclusions, both actionable:

1. The decoder works. Where the dictionary cannot answer, the runtime channel adds 23 exact
   cases; on the release artifact it adds nothing only because the answer is already embedded.
2. `max_unknown_len = 2` is a hard ceiling. 223 of 479 droppable gold words (46.6 %) are longer
   than 2 characters and score `0/N` every time. Raising it globally is not free: the runtime
   merges `他来到了网易` at `max_unknown_len=6`, and the harvested real-text queue below contains
   an over-merge across a digit boundary (`29号国通` -> `号国`). Any increase needs a real-text
   gold set to tune against.

`check_hmm_quality.py` fails if dropout token F1 falls under `0.75` or 2-character recovery under
`0.95`, so the non-dictionary half of the model is now guarded.

## Real-Text Harvest

`Nexaloid/tools/hmm_real_text_harvest.py` samples real review sentences (jd + dianping, 36 336
after filtering, 400 sampled) and writes two assets under `data/tasks/unk_hmm/real_text_harvest/`:

- `auto_consistent.tsv` — 291 sentences where the base dictionary and the HMM-loaded tokenizer
  agree. Usable as a real-text regression floor immediately, with no annotation.
- `review_pending.tsv` — 109 sentences (27.25 %) where the plugin changed the segmentation, each
  novel span attributed to `lexicon` or `hmm`. This is the human labeling queue.

It deliberately does not invent gold labels. The queue already separates genuine wins
(`太差`, `穿上`, `薄款`, `货到`) from over-merges (`号国`), which is what `max_unknown_len` tuning
needs before it can move.

`Nexaloid/tools/hmm_real_text_agreement.py`, registered in the Python regression suite, locks the
291 agreement lines in: if the plugin starts changing real prose it previously left alone, that
gate fails today, before anyone labels anything.

### The last step needs a person

1. Open `data/tasks/unk_hmm/real_text_harvest/review_pending.tsv`
   (columns: `text / base / plugin / novel_spans:channel`).
2. Decide the correct segmentation for each sentence.
3. Save it as `data/tasks/unk_hmm/eval_real.tsv`, tab-separated `text<TAB>gold words`. A BOM is
   tolerated; unlabeled rows are skipped rather than treated as agreement.
4. Re-run the gates. They activate on their own:

```powershell
python tools\eval_hmm_real.py
python tools\check_hmm_quality.py
```

While `eval_real.tsv` has no labeled rows both report `skipped` and pass. As soon as it does,
`check_hmm_quality.py` enforces a `0.90` real-text token F1 floor. On a two-line probe the real
set's lexicon overlap was 58.3% against the WordHub heldout's 98.3%, which is precisely why the
new set is required before `max_unknown_len` can move.


