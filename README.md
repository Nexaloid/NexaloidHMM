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
python tools/export_hmm_artifact.py
python tools/check_hmm_artifact.py
```

Expected current artifact:

```text
sha256 5876df1d7a98ac220c042d3bfb4e82a59af94f6c307b3175e2c4607df9fd0782
```

## Rebuild Model

```powershell
python tools/train_bmes_hmm.py --train data/tasks/unk_hmm/train_wordhub.txt --out data/tasks/unk_hmm/bmes_hmm_wordhub.json
python tools/check_hmm_quality.py
python tools/export_hmm_artifact.py
python tools/check_hmm_artifact.py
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
{"artifact":"data/releases/hmm/bmes_hmm_wordhub_lattice.json","hmm_score":-14.0}
```
