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
{"artifact":"data/releases/hmm/bmes_hmm_wordhub_lattice.nxhmm","hmm_score":-14.0}
```
