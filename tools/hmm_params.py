"""Canonical HMM parameters and metrics (single source of truth).

Every tool that needs decoder tuning, runtime candidate scoring, or quality-gate
thresholds imports them from here instead of repeating literals. `export_nxhmm.py`
writes these values into the release manifest, so the shipped artifact carries the
numbers that produced it and downstream bindings can read them rather than invent
their own.

The Zig plugin (`plugins/hmm_lattice_plugin.zig`) has its own compiled-in defaults.
`check_nxhmm.py` diffs `RUNTIME` against that source so the two sides cannot drift
silently.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Lattice decoder exported into the .nxhmm header and manifest["decoder"].
DECODER = {
    "max_word_len": 10,
    "max_unknown_len": 2,
    "lexicon_bonus": 8.0,
    "unknown_penalty": -4.0,
}

# Candidate edge scores the runtime plugin actually uses. These are *not* the
# lattice bonus/penalty above: the plugin injects candidates and the core Viterbi
# decides, so the runtime has a different (weaker) decoding strategy than the
# Python quality-gate lattice. Keep both sets explicit; never conflate them.
# abi_version and plugin_version identify the binary these numbers describe;
# check_nxhmm.py re-reads both from the plugin source and fails on a mismatch.
RUNTIME = {
    "hmm_score": -14.0,
    "lexicon_score": -5.0,
    "abi_version": 2,
    "plugin_version": "2026.12.01",
}

GATES = {
    "min_pure_token_f1": 0.91,
    "min_lattice_token_f1": 0.98,
    "min_lattice_boundary_f1": 0.99,
    # Unknown-word recovery with every droppable gold word removed from the lexicon.
    # These are the only numbers here that are not dictionary lookup: measured 2026-11-30
    # at token_f1 0.7775 and 2-character recovery 0.9894.
    "min_dropout_token_f1": 0.75,
    "min_two_char_recovery": 0.95,
    # Ratchet on human-labeled real text, NOT an aspiration. Measured 2026-11-30 against
    # 34 usable hand-adjudicated sentences: the Python lattice decoder scores token F1
    # 0.6259 and the shipped runtime plugin 0.8761 versus 0.9538 with no plugin at all.
    # The target is 0.90; until the plugin stops over-merging that is a goal, not a gate,
    # so this floor only exists to stop real-text behaviour getting worse from here.
    "min_real_token_f1": 0.60,
    "real_token_f1_target": 0.90,
}
REAL_EVAL = ROOT / "data" / "tasks" / "unk_hmm" / "eval_real.tsv"
REAL_REPORT = ROOT / "data" / "tasks" / "unk_hmm" / "real_text_report.json"
REAL_BASELINE = ROOT / "data" / "releases" / "hmm" / "runtime_real_baseline.json"
DROPOUT_REPORT = ROOT / "data" / "tasks" / "unk_hmm" / "dropout_wordhub.json"

MODEL = ROOT / "data" / "tasks" / "unk_hmm" / "bmes_hmm_wordhub.json"
LEXICON = ROOT / "data" / "tasks" / "unk_hmm" / "lexicon_wordhub.txt"
TRAIN = ROOT / "data" / "tasks" / "unk_hmm" / "train_wordhub.txt"
BADCASES = ROOT / "data" / "tasks" / "unk_hmm" / "eval_badcases.tsv"
HELDOUT = ROOT / "data" / "tasks" / "unk_hmm" / "eval_wordhub.tsv"
ARTIFACT = ROOT / "data" / "releases" / "hmm" / "bmes_hmm_wordhub_lattice.nxhmm"
MANIFEST = ROOT / "data" / "releases" / "hmm" / "bmes_hmm_wordhub_lattice.manifest.json"
# Runtime numbers measured by Nexaloid/tools/hmm_runtime_baseline.py against the
# real plugin + core, then committed here so the release manifest can carry them.
RUNTIME_BASELINE = ROOT / "data" / "releases" / "hmm" / "runtime_plugin_baseline.json"
# The runtime plugin source; in the sibling checkout because the plugin builds
# from Nexaloid and this repository only mirrors it.
PLUGIN_SOURCE = ROOT.parent / "Nexaloid" / "tools" / "hmm_lattice_plugin.zig"
