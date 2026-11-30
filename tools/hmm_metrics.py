"""Shared HMM metrics so the quality gate and the release manifest cannot disagree.

`export_nxhmm.py` calls `measure()` while writing the manifest, which means
`manifest["quality"]` is always recomputed from the checked-in inputs instead of
surviving as a hand-edited block that nothing rewrites.
"""
from __future__ import annotations

from pathlib import Path

import eval_bmes_hmm as pure
import eval_bmes_hmm_lattice as lattice
import hmm_params


def f1(tp: int, pred: int, gold: int) -> float:
    precision = tp / pred if pred else 0.0
    recall = tp / gold if gold else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def score_cases(cases, decode) -> dict:
    total = failed = 0
    token_tp = token_pred = token_gold = 0
    boundary_tp = boundary_pred = boundary_gold = 0
    for text, expected in cases:
        total += 1
        actual = decode(text)
        actual_spans = pure.spans(actual)
        expected_spans = pure.spans(expected)
        token_tp += len(actual_spans & expected_spans)
        token_pred += len(actual_spans)
        token_gold += len(expected_spans)
        actual_boundaries = {end for _, end in actual_spans if end < len(text)}
        expected_boundaries = {end for _, end in expected_spans if end < len(text)}
        boundary_tp += len(actual_boundaries & expected_boundaries)
        boundary_pred += len(actual_boundaries)
        boundary_gold += len(expected_boundaries)
        failed += actual != expected
    return {
        "passed": total - failed,
        "total": total,
        "token_f1": f1(token_tp, token_pred, token_gold),
        "boundary_f1": f1(boundary_tp, boundary_pred, boundary_gold),
    }


def lattice_decode(model: dict, lexicon: set[str]):
    decoder = hmm_params.DECODER
    return lambda text: lattice.decode(
        model,
        text,
        lexicon,
        decoder["max_word_len"],
        decoder["max_unknown_len"],
        decoder["lexicon_bonus"],
        decoder["unknown_penalty"],
    )


def lexicon_coverage(cases, lexicon: set[str]) -> dict:
    """How much of the expected answer is already sitting in the shipped lexicon.

    The runtime artifact embeds the lexicon and the plugin proposes every entry of it
    as a candidate. Any word the eval expects that already exists there needs no HMM
    at all, so a high ratio means this set measures dictionary lookup rather than
    unknown-word recovery. Report it next to the F1 so the two are never confused.
    """
    words = covered = 0
    cases_full = cases_total = 0
    for _, expected in cases:
        cases_total += 1
        case_covered = 0
        for word in expected:
            words += 1
            if word in lexicon:
                covered += 1
                case_covered += 1
        cases_full += case_covered == len(expected) and len(expected) > 0
    return {
        "expected_words": words,
        "words_in_lexicon": covered,
        "word_overlap": round(covered / words, 6) if words else 0.0,
        "cases_total": cases_total,
        "cases_fully_covered": cases_full,
        "case_full_coverage": round(cases_full / cases_total, 6) if cases_total else 0.0,
    }


def measure(
    model_path: Path,
    lexicon_path: Path,
    badcases_path: Path,
    heldout_path: Path,
) -> dict:
    """Score both decoders on both eval sets, using the canonical decoder params."""
    model = pure.load_model(model_path)
    lexicon = lattice.load_lexicon(lexicon_path)
    badcases = list(pure.iter_cases(badcases_path))
    heldout = list(pure.iter_cases(heldout_path))
    decode = lattice_decode(model, lexicon)
    return {
        "pure_badcases": score_cases(badcases, lambda text: pure.decode(model, text)),
        "pure_heldout": score_cases(heldout, lambda text: pure.decode(model, text)),
        "lattice_badcases": score_cases(badcases, decode),
        "lattice_heldout": score_cases(heldout, decode),
        "lexicon_coverage": {
            "heldout": lexicon_coverage(heldout, lexicon),
            "badcases": lexicon_coverage(badcases, lexicon),
            "lexicon_size": len(lexicon),
        },
    }
