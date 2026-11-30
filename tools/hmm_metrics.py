"""Shared HMM metrics so the quality gate and the release manifest cannot disagree.

`export_nxhmm.py` calls `measure()` while writing the manifest, which means
`manifest["quality"]` is always recomputed from the checked-in inputs instead of
surviving as a hand-edited block that nothing rewrites.
"""
from __future__ import annotations

import random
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


def droppable_words(cases, lexicon: set[str]) -> set[str]:
    """Gold words that the shipped lexicon already knows, so lookup alone can produce them."""
    return {word for _, expected in cases for word in expected if word in lexicon}


def apply_dropout(lexicon: set[str], candidates: set[str], rate: float, seed: int = 0) -> tuple[set[str], set[str]]:
    """Return (kept lexicon, actually dropped words).

    Recovery must be scored over the dropped set only: counting every droppable word as
    dropped leaves the non-dropped half trivially recoverable and inflates the rate.
    """
    rng = random.Random(seed)
    dropped = {word for word in sorted(candidates) if rng.random() < rate}
    return lexicon - dropped, dropped


def measure_dropout(model: dict, cases, lexicon: set[str], dropped: set[str], decoder: dict) -> dict:
    """Score the lattice decoder with `dropped` removed from `lexicon`.

    Recovery is broken down by word length because the artifact's max_unknown_len caps
    how long an unknown word may be: anything longer is unrecoverable by construction,
    however good the model is.
    """
    decode = lambda text: lattice.decode(  # noqa: E731
        model,
        text,
        lexicon,
        decoder["max_word_len"],
        decoder["max_unknown_len"],
        decoder["lexicon_bonus"],
        decoder["unknown_penalty"],
    )
    exact = 0
    token_tp = token_pred = token_gold = 0
    dropped_total = dropped_hit = 0
    by_length: dict[int, list[int]] = {}
    for text, expected in cases:
        actual = decode(text)
        exact += actual == expected
        actual_spans, expected_spans = pure.spans(actual), pure.spans(expected)
        token_tp += len(actual_spans & expected_spans)
        token_pred += len(actual_spans)
        token_gold += len(expected_spans)
        produced = set(actual)
        for word in expected:
            if word in dropped:
                dropped_total += 1
                entry = by_length.setdefault(len(word), [0, 0])
                entry[1] += 1
                if word in produced:
                    dropped_hit += 1
                    entry[0] += 1
    lengths = {
        str(length): {
            "recovered": hit[0],
            "total": hit[1],
            "rate": round(hit[0] / hit[1], 4) if hit[1] else None,
        }
        for length, hit in sorted(by_length.items())
    }
    return {
        "exact": exact,
        "total": len(cases),
        "token_f1": round(f1(token_tp, token_pred, token_gold), 4),
        "dropped_words": len(dropped),
        "dropped_occurrences": dropped_total,
        "recovered": dropped_hit,
        "recovery": round(dropped_hit / dropped_total, 4) if dropped_total else None,
        "two_char_recovery": (lengths.get("2") or {}).get("rate"),
        "over_cap_recovered": sum(
            entry["recovered"] for length, entry in lengths.items() if int(length) > decoder["max_unknown_len"]
        ),
        "recovery_by_word_length": lengths,
    }


def dropout_report(model_path: Path, lexicon_path: Path, eval_path: Path, rates=(0.5, 1.0), seeds=1) -> dict:
    """Full lexicon-dropout report over an eval set, used by both the gate and the CLI."""
    model = pure.load_model(model_path)
    lexicon = lattice.load_lexicon(lexicon_path)
    cases = list(pure.iter_cases(eval_path))
    candidates = droppable_words(cases, lexicon)
    decoder = hmm_params.DECODER
    over_cap = sorted(word for word in candidates if len(word) > decoder["max_unknown_len"])
    runs = []
    for rate in rates:
        for seed in range(seeds):
            kept, dropped = apply_dropout(lexicon, candidates, rate, seed)
            run = measure_dropout(model, cases, kept, dropped, decoder)
            run["rate"] = rate
            run["seed"] = seed
            run["lexicon_size"] = len(kept)
            runs.append(run)
    return {
        "schema": "nexaloid.hmm_dropout.v1",
        "model": str(model_path).replace("\\", "/"),
        "eval": str(eval_path).replace("\\", "/"),
        "max_unknown_len": decoder["max_unknown_len"],
        "droppable_words": len(candidates),
        "droppable_words_over_cap": len(over_cap),
        "structurally_unrecoverable": over_cap[:20],
        "runs": runs,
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
        # The only numbers here that are not dictionary lookup: gold words are removed
        # from the lexicon, so the decoder has to synthesise them.
        "dropout": dropout_report(model_path, lexicon_path, heldout_path, (1.0,), 1),
    }
