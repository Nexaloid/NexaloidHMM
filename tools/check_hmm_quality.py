from __future__ import annotations

import argparse
from pathlib import Path

import eval_bmes_hmm as pure
import eval_bmes_hmm_lattice as lattice


def score_cases(cases, decode):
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


def f1(tp: int, pred: int, gold: int) -> float:
    precision = tp / pred if pred else 0.0
    recall = tp / gold if gold else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def require(name: str, ok: bool) -> None:
    if not ok:
        raise SystemExit(f"quality gate failed: {name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("data/tasks/unk_hmm/bmes_hmm_wordhub.json"))
    parser.add_argument("--lexicon", type=Path, default=Path("data/tasks/unk_hmm/lexicon_wordhub.txt"))
    parser.add_argument("--badcases", type=Path, default=Path("data/tasks/unk_hmm/eval_badcases.tsv"))
    parser.add_argument("--heldout", type=Path, default=Path("data/tasks/unk_hmm/eval_wordhub.tsv"))
    parser.add_argument("--min-pure-token-f1", type=float, default=0.91)
    parser.add_argument("--min-lattice-token-f1", type=float, default=0.98)
    parser.add_argument("--min-lattice-boundary-f1", type=float, default=0.99)
    args = parser.parse_args()

    model = pure.load_model(args.model)
    lexicon = lattice.load_lexicon(args.lexicon)
    require("schema", model["schema"] == "nexaloid.hmm_bmes.v2")
    require("single_char", pure.decode(model, "我") == ["我"])

    badcases = list(pure.iter_cases(args.badcases))
    heldout = list(pure.iter_cases(args.heldout))
    pure_bad = score_cases(badcases, lambda text: pure.decode(model, text))
    pure_heldout = score_cases(heldout, lambda text: pure.decode(model, text))
    lattice_bad = score_cases(
        badcases,
        lambda text: lattice.decode(model, text, lexicon, 10, 2, 8.0, -4.0),
    )
    lattice_heldout = score_cases(
        heldout,
        lambda text: lattice.decode(model, text, lexicon, 10, 2, 8.0, -4.0),
    )

    require("pure badcases", pure_bad["passed"] == pure_bad["total"])
    require("lattice badcases", lattice_bad["passed"] == lattice_bad["total"])
    require("lattice heldout exact", lattice_heldout["passed"] == lattice_heldout["total"])
    require("pure heldout token_f1", pure_heldout["token_f1"] >= args.min_pure_token_f1)
    require("lattice heldout token_f1", lattice_heldout["token_f1"] >= args.min_lattice_token_f1)
    require("lattice heldout boundary_f1", lattice_heldout["boundary_f1"] >= args.min_lattice_boundary_f1)

    for name, metrics in (
        ("pure_badcases", pure_bad),
        ("pure_heldout", pure_heldout),
        ("lattice_badcases", lattice_bad),
        ("lattice_heldout", lattice_heldout),
    ):
        print(
            f"{name}\t{metrics['passed']}/{metrics['total']}"
            f"\ttoken_f1={metrics['token_f1']:.4f}"
            f"\tboundary_f1={metrics['boundary_f1']:.4f}"
        )
    print("quality_gate\tok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
