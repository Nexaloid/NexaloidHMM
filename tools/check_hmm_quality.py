from __future__ import annotations

import argparse
from pathlib import Path

import eval_hmm_real
import hmm_metrics
import hmm_params


def require(name: str, ok: bool) -> None:
    if not ok:
        raise SystemExit(f"quality gate failed: {name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=hmm_params.MODEL)
    parser.add_argument("--lexicon", type=Path, default=hmm_params.LEXICON)
    parser.add_argument("--badcases", type=Path, default=hmm_params.BADCASES)
    parser.add_argument("--heldout", type=Path, default=hmm_params.HELDOUT)
    parser.add_argument("--real-eval", type=Path, default=hmm_params.REAL_EVAL)
    parser.add_argument("--min-pure-token-f1", type=float, default=hmm_params.GATES["min_pure_token_f1"])
    parser.add_argument("--min-lattice-token-f1", type=float, default=hmm_params.GATES["min_lattice_token_f1"])
    parser.add_argument("--min-lattice-boundary-f1", type=float, default=hmm_params.GATES["min_lattice_boundary_f1"])
    parser.add_argument("--min-dropout-token-f1", type=float, default=hmm_params.GATES["min_dropout_token_f1"])
    parser.add_argument("--min-two-char-recovery", type=float, default=hmm_params.GATES["min_two_char_recovery"])
    args = parser.parse_args()

    model = hmm_metrics.pure.load_model(args.model)
    require("schema", model["schema"] == "nexaloid.hmm_bmes.v2")
    require("single_char", hmm_metrics.pure.decode(model, "我") == ["我"])

    metrics = hmm_metrics.measure(args.model, args.lexicon, args.badcases, args.heldout)
    pure_bad = metrics["pure_badcases"]
    pure_heldout = metrics["pure_heldout"]
    lattice_bad = metrics["lattice_badcases"]
    lattice_heldout = metrics["lattice_heldout"]

    require("pure badcases", pure_bad["passed"] == pure_bad["total"])
    require("lattice badcases", lattice_bad["passed"] == lattice_bad["total"])
    require("lattice heldout exact", lattice_heldout["passed"] == lattice_heldout["total"])
    require("pure heldout token_f1", pure_heldout["token_f1"] >= args.min_pure_token_f1)
    require("lattice heldout token_f1", lattice_heldout["token_f1"] >= args.min_lattice_token_f1)
    require("lattice heldout boundary_f1", lattice_heldout["boundary_f1"] >= args.min_lattice_boundary_f1)

    # Dictionary-lookup scores can stay perfect while unknown-word recovery rots, because
    # the shipped lexicon already contains nearly every expected word. These floors are on
    # a run with the gold words removed from the lexicon.
    dropout = metrics["dropout"]["runs"][0]
    require("dropout token_f1", dropout["token_f1"] >= args.min_dropout_token_f1)
    require("dropout two_char_recovery", (dropout["two_char_recovery"] or 0.0) >= args.min_two_char_recovery)

    for name, result in metrics.items():
        if name in ("lexicon_coverage", "dropout"):
            continue
        print(
            f"{name}\t{result['passed']}/{result['total']}"
            f"\ttoken_f1={result['token_f1']:.4f}"
            f"\tboundary_f1={result['boundary_f1']:.4f}"
        )
    coverage = metrics["lexicon_coverage"]["heldout"]
    print(
        f"heldout_lexicon_overlap\t{coverage['word_overlap']:.4f}"
        f"\t({coverage['words_in_lexicon']}/{coverage['expected_words']} expected words ship inside the lexicon)"
    )
    print(
        f"heldout_cases_fully_covered\t{coverage['cases_fully_covered']}/{coverage['cases_total']}"
        f"\t({coverage['case_full_coverage']:.4f})"
    )
    print(
        f"dropout_heldout\ttoken_f1={dropout['token_f1']:.4f}"
        f"\texact={dropout['exact']}/{dropout['total']}"
        f"\ttwo_char_recovery={dropout['two_char_recovery']}"
        f"\tover_cap_words={metrics['dropout']['droppable_words_over_cap']}"
        f"/{metrics['dropout']['droppable_words']}"
    )
    # Self-activating real-text gate. eval_wordhub cannot show unknown-word recovery on
    # prose, so the moment eval_real.tsv gains human labels this starts enforcing it.
    # While nobody has labeled the review queue it reports skipped instead of pretending.
    real_cases = eval_hmm_real.labeled_cases(args.real_eval)
    if real_cases:
        lexicon = hmm_metrics.lattice.load_lexicon(args.lexicon)
        real = hmm_metrics.score_cases(real_cases, hmm_metrics.lattice_decode(model, lexicon))
        print(f"real_heldout\t{real['passed']}/{real['total']}\ttoken_f1={real['token_f1']:.4f}")
        require("real heldout token_f1", real["token_f1"] >= hmm_params.GATES["min_real_token_f1"])
    else:
        print(f"real_heldout\tskipped\tno labeled rows in {args.real_eval}")

    print("quality_gate\tok")
    print(
        "note\tlattice_* is the Python lexicon-lattice decoder. The shipped runtime loads "
        "the candidate-provider plugin and measures lower; see manifest['runtime_plugin_baseline'] "
        "and manifest['quality']['lexicon_coverage']."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
