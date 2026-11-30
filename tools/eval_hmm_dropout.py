"""CLI over the lexicon-dropout measurement in `hmm_metrics`.

`eval_wordhub.tsv` is built from the same WordHub slices as `lexicon_wordhub.txt`, and
the shipped artifact embeds that lexicon, so 98.3% of the expected words are already
known to the decoder. On that set the BMES channel adds +0.0000 token F1: the quality
gate measures dictionary lookup, not unknown-word recovery.

This keeps the existing gold labels and instead *removes* a seeded slice of them from
the lexicon at decode time, so recovery is a real measurement. Rate 1.0 drops every
droppable gold word and isolates the decoder.

    python tools/eval_hmm_dropout.py
    python tools/eval_hmm_dropout.py --rates 0.5 1 --seeds 3 --out data/tasks/unk_hmm/dropout_wordhub.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import hmm_metrics
import hmm_params


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=hmm_params.MODEL)
    parser.add_argument("--lexicon", type=Path, default=hmm_params.LEXICON)
    parser.add_argument("--eval", type=Path, default=hmm_params.HELDOUT)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.5, 1.0])
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--out", type=Path, default=hmm_params.DROPOUT_REPORT)
    args = parser.parse_args()

    report = hmm_metrics.dropout_report(args.model, args.lexicon, args.eval, args.rates, args.seeds)
    for run in report["runs"]:
        print(
            f"rate={run['rate']:g}\tseed={run['seed']}\tlexicon={run['lexicon_size']}"
            f"\tdropped={run['dropped_words']}\ttoken_f1={run['token_f1']:.4f}"
            f"\texact={run['exact']}/{run['total']}\trecovery={run['recovery']}"
            f"\t2字恢复={run['two_char_recovery']}"
        )
        detail = "  ".join(
            f"{length}字:{entry['recovered']}/{entry['total']}"
            for length, entry in run["recovery_by_word_length"].items()
        )
        if detail:
            print(f"        by length  {detail}")
        over_cap = run["over_cap_recovered"]
        print(f"        recovered above max_unknown_len({report['max_unknown_len']}): {over_cap}")

    print(
        f"droppable_words\t{report['droppable_words']}"
        f"\tover_cap\t{report['droppable_words_over_cap']}"
        f"\t({report['droppable_words_over_cap'] / report['droppable_words']:.1%} of droppable gold"
        " is structurally unrecoverable)"
    )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"wrote\t{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
