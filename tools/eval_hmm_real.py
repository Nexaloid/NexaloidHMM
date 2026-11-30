"""Score the HMM on real, human-labeled text — and make the gates self-activating.

`eval_wordhub.tsv` is template-derived and 98.3% of its expected words are embedded in the
shipped artifact, so it cannot show unknown-word recovery on prose. `hmm_real_text_harvest.py`
in the Nexaloid repository produces `review_pending.tsv`: real sentences where the plugin
changed the segmentation, with every novel span attributed to the lexicon or BMES channel.
A person has to decide those spans; nothing here invents labels.

Fill in column 5 (`gold`) of a copy of that queue as a tab-separated
`text<TAB>gold words` file at `data/tasks/unk_hmm/eval_real.tsv`, and this tool starts
reporting on it. While that file is absent the gates stay green and say so explicitly, so
the missing input is visible instead of silently assumed solved.

    python tools/eval_hmm_real.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import eval_bmes_hmm as pure
import eval_bmes_hmm_lattice as lattice
import hmm_metrics
import hmm_params

REAL_EVAL = hmm_params.ROOT / "data" / "tasks" / "unk_hmm" / "eval_real.tsv"


def labeled_cases(path: Path) -> list[tuple[str, list[str]]]:
    if not path.exists():
        return []
    cases = []
    # utf-8-sig: a person labeling this file on Windows will very likely save it with a
    # BOM, which would silently corrupt the first sentence and skew the whole gate.
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2 or not parts[1].strip():
            continue  # unlabeled row: skip rather than treat the plugin output as truth
        cases.append((parts[0], parts[1].split()))
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=Path, default=REAL_EVAL)
    parser.add_argument("--model", type=Path, default=hmm_params.MODEL)
    parser.add_argument("--lexicon", type=Path, default=hmm_params.LEXICON)
    parser.add_argument("--min-token-f1", type=float, default=hmm_params.GATES["min_real_token_f1"])
    parser.add_argument("--out", type=Path, default=hmm_params.REAL_REPORT)
    args = parser.parse_args()

    cases = labeled_cases(args.eval)
    if not cases:
        print(f"real_text_eval\tskipped\tno labeled rows in {args.eval}")
        print(
            "action\tlabel column 5 of real_text_harvest/review_pending.tsv and copy it here as"
            " 'text<TAB>gold words'; the gates pick it up automatically"
        )
        return 0

    model = pure.load_model(args.model)
    lexicon = lattice.load_lexicon(args.lexicon)
    coverage = hmm_metrics.lexicon_coverage(cases, lexicon)
    lattice_run = hmm_metrics.score_cases(
        cases, lambda text: lattice.decode(
            model,
            text,
            lexicon,
            hmm_params.DECODER["max_word_len"],
            hmm_params.DECODER["max_unknown_len"],
            hmm_params.DECODER["lexicon_bonus"],
            hmm_params.DECODER["unknown_penalty"],
        )
    )
    pure_run = hmm_metrics.score_cases(cases, lambda text: pure.decode(model, text))
    dropout = hmm_metrics.dropout_report(args.model, args.lexicon, args.eval, (1.0,), 1)["runs"][0]

    print(f"real_text_cases\t{len(cases)}")
    print(
        f"real_lexicon_overlap\t{coverage['word_overlap']:.4f}"
        f"\tfully_covered_cases={coverage['cases_fully_covered']}/{coverage['cases_total']}"
    )
    print(f"real_lattice\t{lattice_run['passed']}/{lattice_run['total']}\ttoken_f1={lattice_run['token_f1']:.4f}")
    print(f"real_pure\t{pure_run['passed']}/{pure_run['total']}\ttoken_f1={pure_run['token_f1']:.4f}")
    print(
        f"real_dropout\ttoken_f1={dropout['token_f1']:.4f}"
        f"\ttwo_char_recovery={dropout['two_char_recovery']}\tover_cap={dropout['over_cap_recovered']}"
    )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "schema": "nexaloid.hmm_real_text.v1",
                    "eval": str(args.eval).replace("\\", "/"),
                    "cases": len(cases),
                    "lexicon_coverage": coverage,
                    "lattice": lattice_run,
                    "pure": pure_run,
                    "dropout": dropout,
                },
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"wrote\t{args.out}")

    if lattice_run["token_f1"] < args.min_token_f1:
        raise SystemExit(
            f"real-text token F1 {lattice_run['token_f1']:.4f} below floor {args.min_token_f1}"
        )
    print("real_text_gate\tok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
