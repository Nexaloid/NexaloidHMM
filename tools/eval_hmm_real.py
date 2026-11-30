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
    """Read confirmed gold rows.

    Accepts either the canonical two-column form (``text<TAB>gold``) or the five-column
    ``gold_template.tsv`` produced by ``Nexaloid/tools/hmm_review_sheet.py``
    (``text<TAB>base<TAB>plugin<TAB>suggestion<TAB>gold``), taking the last column. Without
    this, a reviewer who saves the template as-is would silently feed the *base* column in as
    gold and certify the very behaviour under test.

    Rows whose gold still carries an ``[auto:...]`` marker are skipped: those are the tool's
    suggestions, not human decisions, and must not count as labels until confirmed.

    Rows that do not reconstruct their source text are skipped and counted, so a malformed or
    space-bearing annotation degrades the sample size rather than silently shifting every span
    offset in the score.
    """
    if not path.exists():
        return []
    cases = []
    dropped = 0
    # utf-8-sig: a person labeling this file on Windows will very likely save it with a
    # BOM, which would silently corrupt the first sentence and skew the whole gate.
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        # Do not strip the line first: an empty trailing gold column is exactly what an
        # unreviewed manual row looks like, and rstrip() would remove its tab and make the
        # row appear to have four columns, silently promoting column 2 (the base dictionary
        # output) to gold.
        parts = [column.strip() for column in raw.split("\t")]
        if len(parts) >= 5:
            gold = parts[4]  # gold_template.tsv: text, base, plugin, suggestion, gold
        elif len(parts) == 2:
            gold = parts[1]  # canonical eval_real.tsv: text, gold
        else:
            continue  # malformed or unreviewed row
        if not gold or "[auto:" in gold:
            continue  # unlabeled or merely auto-suggested: never treat as truth
        tokens = gold.split("[auto:")[0].split()
        if not tokens:
            continue
        # Skip rows that cannot reconstruct their source text. `text<TAB>word word` cannot
        # represent a text containing a literal space, and every metric here derives character
        # offsets by accumulating token lengths, so one lost space shifts all later spans and
        # corrupts the whole score rather than just that row.
        if "".join(tokens) != parts[0]:
            dropped += 1
            continue
        cases.append((parts[0], tokens))
    if dropped:
        print(
            f"dropped_unrepresentable_rows\t{dropped}\t"
            "(gold does not reconstruct the text; usually a literal space in the source)"
        )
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
            "action\tconfirm rows in real_text_harvest/gold_template.tsv (delete the [auto:...] tag,"
            " or fill column 5 for suggestion=manual rows); the gates pick it up automatically"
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
