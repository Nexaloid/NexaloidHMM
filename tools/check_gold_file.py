"""Validate a real-text gold file and recover the per-span verdicts it encodes.

A segmentation file is only usable if each gold line reconstructs its source text exactly;
a stray or dropped space silently shifts every downstream span offset. On top of that check,
this compares each row against the base-dictionary and plugin segmentations recorded in the
review sheet, so the annotation comes back as an explicit list of span decisions instead of
an opaque wall of tokens.

    python tools/check_gold_file.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import eval_hmm_real  # noqa: E402

HARVEST = ROOT / "data" / "tasks" / "unk_hmm" / "real_text_harvest"


def read_rows(path: Path) -> list[list[str]]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rows.append(line.split("\t"))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "tasks" / "unk_hmm" / "eval_real.tsv")
    parser.add_argument("--template", type=Path, default=HARVEST / "gold_template.tsv")
    args = parser.parse_args()

    gold_rows = read_rows(args.gold)
    template = {parts[0]: parts for parts in read_rows(args.template) if len(parts) >= 4}

    bad: list[str] = []
    unrepresentable: list[str] = []
    accepted: dict[str, int] = {}
    rejected: dict[str, int] = {}
    custom: list[str] = []
    missing: list[str] = []
    equal_base = equal_plugin = 0

    for parts in gold_rows:
        if len(parts) < 2:
            bad.append(f"malformed row: {parts}")
            continue
        text, tokens = parts[0], parts[1].split()
        if "".join(tokens) != text:
            # A literal space in the source text is a format limitation, not a labelling
            # mistake: `text<TAB>word word` cannot tell a separator from a space character.
            if " " in text and "".join(tokens) == text.replace(" ", ""):
                unrepresentable.append(text)
            else:
                bad.append(f"text mismatch: {text!r}\n    gold  : {'|'.join(tokens)}")
        row = template.get(text)
        if row is None:
            missing.append(text)
            continue
        base, plugin = row[1].split(), row[2].split()
        if tokens == base:
            equal_base += 1
        if tokens == plugin:
            equal_plugin += 1
        if tokens not in (base, plugin):
            custom.append(text)
        # Attribute the difference: a merged span kept -> accepted, split back -> rejected.
        disputed = {word for word in plugin if len(word) >= 2 and word not in set(base)}
        for span in disputed:
            if span in tokens:
                accepted[span] = accepted.get(span, 0) + 1
            else:
                rejected[span] = rejected.get(span, 0) + 1

    print(f"rows\t{len(gold_rows)}")
    print(f"text_reconstruction\t{'OK' if not bad else 'FAILED'}")
    for line in bad[:10]:
        print(f"  BAD\t{line}")
    if unrepresentable:
        print(
            f"format_limited_rows\t{len(unrepresentable)}\t"
            "(source text contains a literal space; the scorer skips these)"
        )
        for text in unrepresentable:
            print(f"  SKIP\t{text}")
    if missing:
        print(f"not_in_template\t{len(missing)}")
        for text in missing[:5]:
            print(f"  {text}")
    print(f"equals_base\t{equal_base}\tequals_plugin\t{equal_plugin}\tcustom\t{len(custom)}")
    for text in custom:
        print(f"  CUSTOM\t{text}")

    print(f"\naccepted spans\t{len(accepted)}")
    for span, hits in sorted(accepted.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {span}\t{hits}")
    print(f"rejected spans\t{len(rejected)}")
    for span, hits in sorted(rejected.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {span}\t{hits}")

    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
