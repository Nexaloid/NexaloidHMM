"""Turn span-level verdicts into confirmed gold rows, so annotating is one short answer.

The 36 manual sentences collapse to 42 distinct disputed spans (`好的` alone accounts for
eight of them), because most disagreements are the same merge repeated. Deciding a span once
is both less work and more consistent than deciding each sentence separately.

Each accepted span stays merged; each rejected span is split back into whatever the base
dictionary had at that character range. A sentence is written only when every one of its
disputed spans has been decided, so partial progress is always safe and the gates only ever
see rows you actually adjudicated.

    python tools/apply_span_decisions.py --accept 差评,卫衣,泳镜 --reject 注的,件有
    python tools/apply_span_decisions.py --accept-file yes.txt --reject-file no.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARVEST = ROOT / "data" / "tasks" / "unk_hmm" / "real_text_harvest"
TEMPLATE = HARVEST / "gold_template.tsv"
DEFAULT_OUT = ROOT / "data" / "tasks" / "unk_hmm" / "eval_real.tsv"


def read_rows(path: Path) -> list[list[str]]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rows.append(line.split("\t"))
    return rows


def read_words(values: list[str], files: list[Path]) -> set[str]:
    words: set[str] = set()
    for value in values:
        words.update(part.strip() for part in value.replace(",", " ").split() if part.strip())
    for path in files:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#")[0].strip()
            if line:
                words.update(line.replace(",", " ").split())
    return words


def span_positions(text: str, tokens: list[str]) -> list[tuple[int, int, str]]:
    """Character ranges for a segmentation, walking the text left to right."""
    out: list[tuple[int, int, str]] = []
    cursor = 0
    for token in tokens:
        index = text.find(token, cursor)
        if index < 0:
            return []
        out.append((index, index + len(token), token))
        cursor = index + len(token)
    return out


def build_gold(text: str, base: list[str], plugin: list[str], accept: set[str], reject: set[str]) -> tuple[list[str] | None, list[str]]:
    """Rebuild the segmentation from per-span verdicts.

    Returns (tokens, undecided). tokens is None when some disputed span has no verdict.
    """
    base_ranges = span_positions(text, base)
    plugin_ranges = span_positions(text, plugin)
    if not base_ranges or not plugin_ranges:
        return None, ["<alignment failed>"]
    bases = set(base)
    gold: list[str] = []
    undecided: list[str] = []
    for start, end, token in plugin_ranges:
        if token in bases:
            gold.append(token)
            continue
        if len(token) < 2:
            gold.append(token)
            continue
        if token in accept:
            gold.append(token)
            continue
        if token in reject:
            gold.extend(name for bstart, bend, name in base_ranges if start <= bstart and bend <= end)
            continue
        undecided.append(token)
        gold.append(token)
    return (None if undecided else gold), undecided


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--accept", action="append", default=[], help="Comma or space separated spans to keep merged.")
    parser.add_argument("--reject", action="append", default=[], help="Comma or space separated spans to split back.")
    parser.add_argument("--accept-file", type=Path, action="append", default=[])
    parser.add_argument("--reject-file", type=Path, action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    accept = read_words(args.accept, args.accept_file)
    reject = read_words(args.reject, args.reject_file)
    overlap = accept & reject
    if overlap:
        raise SystemExit(f"span(s) both accepted and rejected: {sorted(overlap)}")
    if not accept and not reject:
        raise SystemExit("nothing to do: pass --accept and/or --reject")

    rows = read_rows(args.template)
    written: list[str] = []
    skipped: dict[str, list[str]] = {}
    preexisting: list[str] = []
    if args.out.exists():
        preexisting = [
            f"{parts[0]}\t{' '.join(parts[1].split())}"
            for parts in read_rows(args.out)
            if len(parts) >= 2
        ]

    for parts in rows:
        if len(parts) < 4:
            continue
        text, base_text, plugin_text = parts[0], parts[1], parts[2]
        suggestion = parts[3]
        prefilled = parts[4].strip() if len(parts) >= 5 else ""
        if suggestion != "manual" and prefilled:
            # Auto-suggested rows stay unconfirmed until a person strips the tag, so this
            # tool never promotes corpus evidence into gold on its own.
            if "[auto:" in prefilled:
                continue
            written.append(f"{text}\t{' '.join(prefilled.split())}")
            continue
        base, plugin = base_text.split(), plugin_text.split()
        if base == plugin:
            continue
        gold, undecided = build_gold(text, base, plugin, accept, reject)
        if undecided:
            for span in set(undecided):
                skipped.setdefault(span, []).append(text)
            continue
        if gold:
            written.append(f"{text}\t{' '.join(gold)}")

    seen: set[str] = set()
    lines: list[str] = []
    for row in [*preexisting, *written]:
        text = row.split("\t")[0]
        if text in seen:
            continue
        seen.add(text)
        lines.append(row)

    print(f"verdicts\taccept={len(accept)}\treject={len(reject)}")
    print(f"confirmed_rows\t{len(lines)}")
    if skipped:
        print(f"still_undecided_spans\t{len(skipped)}")
        for span, hits in sorted(skipped.items(), key=lambda kv: -len(kv[1]))[:12]:
            print(f"  {span}\t{len(hits)} row(s)")
    if args.dry_run:
        for line in lines[:8]:
            print(f"  preview: {line}")
        print("dry-run: nothing written")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote\t{args.out}")
    print("next\tpython tools/eval_hmm_real.py   (gates now enforce real-text F1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
