from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import jieba


HAN = re.compile(r"[\u3400-\u9fff]")
SPLIT = re.compile(r"[，。！？；,.!?;、\s]+")


def iter_base(path: Path):
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            yield line


def words_from_text(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for part in SPLIT.split(text.strip()):
        if len(part) < 2 or not HAN.search(part):
            continue
        words = [word.strip() for word in jieba.cut(part, HMM=True) if word.strip()]
        if len(words) >= 2:
            rows.append(words)
    return rows


def iter_jd_rows(root: Path, limit: int, max_chars: int):
    count = 0
    for path in (root / "train.csv", root / "dev.csv"):
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as fh:
            for row in csv.DictReader(fh):
                text = (row.get("sentence") or "").strip()
                if not text:
                    continue
                for words in words_from_text(text[:max_chars]):
                    yield " ".join(words)
                    count += 1
                    if count >= limit:
                        return


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wordhub", type=Path, default=Path(r"G:\WordHub"))
    parser.add_argument("--base", type=Path, default=Path("data/tasks/unk_hmm/train_wordhub.txt"))
    parser.add_argument("--out", type=Path, default=Path("data/tasks/unk_hmm/train_wordhub_jieba.txt"))
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--max-chars", type=int, default=80)
    args = parser.parse_args()

    rows = list(iter_base(args.base))
    base_count = len(rows)
    rows.extend(iter_jd_rows(args.wordhub / "jd", args.rows, args.max_chars))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(f"base_rows\t{base_count}")
    print(f"teacher_rows\t{len(rows) - base_count}")
    print(f"rows\t{len(rows)}")
    print(f"wrote\t{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
