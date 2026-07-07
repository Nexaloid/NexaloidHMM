from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


STATES = ("B", "M", "E", "S")
START_STATES = ("B", "S")
ALLOWED_NEXT = {
    "B": ("M", "E"),
    "M": ("M", "E"),
    "E": ("B", "S"),
    "S": ("B", "S"),
}


def word_tags(word: str) -> list[str]:
    if len(word) == 1:
        return ["S"]
    if len(word) == 2:
        return ["B", "E"]
    return ["B"] + ["M"] * (len(word) - 2) + ["E"]


def iter_sentences(path: Path):
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        yield line.split()


def log_probs(counter: Counter[str], keys: tuple[str, ...], smoothing: float) -> dict[str, float]:
    total = sum(counter.values()) + smoothing * len(keys)
    return {key: math.log((counter[key] + smoothing) / total) for key in keys}


def train(path: Path, smoothing: float) -> dict:
    start_counts: Counter[str] = Counter()
    trans_counts: dict[str, Counter[str]] = defaultdict(Counter)
    emit_counts: dict[str, Counter[str]] = defaultdict(Counter)
    vocab: set[str] = set()
    sentence_count = 0

    for words in iter_sentences(path):
        chars: list[str] = []
        tags: list[str] = []
        for word in words:
            chars.extend(word)
            tags.extend(word_tags(word))
        if not chars:
            continue
        sentence_count += 1
        start_counts[tags[0]] += 1
        for ch, tag in zip(chars, tags):
            emit_counts[tag][ch] += 1
            vocab.add(ch)
        for prev, cur in zip(tags, tags[1:]):
            trans_counts[prev][cur] += 1

    emissions: dict[str, dict[str, float]] = {}
    unknown: dict[str, float] = {}
    for state in STATES:
        total = sum(emit_counts[state].values()) + smoothing * (len(vocab) + 1)
        emissions[state] = {
            ch: math.log((count + smoothing) / total)
            for ch, count in sorted(emit_counts[state].items())
        }
        unknown[state] = math.log(smoothing / total)

    return {
        "schema": "nexaloid.hmm_bmes.v2",
        "states": list(STATES),
        "start_states": list(START_STATES),
        "allowed_next": {state: list(next_states) for state, next_states in ALLOWED_NEXT.items()},
        "smoothing": smoothing,
        "sentence_count": sentence_count,
        "vocab_size": len(vocab),
        "start": log_probs(start_counts, START_STATES, smoothing),
        "transition": {
            state: log_probs(trans_counts[state], ALLOWED_NEXT[state], smoothing)
            for state in STATES
        },
        "emission": emissions,
        "unknown_emission": unknown,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/tasks/unk_hmm/train_seed.txt"))
    parser.add_argument("--out", type=Path, default=Path("data/tasks/unk_hmm/bmes_hmm_seed.json"))
    parser.add_argument("--smoothing", type=float, default=0.1)
    args = parser.parse_args()

    model = train(args.train, args.smoothing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"sentences\t{model['sentence_count']}")
    print(f"vocab\t{model['vocab_size']}")
    print(f"wrote\t{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
