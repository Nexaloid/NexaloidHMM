from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


STATES = ("B", "M", "E", "S")
DEFAULT_ALLOWED_NEXT = {
    "B": ("M", "E"),
    "M": ("M", "E"),
    "E": ("B", "S"),
    "S": ("B", "S"),
}


def load_model(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def emission(model: dict, state: str, ch: str) -> float:
    return model["emission"][state].get(ch, model["unknown_emission"][state])


def prev_states(model: dict, state: str) -> list[str]:
    allowed_next = model.get("allowed_next", DEFAULT_ALLOWED_NEXT)
    return [prev for prev, next_states in allowed_next.items() if state in next_states]


def decode(model: dict, text: str) -> list[str]:
    if not text:
        return []

    scores = {
        state: model["start"][state] + emission(model, state, text[0])
        for state in ("B", "S")
    }
    paths = {state: [state] for state in scores}
    for ch in text[1:]:
        next_scores: dict[str, float] = {}
        next_paths: dict[str, list[str]] = {}
        for cur in STATES:
            prev_candidates = [prev for prev in prev_states(model, cur) if prev in scores]
            if not prev_candidates:
                continue
            best_prev = max(
                prev_candidates,
                key=lambda prev: scores[prev] + model["transition"][prev][cur],
            )
            next_scores[cur] = scores[best_prev] + model["transition"][best_prev][cur] + emission(model, cur, ch)
            next_paths[cur] = paths[best_prev] + [cur]
        scores = next_scores
        paths = next_paths

    final = max((state for state in ("E", "S") if state in scores), key=lambda state: scores[state])
    return tags_to_words(text, paths[final])


def tags_to_words(text: str, tags: list[str]) -> list[str]:
    out: list[str] = []
    start = 0
    for i, tag in enumerate(tags):
        if tag in {"E", "S"}:
            out.append(text[start : i + 1])
            start = i + 1
    if start < len(text):
        out.append(text[start:])
    return out


def spans(words: list[str]) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    cursor = 0
    for word in words:
        start = cursor
        cursor += len(word)
        out.add((start, cursor))
    return out


def iter_cases(path: Path):
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        raw_text, expected = line.split("\t", 1)
        yield raw_text, expected.split()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("data/tasks/unk_hmm/bmes_hmm_seed.json"))
    parser.add_argument("--eval", type=Path, default=Path("data/tasks/unk_hmm/eval_badcases.tsv"))
    parser.add_argument("--max-failures", type=int, default=-1)
    args = parser.parse_args()

    model = load_model(args.model)
    failed = 0
    total = 0
    token_tp = token_pred = token_gold = 0
    boundary_tp = boundary_pred = boundary_gold = 0
    for text, expected in iter_cases(args.eval):
        total += 1
        actual = decode(model, text)
        actual_spans = spans(actual)
        expected_spans = spans(expected)
        token_tp += len(actual_spans & expected_spans)
        token_pred += len(actual_spans)
        token_gold += len(expected_spans)
        actual_boundaries = {end for _, end in actual_spans if end < len(text)}
        expected_boundaries = {end for _, end in expected_spans if end < len(text)}
        boundary_tp += len(actual_boundaries & expected_boundaries)
        boundary_pred += len(actual_boundaries)
        boundary_gold += len(expected_boundaries)
        if actual == expected:
            print(f"PASS\t{text}")
        else:
            failed += 1
            if args.max_failures < 0 or failed <= args.max_failures:
                print(f"FAIL\t{text}")
                print(f"  expected\t{' '.join(expected)}")
                print(f"  actual\t{' '.join(actual)}")
    print(f"{total - failed}/{total} passed")
    print_metrics("token", token_tp, token_pred, token_gold)
    print_metrics("boundary", boundary_tp, boundary_pred, boundary_gold)
    return 1 if failed else 0


def print_metrics(name: str, tp: int, pred: int, gold: int) -> None:
    precision = tp / pred if pred else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"{name}_precision\t{precision:.4f}")
    print(f"{name}_recall\t{recall:.4f}")
    print(f"{name}_f1\t{f1:.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
