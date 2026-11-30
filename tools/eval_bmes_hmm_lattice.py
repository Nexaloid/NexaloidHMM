from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

from eval_bmes_hmm import emission, iter_cases, load_model, print_metrics, spans
from hmm_params import DECODER
from train_bmes_hmm import word_tags


def load_lexicon(path: Path) -> set[str]:
    words: Counter[str] = Counter()
    split_compounds: Counter[str] = Counter()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        row = line.split()
        words.update(row)
        split_compounds.update(left + right for left, right in zip(row, row[1:]))
    return {
        word
        for word, count in words.items()
        if split_compounds.get(word, 0) < count
    }


def word_score(model: dict, word: str, prev_tag: str | None) -> tuple[float, str] | None:
    tags = word_tags(word)
    if prev_tag is None:
        if tags[0] not in model["start"]:
            return None
        score = model["start"][tags[0]]
    else:
        score = model["transition"].get(prev_tag, {}).get(tags[0], -math.inf)
        if not math.isfinite(score):
            return None
    for i, (ch, tag) in enumerate(zip(word, tags)):
        score += emission(model, tag, ch)
        if i:
            score += model["transition"][tags[i - 1]][tag]
    return score, tags[-1]


def decode(
    model: dict,
    text: str,
    lexicon: set[str],
    max_word_len: int,
    max_unknown_len: int,
    lexicon_bonus: float,
    unknown_penalty: float,
) -> list[str]:
    if not text:
        return []
    dp: list[dict[str, tuple[float, list[str]]]] = [{} for _ in range(len(text) + 1)]
    dp[0][None] = (0.0, [])  # type: ignore[index]
    for start in range(len(text)):
        if not dp[start]:
            continue
        for end in range(start + 1, min(len(text), start + max_word_len) + 1):
            word = text[start:end]
            known = word in lexicon
            if len(word) > 1 and not known and len(word) > max_unknown_len:
                continue
            bonus = lexicon_bonus * (len(word) - 1) if len(word) > 1 and known else 0.0
            penalty = unknown_penalty * (len(word) - 1) if len(word) > 1 and not known else 0.0
            for prev_tag, (base, path) in dp[start].items():
                scored = word_score(model, word, prev_tag)
                if scored is None:
                    continue
                score, last_tag = scored
                total = base + score + bonus + penalty
                best = dp[end].get(last_tag)
                if best is None or total > best[0]:
                    dp[end][last_tag] = (total, path + [word])
    finals = [(score, path) for tag, (score, path) in dp[-1].items() if tag in {"E", "S"}]
    if not finals:
        return list(text)
    return max(finals, key=lambda item: item[0])[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("data/tasks/unk_hmm/bmes_hmm_wordhub.json"))
    parser.add_argument("--eval", type=Path, default=Path("data/tasks/unk_hmm/eval_wordhub.tsv"))
    parser.add_argument("--lexicon", type=Path, default=Path("data/tasks/unk_hmm/train_wordhub.txt"))
    parser.add_argument("--max-word-len", type=int, default=DECODER["max_word_len"])
    parser.add_argument("--max-unknown-len", type=int, default=DECODER["max_unknown_len"])
    parser.add_argument("--lexicon-bonus", type=float, default=DECODER["lexicon_bonus"])
    parser.add_argument("--unknown-penalty", type=float, default=DECODER["unknown_penalty"])
    parser.add_argument("--max-failures", type=int, default=-1)
    args = parser.parse_args()

    model = load_model(args.model)
    lexicon = load_lexicon(args.lexicon)
    failed = total = 0
    token_tp = token_pred = token_gold = 0
    boundary_tp = boundary_pred = boundary_gold = 0
    for text, expected in iter_cases(args.eval):
        total += 1
        actual = decode(
            model,
            text,
            lexicon,
            args.max_word_len,
            args.max_unknown_len,
            args.lexicon_bonus,
            args.unknown_penalty,
        )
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
        if actual != expected:
            failed += 1
            if args.max_failures < 0 or failed <= args.max_failures:
                print(f"FAIL\t{text}")
                print(f"  expected\t{' '.join(expected)}")
                print(f"  actual\t{' '.join(actual)}")
    print(f"{total - failed}/{total} passed")
    print_metrics("token", token_tp, token_pred, token_gold)
    print_metrics("boundary", boundary_tp, boundary_pred, boundary_gold)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
