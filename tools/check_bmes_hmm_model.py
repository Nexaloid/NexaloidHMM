from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_bmes_hmm import decode


LEGAL = {
    "B": ["M", "E"],
    "M": ["M", "E"],
    "E": ["B", "S"],
    "S": ["B", "S"],
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("data/tasks/unk_hmm/bmes_hmm_wordhub.json"))
    args = parser.parse_args()

    model = json.loads(args.model.read_text(encoding="utf-8"))
    assert model["schema"] == "nexaloid.hmm_bmes.v2"
    assert set(model["start"]) == {"B", "S"}
    assert model["allowed_next"] == LEGAL
    assert decode(model, "我") == ["我"]
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
