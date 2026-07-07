from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import check_hmm_quality as quality
import eval_bmes_hmm as pure
import eval_bmes_hmm_lattice as lattice


DECODER = {
    "kind": "bmes_hmm_lexicon_lattice",
    "max_word_len": 10,
    "max_unknown_len": 2,
    "lexicon_bonus": 8.0,
    "unknown_penalty": -4.0,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("data/tasks/unk_hmm/bmes_hmm_wordhub.json"))
    parser.add_argument("--lexicon", type=Path, default=Path("data/tasks/unk_hmm/lexicon_wordhub.txt"))
    parser.add_argument("--badcases", type=Path, default=Path("data/tasks/unk_hmm/eval_badcases.tsv"))
    parser.add_argument("--heldout", type=Path, default=Path("data/tasks/unk_hmm/eval_wordhub.tsv"))
    parser.add_argument("--out", type=Path, default=Path("data/releases/hmm/bmes_hmm_wordhub_lattice.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/releases/hmm/bmes_hmm_wordhub_lattice.manifest.json"))
    args = parser.parse_args()

    model = pure.load_model(args.model)
    lexicon = sorted(lattice.load_lexicon(args.lexicon))
    badcases = list(pure.iter_cases(args.badcases))
    heldout = list(pure.iter_cases(args.heldout))
    metrics = {
        "pure_badcases": quality.score_cases(badcases, lambda text: pure.decode(model, text)),
        "pure_heldout": quality.score_cases(heldout, lambda text: pure.decode(model, text)),
        "lattice_badcases": quality.score_cases(
            badcases,
            lambda text: lattice.decode(model, text, set(lexicon), 10, 2, 8.0, -4.0),
        ),
        "lattice_heldout": quality.score_cases(
            heldout,
            lambda text: lattice.decode(model, text, set(lexicon), 10, 2, 8.0, -4.0),
        ),
    }
    artifact = {
        "schema": "nexaloid.hmm_artifact.v1",
        "name": "bmes_hmm_wordhub_lattice",
        "model_schema": model["schema"],
        "decoder": DECODER,
        "inputs": {
            "model": str(args.model).replace("\\", "/"),
            "model_sha256": sha256(args.model),
            "lexicon": str(args.lexicon).replace("\\", "/"),
            "lexicon_sha256": sha256(args.lexicon),
            "badcases": str(args.badcases).replace("\\", "/"),
            "badcases_sha256": sha256(args.badcases),
            "heldout": str(args.heldout).replace("\\", "/"),
            "heldout_sha256": sha256(args.heldout),
        },
        "quality": metrics,
        "model": model,
        "lexicon": lexicon,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(artifact, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    args.out.write_text(payload, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    args.out.with_suffix(args.out.suffix + ".sha256").write_text(
        f"{digest}  {args.out.name}\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "schema": "nexaloid.hmm_manifest.v1",
        "artifact": str(args.out).replace("\\", "/"),
        "artifact_sha256": digest,
        "name": artifact["name"],
        "model_schema": artifact["model_schema"],
        "decoder": DECODER,
        "inputs": artifact["inputs"],
        "quality": metrics,
        "lexicon_size": len(lexicon),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"lexicon\t{len(lexicon)}")
    print(f"sha256\t{digest}")
    print(f"wrote\t{args.out}")
    print(f"wrote_manifest\t{args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
