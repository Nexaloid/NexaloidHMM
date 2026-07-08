from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path

import eval_bmes_hmm as pure
import eval_bmes_hmm_lattice as lattice


MAGIC = b"NXHMM001"
STATES = ("B", "M", "E", "S")
HEADER = "<8sIIIIIIIff"
DECODER = {
    "max_word_len": 10,
    "max_unknown_len": 2,
    "lexicon_bonus": 8.0,
    "unknown_penalty": -4.0,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_scores(mapping: dict[str, float], default: float = float("-inf")) -> list[float]:
    return [float(mapping.get(state, default)) for state in STATES]


def lexicon_blob(words: list[str]) -> bytes:
    out = bytearray()
    for word in words:
        data = word.encode("utf-8")
        if len(data) > 0xFFFF:
            raise ValueError(f"lexicon word too long: {word!r}")
        out += struct.pack("<H", len(data))
        out += data
    return bytes(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("data/tasks/unk_hmm/bmes_hmm_wordhub.json"))
    parser.add_argument("--lexicon", type=Path, default=Path("data/tasks/unk_hmm/lexicon_wordhub.txt"))
    parser.add_argument("--out", type=Path, default=Path("data/releases/hmm/bmes_hmm_wordhub_lattice.nxhmm"))
    parser.add_argument("--manifest", type=Path, default=Path("data/releases/hmm/bmes_hmm_wordhub_lattice.manifest.json"))
    args = parser.parse_args()

    model = pure.load_model(args.model)
    lexicon = sorted(lattice.load_lexicon(args.lexicon))

    emissions: list[tuple[int, list[float]]] = []
    chars = sorted({ch for state in STATES for ch in model["emission"][state].keys()})
    for ch in chars:
        codepoint = ord(ch)
        if codepoint > 0x10FFFF:
            raise ValueError(f"invalid codepoint: {ch!r}")
        emissions.append((codepoint, [float(model["emission"][state].get(ch, model["unknown_emission"][state])) for state in STATES]))

    raw_lexicon = lexicon_blob(lexicon)
    compressed_lexicon = zlib.compress(raw_lexicon, level=9)

    payload = bytearray()
    payload += struct.pack(
        HEADER,
        MAGIC,
        1,
        len(emissions),
        len(lexicon),
        len(raw_lexicon),
        len(compressed_lexicon),
        DECODER["max_word_len"],
        DECODER["max_unknown_len"],
        DECODER["lexicon_bonus"],
        DECODER["unknown_penalty"],
    )
    payload += struct.pack("<4d", *state_scores(model["start"]))
    for from_state in STATES:
        payload += struct.pack("<4d", *state_scores(model["transition"].get(from_state, {})))
    payload += struct.pack("<4d", *state_scores(model["unknown_emission"]))
    for codepoint, scores in emissions:
        payload += struct.pack("<I4d", codepoint, *scores)
    payload += compressed_lexicon

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    args.out.with_suffix(args.out.suffix + ".sha256").write_text(f"{digest}  {args.out.name}\n", encoding="utf-8", newline="\n")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest.exists() else {}
    manifest.update(
        {
            "schema": "nexaloid.hmm_manifest.v1",
            "artifact": str(args.out).replace("\\", "/"),
            "artifact_sha256": digest,
            "artifact_format": "nxhmm.v1",
            "compression": "zlib",
            "model_schema": model["schema"],
            "decoder": DECODER,
            "inputs": {
                "model": str(args.model).replace("\\", "/"),
                "model_sha256": sha256(args.model),
                "lexicon": str(args.lexicon).replace("\\", "/"),
                "lexicon_sha256": sha256(args.lexicon),
            },
            "emission_size": len(emissions),
            "lexicon_size": len(lexicon),
            "uncompressed_lexicon_bytes": len(raw_lexicon),
            "compressed_lexicon_bytes": len(compressed_lexicon),
        }
    )
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"emissions\t{len(emissions)}")
    print(f"lexicon\t{len(lexicon)}")
    print(f"lexicon_zlib\t{len(raw_lexicon)} -> {len(compressed_lexicon)}")
    print(f"sha256\t{digest}")
    print(f"wrote\t{args.out}")
    print(f"wrote_manifest\t{args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
