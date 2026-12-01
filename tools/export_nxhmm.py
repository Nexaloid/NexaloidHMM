from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import struct
import zlib
from pathlib import Path

import eval_bmes_hmm as pure
import eval_bmes_hmm_lattice as lattice
import hmm_metrics
import hmm_params


MAGIC = b"NXHMM001"
STATES = ("B", "M", "E", "S")
HEADER = "<8sIIIIIIIff"

# Header fields that the runtime plugin does not consume. `max_word_len`,
# `lexicon_bonus` and `unknown_penalty` describe the *lattice* decoder above;
# the shipped plugin injects candidates instead of running that DP, so it only
# reads `max_unknown_len`. They stay in the format so a self-decoding host can use
# them and so the artifact hash stays reproducible.
INFORMATIONAL_HEADER_FIELDS = ("max_word_len", "lexicon_bonus", "unknown_penalty")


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
    parser.add_argument("--model", type=Path, default=hmm_params.MODEL)
    parser.add_argument("--lexicon", type=Path, default=hmm_params.LEXICON)
    parser.add_argument("--badcases", type=Path, default=hmm_params.BADCASES)
    parser.add_argument("--heldout", type=Path, default=hmm_params.HELDOUT)
    parser.add_argument("--out", type=Path, default=hmm_params.ARTIFACT)
    parser.add_argument("--manifest", type=Path, default=hmm_params.MANIFEST)
    parser.add_argument(
        "--runtime-baseline",
        type=Path,
        default=hmm_params.RUNTIME_BASELINE,
        help='Measured runtime numbers to embed as manifest["runtime_plugin_baseline"].',
    )
    parser.add_argument(
        "--runtime-real-baseline",
        type=Path,
        default=hmm_params.REAL_BASELINE,
        help='Human-labeled real-text runtime numbers to embed as manifest["runtime_real_baseline"].',
    )
    parser.add_argument(
        "--allow-missing-runtime-baseline",
        action="store_true",
        help="Export without runtime numbers (CI without a sibling Nexaloid checkout).",
    )
    parser.add_argument(
        "--skip-quality",
        action="store_true",
        help="Do not recompute manifest[\"quality\"]; keep whatever the manifest already says.",
    )
    args = parser.parse_args()

    model = pure.load_model(args.model)
    lexicon = sorted(lattice.load_lexicon(args.lexicon))
    decoder = hmm_params.DECODER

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
        decoder["max_word_len"],
        decoder["max_unknown_len"],
        decoder["lexicon_bonus"],
        decoder["unknown_penalty"],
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
        # Production date; the artifact identity is its content hash.
        "released": datetime.date.today().isoformat(),
            # Derived from the artifact, not inherited from a previous manifest, so a
            # renamed export cannot keep advertising the old name.
            "name": args.out.stem,
            "artifact": str(args.out).replace("\\", "/"),
            "artifact_sha256": digest,
            "artifact_format": "nxhmm.v1",
            "compression": "zlib",
            "model_schema": model["schema"],
            "decoder": dict(decoder),
            "runtime": dict(hmm_params.RUNTIME),
            "decoder_notes": {
                "header_informational_fields": list(INFORMATIONAL_HEADER_FIELDS),
                "plugin": (
                    "nxhmm.v1 header carries the lattice decoder params; the runtime "
                    "CandidateProvider plugin only reads max_unknown_len and scores "
                    "edges with the runtime block above."
                ),
                "quality": (
                    "manifest[\"quality\"] is the Python lattice decoder, not the runtime. "
                    "The runtime plugin baseline lives in Nexaloid's HMM audit."
                ),
            },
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
    if not args.skip_quality:
        manifest["quality"] = hmm_metrics.measure(args.model, args.lexicon, args.badcases, args.heldout)
    elif "quality" not in manifest:
        # Scratch exports (a reduced-lexicon artifact built by the runtime baseline tool)
        # have no history to preserve. check_nxhmm.py still requires quality on the
        # release manifest, so strictness lives in the gate rather than here.
        print("quality\tskipped\tmanifest has no quality block to preserve")

    # Runtime numbers come from the real plugin + core (Nexaloid/tools/hmm_runtime_baseline.py).
    # Without them the manifest only knows the Python lattice decoder, which is the exact
    # confusion this block exists to prevent, so a missing file is fatal unless allowed.
    baseline_path = args.runtime_baseline
    if baseline_path.exists():
        manifest["runtime_plugin_baseline"] = json.loads(baseline_path.read_text(encoding="utf-8"))
    elif args.allow_missing_runtime_baseline:
        manifest.pop("runtime_plugin_baseline", None)
        print(f"runtime_plugin_baseline\tskipped\t{baseline_path} not found")
    else:
        raise SystemExit(
            f"missing {baseline_path}; run Nexaloid/tools/hmm_runtime_baseline.py first "
            "or pass --allow-missing-runtime-baseline"
        )

    # Human-labeled real text, measured against the real plugin. This is the only number
    # here that is not dictionary-derived, and it currently says the plugin is a net
    # regression, so it belongs in the release metadata rather than in a commit message.
    if args.runtime_real_baseline.exists():
        manifest["runtime_real_baseline"] = json.loads(
            args.runtime_real_baseline.read_text(encoding="utf-8")
        )
    else:
        manifest.pop("runtime_real_baseline", None)
        print(f"runtime_real_baseline\tskipped\t{args.runtime_real_baseline} not found")

    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"emissions\t{len(emissions)}")
    print(f"lexicon\t{len(lexicon)}")
    print(f"lexicon_zlib\t{len(raw_lexicon)} -> {len(compressed_lexicon)}")
    print(f"sha256\t{digest}")
    if not args.skip_quality:
        heldout = manifest["quality"]["lattice_heldout"]
        print(f"quality_lattice_heldout\t{heldout['passed']}/{heldout['total']}\ttoken_f1={heldout['token_f1']:.4f}")
    print(f"wrote\t{args.out}")
    print(f"wrote_manifest\t{args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
