from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import zlib
from pathlib import Path

import hmm_params


MAGIC = b"NXHMM001"
HEADER = "<8sIIIIIIIff"
HEADER_SIZE = struct.calcsize(HEADER)
SCORES_SIZE = (4 + 16 + 4) * 8
EMISSION_SIZE = struct.calcsize("<I4d")


def plugin_defaults(source: Path) -> dict[str, object]:
    """Read the compiled-in runtime defaults out of the Zig plugin source."""
    text = source.read_text(encoding="utf-8")
    found: dict[str, object] = {}
    for name in ("hmm_score", "lexicon_score"):
        match = re.search(rf"const default_{name}: f32 = (-?[\d.]+);", text)
        if match is None:
            raise SystemExit(f"check failed: default_{name} not found in {source}")
        found[name] = float(match.group(1))
    abi = re.search(r"const abi_version = (\d+);", text)
    if abi is None:
        raise SystemExit(f"check failed: abi_version not found in {source}")
    found["abi_version"] = int(abi.group(1))
    version = re.search(r'const plugin_version = "([\d.]+)";', text)
    if version is None:
        raise SystemExit(f"check failed: plugin_version not found in {source}")
    found["plugin_version"] = version.group(1)
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=hmm_params.ARTIFACT)
    parser.add_argument("--manifest", type=Path, default=hmm_params.MANIFEST)
    parser.add_argument("--plugin-source", type=Path, default=hmm_params.PLUGIN_SOURCE)
    parser.add_argument(
        "--max-hmm-marginal-slack",
        type=float,
        default=0.0,
        help="Treat the BMES channel as inert when its marginal token F1 is at or below this.",
    )
    parser.add_argument(
        "--require-hmm-marginal",
        action="store_true",
        help="Fail instead of noting when the BMES channel adds nothing on the "
        "lexicon-disjoint run. Ignored if the baseline has no dropout run.",
    )
    args = parser.parse_args()

    payload = args.artifact.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    expected = args.artifact.with_suffix(args.artifact.suffix + ".sha256").read_text(encoding="utf-8").split()[0]
    assert digest == expected

    magic, version, emission_count, lexicon_count, raw_len, compressed_len, max_word_len, max_unknown_len, lexicon_bonus, unknown_penalty = struct.unpack_from(HEADER, payload, 0)
    assert magic == MAGIC
    assert version == 1
    assert emission_count > 1000
    assert lexicon_count > 10000
    assert max_word_len == hmm_params.DECODER["max_word_len"]
    assert max_unknown_len == hmm_params.DECODER["max_unknown_len"]
    assert lexicon_bonus == hmm_params.DECODER["lexicon_bonus"]
    assert unknown_penalty == hmm_params.DECODER["unknown_penalty"]

    lexicon_offset = HEADER_SIZE + SCORES_SIZE + emission_count * EMISSION_SIZE
    assert lexicon_offset + compressed_len == len(payload), "trailing bytes after the lexicon blob"
    compressed = payload[lexicon_offset : lexicon_offset + compressed_len]
    assert len(compressed) == compressed_len
    raw = zlib.decompress(compressed)
    assert len(raw) == raw_len

    words: set[str] = set()
    pos = 0
    while pos < len(raw):
        (length,) = struct.unpack_from("<H", raw, pos)
        pos += 2
        words.add(raw[pos : pos + length].decode("utf-8"))
        pos += length
    assert len(words) == lexicon_count
    for word in ("北京大学", "二甲双胍", "证券市场", "数据结构", "正常运行"):
        assert word in words

    emission_codepoints = [
        struct.unpack_from("<I", payload, HEADER_SIZE + SCORES_SIZE + index * EMISSION_SIZE)[0]
        for index in range(emission_count)
    ]
    assert emission_codepoints == sorted(emission_codepoints), "emissions must stay codepoint-sorted for the plugin binary search"

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    assert manifest["artifact"] == str(args.artifact).replace("\\", "/")
    assert manifest["artifact_sha256"] == digest
    assert manifest["artifact_format"] == "nxhmm.v1"
    assert manifest["compression"] == "zlib"
    assert manifest["lexicon_size"] == lexicon_count
    assert manifest["emission_size"] == emission_count
    assert manifest["decoder"] == hmm_params.DECODER, "manifest decoder drifted from hmm_params.DECODER"
    # `name` survived in the manifest only because export merges into the existing file;
    # nothing wrote or checked it, so a renamed artifact kept advertising the old one.
    assert manifest.get("name") == args.artifact.stem, (
        f"manifest name {manifest.get('name')!r} does not match artifact {args.artifact.stem!r}"
    )

    # The manifest must describe the inputs that are actually checked in, otherwise
    # a hand-edited quality block would outlive a model or lexicon change.
    for key, path in (("model", hmm_params.MODEL), ("lexicon", hmm_params.LEXICON)):
        recorded = manifest["inputs"][f"{key}_sha256"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert recorded == actual, f"manifest inputs.{key}_sha256 is stale ({recorded[:8]}… != {actual[:8]}…)"

    quality = manifest["quality"]
    for key in ("pure_badcases", "pure_heldout", "lattice_badcases", "lattice_heldout"):
        assert key in quality, f"manifest quality is missing {key}"
    heldout = quality["lattice_heldout"]
    assert heldout["token_f1"] >= hmm_params.GATES["min_lattice_token_f1"]
    assert heldout["boundary_f1"] >= hmm_params.GATES["min_lattice_boundary_f1"]
    assert heldout["passed"] == heldout["total"]

    # Cross-language guard: the Python runtime params must equal the plugin's
    # compiled-in defaults, otherwise the manifest lies about the shipped binary.
    assert manifest.get("runtime") == hmm_params.RUNTIME, "manifest runtime block drifted"

    baseline = manifest.get("runtime_plugin_baseline")
    if baseline is None:
        print("runtime_plugin_baseline\tskipped\tmanifest carries no runtime numbers")
    else:
        assert baseline["schema"] == "nexaloid.hmm_runtime_baseline.v1"
        assert baseline["artifact_sha256"] == digest, (
            "runtime baseline was measured against a different .nxhmm artifact"
        )
        assert baseline["eval_sha256"] == hashlib.sha256(hmm_params.HELDOUT.read_bytes()).hexdigest(), (
            "runtime baseline is stale: the heldout eval set changed since it was measured"
        )
        runtime = baseline["runtime"]
        plain = baseline["without_plugin"]
        assert runtime["total"] == plain["total"] == heldout["total"]
        assert runtime["token_f1"] > plain["token_f1"], "the HMM plugin made segmentation worse"
        assert baseline["hmm_score"] == hmm_params.RUNTIME["hmm_score"]
        assert baseline["lexicon_score"] == hmm_params.RUNTIME["lexicon_score"]
        print(
            f"runtime_plugin\t{runtime['exact']}/{runtime['total']}\ttoken_f1={runtime['token_f1']:.4f}"
            f"\twithout_plugin={plain['exact']}/{plain['total']}\ttoken_f1={plain['token_f1']:.4f}"
        )
        attribution = baseline.get("channel_attribution")
        if attribution:
            marginal = attribution["hmm_marginal_token_f1"]
            print(
                f"channel_attribution\tboth={attribution['both']['exact']}/{attribution['both']['total']}"
                f"\tlexicon_only={attribution['lexicon_only']['exact']}"
                f"\thmm_only={attribution['hmm_only']['exact']}\thmm_marginal_token_f1={marginal:+.4f}"
            )
            # Zero marginal on this set is expected: 98.3% of its gold words ship inside the
            # artifact's own lexicon, so the decoder has nothing to do. The honest number is
            # the lexicon-disjoint run below, or quality.dropout.
            dropout = baseline.get("lexicon_dropout")
            if dropout:
                disc = dropout["attribution"]
                print(
                    f"dropout_channel_attribution\trate={dropout['rate']:g}"
                    f"\tlexicon_only={disc['lexicon_only']['exact']}"
                    f"\tboth={disc['both']['exact']}/{disc['both']['total']}"
                    f"\thmm_marginal_token_f1={disc['hmm_marginal_token_f1']:+.4f}"
                )
                if disc["hmm_marginal_token_f1"] <= args.max_hmm_marginal_slack and args.require_hmm_marginal:
                    raise SystemExit(
                        f"on the lexicon-disjoint artifact the BMES channel adds only "
                        f"{disc['hmm_marginal_token_f1']:+.4f} token F1; unknown-word recovery has regressed"
                    )
            elif marginal <= args.max_hmm_marginal_slack:
                print(
                    "note\truntime BMES marginal is 0 on the shipped set because the embedded lexicon "
                    "already covers it; re-run with --lexicon-dropout for the honest number"
                )

    coverage = quality.get("lexicon_coverage", {}).get("heldout")
    if coverage:
        print(
            f"heldout_lexicon_overlap\t{coverage['word_overlap']:.4f}"
            f"\tfully_covered_cases={coverage['cases_fully_covered']}/{coverage['cases_total']}"
        )

    real = manifest.get("runtime_real_baseline")
    if real:
        assert real["eval_sha256"] == hashlib.sha256(hmm_params.REAL_EVAL.read_bytes()).hexdigest(), (
            "real-text baseline is stale: eval_real.tsv changed since it was measured"
        )
        assert real["artifact_sha256"] == digest, "real-text baseline used a different artifact"
        rt, rb = real["runtime"], real["without_plugin"]
        marginal = real["channel_attribution"]["hmm_marginal_token_f1"]
        print(
            f"real_text_gold\t{rt['exact']}/{rt['total']}\ttoken_f1={rt['token_f1']:.4f}"
            f"\tbase_only={rb['exact']}/{rb['total']}\ttoken_f1={rb['token_f1']:.4f}"
            f"\thmm_marginal={marginal:+.4f}"
        )
        if rt["token_f1"] < rb["token_f1"]:
            # Not fatal: failing the release over a known-open modelling problem would just
            # train people to bypass the gate. It is printed loudly, and the real-text
            # ratchet in check_hmm_quality.py is what protects against getting worse.
            print(
                "REGRESSION\tthe HMM plugin is worse than the base dictionary alone on "
                "human-labeled real text; see README before quoting any HMM accuracy number"
            )
        if real.get("lexicon_dropout"):
            print("note\treal-text channel attribution also recorded in runtime_real_baseline")

    if args.plugin_source.exists():
        defaults = plugin_defaults(args.plugin_source)
        for key in ("hmm_score", "lexicon_score", "abi_version", "plugin_version"):
            assert defaults[key] == hmm_params.RUNTIME[key], (
                f"plugin {key} {defaults[key]!r} != manifest runtime {hmm_params.RUNTIME[key]!r}"
            )
        print(
            f"plugin_defaults\thmm_score={defaults['hmm_score']}\tlexicon_score={defaults['lexicon_score']}"
            f"\tabi_version={defaults['abi_version']}\tplugin_version={defaults['plugin_version']}"
        )
    else:
        print(f"plugin_defaults\tskipped\t{args.plugin_source} not found")

    print("nxhmm_ok")
    print(f"sha256\t{digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
