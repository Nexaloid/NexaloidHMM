from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path


MAGIC = b"NXHMM001"
HEADER = "<8sIIIIIIIff"
HEADER_SIZE = struct.calcsize(HEADER)
SCORES_SIZE = (4 + 16 + 4) * 8
EMISSION_SIZE = struct.calcsize("<I4d")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=Path("data/releases/hmm/bmes_hmm_wordhub_lattice.nxhmm"))
    parser.add_argument("--manifest", type=Path, default=Path("data/releases/hmm/bmes_hmm_wordhub_lattice.manifest.json"))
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
    assert max_word_len == 10
    assert max_unknown_len == 2
    assert lexicon_bonus == 8.0
    assert unknown_penalty == -4.0

    lexicon_offset = HEADER_SIZE + SCORES_SIZE + emission_count * EMISSION_SIZE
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

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    assert manifest["artifact"] == str(args.artifact).replace("\\", "/")
    assert manifest["artifact_sha256"] == digest
    assert manifest["artifact_format"] == "nxhmm.v1"
    assert manifest["compression"] == "zlib"
    assert manifest["lexicon_size"] == lexicon_count
    assert manifest["emission_size"] == emission_count
    print("nxhmm_ok")
    print(f"sha256\t{digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
