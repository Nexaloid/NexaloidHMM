"""Read-only inspector for the .nxhmm artifact: decodes the score tables, checks the
size arithmetic, and reports how much of the emission table the runtime can never
query (non-Han codepoints, since the plugin only decodes Han runs).

Diagnostic aid, not a gate. `check_nxhmm.py` is the gate.
"""
from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import hmm_params

STATES = ("B", "M", "E", "S")
HEADER = "<8sIIIIIIIff"
H = struct.calcsize(HEADER)


def is_han(cp: int) -> bool:
    # Mirrors isHan() in hmm_lattice_plugin.zig
    return (0x3400 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF) or (0x20000 <= cp <= 0x2A6DF)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=hmm_params.ARTIFACT)
    args = parser.parse_args()

    payload = args.artifact.read_bytes()
    (magic, version, n_emit, n_lex, raw_len, comp_len,
     max_word_len, max_unknown_len, lexicon_bonus, unknown_penalty) = struct.unpack_from(HEADER, payload, 0)
    print(f"magic\t{magic.decode()}\tversion\t{version}")
    print(f"emissions\t{n_emit}\tlexicon\t{n_lex}")
    print(f"header\t{H}\tmax_word_len\t{max_word_len}\tmax_unknown_len\t{max_unknown_len}")
    print(f"lexicon_bonus\t{lexicon_bonus}\tunknown_penalty\t{unknown_penalty}")
    print(f"total_bytes\t{len(payload)}\texpected\t{H + 192 + n_emit * 36 + comp_len}")

    off = H
    start = struct.unpack_from("<4d", payload, off)
    print("\nstart " + "\t".join(f"{s}={v:.5f}" for s, v in zip(STATES, start)))
    off += 32
    print("transition")
    for r, from_state in enumerate(STATES):
        row = struct.unpack_from("<4d", payload, off + r * 32)
        print(f"  {from_state}\t" + "\t".join(f"{to}:{v:.5f}" for to, v in zip(STATES, row)))
    off += 128
    unknown = struct.unpack_from("<4d", payload, off)
    print("unknown_emission\t" + "\t".join(f"{s}={v:.5f}" for s, v in zip(STATES, unknown)))
    off += 32

    han = 0
    first_cp = last_cp = None
    prev = -1
    ordered = True
    for _ in range(n_emit):
        cp = struct.unpack_from("<I", payload, off)[0]
        if first_cp is None:
            first_cp = cp
        last_cp = cp
        if cp <= prev:
            ordered = False
        prev = cp
        han += is_han(cp)
        off += 36
    print(f"\nemission_range\tU+{first_cp:04X}..U+{last_cp:04X}\tcodepoint_sorted\t{ordered}")
    print(f"emission_han_rows\t{han}\temission_non_han_rows\t{n_emit - han}")
    print(f"non_han_rows_bytes\t{(n_emit - han) * 36}\tartifact_share\t{(n_emit - han) * 36 / len(payload):.1%}")

    lex_off = H + 192 + n_emit * 36
    print(f"zlib_magic\t{payload[lex_off]:#04x}{payload[lex_off + 1]:#04x}")
    raw = zlib.decompress(payload[lex_off:lex_off + comp_len])
    print(f"lexicon_decompressed_len\t{len(raw)}\theader_claims\t{raw_len}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
