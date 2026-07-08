from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "bmes_hmm_wordhub_lattice.nxhmm",
    "bmes_hmm_wordhub_lattice.nxhmm.sha256",
    "bmes_hmm_wordhub_lattice.manifest.json",
)
OLD_FILES = (
    "bmes_hmm_wordhub_lattice.json",
    "bmes_hmm_wordhub_lattice.json.sha256",
)


def copy_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(src / name, dst / name)
    for name in OLD_FILES:
        (dst / name).unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nexaloid-dir", type=Path, default=ROOT.parent / "Nexaloid")
    args = parser.parse_args()

    src = ROOT / "data" / "releases" / "hmm"
    copy_tree(src, args.nexaloid_dir / "data" / "hmm")
    copy_tree(src, args.nexaloid_dir / "bindings" / "rust" / "nexaloid-sys" / "data" / "hmm")
    print(args.nexaloid_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
