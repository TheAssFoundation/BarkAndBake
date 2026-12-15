# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Create or check a local model layout without fetching any weights."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("models"))
    parser.add_argument("--init", action="store_true", help="Create the folder layout and show where to put the files.")
    parser.add_argument("--verify", action="store_true", help="Read all files to verify the pinned SHA-256 values.")
    parser.add_argument("--profile", choices=("direct3d",),
                        help="Check the optional files of an experimental backend instead of the standard set.")
    args = parser.parse_args()
    root = args.folder.expanduser().resolve()
    inventory = json.loads(Path(__file__).with_name("model_files.json").read_text())
    if args.profile:
        # Optional sets live in their own files, so a standard library still verifies without them.
        optional = json.loads(Path(__file__).with_name(f"model_files_{args.profile}.json").read_text())
        inventory = {name: (item["size"], item["sha256"]) for name, item in optional.items()}
    if args.init:
        for name in inventory:
            (root / name).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        print(f"Model folder: {root}\nObtain the weights separately and place them as listed in docs/model-lab.md.")
        return 0
    verified = 0
    for name, (size, sha256) in inventory.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != size:
            print(f"Missing or wrong size: {path}")
            continue
        if args.verify:
            with path.open("rb") as weights:
                if file_digest(weights, "sha256").hexdigest() != sha256:
                    print(f"Checksum mismatch: {path}")
                    continue
        verified += 1
    print(f"{verified}/{len(inventory)} pinned files {'verified' if args.verify else 'have the expected sizes'}.")
    if verified != len(inventory):
        guide = "docs/direct3d-v3.md" if args.profile else "docs/model-lab.md"
        print(f"See {guide} for the exact files and upstream sources. Weights are supplied separately.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
