# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Check or fetch the pinned Direct3D-V3 model files.

Nothing is downloaded unless --download is given. This is the only part of the Direct3D-V3
backend that uses the network; generation and export never do.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from urllib.request import Request, urlopen

from bark_and_bake.direct3d import check_models
from bark_and_bake.models import BackendError


INVENTORY = Path(__file__).with_name("model_files_direct3d.json")
BLOCK = 4 * 1024**2


def source(item):
    return f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{item['path']}"


def digest(path):
    total = sha256()
    with path.open("rb") as data:
        while block := data.read(BLOCK):
            total.update(block)
    return total.hexdigest()


def fetch(url, target, size, checksum, *, opener=urlopen, report=print):
    """Download to a partial file, resuming if one exists, and publish it only after its SHA-256 matches."""
    partial = target.with_name(f".{target.name}.part")
    have = partial.stat().st_size if partial.exists() else 0
    if have > size:
        have = 0
    if have < size:
        headers = {"User-Agent": "bark-and-bake-setup", **({"Range": f"bytes={have}-"} if have else {})}
        request = Request(url, headers=headers)
        with opener(request, timeout=60) as response:
            if have and response.status != 206:  # The server sent the whole file again.
                have = 0
            shown = -1
            with partial.open("ab" if have else "wb") as output:
                while block := response.read(BLOCK):
                    output.write(block)
                    have += len(block)
                    if (tenth := have * 10 // size) != shown:
                        shown = tenth
                        report(f"  {target.name}: {have / 1024**3:.2f} of {size / 1024**3:.2f} GB")
    if partial.stat().st_size != size:
        raise ValueError(f"{target.name} is {partial.stat().st_size:,} bytes; expected {size:,}. Run again to resume.")
    if digest(partial) != checksum:
        partial.unlink()
        raise ValueError(f"{target.name} does not match its pinned SHA-256. The download was removed.")
    partial.replace(target)


def main(arguments=None, *, opener=urlopen):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="Model library folder; files go in its native/ folder.")
    parser.add_argument("--resolution", type=int, choices=(512, 1024, 1536), default=1536,
                        help="Highest geometry resolution to prepare. 512 needs 4.7 GB of new files, 1536 needs 11.5 GB.")
    parser.add_argument("--download", action="store_true", help="Fetch missing files from their pinned revisions.")
    parser.add_argument("--verify", action="store_true", help="Also re-read files already present to check SHA-256.")
    args = parser.parse_args(arguments)
    native = args.library.expanduser().resolve() / "native"
    if not native.is_dir():
        parser.error(f"{native} does not exist. Point this at the model library that holds the TRELLIS.2 files.")
    wanted = {name: item for name, item in json.loads(INVENTORY.read_text()).items()
              if item["from_resolution"] <= args.resolution}
    missing = {}
    for name, item in wanted.items():
        path = args.library.expanduser().resolve() / name
        if not path.is_file() or path.stat().st_size != item["size"]:
            missing[path] = item
        elif args.verify and digest(path) != item["sha256"]:
            print(f"Checksum mismatch: {path}")
            missing[path] = item
    if missing and not args.download:
        total = sum(item["size"] for item in missing.values()) / 1024**3
        print(f"{len(missing)} of {len(wanted)} Direct3D-V3 files are missing ({total:.2f} GB):")
        for path, item in missing.items():
            print(f"  {path.name}  {item['size']:,} bytes  {source(item)}")
        print("Run again with --download to fetch them. Each file is checked against its pinned SHA-256.")
        return 1
    if missing:
        needed = sum(item["size"] for item in missing.values())
        if shutil.disk_usage(native).free < needed + 1024**3:
            print(f"Not enough free space in {native}: {needed / 1024**3:.1f} GB needed.")
            return 1
        for path, item in missing.items():
            print(f"Downloading {path.name} from {item['repo']} at {item['revision'][:12]}")
            try:
                fetch(source(item), path, item["size"], item["sha256"], opener=opener)
            except (OSError, ValueError) as error:
                print(f"Could not fetch {path.name}: {error}")
                return 1
    try:
        layout = check_models(native, args.resolution, True, 1024)
    except BackendError as error:
        print(error)
        return 1
    stages = sorted(item["resolution"] for item in layout.values() if "resolution" in item)
    print(f"Direct3D-V3 1.1 files are ready in {native} for {', '.join(map(str, stages))}: "
          "22 transformer blocks, decoder width 4, with the TRELLIS.2 files needed for the coarse shell and PBR.")
    print("Next: bash scripts/build_direct3d_cli.sh, then restart Bark & Bake.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
