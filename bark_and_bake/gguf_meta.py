# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Read a GGUF file's metadata and tensor shapes without loading its weights."""

from dataclasses import dataclass
from pathlib import Path
import struct


SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
MAX_ITEMS = 1 << 20


@dataclass(frozen=True)
class GGUFInfo:
    version: int
    metadata: dict[str, object]
    tensors: dict[str, tuple[int, ...]]


class _Reader:
    def __init__(self, stream, limit):
        self.stream = stream
        self.left = limit

    def take(self, size):
        if size > self.left:
            raise ValueError("The GGUF header exceeds the read limit.")
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("The GGUF file ends early.")
        self.left -= size
        return data

    def number(self, code):
        layout = SCALARS[code]
        return struct.unpack(layout, self.take(struct.calcsize(layout)))[0]

    def string(self):
        return self.take(self.number(10)).decode("utf-8", errors="replace")

    def value(self, code, nested=False):
        if code in SCALARS:
            return self.number(code)
        if code == STRING:
            return self.string()
        if code == ARRAY and not nested:
            element, count = self.number(4), self.number(10)
            if count > MAX_ITEMS:
                raise ValueError("The GGUF header has an implausible array.")
            return [self.value(element, True) for _ in range(count)]
        raise ValueError("The GGUF header has an unsupported value type.")


def read_gguf(path: Path, *, limit: int = 64 * 1024**2) -> GGUFInfo:
    """Parse the header only. ``limit`` bounds the bytes read, whatever the file claims."""
    with Path(path).open("rb") as stream:
        reader = _Reader(stream, limit)
        if reader.take(4) != b"GGUF":
            raise ValueError("This is not GGUF data.")
        version = reader.number(4)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}.")
        tensor_count, pair_count = reader.number(10), reader.number(10)
        if max(tensor_count, pair_count) > MAX_ITEMS:
            raise ValueError("The GGUF header has implausible counts.")
        metadata = {}
        for _ in range(pair_count):
            key = reader.string()
            metadata[key] = reader.value(reader.number(4))
        tensors = {}
        for _ in range(tensor_count):
            name = reader.string()
            rank = reader.number(4)
            if rank > 8:
                raise ValueError("The GGUF header has an implausible tensor.")
            tensors[name] = tuple(reader.number(10) for _ in range(rank))
            reader.take(12)  # Element type and data offset.
    return GGUFInfo(version, metadata, tensors)
