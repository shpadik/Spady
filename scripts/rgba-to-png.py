#!/usr/bin/env python3
"""Converts the raw RGBA frames written by `examples/shot.rs` into PNGs.

The screenshot example writes plain bytes so it needs no image dependency;
this turns them into something viewable using only the standard library.

Usage: rgba-to-png.py <frame.rgba> <out.png> [width] [height]

Width and height default to reading the two trailing numbers of the file name
(`frame-1280x720.rgba`), falling back to 1280x720.
"""

import re
import struct
import sys
import zlib


def write_png(path, width, height, pixels):
    raw = bytearray()
    stride = width * 4
    for row in range(height):
        raw.append(0)  # filter type 0 (none)
        raw += pixels[row * stride:(row + 1) * stride]

    def chunk(tag, data):
        out = struct.pack(">I", len(data)) + tag + data
        return out + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    with open(path, "wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n")
        handle.write(chunk(b"IHDR", header))
        handle.write(chunk(b"IDAT", zlib.compress(bytes(raw), 6)))
        handle.write(chunk(b"IEND", b""))


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    source, target = sys.argv[1], sys.argv[2]
    if len(sys.argv) >= 5:
        width, height = int(sys.argv[3]), int(sys.argv[4])
    else:
        found = re.search(r"(\d+)x(\d+)", source)
        width, height = (int(found.group(1)), int(found.group(2))) if found else (1280, 720)

    with open(source, "rb") as handle:
        pixels = handle.read()
    expected = width * height * 4
    if len(pixels) != expected:
        print(f"expected {expected} bytes for {width}x{height}, got {len(pixels)}")
        return 1
    write_png(target, width, height, pixels)
    print(f"wrote {target} ({width}x{height})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
