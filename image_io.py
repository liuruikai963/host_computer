from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from typing import Iterable, List, Sequence


GrayImage = List[List[int]]


@dataclass(frozen=True)
class LoadedImage:
    path: str
    original_width: int
    original_height: int
    gray: GrayImage


def list_bmp_files(root: str) -> list[str]:
    files: list[str] = []
    for dirpath, _, names in os.walk(root):
        for name in names:
            if name.lower().endswith(".bmp"):
                files.append(os.path.join(dirpath, name))
    return sorted(files, key=_natural_key)


def list_image_groups(root: str) -> list[str]:
    groups: list[str] = []
    for dirpath, _, names in os.walk(root):
        if any(name.lower().endswith(".bmp") for name in names):
            groups.append(dirpath)
    return sorted(groups, key=_natural_key)


def load_bmp_gray(path: str) -> LoadedImage:
    with open(path, "rb") as f:
        data = f.read()

    if data[:2] != b"BM":
        raise ValueError(f"Not a BMP file: {path}")

    pixel_offset = struct.unpack_from("<I", data, 10)[0]
    dib_size = struct.unpack_from("<I", data, 14)[0]
    if dib_size < 40:
        raise ValueError(f"Unsupported BMP DIB header: {path}")

    width = struct.unpack_from("<i", data, 18)[0]
    height_signed = struct.unpack_from("<i", data, 22)[0]
    planes = struct.unpack_from("<H", data, 26)[0]
    bpp = struct.unpack_from("<H", data, 28)[0]
    compression = struct.unpack_from("<I", data, 30)[0]

    if planes != 1:
        raise ValueError(f"Unsupported BMP plane count {planes}: {path}")
    if compression != 0:
        raise ValueError(f"Compressed BMP is not supported: {path}")
    if bpp not in (8, 24, 32):
        raise ValueError(f"Only 8/24/32-bit BMP is supported, got {bpp}: {path}")

    width_abs = abs(width)
    height_abs = abs(height_signed)
    top_down = height_signed < 0
    row_stride = ((width_abs * bpp + 31) // 32) * 4

    palette: list[int] = []
    if bpp == 8:
        palette_start = 14 + dib_size
        palette_entries = (pixel_offset - palette_start) // 4
        for i in range(max(0, palette_entries)):
            b, g, r, _ = struct.unpack_from("<BBBB", data, palette_start + i * 4)
            palette.append(_rgb_to_gray(r, g, b))

    rows: GrayImage = []
    for out_y in range(height_abs):
        src_y = out_y if top_down else height_abs - 1 - out_y
        row_start = pixel_offset + src_y * row_stride
        row: list[int] = []
        for x in range(width_abs):
            if bpp == 32:
                b, g, r, _ = struct.unpack_from("<BBBB", data, row_start + x * 4)
                row.append(_rgb_to_gray(r, g, b))
            elif bpp == 24:
                b, g, r = struct.unpack_from("<BBB", data, row_start + x * 3)
                row.append(_rgb_to_gray(r, g, b))
            else:
                idx = data[row_start + x]
                row.append(palette[idx] if idx < len(palette) else idx)
        rows.append(row)

    return LoadedImage(path=path, original_width=width_abs, original_height=height_abs, gray=rows)


def resize_nearest(src: GrayImage, dst_w: int, dst_h: int) -> GrayImage:
    src_h = len(src)
    src_w = len(src[0]) if src_h else 0
    if src_w == 0 or src_h == 0:
        return [[0 for _ in range(dst_w)] for _ in range(dst_h)]
    if src_w == dst_w and src_h == dst_h:
        return [row[:] for row in src]

    out: GrayImage = []
    for y in range(dst_h):
        sy = min(src_h - 1, int(y * src_h / dst_h))
        row: list[int] = []
        for x in range(dst_w):
            sx = min(src_w - 1, int(x * src_w / dst_w))
            row.append(src[sy][sx])
        out.append(row)
    return out


def pad_or_crop_center(src: GrayImage, dst_w: int, dst_h: int, fill: int = 0) -> GrayImage:
    src_h = len(src)
    src_w = len(src[0]) if src_h else 0
    out = [[fill for _ in range(dst_w)] for _ in range(dst_h)]

    copy_w = min(src_w, dst_w)
    copy_h = min(src_h, dst_h)
    src_x0 = max(0, (src_w - copy_w) // 2)
    src_y0 = max(0, (src_h - copy_h) // 2)
    dst_x0 = max(0, (dst_w - copy_w) // 2)
    dst_y0 = max(0, (dst_h - copy_h) // 2)

    for y in range(copy_h):
        out[dst_y0 + y][dst_x0:dst_x0 + copy_w] = src[src_y0 + y][src_x0:src_x0 + copy_w]
    return out


def adapt_image(src: GrayImage, mode: str, dst_w: int, dst_h: int) -> GrayImage:
    if mode == "stretch":
        return resize_nearest(src, dst_w, dst_h)
    if mode == "pad_crop":
        return pad_or_crop_center(src, dst_w, dst_h)
    return [row[:] for row in src]


def gray_to_ppm(gray: GrayImage, overlay: Iterable[tuple[int, int, tuple[int, int, int]]] = ()) -> bytes:
    h = len(gray)
    w = len(gray[0]) if h else 0
    rgb = [[[v, v, v] for v in row] for row in gray]
    for x, y, color in overlay:
        if 0 <= y < h and 0 <= x < w:
            rgb[y][x] = [color[0], color[1], color[2]]
    body = bytearray()
    for row in rgb:
        for r, g, b in row:
            body.extend((r, g, b))
    return f"P6\n{w} {h}\n255\n".encode("ascii") + bytes(body)


def _rgb_to_gray(r: int, g: int, b: int) -> int:
    return max(0, min(255, (299 * r + 587 * g + 114 * b) // 1000))


def _natural_key(path: str) -> list[object]:
    import re

    base = os.path.normcase(path)
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", base)]
