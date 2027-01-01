"""Shared image preparation primitives used by every rendering mode.

Loading, tone mapping, luminance, dithering and edge detection live here so
individual mode modules (halfblock, braille, ascii, quarterblock) do not
duplicate them. ``renderer`` re-exports the underscore-prefixed names it
historically owned for backwards compatibility.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def resolve_width(requested: int | None) -> int:
    if requested is not None and requested > 0:
        return requested
    cols = shutil.get_terminal_size(fallback=(100, 40)).columns
    return max(20, min(cols, 160))


def load_rgb(image_path: Path, target_w: int, target_h: int) -> np.ndarray:
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.float32)


def apply_tone(arr: np.ndarray, contrast: float, gamma: float, invert: bool) -> np.ndarray:
    norm = np.clip(arr / 255.0, 0.0, 1.0)
    if gamma != 1.0:
        norm = np.power(norm, 1.0 / max(gamma, 1e-3))
    if contrast != 1.0:
        norm = np.clip((norm - 0.5) * contrast + 0.5, 0.0, 1.0)
    if invert:
        norm = 1.0 - norm
    return norm * 255.0


def luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def floyd_steinberg(gray: np.ndarray, levels: int) -> np.ndarray:
    out = gray.astype(np.float32).copy()
    h, w = out.shape
    step = 255.0 / max(levels - 1, 1)
    for y in range(h):
        for x in range(w):
            old = out[y, x]
            new = round(old / step) * step
            out[y, x] = np.clip(new, 0.0, 255.0)
            err = old - out[y, x]
            if x + 1 < w:
                out[y, x + 1] += err * (7.0 / 16.0)
            if y + 1 < h:
                if x > 0:
                    out[y + 1, x - 1] += err * (3.0 / 16.0)
                out[y + 1, x] += err * (5.0 / 16.0)
                if x + 1 < w:
                    out[y + 1, x + 1] += err * (1.0 / 16.0)
    return np.clip(out, 0.0, 255.0)


def sobel_edges(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    padded = np.pad(gray, 1, mode="edge")
    gx = (
        -padded[:-2, :-2] + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2] + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2] + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:]
        + padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
    )
    mag = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx)
    return mag, angle


def edge_char(angle_rad: float) -> str:
    deg = (np.degrees(angle_rad) + 180.0) % 180.0
    if deg < 22.5 or deg >= 157.5:
        return "|"
    if deg < 67.5:
        return "/"
    if deg < 112.5:
        return "-"
    return "\\"
