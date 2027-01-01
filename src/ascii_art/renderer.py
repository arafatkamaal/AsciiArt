from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps

from .imaging import (
    apply_tone,
    edge_char,
    floyd_steinberg,
    load_rgb,
    luminance,
    resolve_width,
    sobel_edges,
)
from .quadrants import QUADRANT_CHARS, best_color_partition, quadrant_char
from .quarterblock import render_quarterblock

# Historical private names, now owned by ascii_art.imaging.
_apply_tone = apply_tone
_edge_char = edge_char
_floyd_steinberg = floyd_steinberg
_load_rgb = load_rgb
_luminance = luminance
_resolve_width = resolve_width
_sobel_edges = sobel_edges

# Historical private name for the quarter-block renderer.
_render_quarterblock = render_quarterblock

RenderMode = Literal["halfblock", "quarterblock", "braille", "ascii", "dense"]

_VALID_MODES: frozenset[str] = frozenset(["halfblock", "quarterblock", "braille", "ascii", "dense"])

# Accepted spellings that all mean the 2x2 subpixel mode.
MODE_ALIASES: dict[str, str] = {
    "quarterblock": "quarterblock",
    "quarter-block": "quarterblock",
    "quarter_block": "quarterblock",
}


def normalize_mode(mode: str) -> RenderMode:
    """Canonicalise a mode string (aliases included); reject unknown modes."""
    canonical = MODE_ALIASES.get(mode, mode)
    if canonical not in _VALID_MODES:
        raise ValueError(
            f"unknown render mode {mode!r}; expected one of {sorted(_VALID_MODES)}"
        )
    return canonical  # type: ignore[return-value]


ASCII_RAMP_SHORT = " .:-=+*#%@"
ASCII_RAMP_DENSE = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"

# Unicode Braille dot bit positions for a 2x4 cell:
# (0,0)->0x01, (0,1)->0x02, (0,2)->0x04, (0,3)->0x40
# (1,0)->0x08, (1,1)->0x10, (1,2)->0x20, (1,3)->0x80
BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def _validate_density(density: float) -> float:
    """Returns ``density`` as a float, rejecting non-positive/non-finite values."""
    try:
        value = float(density)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"density must be a positive finite number, got {density!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"density must be a positive finite number, got {density!r}")
    return value


@dataclass
class RenderOptions:
    mode: RenderMode = "halfblock"
    width: int | None = None
    color: bool = True
    dither: bool = False
    contrast: float = 1.15
    gamma: float = 1.0
    invert: bool = False
    edges: bool = True
    density: float = 1.0

    def __post_init__(self) -> None:
        self.density = _validate_density(self.density)
        self.mode = normalize_mode(self.mode)


def _resolve_width(requested: int | None) -> int:
    if requested is not None and requested > 0:
        return requested
    cols = shutil.get_terminal_size(fallback=(100, 40)).columns
    return max(20, min(cols, 160))


def _effective_columns(cols: int, density: float) -> int:
    """Scales the column count by ``density`` (at least one column).

    Height is derived from this column count and the image aspect ratio in
    :func:`_target_size`, so a single multiplier raises resolution on both axes.
    """
    return max(1, round(cols * _validate_density(density)))


def _target_size(mode: RenderMode, cols: int, aspect: float) -> tuple[int, int]:
    """Pixel dimensions to sample for ``cols`` output columns at ``aspect`` (h/w)."""
    if mode == "halfblock":
        target_h = max(2, round(cols * aspect))
        if target_h % 2 != 0:
            target_h += 1
        return cols, target_h
    if mode == "braille":
        return cols * 2, max(4, round(cols * aspect * 2.0))
    if mode == "quarterblock":
        target_h = max(2, round(cols * aspect))
        if target_h % 2 != 0:
            target_h += 1
        return cols * 2, target_h
    # Terminal characters are roughly 2x taller than wide
    return cols, max(1, round(cols * aspect * 0.5))


def _load_rgb(image_path: Path, target_w: int, target_h: int) -> np.ndarray:
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.float32)


def _apply_tone(arr: np.ndarray, contrast: float, gamma: float, invert: bool) -> np.ndarray:
    norm = np.clip(arr / 255.0, 0.0, 1.0)
    if gamma != 1.0:
        norm = np.power(norm, 1.0 / max(gamma, 1e-3))
    if contrast != 1.0:
        norm = np.clip((norm - 0.5) * contrast + 0.5, 0.0, 1.0)
    if invert:
        norm = 1.0 - norm
    return norm * 255.0


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _floyd_steinberg(gray: np.ndarray, levels: int) -> np.ndarray:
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


def _sobel_edges(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def _edge_char(angle_rad: float) -> str:
    deg = (np.degrees(angle_rad) + 180.0) % 180.0
    if deg < 22.5 or deg >= 157.5:
        return "|"
    if deg < 67.5:
        return "/"
    if deg < 112.5:
        return "-"
    return "\\"


def _render_halfblock(rgb: np.ndarray, color: bool) -> str:
    h, w, _ = rgb.shape
    if h % 2 != 0:
        rgb = np.vstack([rgb, rgb[-1:]])
        h += 1

    lines: list[str] = []
    for y in range(0, h, 2):
        row_parts: list[str] = []
        for x in range(w):
            tr, tg, tb = (int(v) for v in np.clip(rgb[y, x], 0, 255))
            br, bg, bb = (int(v) for v in np.clip(rgb[y + 1, x], 0, 255))
            if color:
                row_parts.append(f"\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m\u2580")
            else:
                tl = 0.2126 * tr + 0.7152 * tg + 0.0722 * tb
                bl = 0.2126 * br + 0.7152 * bg + 0.0722 * bb
                row_parts.append("\u2588" if tl > 127 and bl > 127 else "\u2580" if tl > 127 else "\u2584" if bl > 127 else " ")
        if color:
            row_parts.append("\x1b[0m")
        lines.append("".join(row_parts))
    return "\n".join(lines)


def _render_braille(rgb: np.ndarray, opts: RenderOptions) -> str:
    gray = _luminance(rgb)
    if opts.dither:
        binary = _floyd_steinberg(gray, 2) > 127.0
    else:
        binary = gray > 127.0

    h, w = binary.shape
    pad_h = (4 - (h % 4)) % 4
    pad_w = (2 - (w % 2)) % 2
    if pad_h or pad_w:
        binary = np.pad(binary, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        h, w = binary.shape

    lines: list[str] = []
    for y in range(0, h, 4):
        row_parts: list[str] = []
        for x in range(0, w, 2):
            code = 0x2800
            for dy in range(4):
                for dx in range(2):
                    if binary[y + dy, x + dx]:
                        code |= BRAILLE_BITS[dy][dx]
            ch = chr(code)
            if opts.color:
                cell_rgb = np.clip(rgb[y : y + 4, x : x + 2].mean(axis=(0, 1)), 0, 255)
                r, g, b = (int(v) for v in cell_rgb)
                row_parts.append(f"\x1b[38;2;{r};{g};{b}m{ch}")
            else:
                row_parts.append(ch)
        if opts.color:
            row_parts.append("\x1b[0m")
        lines.append("".join(row_parts))
    return "\n".join(lines)


def _render_ascii(rgb: np.ndarray, opts: RenderOptions) -> str:
    ramp = ASCII_RAMP_DENSE if opts.mode == "dense" else ASCII_RAMP_SHORT
    gray = _luminance(rgb)
    mag, angle = _sobel_edges(gray) if opts.edges else (None, None)

    if opts.dither:
        gray = _floyd_steinberg(gray, len(ramp))

    h, w = gray.shape
    lines: list[str] = []
    for y in range(h):
        row_parts: list[str] = []
        for x in range(w):
            if mag is not None and angle is not None and mag[y, x] > 140.0:
                ch = _edge_char(float(angle[y, x]))
            else:
                idx = int(np.clip(gray[y, x] / 255.0, 0.0, 1.0) * (len(ramp) - 1))
                ch = ramp[idx]

            if opts.color:
                r, g, b = (int(v) for v in np.clip(rgb[y, x], 0, 255))
                row_parts.append(f"\x1b[38;2;{r};{g};{b}m{ch}")
            else:
                row_parts.append(ch)
        if opts.color:
            row_parts.append("\x1b[0m")
        lines.append("".join(row_parts))
    return "\n".join(lines)


def render_image(image_path: Path, opts: RenderOptions | None = None) -> str:
    """Renders an image file into high-precision terminal ASCII/Unicode art."""
    opts = opts or RenderOptions()
    opts.mode = normalize_mode(opts.mode)
    cols = _effective_columns(_resolve_width(opts.width), opts.density)

    with Image.open(image_path) as img:
        orig_w, orig_h = ImageOps.exif_transpose(img).size

    aspect = orig_h / max(orig_w, 1)
    target_w, target_h = _target_size(opts.mode, cols, aspect)

    rgb = _load_rgb(image_path, target_w, target_h)
    rgb = _apply_tone(rgb, opts.contrast, opts.gamma, opts.invert)

    if opts.mode == "halfblock":
        return _render_halfblock(rgb, opts.color)
    if opts.mode == "quarterblock":
        return render_quarterblock(rgb, color=opts.color, dither=opts.dither)
    if opts.mode == "braille":
        return _render_braille(rgb, opts)
    return _render_ascii(rgb, opts)


__all__ = [
    "ASCII_RAMP_DENSE",
    "ASCII_RAMP_SHORT",
    "BRAILLE_BITS",
    "MODE_ALIASES",
    "QUADRANT_CHARS",
    "RenderMode",
    "RenderOptions",
    "best_color_partition",
    "normalize_mode",
    "quadrant_char",
    "render_image",
    "render_quarterblock",
]
