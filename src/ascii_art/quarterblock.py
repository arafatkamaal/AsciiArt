"""Unicode quarter-block (2x2 subpixel) renderer.

Each terminal cell encodes a 2x2 block of image pixels -- twice the
horizontal and the same vertical subpixel resolution as ``halfblock`` --
using the quadrant block characters (" ", "\u2598", "\u259d", ... "\u2588";
see :mod:`ascii_art.quadrants`).

* Monochrome: a subpixel is filled when its (optionally dithered)
  luminance passes mid-grey, mirroring halfblock/braille thresholding.
* Colour: a cell has only a foreground and a background colour in a
  terminal, so the four subpixels are split by the least-squares-optimal
  partition (:func:`ascii_art.quadrants.best_color_partition`). Solid
  cells and two-colour checkerboards therefore reproduce exactly, and
  richer cells get the closest possible two-colour approximation while
  keeping all four subpixel positions sharp.
"""

from __future__ import annotations

import numpy as np

from .imaging import floyd_steinberg, luminance
from .quadrants import best_color_partition, mask_from_booleans, quadrant_char


def _pad_even(rgb: np.ndarray) -> np.ndarray:
    """Edge-replicate to even height/width so every cell is a full 2x2."""
    h, w = rgb.shape[:2]
    pad_h, pad_w = h % 2, w % 2
    if pad_h or pad_w:
        return np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    return rgb


def render_quarterblock(rgb: np.ndarray, color: bool = True, dither: bool = False) -> str:
    """Render an ``(h, w, 3)`` float RGB array as quarter-block art.

    Odd dimensions are edge-padded. ``dither`` only affects monochrome
    output (colour output uses the exact RGB values); ``color=False``
    emits no ANSI escape sequences at all.
    """
    rgb = _pad_even(rgb)
    h, w, _ = rgb.shape

    bright: np.ndarray | None = None
    if not color:
        gray = luminance(rgb)
        if dither:
            gray = floyd_steinberg(gray, 2)
        bright = gray > 127.0

    lines: list[str] = []
    for y in range(0, h, 2):
        row_parts: list[str] = []
        for x in range(0, w, 2):
            if bright is not None:
                mask = mask_from_booleans(
                    bool(bright[y, x]),
                    bool(bright[y, x + 1]),
                    bool(bright[y + 1, x]),
                    bool(bright[y + 1, x + 1]),
                )
                row_parts.append(quadrant_char(mask))
            else:
                cell = (
                    rgb[y, x],
                    rgb[y, x + 1],
                    rgb[y + 1, x],
                    rgb[y + 1, x + 1],
                )
                best = best_color_partition(cell)
                fr, fg, fb = best.foreground
                br, bg, bb = best.background
                row_parts.append(f"\x1b[38;2;{fr};{fg};{fb};48;2;{br};{bg};{bb}m{best.char}")
        if color:
            row_parts.append("\x1b[0m")
        lines.append("".join(row_parts))
    return "\n".join(lines)


# Underscore alias matching the other mode renderers' historical naming.
_render_quarterblock = render_quarterblock
