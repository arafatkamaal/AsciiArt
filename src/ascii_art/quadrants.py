"""Unicode quadrant (2x2 subpixel) primitives.

A quarter-block character cell covers a 2x2 block of image pixels. Each of
the four subpixels may be drawn in the cell's foreground or left in its
background, giving 16 possible patterns, all present in the Unicode
"Block Elements" block (partly shared with the half-block characters).

Subpixels are addressed in reading order -- top-left, top-right,
bottom-left, bottom-right -- and a *mask* sets one bit per filled subpixel:

    BIT_TL = 0b0001, BIT_TR = 0b0010, BIT_BL = 0b0100, BIT_BR = 0b1000
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

BIT_TL = 0b0001
BIT_TR = 0b0010
BIT_BL = 0b0100
BIT_BR = 0b1000

# Index by mask (TL=1, TR=2, BL=4, BR=8).
QUADRANT_CHARS: tuple[str, ...] = (
    " ",  # 0b0000: (none)
    "\u2598",  # 0b0001: ▘ upper left
    "\u259d",  # 0b0010: ▝ upper right
    "\u2580",  # 0b0011: ▀ upper half (top row)
    "\u2596",  # 0b0100: ▖ lower left
    "\u258c",  # 0b0101: ▌ left half (left column)
    "\u259e",  # 0b0110: ▞ upper right + lower left
    "\u259b",  # 0b0111: ▛ upper left + upper right + lower left
    "\u2597",  # 0b1000: ▗ lower right
    "\u259a",  # 0b1001: ▚ upper left + lower right
    "\u2590",  # 0b1010: ▐ right half (right column)
    "\u259c",  # 0b1011: ▜ upper left + upper right + lower right
    "\u2584",  # 0b1100: ▄ lower half (bottom row)
    "\u2599",  # 0b1101: ▙ upper left + lower left + lower right
    "\u259f",  # 0b1110: ▟ upper right + lower left + lower right
    "\u2588",  # 0b1111: █ full block
)

# Aliases a caller might reasonably look for.
QUADRANT_BLOCK_CHARS = QUADRANT_CHARS
QUARTER_BLOCK_CHARS = QUADRANT_CHARS


def quadrant_char(mask: int) -> str:
    """Return the quarter-block character for a 4-bit subpixel mask."""
    if not 0 <= mask <= 0xF:
        raise ValueError(f"quadrant mask out of range 0..15: {mask!r}")
    return QUADRANT_CHARS[mask]


def mask_from_booleans(top_left: bool, top_right: bool, bottom_left: bool, bottom_right: bool) -> int:
    """Pack four subpixel on/off flags (reading order) into a mask."""
    mask = 0
    if top_left:
        mask |= BIT_TL
    if top_right:
        mask |= BIT_TR
    if bottom_left:
        mask |= BIT_BL
    if bottom_right:
        mask |= BIT_BR
    return mask


def luminance_of(rgb: Sequence[float]) -> float:
    """Perceptual luminance (Rec. 709) of one RGB triple."""
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


@dataclass(frozen=True)
class QuadrantColor:
    """Best two-colour approximation of one 2x2 cell.

    ``mask`` selects the subpixels drawn in ``foreground``; the rest are
    drawn in ``background``. ``error`` is the summed squared RGB error of
    that approximation over the four subpixels.
    """

    mask: int
    foreground: tuple[int, int, int]
    background: tuple[int, int, int]
    error: float

    @property
    def char(self) -> str:
        return quadrant_char(self.mask)


# Alias matching the "partition" wording of the optimisation below.
ColorPartition = QuadrantColor


def _to_rgb_ints(values: Sequence[float]) -> tuple[int, int, int]:
    return tuple(round(float(min(255.0, max(0.0, v)))) for v in values)  # type: ignore[return-value]


def best_color_partition(pixels: Sequence[Sequence[float]]) -> QuadrantColor:
    """Choose the mask/foreground/background minimising squared RGB error.

    A terminal cell can only carry two colours (ANSI foreground +
    background), so each of the 16 masks is scored with its optimal pair:
    the mean colour of the masked subpixels as foreground and the mean of
    the remainder as background (an empty side takes the cell mean, as it
    is invisible). Ties are broken toward the brighter foreground, then
    toward more filled subpixels -- so a solid cell renders as a full
    block in its own colour, and a black/white checkerboard puts white in
    the foreground rather than swapping fg/bg and inverting the glyph.
    """
    cell = [tuple(float(c) for c in px) for px in pixels]
    if len(cell) != 4 or any(len(px) != 3 for px in cell):
        raise ValueError(f"expected 4 RGB subpixels, got {pixels!r}")

    total = tuple(sum(px[i] for px in cell) for i in range(3))
    total_sq = sum(c * c for px in cell for c in px)
    cell_mean = tuple(total[i] / 4.0 for i in range(3))

    best: QuadrantColor | None = None
    best_key: tuple[float, float, int] | None = None
    for mask in range(16):
        fg_count = mask.bit_count()
        fg_sum = tuple(
            sum(cell[i][ch] for i in range(4) if mask & (1 << i)) for ch in range(3)
        )
        # SSE via sum(x^2) - sum(x)^2/n per group; invisible side has n=0.
        error = total_sq
        if fg_count:
            fg_mean = tuple(fg_sum[i] / fg_count for i in range(3))
            error -= sum(fg_sum[i] * fg_mean[i] for i in range(3))
        else:
            fg_mean = cell_mean
        bg_count = 4 - fg_count
        if bg_count:
            bg_sum = tuple(total[i] - fg_sum[i] for i in range(3))
            bg_mean = tuple(bg_sum[i] / bg_count for i in range(3))
            error -= sum(bg_sum[i] * bg_mean[i] for i in range(3))
        else:
            bg_mean = fg_mean

        # Maximise fg brightness, then filled count, on (near-)tied error.
        key = (-luminance_of(fg_mean), -fg_count, mask)
        if (
            best is None
            or error < best.error - 1e-9
            or (abs(error - best.error) <= 1e-9 and best_key is not None and key < best_key)
        ):
            best = QuadrantColor(
                mask=mask,
                foreground=_to_rgb_ints(fg_mean),
                background=_to_rgb_ints(bg_mean),
                error=max(error, 0.0),
            )
            best_key = key

    assert best is not None  # the loop always runs 16 times
    return best
