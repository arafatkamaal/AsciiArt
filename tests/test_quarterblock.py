from __future__ import annotations

import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import ascii_art
from ascii_art.quadrants import (
    BIT_BL,
    BIT_BR,
    BIT_TL,
    BIT_TR,
    QUADRANT_BLOCK_CHARS,
    QUADRANT_CHARS,
    QUARTER_BLOCK_CHARS,
    best_color_partition,
    luminance_of,
    mask_from_booleans,
    quadrant_char,
)
from ascii_art.quarterblock import render_quarterblock
from ascii_art.renderer import (
    RenderOptions,
    _render_quarterblock,
    normalize_mode,
    render_image,
)

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def cell_array(top_left=BLACK, top_right=BLACK, bottom_left=BLACK, bottom_right=BLACK) -> np.ndarray:
    """A single 2x2 cell as an (2, 2, 3) float array, reading order."""
    return np.asarray(
        [[top_left, top_right], [bottom_left, bottom_right]], dtype=np.float32
    )


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def save_pixels(path: Path, rows: list[list[tuple[int, int, int]]]) -> Path:
    height = len(rows)
    width = len(rows[0])
    img = Image.new("RGB", (width, height))
    for y, row in enumerate(rows):
        for x, pixel in enumerate(row):
            img.putpixel((x, y), pixel)
    img.save(path)
    return path


# --- quadrant table -------------------------------------------------------


def test_quadrant_table_covers_all_16_masks_with_expected_glyphs() -> None:
    assert len(QUADRANT_CHARS) == 16
    assert len(set(QUADRANT_CHARS)) == 16
    expected_names = {
        0: "SPACE",
        BIT_TL: "QUADRANT UPPER LEFT",
        BIT_TR: "QUADRANT UPPER RIGHT",
        BIT_BL: "QUADRANT LOWER LEFT",
        BIT_BR: "QUADRANT LOWER RIGHT",
        BIT_TL | BIT_TR: "UPPER HALF BLOCK",
        BIT_BL | BIT_BR: "LOWER HALF BLOCK",
        BIT_TL | BIT_BL: "LEFT HALF BLOCK",
        BIT_TR | BIT_BR: "RIGHT HALF BLOCK",
        BIT_TL | BIT_BR: "QUADRANT UPPER LEFT AND LOWER RIGHT",
        BIT_TR | BIT_BL: "QUADRANT UPPER RIGHT AND LOWER LEFT",
        0xF: "FULL BLOCK",
    }
    for mask, name in expected_names.items():
        assert unicodedata.name(QUADRANT_CHARS[mask]) == name
        assert quadrant_char(mask) == QUADRANT_CHARS[mask]


def test_quadrant_char_rejects_out_of_range_masks() -> None:
    with pytest.raises(ValueError):
        quadrant_char(-1)
    with pytest.raises(ValueError):
        quadrant_char(16)


def test_quadrant_char_aliases_are_the_same_table() -> None:
    assert QUADRANT_BLOCK_CHARS is QUADRANT_CHARS
    assert QUARTER_BLOCK_CHARS is QUADRANT_CHARS


def test_luminance_of_uses_rec709_weights() -> None:
    assert luminance_of((255, 0, 0)) == pytest.approx(0.2126 * 255)
    assert luminance_of((0, 255, 0)) == pytest.approx(0.7152 * 255)
    assert luminance_of((0, 0, 255)) == pytest.approx(0.0722 * 255)
    assert luminance_of(BLACK) == 0.0


def test_package_and_renderer_reexport_the_quarterblock_renderer() -> None:
    assert ascii_art.render_quarterblock is render_quarterblock
    assert ascii_art.quadrant_char is quadrant_char
    assert _render_quarterblock is render_quarterblock


def test_mask_from_booleans_uses_reading_order_bits() -> None:
    assert mask_from_booleans(False, False, False, False) == 0
    assert mask_from_booleans(True, False, False, False) == BIT_TL
    assert mask_from_booleans(False, True, False, False) == BIT_TR
    assert mask_from_booleans(False, False, True, False) == BIT_BL
    assert mask_from_booleans(False, False, False, True) == BIT_BR
    assert mask_from_booleans(True, True, True, True) == 0xF


# --- two-colour partition optimisation -------------------------------------


def test_best_partition_solid_colour_is_full_block_in_that_colour() -> None:
    best = best_color_partition([RED, RED, RED, RED])
    assert best.mask == 0xF
    assert best.char == "\u2588"
    assert best.foreground == RED
    assert best.background == RED
    assert best.error == 0.0


def test_best_partition_single_bright_subpixel() -> None:
    best = best_color_partition([WHITE, BLACK, BLACK, BLACK])
    assert best.char == "\u2598"
    assert best.foreground == WHITE
    assert best.background == BLACK
    assert best.error == 0.0


def test_best_partition_diagonal_checkerboard_keeps_direction() -> None:
    # TL+BR bright: white must be foreground with the \u259a glyph, not the
    # visually-equivalent swapped fg/bg \u259e rendering.
    best = best_color_partition([WHITE, BLACK, BLACK, WHITE])
    assert best.char == "\u259a"
    assert best.foreground == WHITE
    assert best.background == BLACK
    assert best.error == 0.0

    best = best_color_partition([BLACK, WHITE, WHITE, BLACK])
    assert best.char == "\u259e"
    assert best.foreground == WHITE
    assert best.background == BLACK


def test_best_partition_top_and_bottom_rows() -> None:
    top = best_color_partition([WHITE, WHITE, BLACK, BLACK])
    assert (top.char, top.foreground, top.background) == ("\u2580", WHITE, BLACK)
    bottom = best_color_partition([BLACK, BLACK, WHITE, WHITE])
    assert (bottom.char, bottom.foreground, bottom.background) == ("\u2584", WHITE, BLACK)


def test_best_partition_averages_group_colours_for_rich_cells() -> None:
    # TL/TR are near-identical reds and BL/BR near-identical blues: the
    # exact-optimal 2-colour split must beat every other mask's error.
    pixels = [(201, 0, 0), (199, 0, 0), (0, 0, 201), (0, 0, 199)]
    best = best_color_partition(pixels)
    assert best.foreground == (200, 0, 0)
    assert best.background == (0, 0, 200)
    assert best.char == "\u2580"
    assert best.error == pytest.approx(4.0)


def test_best_partition_solid_black_and_white_are_full_blocks() -> None:
    black = best_color_partition([BLACK, BLACK, BLACK, BLACK])
    assert (black.mask, black.char, black.foreground, black.background, black.error) == (
        0xF, "\u2588", BLACK, BLACK, 0.0,
    )
    white = best_color_partition([WHITE, WHITE, WHITE, WHITE])
    assert (white.mask, white.char, white.foreground, white.background, white.error) == (
        0xF, "\u2588", WHITE, WHITE, 0.0,
    )


def test_best_partition_three_to_one_split() -> None:
    best = best_color_partition([WHITE, WHITE, WHITE, BLACK])
    assert (best.mask, best.char) == (BIT_TL | BIT_TR | BIT_BL, "\u259b")
    assert best.foreground == WHITE
    assert best.background == BLACK
    assert best.error == 0.0


def test_best_partition_clips_out_of_range_channels() -> None:
    best = best_color_partition([(300, -10, 0)] * 4)
    assert best.foreground == (255, 0, 0)
    assert best.background == (255, 0, 0)


def test_best_partition_rejects_wrong_number_of_subpixels() -> None:
    with pytest.raises(ValueError):
        best_color_partition([RED, RED])
    with pytest.raises(ValueError):
        best_color_partition([RED, RED, RED, (1, 2)])  # type: ignore[list-item]


# --- monochrome rendering ---------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"top_left": WHITE}, "\u2598"),
        ({"top_right": WHITE}, "\u259d"),
        ({"bottom_left": WHITE}, "\u2596"),
        ({"bottom_right": WHITE}, "\u2597"),
        ({"top_left": WHITE, "bottom_right": WHITE}, "\u259a"),
        ({"top_right": WHITE, "bottom_left": WHITE}, "\u259e"),
        ({"top_left": WHITE, "top_right": WHITE}, "\u2580"),
        ({"bottom_left": WHITE, "bottom_right": WHITE}, "\u2584"),
        ({"top_left": WHITE, "bottom_left": WHITE}, "\u258c"),
        ({"top_right": WHITE, "bottom_right": WHITE}, "\u2590"),
        ({"top_left": WHITE, "top_right": WHITE, "bottom_left": WHITE}, "\u259b"),
        ({"top_left": WHITE, "top_right": WHITE, "bottom_right": WHITE}, "\u259c"),
        ({"top_left": WHITE, "bottom_left": WHITE, "bottom_right": WHITE}, "\u2599"),
        ({"top_right": WHITE, "bottom_left": WHITE, "bottom_right": WHITE}, "\u259f"),
        ({"top_left": WHITE, "top_right": WHITE, "bottom_left": WHITE, "bottom_right": WHITE}, "\u2588"),
        ({}, " "),
    ],
)
def test_monochrome_every_pattern(kwargs: dict, expected: str) -> None:
    art = render_quarterblock(cell_array(**kwargs), color=False)
    assert art == expected


def test_monochrome_threshold_is_mid_grey_luminance() -> None:
    # 128 grey passes >127; a green-dominant pixel passes on luminance
    # even though its red channel is 0, a blue pixel does not.
    assert render_quarterblock(cell_array(top_left=(128, 128, 128)), color=False) == "\u2598"
    assert render_quarterblock(cell_array(top_left=(0, 255, 0)), color=False) == "\u2598"
    assert render_quarterblock(cell_array(top_left=(0, 0, 255)), color=False) == " "


def test_monochrome_emits_no_ansi_and_preserves_cell_dimensions() -> None:
    rgb = np.full((6, 8, 3), 128.0)
    art = render_quarterblock(rgb, color=False)
    lines = art.splitlines()
    assert len(lines) == 3  # 6 subpixel rows / 2
    assert all(len(line) == 4 for line in lines)  # 8 subpixels / 2
    assert "\x1b" not in art


def test_monochrome_dithering_spreads_mid_grey() -> None:
    gray = np.full((2, 8, 3), 128.0)
    undithered = render_quarterblock(gray, color=False)
    dithered = render_quarterblock(gray, color=False, dither=True)
    assert undithered == "\u2588" * 4  # 128 > 127: every subpixel on
    # Floyd-Steinberg alternates subpixels, producing a checkerboard glyph
    # instead of a misleading solid block.
    assert dithered == "\u259a" * 4
    assert "\x1b" not in dithered


def test_odd_dimensions_are_edge_padded_to_whole_cells() -> None:
    art = render_quarterblock(np.full((3, 3, 3), 255.0), color=False)
    lines = art.splitlines()
    assert len(lines) == 2
    assert all(len(line) == 2 for line in lines)
    assert art == "\u2588\u2588\n\u2588\u2588"

    single = render_quarterblock(np.full((1, 1, 3), 255.0), color=False)
    assert single == "\u2588"


def test_single_row_and_odd_width_are_edge_padded() -> None:
    # One source row pads to a whole 2x2 cell row; three columns pad to two cells.
    assert render_quarterblock(np.full((1, 4, 3), 255.0), color=False) == "\u2588\u2588"
    assert render_quarterblock(np.full((2, 3, 3), 255.0), color=False) == "\u2588\u2588"


def test_colour_rendering_clips_out_of_range_channels() -> None:
    art = render_quarterblock(np.full((2, 2, 3), (300.0, -10.0, 0.0)), color=True)
    assert art == "\x1b[38;2;255;0;0;48;2;255;0;0m\u2588\x1b[0m"


def test_left_right_subpixels_are_distinguishable_unlike_halfblock() -> None:
    # The whole point of 2x2: a vertical split inside one cell survives.
    rgb = cell_array(top_left=WHITE, bottom_left=WHITE)
    assert render_quarterblock(rgb, color=False) == "\u258c"
    rgb = cell_array(top_right=WHITE, bottom_right=WHITE)
    assert render_quarterblock(rgb, color=False) == "\u2590"


# --- colour rendering -------------------------------------------------------


def test_colour_solid_cell_uses_fg_and_bg_truecolor() -> None:
    art = render_quarterblock(cell_array(RED, RED, RED, RED), color=True)
    assert art == "\x1b[38;2;255;0;0;48;2;255;0;0m\u2588\x1b[0m"


def test_colour_two_colour_cell_is_exact() -> None:
    art = render_quarterblock(cell_array(top_left=WHITE), color=True)
    assert art == "\x1b[38;2;255;255;255;48;2;0;0;0m\u2598\x1b[0m"

    art = render_quarterblock(
        cell_array(top_left=WHITE, bottom_right=WHITE), color=True
    )
    assert art == "\x1b[38;2;255;255;255;48;2;0;0;0m\u259a\x1b[0m"


def test_colour_each_line_reset_and_cleaned_width(tmp_path: Path) -> None:
    rgb = np.tile(np.asarray(RED, dtype=np.float32), (4, 6, 1))
    art = render_quarterblock(rgb, color=True)
    assert art.count("\x1b[0m") == 2
    assert all(len(line) == 3 for line in strip_ansi(art).splitlines())


def test_colour_dither_flag_is_accepted_and_keeps_exact_colours() -> None:
    art = render_quarterblock(cell_array(top_left=WHITE), color=True, dither=True)
    assert art == "\x1b[38;2;255;255;255;48;2;0;0;0m\u2598\x1b[0m"


# --- integration through render_image ---------------------------------------


def test_render_image_quarterblock_exact_subpixel_patterns(tmp_path: Path) -> None:
    # 4x2 source at width=2 targets exactly 4x2 subpixels, so no resampling
    # blur: cell 1 has only TL lit, cell 2 only BL lit.
    path = save_pixels(
        tmp_path / "cells.png",
        [
            [WHITE, BLACK, BLACK, BLACK],
            [BLACK, BLACK, WHITE, BLACK],
        ],
    )
    art = render_image(
        path,
        RenderOptions(mode="quarterblock", width=2, color=False, contrast=1.0),
    )
    assert art == "\u2598\u2596"


def test_render_image_quarterblock_dimensions_and_charset(tmp_path: Path) -> None:
    img = Image.new("RGB", (80, 60))
    pixels = img.load()
    assert pixels is not None
    for y in range(60):
        for x in range(80):
            pixels[x, y] = (x * 255 // 79, y * 255 // 59, 128)
    path = tmp_path / "grad.png"
    img.save(path)

    art = render_image(
        path,
        RenderOptions(mode="quarterblock", width=20, color=False, contrast=1.0),
    )
    lines = art.splitlines()
    assert len(lines) == 8  # round(20 * 60/80)=15 -> padded to 16 subrows / 2
    assert all(len(line) == 20 for line in lines)
    assert set(art) <= set(QUADRANT_CHARS) | {"\n"}
    assert "\x1b" not in art


def test_render_image_quarterblock_colour_ansi(tmp_path: Path) -> None:
    path = save_pixels(
        tmp_path / "red.png",
        [[RED, RED], [RED, RED]],
    )
    art = render_image(
        path,
        RenderOptions(mode="quarterblock", width=1, color=True, contrast=1.0),
    )
    assert "\x1b[38;2;255;0;0" in art
    assert "48;2;255;0;0" in art
    assert "\u2588" in art
    assert strip_ansi(art) == "\u2588"


def test_render_image_quarterblock_invert(tmp_path: Path) -> None:
    path = save_pixels(tmp_path / "black.png", [[BLACK, BLACK], [BLACK, BLACK]])
    art = render_image(
        path,
        RenderOptions(
            mode="quarterblock", width=1, color=False, contrast=1.0, invert=True
        ),
    )
    assert art == "\u2588"


def test_mode_aliases_normalise_to_quarterblock(tmp_path: Path) -> None:
    assert normalize_mode("quarterblock") == "quarterblock"
    assert normalize_mode("quarter-block") == "quarterblock"
    assert normalize_mode("quarter_block") == "quarterblock"
    assert RenderOptions(mode="quarter-block").mode == "quarterblock"  # type: ignore[arg-type]

    path = save_pixels(tmp_path / "half.png", [[WHITE, BLACK], [BLACK, WHITE]])
    canonical = render_image(
        path, RenderOptions(mode="quarterblock", width=1, color=False, contrast=1.0)
    )
    aliased = render_image(
        path, RenderOptions(mode="quarter-block", width=1, color=False, contrast=1.0)  # type: ignore[arg-type]
    )
    assert canonical == aliased == "\u259a"


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown render mode"):
        RenderOptions(mode="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown render mode"):
        normalize_mode("quadrant")


# --- CLI --------------------------------------------------------------------


def test_cli_quarterblock_monochrome(tmp_path: Path) -> None:
    path = save_pixels(
        tmp_path / "cells.png",
        [
            [WHITE, BLACK, BLACK, BLACK],
            [BLACK, BLACK, WHITE, BLACK],
        ],
    )
    out = tmp_path / "out.txt"
    res = subprocess.run(
        [
            sys.executable, "-m", "ascii_art.cli", str(path),
            "--mode", "quarterblock", "--width", "2", "--no-color",
            "--contrast", "1.0", "-o", str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert out.read_text(encoding="utf-8") == "\u2598\u2596\n"


def test_cli_quarterblock_colour_has_truecolor(tmp_path: Path) -> None:
    path = save_pixels(tmp_path / "red.png", [[RED, RED], [RED, RED]])
    res = subprocess.run(
        [
            sys.executable, "-m", "ascii_art.cli", str(path),
            "--mode", "quarterblock", "--width", "1", "--contrast", "1.0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "48;2;255;0;0" in res.stdout
    assert "\u2588" in res.stdout


def test_cli_help_advertises_quarterblock() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "ascii_art.cli", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "quarterblock" in res.stdout


def test_render_image_quarterblock_monochrome_dither(tmp_path: Path) -> None:
    # End-to-end: --dither reaches the quarterblock monochrome threshold.
    path = save_pixels(tmp_path / "grey.png", [[(128, 128, 128)] * 8, [(128, 128, 128)] * 8])
    undithered = render_image(
        path, RenderOptions(mode="quarterblock", width=4, color=False, contrast=1.0)
    )
    dithered = render_image(
        path, RenderOptions(mode="quarterblock", width=4, color=False, contrast=1.0, dither=True)
    )
    assert undithered == "\u2588" * 4
    assert dithered == "\u259a" * 4


def test_render_image_quarterblock_gamma_affects_threshold(tmp_path: Path) -> None:
    # Tone mapping runs before rendering: gamma 0.5 darkens mid-grey below
    # the monochrome threshold, gamma 2.0 lifts it above.
    path = save_pixels(tmp_path / "grey.png", [[(128, 128, 128), (128, 128, 128)]] * 2)
    dark = render_image(
        path, RenderOptions(mode="quarterblock", width=1, color=False, contrast=1.0, gamma=0.5)
    )
    bright = render_image(
        path, RenderOptions(mode="quarterblock", width=1, color=False, contrast=1.0, gamma=2.0)
    )
    assert dark == " "
    assert bright == "\u2588"


@pytest.mark.parametrize("alias", ["quarterblock", "quarter-block", "quarter_block"])
def test_cli_quarterblock_mode_aliases_match_canonical(tmp_path: Path, alias: str) -> None:
    path = save_pixels(
        tmp_path / "cells.png",
        [
            [WHITE, BLACK, BLACK, BLACK],
            [BLACK, BLACK, WHITE, BLACK],
        ],
    )

    def run(mode: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable, "-m", "ascii_art.cli", str(path),
                "--mode", mode, "--width", "2", "--no-color", "--contrast", "1.0",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    assert run(alias).stdout == run("quarterblock").stdout == "\u2598\u2596\n"


@pytest.mark.parametrize("choice", ["quarterblock", "quarter-block", "quarter_block"])
def test_cli_quarterblock_dither_flag(tmp_path: Path, choice: str) -> None:
    path = save_pixels(tmp_path / "grey.png", [[(128, 128, 128)] * 8, [(128, 128, 128)] * 8])
    res = subprocess.run(
        [
            sys.executable, "-m", "ascii_art.cli", str(path),
            "--mode", choice, "--width", "4", "--no-color", "--contrast", "1.0", "--dither",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.stdout == "\u259a" * 4 + "\n"
