"""Cross-feature tests: ``--density`` applied to ``quarterblock`` mode.

``test_density.py`` covers ``--density`` for the original modes and
``test_quarterblock.py`` covers quarterblock at the default density. This
file pins the interaction: density must scale quarterblock output on both
axes (through the CLI and through ``RenderOptions``), preserve its
truecolor/quadrant character set, and compose with the mode aliases.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from ascii_art.quadrants import QUADRANT_CHARS
from ascii_art.renderer import RenderOptions, _target_size, render_image

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
README = Path(__file__).resolve().parent.parent / "README.md"


def make_square_image(path: Path, size: int = 40) -> Path:
    # Square source: quarterblock at C effective columns has C subpixel
    # rows (padded to even), i.e. next_even(C) / 2 output lines.
    Image.new("RGB", (size, size), (128, 64, 32)).save(path)
    return path


def make_sized_image(path: Path, size: tuple[int, int], colour: tuple[int, int, int] = (128, 64, 32)) -> Path:
    Image.new("RGB", size, colour).save(path)
    return path


def strip_ansi(line: str) -> str:
    return ANSI_RE.sub("", line)


def run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "ascii_art.cli", *args],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


@pytest.mark.parametrize(
    ("width", "density", "expected_cols", "expected_lines"),
    [
        (20, 1.0, 20, 10),
        (20, 1.5, 30, 15),
        (20, 2.0, 40, 20),
        (20, 0.5, 10, 5),
        (30, 1.5, 45, 23),  # 45 subpixel rows pad to 46 -> 23 lines
    ],
)
def test_density_scales_quarterblock_both_axes(
    tmp_path: Path, width: int, density: float, expected_cols: int, expected_lines: int
) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    art = render_image(
        img_path,
        RenderOptions(mode="quarterblock", width=width, density=density, color=False, contrast=1.0),
    )
    lines = art.splitlines()
    assert len(lines) == expected_lines
    assert all(len(line) == expected_cols for line in lines)
    assert set(art) <= set(QUADRANT_CHARS) | {"\n"}


def test_quarterblock_density_one_matches_default(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    kwargs = {"mode": "quarterblock", "width": 20, "color": False, "contrast": 1.0}
    assert render_image(img_path, RenderOptions(density=1.0, **kwargs)) == render_image(  # type: ignore[arg-type]
        img_path, RenderOptions(**kwargs)  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("mode", ["quarterblock", "quarter-block", "quarter_block"])
def test_density_applies_through_mode_aliases(tmp_path: Path, mode: str) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    art = render_image(
        img_path,
        RenderOptions(mode=mode, width=20, density=2.0, color=False, contrast=1.0),  # type: ignore[arg-type]
    )
    lines = art.splitlines()
    assert len(lines) == 20
    assert all(len(line) == 40 for line in lines)


def test_density_quarterblock_preserves_truecolor(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    art = render_image(
        img_path,
        RenderOptions(mode="quarterblock", width=20, density=2.0, color=True, contrast=1.0),
    )
    lines = art.splitlines()
    assert len(lines) == 20
    assert all(len(strip_ansi(line)) == 40 for line in lines)
    assert "\x1b[38;2;" in art
    assert "48;2;" in art
    assert "\x1b[0m" in art


def test_tiny_density_quarterblock_still_one_cell(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    art = render_image(
        img_path,
        RenderOptions(mode="quarterblock", width=20, density=0.01, color=False, contrast=1.0),
    )
    assert art.splitlines()
    assert all(len(line) == 1 for line in art.splitlines())


def test_invalid_density_rejected_for_quarterblock_options() -> None:
    with pytest.raises(ValueError, match="density must be a positive finite number"):
        RenderOptions(mode="quarterblock", density=0)


def test_cli_quarterblock_with_density_to_stdout(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    res = run_cli(
        str(img_path),
        "--mode",
        "quarterblock",
        "--width",
        "20",
        "--density",
        "2.0",
        "--no-color",
        "--contrast",
        "1.0",
    )
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert len(lines) == 20
    assert all(len(line) == 40 for line in lines)
    assert set(res.stdout) <= set(QUADRANT_CHARS) | {"\n"}


def test_cli_quarterblock_with_density_to_output_file(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    out_path = tmp_path / "out.txt"
    res = run_cli(
        str(img_path),
        "--mode",
        "quarterblock",
        "--width",
        "10",
        "--density=1.5",
        "--no-color",
        "--contrast",
        "1.0",
        "-o",
        str(out_path),
    )
    assert res.returncode == 0, res.stderr
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8  # 15 effective columns -> 16 subpixel rows / 2
    assert all(len(line) == 15 for line in lines)


@pytest.mark.parametrize("value", ["0", "-1", "inf", "nan"])
def test_cli_invalid_density_rejected_for_quarterblock(tmp_path: Path, value: str) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    res = run_cli(str(img_path), "--mode", "quarterblock", "--density", value)
    assert res.returncode == 2
    assert "density" in res.stderr


def test_cli_help_advertises_density_and_quarterblock() -> None:
    res = run_cli("--help")
    assert res.returncode == 0
    assert "--density" in res.stdout
    assert "quarterblock" in res.stdout


# --- non-square sources, rounding, and target sizing ----------------------


@pytest.mark.parametrize(
    ("size", "density", "expected_cols", "expected_lines"),
    [
        ((80, 40), 1.0, 20, 5),
        ((80, 40), 2.0, 40, 10),
        ((80, 40), 0.5, 10, 3),  # 5 subpixel rows pad to 6 -> 3 lines
        ((40, 80), 1.0, 20, 20),
        ((40, 80), 2.0, 40, 40),
        ((40, 80), 0.5, 10, 10),
    ],
)
def test_density_scales_quarterblock_height_by_aspect(
    tmp_path: Path, size: tuple[int, int], density: float, expected_cols: int, expected_lines: int
) -> None:
    img_path = make_sized_image(tmp_path / "sized.png", size)
    art = render_image(
        img_path,
        RenderOptions(mode="quarterblock", width=20, density=density, color=False, contrast=1.0),
    )
    lines = art.splitlines()
    assert len(lines) == expected_lines
    assert all(len(line) == expected_cols for line in lines)


@pytest.mark.parametrize(
    ("width", "density", "expected_cols", "expected_lines"),
    [
        (5, 0.5, 2, 1),
        (7, 0.5, 4, 2),
        (20, 1.02, 20, 10),
        (20, 1.03, 21, 11),  # 21 subpixel rows pad to 22 -> 11 lines
    ],
)
def test_density_quarterblock_column_rounding(
    tmp_path: Path, width: int, density: float, expected_cols: int, expected_lines: int
) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    art = render_image(
        img_path,
        RenderOptions(mode="quarterblock", width=width, density=density, color=False, contrast=1.0),
    )
    lines = art.splitlines()
    assert len(lines) == expected_lines
    assert all(len(line) == expected_cols for line in lines)


@pytest.mark.parametrize(
    ("cols", "aspect", "expected"),
    [
        (20, 1.0, (40, 20)),
        (45, 1.0, (90, 46)),  # odd subpixel height pads up to even
        (20, 0.5, (40, 10)),
        (20, 2.0, (40, 40)),
        (20, 0.33, (40, 8)),  # round(6.6) == 7, padded to 8
        (1, 0.01, (2, 2)),  # minimum one full 2x2 cell
    ],
)
def test_quarterblock_target_size_pads_to_whole_cells(
    cols: int, aspect: float, expected: tuple[int, int]
) -> None:
    assert _target_size("quarterblock", cols, aspect) == expected


# --- density composed with dither / invert / colour -------------------------


@pytest.mark.parametrize("dither", [False, True])
def test_density_quarterblock_monochrome_dither(tmp_path: Path, dither: bool) -> None:
    img_path = make_sized_image(tmp_path / "grey.png", (40, 40), colour=(128, 128, 128))
    art = render_image(
        img_path,
        RenderOptions(
            mode="quarterblock", width=4, density=2.0, color=False, contrast=1.0, dither=dither
        ),
    )
    lines = art.splitlines()
    assert len(lines) == 4
    assert all(len(line) == 8 for line in lines)
    expected = "\u259a" if dither else "\u2588"
    assert set(art) <= {expected, "\n"}


def test_density_quarterblock_colour_dither_keeps_exact_colours(tmp_path: Path) -> None:
    img_path = make_sized_image(tmp_path / "red.png", (40, 40), colour=(255, 0, 0))
    art = render_image(
        img_path,
        RenderOptions(
            mode="quarterblock", width=4, density=2.0, color=True, contrast=1.0, dither=True
        ),
    )
    lines = art.splitlines()
    assert len(lines) == 4
    assert all(len(strip_ansi(line)) == 8 for line in lines)
    assert set(strip_ansi(art)) <= {"\u2588", "\n"}
    assert "\x1b[38;2;255;0;0;48;2;255;0;0m" in art


def test_density_quarterblock_invert(tmp_path: Path) -> None:
    img_path = make_sized_image(tmp_path / "black.png", (40, 40), colour=(0, 0, 0))
    art = render_image(
        img_path,
        RenderOptions(
            mode="quarterblock", width=10, density=2.0, color=False, contrast=1.0, invert=True
        ),
    )
    lines = art.splitlines()
    assert len(lines) == 10
    assert all(len(line) == 20 for line in lines)
    assert set(art) <= {"\u2588", "\n"}


def test_render_renormalises_mode_alias_set_after_construction(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    opts = RenderOptions(mode="quarterblock", width=20, density=2.0, color=False, contrast=1.0)
    opts.mode = "quarter-block"  # type: ignore[assignment]
    canonical = render_image(
        img_path,
        RenderOptions(mode="quarterblock", width=20, density=2.0, color=False, contrast=1.0),
    )
    assert render_image(img_path, opts) == canonical


def test_render_rejects_unknown_mode_set_after_construction(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    opts = RenderOptions(mode="quarterblock", width=20, color=False)
    opts.mode = "nope"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="unknown render mode"):
        render_image(img_path, opts)


# --- CLI: density without an explicit width ---------------------------------


@pytest.mark.parametrize(
    ("density", "expected_cols", "expected_lines"),
    [
        ("1.0", 20, 10),
        ("2.0", 40, 20),
        ("0.5", 10, 5),
    ],
)
def test_cli_density_scales_terminal_width_without_width_flag(
    tmp_path: Path, density: str, expected_cols: int, expected_lines: int
) -> None:
    # COLUMNS pins the terminal width the CLI resolves when --width is omitted.
    img_path = make_square_image(tmp_path / "square.png")
    env = {**os.environ, "COLUMNS": "20"}
    res = run_cli(
        str(img_path),
        "--mode",
        "quarterblock",
        "--no-color",
        "--contrast",
        "1.0",
        "--density",
        density,
        env=env,
    )
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert len(lines) == expected_lines
    assert all(len(line) == expected_cols for line in lines)


def test_readme_documents_density_and_quarterblock() -> None:
    text = README.read_text(encoding="utf-8")
    assert "--density" in text
    assert "quarterblock" in text
    assert "quarter-block" in text
    assert "2x2" in text
    assert "round(width * density)" in text
    assert "terminal" in text
    assert "padded" in text
