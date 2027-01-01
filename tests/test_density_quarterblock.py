"""Cross-feature tests: ``--density`` applied to ``quarterblock`` mode.

``test_density.py`` covers ``--density`` for the original modes and
``test_quarterblock.py`` covers quarterblock at the default density. This
file pins the interaction: density must scale quarterblock output on both
axes (through the CLI and through ``RenderOptions``), preserve its
truecolor/quadrant character set, and compose with the mode aliases.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from ascii_art.quadrants import QUADRANT_CHARS
from ascii_art.renderer import RenderOptions, render_image

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
README = Path(__file__).resolve().parent.parent / "README.md"


def make_square_image(path: Path, size: int = 40) -> Path:
    # Square source: quarterblock at C effective columns has C subpixel
    # rows (padded to even), i.e. next_even(C) / 2 output lines.
    Image.new("RGB", (size, size), (128, 64, 32)).save(path)
    return path


def strip_ansi(line: str) -> str:
    return ANSI_RE.sub("", line)


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "ascii_art.cli", *args],
        check=False,
        capture_output=True,
        text=True,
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


def test_readme_documents_density_and_quarterblock() -> None:
    text = README.read_text(encoding="utf-8")
    assert "--density" in text
    assert "quarterblock" in text
    assert "2x2" in text
    assert "round(width * density)" in text
