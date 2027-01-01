from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from ascii_art.renderer import RenderOptions, render_image

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def make_square_image(path: Path, size: int = 40) -> Path:
    # A square source keeps expected line/column counts exact for every mode:
    # at width W and density D the output is round(W * D) characters wide and
    # half that many lines tall (every mode packs two pixel rows per line
    # vertically in effect, via half-blocks, 2x4 braille, or tall-char
    # aspect correction).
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


def test_density_defaults_to_one() -> None:
    assert RenderOptions().density == 1.0


def test_density_coerces_int_to_float() -> None:
    opts = RenderOptions(density=2)
    assert opts.density == 2.0
    assert isinstance(opts.density, float)


@pytest.mark.parametrize("density", [0, 0.0, -1, -0.5, math.inf, -math.inf, math.nan])
def test_invalid_density_rejected_by_options(density: float) -> None:
    with pytest.raises(ValueError, match="density must be a positive finite number"):
        RenderOptions(density=density)


@pytest.mark.parametrize(
    ("mode", "density", "expected_cols", "expected_lines"),
    [
        ("halfblock", 1.5, 30, 15),
        ("halfblock", 2.0, 40, 20),
        ("braille", 1.5, 30, 15),
        ("braille", 2.0, 40, 20),
        ("ascii", 1.5, 30, 15),
        ("ascii", 2.0, 40, 20),
        ("dense", 2.0, 40, 20),
    ],
)
def test_density_scales_horizontal_and_vertical_resolution(
    tmp_path: Path, mode: str, density: float, expected_cols: int, expected_lines: int
) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    art = render_image(
        img_path,
        RenderOptions(mode=mode, width=20, density=density, color=False),  # type: ignore[arg-type]
    )
    lines = art.splitlines()
    assert len(lines) == expected_lines
    assert all(len(line) == expected_cols for line in lines)


@pytest.mark.parametrize("mode", ["halfblock", "braille", "ascii", "dense"])
def test_density_one_matches_default_output(tmp_path: Path, mode: str) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    kwargs = {"mode": mode, "width": 20, "color": False}
    default = render_image(img_path, RenderOptions(**kwargs))  # type: ignore[arg-type]
    explicit = render_image(img_path, RenderOptions(density=1.0, **kwargs))  # type: ignore[arg-type]
    assert explicit == default


def test_density_below_one_reduces_resolution(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    art = render_image(img_path, RenderOptions(mode="ascii", width=20, density=0.5, color=False))
    lines = art.splitlines()
    assert len(lines) == 5
    assert all(len(line) == 10 for line in lines)


def test_density_fractional_rounding_to_nearest_column(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    # 30 columns * 1.5 = 45 columns exactly.
    art = render_image(img_path, RenderOptions(mode="ascii", width=30, density=1.5, color=False))
    lines = art.splitlines()
    assert all(len(line) == 45 for line in lines)


def test_tiny_density_still_produces_one_column(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    art = render_image(img_path, RenderOptions(mode="ascii", width=20, density=0.01, color=False))
    lines = art.splitlines()
    assert lines
    assert all(len(line) == 1 for line in lines)


def test_density_preserves_truecolor_output(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    art = render_image(img_path, RenderOptions(mode="halfblock", width=20, density=2.0, color=True))
    lines = art.splitlines()
    assert len(lines) == 20
    assert all(len(strip_ansi(line)) == 40 for line in lines)
    assert "\x1b[38;2;" in art


def test_cli_density_scales_output(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    res = run_cli(str(img_path), "--mode", "ascii", "--width", "20", "--no-color", "--density", "2.0")
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert len(lines) == 20
    assert all(len(line) == 40 for line in lines)


def test_cli_density_accepts_equals_form_and_fraction(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    res = run_cli(str(img_path), "--mode", "ascii", "--width", "20", "--no-color", "--density=1.5")
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert len(lines) == 15
    assert all(len(line) == 30 for line in lines)


def test_cli_without_density_keeps_default_resolution(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    res = run_cli(str(img_path), "--mode", "ascii", "--width", "20", "--no-color")
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert len(lines) == 10
    assert all(len(line) == 20 for line in lines)


def test_cli_help_shows_density() -> None:
    res = run_cli("--help")
    assert res.returncode == 0
    assert "--density" in res.stdout
    assert "1.5 or 2.0" in res.stdout


@pytest.mark.parametrize("value", ["0", "-1", "-0.5", "inf", "nan", "abc"])
def test_cli_invalid_density_is_rejected(tmp_path: Path, value: str) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    res = run_cli(str(img_path), "--density", value)
    assert res.returncode == 2
    assert "density" in res.stderr


def test_cli_density_with_output_file(tmp_path: Path) -> None:
    img_path = make_square_image(tmp_path / "square.png")
    out_path = tmp_path / "out.txt"
    res = run_cli(
        str(img_path),
        "--mode",
        "braille",
        "--width",
        "10",
        "--no-color",
        "--density",
        "2.0",
        "-o",
        str(out_path),
    )
    assert res.returncode == 0, res.stderr
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    assert all(len(line) == 20 for line in lines)
