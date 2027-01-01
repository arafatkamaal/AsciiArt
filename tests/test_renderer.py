from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image

from ascii_art.renderer import RenderOptions, render_image


def make_gradient_image(path: Path, width: int = 80, height: int = 60) -> Path:
    img = Image.new("RGB", (width, height))
    pixels = img.load()
    assert pixels is not None
    for y in range(height):
        for x in range(width):
            r = int((x / max(width - 1, 1)) * 255)
            g = int((y / max(height - 1, 1)) * 255)
            b = 128
            pixels[x, y] = (r, g, b)
    img.save(path)
    return path


def test_halfblock_truecolor_output(tmp_path: Path) -> None:
    img_path = make_gradient_image(tmp_path / "grad.png")
    art = render_image(img_path, RenderOptions(mode="halfblock", width=20, color=True))
    lines = art.splitlines()
    assert len(lines) > 5
    assert "\u2580" in art
    assert "\x1b[38;2;" in art
    assert "\x1b[0m" in art


def test_braille_mode_uses_unicode_braille(tmp_path: Path) -> None:
    img_path = make_gradient_image(tmp_path / "grad.png")
    art = render_image(img_path, RenderOptions(mode="braille", width=16, color=False, dither=True))
    lines = art.splitlines()
    assert len(lines) > 2
    assert len(lines[0]) == 16
    assert any(0x2800 <= ord(ch) <= 0x28FF for ch in art if ch != "\n")


def test_ascii_mode_monochrome_and_edges(tmp_path: Path) -> None:
    img_path = tmp_path / "box.png"
    img = Image.new("RGB", (60, 40), (0, 0, 0))
    for y in range(10, 30):
        for x in range(15, 45):
            img.putpixel((x, y), (255, 255, 255))
    img.save(img_path)

    art = render_image(img_path, RenderOptions(mode="ascii", width=30, color=False, dither=True))
    lines = art.splitlines()
    assert len(lines) == 10
    assert all(len(line) == 30 for line in lines)
    assert "\x1b[" not in art


def test_cli_writes_output_file(tmp_path: Path) -> None:
    img_path = make_gradient_image(tmp_path / "grad.png")
    out_path = tmp_path / "out.txt"
    res = subprocess.run(
        [sys.executable, "-m", "ascii_art.cli", str(img_path), "--mode", "dense", "--width", "20", "--no-color", "-o", str(out_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert out_path.exists()
    assert len(out_path.read_text(encoding="utf-8").splitlines()) > 0
