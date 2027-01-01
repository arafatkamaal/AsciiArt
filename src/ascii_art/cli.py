from __future__ import annotations

import argparse
from pathlib import Path

from .renderer import RenderOptions, _validate_density, render_image


def _density_type(value: str) -> float:
    try:
        return _validate_density(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="asciiart",
        description="Convert a photograph into high-precision terminal ASCII/Unicode art.",
    )
    parser.add_argument("image", type=Path, help="Path to input photograph (PNG, JPEG, WebP, etc.)")
    parser.add_argument(
        "-m",
        "--mode",
        choices=["halfblock", "quarterblock", "quarter-block", "quarter_block", "braille", "ascii", "dense"],
        default="halfblock",
        help="Rendering mode (default: halfblock). quarterblock: 2x2 subpixel Unicode quadrants",
    )
    parser.add_argument("-w", "--width", type=int, default=None, help="Output width in terminal columns")
    parser.add_argument(
        "--density",
        type=_density_type,
        default=1.0,
        metavar="MULTIPLIER",
        help="Character resolution multiplier applied to both axes, e.g. 1.5 or 2.0 (default: 1.0)",
    )
    parser.add_argument("--no-color", action="store_true", help="Disable 24-bit ANSI truecolor output")
    parser.add_argument("--dither", action="store_true", help="Apply Floyd-Steinberg dithering")
    parser.add_argument("--no-edges", action="store_true", help="Disable Sobel edge-aware characters in ascii mode")
    parser.add_argument("--contrast", type=float, default=1.15, help="Contrast multiplier (default: 1.15)")
    parser.add_argument("--gamma", type=float, default=1.0, help="Gamma correction (default: 1.0)")
    parser.add_argument("--invert", action="store_true", help="Invert brightness")
    parser.add_argument("-o", "--out", type=Path, default=None, help="Write output to a text file instead of stdout")

    args = parser.parse_args()
    opts = RenderOptions(
        mode=args.mode,
        width=args.width,
        density=args.density,
        color=not args.no_color,
        dither=args.dither,
        contrast=args.contrast,
        gamma=args.gamma,
        invert=args.invert,
        edges=not args.no_edges,
    )

    art = render_image(args.image, opts)
    if args.out is not None:
        args.out.write_text(art + "\n", encoding="utf-8")
    else:
        print(art)


if __name__ == "__main__":
    main()
