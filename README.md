# AsciiArt

High-precision photograph-to-terminal art CLI in Python (`uv`), bootstrapped with [FactoryFactory](https://github.com/arafatkamaal/FactoryFactory).

## Rendering Pipeline

```mermaid
flowchart LR
    IMG["Photograph (PNG/JPEG/WebP)"] --> PRE["Resize + Aspect Correction + Contrast/Gamma"]
    PRE --> HB["halfblock (2x Vertical Truecolor ▀)"]
    PRE --> QB["quarterblock (2x2 Sub-Pixel Quadrants ▚)"]
    PRE --> BR["braille (2x4 Sub-Pixel + Dithering)"]
    PRE --> ASC["ascii / dense (Luminance + Sobel Edges)"]
    HB --> TERM["24-bit ANSI Terminal Output"]
    QB --> TERM
    BR --> TERM
    ASC --> TERM
```

## Modes

- **`halfblock`** *(default)*: Uses Unicode upper half-block (`▀`) with 24-bit foreground + background RGB codes for **2x vertical resolution**.
- **`quarterblock`** (aliases `quarter-block`, `quarter_block`): Uses Unicode quadrant blocks (`▖▗▘▚▟█` …) for **2x2 subpixel resolution** in both axes. Monochrome thresholds (optionally dithers) each subpixel — dithering does not alter colour mode; colour mode picks the least-squares-optimal foreground/background pair per cell, so solid and two-colour cells reproduce exactly.
- **`braille`**: Uses 2x4 Unicode Braille matrices (`⠀`–`⣿`) with Floyd-Steinberg dithering for ultra-sharp line detail.
- **`ascii` / `dense`**: Classic ASCII density ramps with perceptual luminance (`0.2126R + 0.7152G + 0.0722B`), optional Floyd-Steinberg dithering, Sobel edge-aware highlights, and 24-bit ANSI color.

## Resolution: `--width` and `--density`

`--width` sets the base output width in terminal columns. `--density MULTIPLIER` (default `1.0`) scales that resolution on **both axes** for every mode: the effective width is `round(width * density)` columns (at least 1), and the height follows from the image aspect ratio, so `--density 2.0` doubles the character count in each dimension and `--density 0.5` halves it. It composes with all modes, including `quarterblock`:

```bash
uv run asciiart path/to/photo.jpg --mode quarterblock --width 100 --density 1.5
uv run asciiart path/to/photo.jpg --mode halfblock --width 80 --density 2.0
```

When `--width` is omitted, the base width is first resolved from the terminal size and then scaled by `--density` the same way. Effective widths are rounded to the nearest column (at least 1); for `quarterblock`, the resulting subpixel rows are padded up to a whole number of 2x2 cells when the count is odd.

The density must be a positive finite number; `0`, negative values, `inf`, and `nan` are rejected.

## Quickstart

```bash
uv sync
uv run asciiart path/to/photo.jpg
uv run asciiart path/to/photo.jpg --mode braille --dither --width 100
uv run asciiart path/to/photo.jpg --mode quarterblock --width 100
uv run asciiart path/to/photo.jpg --mode quarterblock --width 100 --density 1.5
uv run asciiart path/to/photo.jpg --mode quarterblock --width 100 --density 2.0 --dither --no-color
uv run asciiart path/to/photo.jpg --mode ascii --no-color --contrast 1.3
```
