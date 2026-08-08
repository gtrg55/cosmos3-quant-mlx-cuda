#!/usr/bin/env python3
"""Build Reddit-ready INT4 / INT8 / BF16 comparison boards."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


LABEL_HEIGHT = 76
PANEL_SIZE = 640
BACKGROUND = (18, 20, 24)
TEXT = (245, 247, 250)
MUTED = (164, 174, 190)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--int4", type=Path, default=Path("assets/INT4.png"))
    parser.add_argument("--int8", type=Path, default=Path("assets/INT8.png"))
    parser.add_argument("--bf16", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("assets/rendered"))
    parser.add_argument(
        "--crop",
        default="256,576,512,384",
        help="x,y,width,height crop used for the zoom board",
    )
    return parser.parse_args()


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def open_panel(path: Path | None, label: str) -> Image.Image:
    if path is not None and path.is_file():
        return Image.open(path).convert("RGB")
    panel = Image.new("RGB", (1024, 1024), (38, 43, 52))
    draw = ImageDraw.Draw(panel)
    title_font = font(54, bold=True)
    body_font = font(30)
    title = f"DROP {label} HERE"
    body = "Generate with the included prompt, latent, seed 1143 and 4-step schedule"
    title_box = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((1024 - (title_box[2] - title_box[0])) / 2, 430), title, fill=TEXT, font=title_font)
    body_box = draw.multiline_textbbox((0, 0), body, font=body_font, spacing=12, align="center")
    draw.multiline_text(
        ((1024 - (body_box[2] - body_box[0])) / 2, 520),
        body,
        fill=MUTED,
        font=body_font,
        spacing=12,
        align="center",
    )
    return panel


def fit_square(image: Image.Image, size: int) -> Image.Image:
    side = min(image.size)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)


def board(images: list[Image.Image], labels: list[str], subtitles: list[str]) -> Image.Image:
    canvas = Image.new("RGB", (PANEL_SIZE * len(images), PANEL_SIZE + LABEL_HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    label_font = font(27, bold=True)
    subtitle_font = font(17)
    for index, (image, label, subtitle) in enumerate(zip(images, labels, subtitles, strict=True)):
        x = index * PANEL_SIZE
        canvas.paste(fit_square(image, PANEL_SIZE), (x, LABEL_HEIGHT))
        draw.text((x + 20, 12), label, fill=TEXT, font=label_font)
        draw.text((x + 20, 45), subtitle, fill=MUTED, font=subtitle_font)
    return canvas


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    int4 = open_panel(args.int4, "INT4")
    int8 = open_panel(args.int8, "INT8")
    bf16_present = args.bf16 is not None and args.bf16.is_file()
    bf16 = open_panel(args.bf16, "BF16")
    labels = ["INT4 G64", "INT8 G64", "BF16 BASELINE"]
    subtitles = [
        "35.70 GiB · 75.4 s · 39.0 GiB peak",
        "64.77 GiB · 70.5 s · 67.6 GiB peak",
        "119.21 GiB · 731.0 s · 118.6 GiB peak",
    ]

    overview = board([int4, int8, bf16], labels, subtitles)
    overview.save(args.output_dir / "comparison-overview.png", optimize=True)

    x, y, width, height = (int(value) for value in args.crop.split(","))
    crop_box = (x, y, x + width, y + height)
    zooms = [int4.crop(crop_box), int8.crop(crop_box), bf16.crop(crop_box) if bf16_present else bf16]
    zoom = board(zooms, labels, [f"same crop: {args.crop}"] * 3)
    zoom.save(args.output_dir / "comparison-zoom.png", optimize=True)

    print(args.output_dir / "comparison-overview.png")
    print(args.output_dir / "comparison-zoom.png")


if __name__ == "__main__":
    main()
