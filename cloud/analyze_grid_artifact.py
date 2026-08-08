#!/usr/bin/env python3
"""Measure the repeated output-patch grid in generated PNG files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Repeat for every image in the comparison matrix.",
    )
    parser.add_argument("--reference-label")
    parser.add_argument("--period", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gaussian_blur(array: np.ndarray, sigma: float) -> np.ndarray:
    fy = np.fft.fftfreq(array.shape[0])[:, None]
    fx = np.fft.fftfreq(array.shape[1])[None, :]
    transfer = np.exp(-2 * np.pi**2 * sigma**2 * (fx * fx + fy * fy))
    return np.fft.ifft2(np.fft.fft2(array) * transfer).real.astype(np.float32)


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def analyze_image(path: Path, *, period: int) -> dict[str, object]:
    rgb = load_rgb(path)
    height, width = rgb.shape[:2]
    luminance = rgb @ LUMA
    highpass = luminance - gaussian_blur(luminance, 4.0)
    local_energy = gaussian_blur(highpass * highpass, 12.0)
    normalized = highpass / np.sqrt(local_energy + 1e-5)

    crop_height = height // period * period
    crop_width = width // period * period
    if not crop_height or not crop_width:
        raise ValueError(f"Image {path} is smaller than period {period}")
    cropped = normalized[:crop_height, :crop_width]
    phase_means = cropped.reshape(
        crop_height // period,
        period,
        crop_width // period,
        period,
    ).mean(axis=(0, 2))

    window = np.outer(np.hanning(height), np.hanning(width))
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(normalized * window))) ** 2)
    center_y, center_x = height // 2, width // 2
    step_y, step_x = round(height / period), round(width / period)
    mask = np.ones(spectrum.shape, dtype=bool)
    radius = min(12, center_y, center_x)
    mask[
        center_y - radius : center_y + radius + 1,
        center_x - radius : center_x + radius + 1,
    ] = False
    mean = float(spectrum[mask].mean())
    std = float(spectrum[mask].std())

    def zscore(y: int, x: int) -> float:
        return (float(spectrum[y, x]) - mean) / std

    zscores = {
        "horizontal": zscore(center_y, center_x + step_x),
        "vertical": zscore(center_y + step_y, center_x),
        "diagonal_down": zscore(center_y + step_y, center_x + step_x),
        "diagonal_up": zscore(center_y + step_y, center_x - step_x),
    }
    return {
        "path": str(path),
        "sha256": sha256(path),
        "width": width,
        "height": height,
        "period": period,
        "phase_std": float(phase_means.std()),
        "phase_range": float(np.ptp(phase_means)),
        "phase_min": float(phase_means.min()),
        "phase_max": float(phase_means.max()),
        "fft_zscores": zscores,
        "fft_axis_mean_z": float((zscores["horizontal"] + zscores["vertical"]) / 2),
        "fft_all_mean_z": float(sum(zscores.values()) / len(zscores)),
    }


def reference_metrics(image: Path, reference: Path) -> dict[str, float | None]:
    rgb = load_rgb(image)
    target = load_rgb(reference)
    if rgb.shape != target.shape:
        raise ValueError(f"Reference shape mismatch: {rgb.shape} != {target.shape}")
    delta = rgb.astype(np.float64) - target.astype(np.float64)
    mse = float(np.mean(delta * delta))
    return {
        "rgb_mse": mse,
        "rgb_rmse": math.sqrt(mse),
        "rgb_psnr_db": None if mse == 0 else -10.0 * math.log10(mse),
        "rgb_mean_absolute_error": float(np.mean(np.abs(delta))),
    }


def parse_images(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        label, separator, raw_path = value.partition("=")
        if not separator or not label or not raw_path:
            raise SystemExit(f"Invalid --image value: {value!r}; expected LABEL=PATH")
        if label in parsed:
            raise SystemExit(f"Duplicate image label: {label}")
        path = Path(raw_path)
        if not path.is_file():
            raise SystemExit(f"Image does not exist: {path}")
        parsed[label] = path
    return parsed


def main() -> None:
    args = parse_args()
    images = parse_images(args.image)
    if args.reference_label and args.reference_label not in images:
        raise SystemExit(f"Unknown --reference-label: {args.reference_label}")

    results = {
        label: analyze_image(path, period=args.period) for label, path in images.items()
    }
    if args.reference_label:
        reference = images[args.reference_label]
        for label, path in images.items():
            results[label]["reference_metrics"] = reference_metrics(path, reference)

    payload = {
        "format": "cosmos3-grid-artifact-analysis-v1",
        "reference_label": args.reference_label,
        "period": args.period,
        "images": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
