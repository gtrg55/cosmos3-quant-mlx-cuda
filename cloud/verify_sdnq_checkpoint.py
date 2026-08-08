#!/usr/bin/env python3
"""Verify saved row-wise SDNQ INT8 tensors against a BF16 source."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open
from sdnq.common import dtype_dict
from sdnq.packed_int import unpack_int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--selection-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def index(path: Path, name: str) -> dict[str, str]:
    return json.loads((path / name).read_text(encoding="utf-8"))["weight_map"]


def load_tensor(root: Path, weight_map: dict[str, str], name: str) -> torch.Tensor:
    with safe_open(root / weight_map[name], framework="pt", device="cpu") as handle:
        return handle.get_tensor(name)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    source_map = index(args.source, "diffusion_pytorch_model.safetensors.index.json")
    checkpoint_map = index(
        args.checkpoint, "diffusion_pytorch_model.safetensors.index.json"
    )
    quantization_config = json.loads(
        (args.checkpoint / "quantization_config.json").read_text(encoding="utf-8")
    )
    weights_dtype = str(quantization_config["weights_dtype"])
    group_size = int(quantization_config["group_size"])
    selection = json.loads(args.selection_report.read_text(encoding="utf-8"))[
        "selected_tensors"
    ]
    total_error = 0.0
    total_energy = 0.0
    core_error = 0.0
    core_energy = 0.0
    packing_exact = True
    tensors = []
    for name in selection:
        source = load_tensor(args.source, source_map, name).float()
        scale_name = f"{name.removesuffix('.weight')}.scale"
        if scale_name not in checkpoint_map:
            restored = load_tensor(args.checkpoint, checkpoint_map, name).float()
            exact = torch.equal(source, restored)
            tensors.append({"name": name, "quantized": False, "exact": exact})
            continue

        quantized = load_tensor(args.checkpoint, checkpoint_map, name)
        scale = load_tensor(args.checkpoint, checkpoint_map, scale_name).float()
        if dtype_dict[weights_dtype]["is_packed"]:
            if group_size <= 0 or source.shape[-1] % group_size:
                raise ValueError(f"Cannot infer packed shape for {name}")
            storage_shape = torch.Size(
                (*source.shape[:-1], source.shape[-1] // group_size, group_size)
            )
            unpacked = unpack_int(
                quantized, weights_dtype, storage_shape, dtype=torch.float32
            )
        else:
            unpacked = quantized.float()
        restored = unpacked.mul(scale)
        if restored.shape == source.shape[::-1]:
            restored = restored.t()
        elif restored.shape != source.shape:
            restored = restored.reshape(source.shape)
        error = float(torch.sum((source - restored) ** 2, dtype=torch.float64))
        energy = float(torch.sum(source**2, dtype=torch.float64))

        if unpacked.shape == source.shape[::-1]:
            source_for_quantization = source.t()
        elif unpacked.shape != source.shape:
            source_for_quantization = source.reshape(unpacked.shape)
        else:
            source_for_quantization = source
        expected = torch.round(source_for_quantization / scale).clamp(
            dtype_dict[weights_dtype]["min"], dtype_dict[weights_dtype]["max"]
        )
        exact = torch.equal(expected, unpacked)
        packing_exact = packing_exact and exact
        tensors.append(
            {
                "name": name,
                "quantized": True,
                "packing_exact": exact,
                "relative_mse": error / energy,
            }
        )
        total_error += error
        total_energy += energy
        if name.startswith("layers."):
            core_error += error
            core_energy += energy

    payload = {
        "format": "cosmos3-sdnq-int8-verification-v1",
        "source": str(args.source),
        "checkpoint": str(args.checkpoint),
        "selection_report": str(args.selection_report),
        "weights_dtype": weights_dtype,
        "group_size": group_size,
        "selected_tensors": selection,
        "packing_exact": packing_exact,
        "global_relative_mse": total_error / total_energy,
        "core_global_relative_mse": core_error / core_energy,
        "elapsed_seconds": time.perf_counter() - started,
        "tensors": tensors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
