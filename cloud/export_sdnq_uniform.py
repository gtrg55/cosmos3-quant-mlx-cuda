#!/usr/bin/env python3
"""Export simple community SDNQ INT4/INT8 G64 BF16IO checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights-dtype", choices=("int4", "int8"), required=True)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    parser.add_argument("--max-shard-size", default="5GB")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_report(path: Path, report: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.group_size <= 0:
        raise SystemExit("--group-size must be positive for a uniform community export")
    if (args.output / "diffusion_pytorch_model.safetensors.index.json").is_file():
        raise SystemExit(f"Complete-looking output already exists: {args.output}")

    os.environ.setdefault("SDNQ_REGISTER_DIFFUSERS", "1")
    import torch
    from diffusers import Cosmos3OmniTransformer
    from sdnq import SDNQConfig, save_sdnq_model

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS requested but unavailable")
    source_index = args.source / "diffusion_pytorch_model.safetensors.index.json"
    if not source_index.is_file():
        raise FileNotFoundError(source_index)

    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "export-report.json"
    report = {
        "format": "cosmos3-sdnq-uniform-community-v1",
        "status": "loading-and-quantizing",
        "started_at": utc_now(),
        "source": str(args.source),
        "output": str(args.output),
        "weights_dtype": args.weights_dtype,
        "group_size": args.group_size,
        "activation_dtype": "bfloat16",
        "bf16_io": ["proj_in", "proj_out"],
        "use_svd": False,
        "use_hadamard": False,
        "use_dynamic_quantization": False,
        "use_quantized_matmul_by_default": False,
        "quantization_device": args.device,
    }
    write_report(report_path, report)

    config = SDNQConfig(
        weights_dtype=args.weights_dtype,
        quantized_matmul_dtype=None,
        group_size=args.group_size,
        hadamard_group_size=128,
        svd_rank=32,
        svd_steps=8,
        use_svd=False,
        use_hadamard=False,
        quant_conv=False,
        quant_embedding=False,
        use_quantized_matmul=False,
        use_quantized_matmul_conv=False,
        use_dynamic_quantization=False,
        dequantize_fp32=True,
        non_blocking=False,
        add_skip_keys=True,
        use_stochastic_rounding=False,
        modules_to_not_convert=[".proj_in", ".proj_out"],
        quantization_device=torch.device(args.device),
        return_device=torch.device("cpu"),
    )
    model = Cosmos3OmniTransformer.from_pretrained(
        str(args.source),
        quantization_config=config,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
        device_map={"": "cpu"},
    )
    quantization_seconds = time.perf_counter() - started
    named_parameters = list(model.named_parameters())
    report.update(
        status="saving",
        quantization_seconds=quantization_seconds,
        quantized_matrix_count=sum(name.endswith(".scale") for name, _ in named_parameters),
        parameter_bytes=sum(value.numel() * value.element_size() for _, value in named_parameters),
    )
    write_report(report_path, report)

    save_started = time.perf_counter()
    save_sdnq_model(
        model,
        str(args.output),
        max_shard_size=args.max_shard_size,
        sdnq_config=config,
    )
    safetensor_bytes = sum(path.stat().st_size for path in args.output.glob("*.safetensors"))
    report.update(
        status="complete",
        finished_at=utc_now(),
        save_seconds=time.perf_counter() - save_started,
        total_seconds=time.perf_counter() - started,
        safetensor_bytes=safetensor_bytes,
        safetensor_gib=safetensor_bytes / 1024**3,
        sdnq_version=config.sdnq_version,
    )
    write_report(report_path, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
