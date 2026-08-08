#!/usr/bin/env python3
"""Run a saved SDNQ Cosmos3 4-Step transformer on one CUDA GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--transformer", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--latents", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1143)
    parser.add_argument(
        "--use-quantized-matmul",
        action="store_true",
        help="Enable SDNQ's optimized quantized matmul instead of the reference path.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gib(value: int) -> float:
    return value / 1024**3


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def install_safetensors_compatibility_patch() -> None:
    """Keep SDNQ 0.2.4 compatible with recent safetensors releases."""
    import torch
    from safetensors.torch import safe_open
    import sdnq.file_loader as sdnq_file_loader

    def load_safetensors_compat(
        files: list[str],
        state_dict: dict | None = None,
        key_mapping: dict | None = None,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        if state_dict is None:
            state_dict = {}
        for filename in files:
            with safe_open(filename, framework="pt", device=str(device)) as handle:
                for key in handle.keys():
                    mapped_key = sdnq_file_loader.map_keys(key, key_mapping)
                    state_dict[mapped_key] = handle.get_tensor(key)

    sdnq_file_loader.load_safetensors = load_safetensors_compat


def main() -> None:
    args = parse_args()
    os.environ.setdefault("SDNQ_REGISTER_DIFFUSERS", "1")

    import torch
    from diffusers import Cosmos3DistilledModularPipeline, Cosmos3OmniTransformer
    from safetensors.torch import load_file
    from sdnq import load_sdnq_model

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    install_safetensors_compatibility_patch()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.output.with_suffix(".json")
    report = {
        "runtime": "sdnq-pytorch-cuda",
        "status": "loading-transformer",
        "gpu": torch.cuda.get_device_name(0),
        "model": str(args.model),
        "transformer": str(args.transformer),
        "prompt": str(args.prompt),
        "prompt_sha256": sha256(args.prompt),
        "latents": str(args.latents),
        "latents_sha256": sha256(args.latents),
        "height": args.height,
        "width": args.width,
        "seed": args.seed,
        "use_quantized_matmul": args.use_quantized_matmul,
    }
    write_report(report_path, report)

    load_started = time.perf_counter()
    transformer = load_sdnq_model(
        str(args.transformer),
        model_cls=Cosmos3OmniTransformer,
        dtype=torch.bfloat16,
        device=torch.device("cuda"),
        dequantize_fp32=True,
        use_quantized_matmul=args.use_quantized_matmul,
        load_method="safetensors",
    )
    torch.cuda.synchronize()
    report.update(
        status="transformer-loaded",
        transformer_load_seconds=time.perf_counter() - load_started,
        allocated_after_transformer_load_gib=gib(torch.cuda.memory_allocated()),
        reserved_after_transformer_load_gib=gib(torch.cuda.memory_reserved()),
    )
    write_report(report_path, report)

    pipeline_started = time.perf_counter()
    pipe = Cosmos3DistilledModularPipeline.from_pretrained(str(args.model))
    pipe.load_components(
        names=["text_tokenizer", "vae", "scheduler"],
        dtype=torch.bfloat16,
        pretrained_model_name_or_path=str(args.model),
        local_files_only=True,
        device_map={"vae": "cuda"},
    )
    pipe.update_components(transformer=transformer)
    pipe.disable_safety_checker()
    torch.cuda.synchronize()
    report.update(
        status="pipeline-loaded",
        pipeline_load_seconds=time.perf_counter() - pipeline_started,
        allocated_after_pipeline_load_gib=gib(torch.cuda.memory_allocated()),
        reserved_after_pipeline_load_gib=gib(torch.cuda.memory_reserved()),
    )
    write_report(report_path, report)

    prompt = json.loads(args.prompt.read_text(encoding="utf-8"))
    prompt["resolution"] = {"H": args.height, "W": args.width}
    prompt["aspect_ratio"] = "1,1"
    initial_latents = load_file(args.latents, device="cpu")["latents"]

    torch.cuda.reset_peak_memory_stats()
    generation_started = time.perf_counter()
    report["status"] = "generating"
    write_report(report_path, report)
    images = pipe(
        prompt=json.dumps(prompt, ensure_ascii=False),
        num_frames=1,
        height=args.height,
        width=args.width,
        add_resolution_template=False,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
        latents=initial_latents,
        output="videos",
    )
    torch.cuda.synchronize()

    temporary_image = args.output.with_suffix(args.output.suffix + ".tmp")
    images[0].save(temporary_image, format="PNG")
    temporary_image.replace(args.output)
    report.update(
        status="complete",
        generation_seconds=time.perf_counter() - generation_started,
        peak_generation_gib=gib(torch.cuda.max_memory_allocated()),
        output=str(args.output),
        output_sha256=sha256(args.output),
    )
    write_report(report_path, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
