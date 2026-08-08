#!/usr/bin/env python3
"""Run the official Cosmos3 Super Text-to-Image 4-Step BF16 baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from diffusers import Cosmos3DistilledModularPipeline
from safetensors.torch import load_file


DEFAULT_MODEL = Path("models/Cosmos3-Super-Text2Image-4Step")
DEFAULT_PROMPT = Path("prompts/winter-spruce-tall-1024.json")
DEFAULT_OUTPUT = Path("outputs/bf16-seed1143.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=1143)
    parser.add_argument("--latents", type=Path)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=768)
    return parser.parse_args()


def gib(value: int) -> float:
    return value / 1024**3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    json_prompt = json.loads(args.prompt.read_text(encoding="utf-8"))
    json_prompt["resolution"] = {"H": args.height, "W": args.width}
    json_prompt["aspect_ratio"] = "1,1"

    print(f"Model: {args.model}", flush=True)
    print(f"Output: {args.output}", flush=True)
    print(f"Resolution: {args.width}x{args.height}; seed={args.seed}", flush=True)
    print("Safety checker: disabled for this technical baseline", flush=True)

    load_started = time.perf_counter()
    pipe = Cosmos3DistilledModularPipeline.from_pretrained(str(args.model))
    # The published modular index references the Hub model ID per component.
    # Override it so a local snapshot is not downloaded into HF_HOME a second time.
    pipe.load_components(
        torch_dtype=torch.bfloat16,
        pretrained_model_name_or_path=str(args.model),
        local_files_only=True,
        device_map={
            "transformer": "cuda",
            "vae": "cuda",
            "sound_tokenizer": "cuda",
        },
    )
    pipe.disable_safety_checker()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started

    allocated_after_load = torch.cuda.memory_allocated()
    reserved_after_load = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()

    generation_started = time.perf_counter()
    initial_latents = (
        load_file(args.latents, device="cpu")["latents"].to("cuda")
        if args.latents is not None
        else None
    )
    images = pipe(
        prompt=json.dumps(json_prompt, ensure_ascii=False),
        num_frames=1,
        height=args.height,
        width=args.width,
        add_resolution_template=False,
        generator=torch.Generator(device="cuda").manual_seed(args.seed),
        latents=initial_latents,
        output="videos",
    )
    torch.cuda.synchronize()
    generation_seconds = time.perf_counter() - generation_started

    images[0].save(args.output)

    report = {
        "profile": "bf16",
        "gpu": torch.cuda.get_device_name(),
        "gpu_total_gib": gib(torch.cuda.get_device_properties(0).total_memory),
        "load_seconds": load_seconds,
        "generation_seconds": generation_seconds,
        "allocated_after_load_gib": gib(allocated_after_load),
        "reserved_after_load_gib": gib(reserved_after_load),
        "peak_generation_gib": gib(torch.cuda.max_memory_allocated()),
        "height": args.height,
        "width": args.width,
        "seed": args.seed,
        "prompt": str(args.prompt),
        "prompt_sha256": sha256(args.prompt),
        "latents": str(args.latents) if args.latents is not None else "cuda-generator",
        "latents_sha256": sha256(args.latents) if args.latents is not None else None,
        "output": str(args.output),
        "output_sha256": sha256(args.output),
    }
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.output.with_suffix(".json"))

    print(f"Load seconds: {load_seconds:.3f}", flush=True)
    print(f"Generation seconds: {generation_seconds:.3f}", flush=True)
    print(f"Allocated after load: {gib(allocated_after_load):.3f} GiB", flush=True)
    print(f"Reserved after load: {gib(reserved_after_load):.3f} GiB", flush=True)
    print(f"Peak generation allocated: {gib(torch.cuda.max_memory_allocated()):.3f} GiB", flush=True)
    print(f"Saved: {args.output}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
