#!/usr/bin/env python3
"""Generate Cosmos3 images with an MLX transformer and MPS host pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import torch
from diffusers import (
    AutoencoderKLWan,
    Cosmos3DistilledModularPipeline,
    Cosmos3OmniPipeline,
    UniPCMultistepScheduler,
)
from safetensors.torch import load_file
from transformers import AutoTokenizer

from prompting import structured_prompt
from torch_bridge import MLXCosmos3TransformerBridge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pipeline", choices=("auto", "distilled", "omni"), default="auto")
    parser.add_argument("--shared-components-model", type=Path)
    parser.add_argument("--scheduler-config", type=Path)
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", type=Path)
    prompt_group.add_argument("--prompt-text")
    parser.add_argument("--latents", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1143)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--num-inference-steps", type=int)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument(
        "--mlx-cache-limit-gib",
        type=float,
        help="Optional MLX free-cache limit in GiB; use 0 for the lowest-memory run.",
    )
    return parser.parse_args()


def resolve_pipeline(args: argparse.Namespace) -> str:
    if args.pipeline != "auto":
        return str(args.pipeline)
    return "distilled" if "4Step" in args.checkpoint.as_posix() else "omni"


def load_distilled_pipeline(args: argparse.Namespace, bridge: MLXCosmos3TransformerBridge):
    pipe = Cosmos3DistilledModularPipeline.from_pretrained(str(args.model))
    pipe.load_components(
        names=["text_tokenizer", "vae", "scheduler"],
        dtype=torch.bfloat16,
        pretrained_model_name_or_path=str(args.model),
        local_files_only=True,
        device_map={"vae": "mps"},
    )
    pipe.update_components(transformer=bridge)
    pipe.disable_safety_checker()
    return pipe


def load_omni_pipeline(args: argparse.Namespace, bridge: MLXCosmos3TransformerBridge):
    shared_model = args.shared_components_model or args.model
    text_tokenizer = AutoTokenizer.from_pretrained(
        str(shared_model), subfolder="text_tokenizer", local_files_only=True
    )
    vae = AutoencoderKLWan.from_pretrained(
        str(shared_model),
        subfolder="vae",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to("mps")
    if args.scheduler_config is not None:
        scheduler_config = json.loads(args.scheduler_config.read_text(encoding="utf-8"))
        scheduler = UniPCMultistepScheduler.from_config(scheduler_config)
    else:
        scheduler = UniPCMultistepScheduler.from_pretrained(
            str(args.model), subfolder="scheduler", local_files_only=True
        )
    return Cosmos3OmniPipeline(
        transformer=bridge,
        text_tokenizer=text_tokenizer,
        vae=vae,
        scheduler=scheduler,
        sound_tokenizer=None,
        safety_checker=None,
        enable_safety_checker=False,
    )


def main() -> None:
    args = parse_args()
    if args.mlx_cache_limit_gib is not None:
        if args.mlx_cache_limit_gib < 0:
            raise SystemExit("--mlx-cache-limit-gib must be non-negative")
        mx.set_cache_limit(int(args.mlx_cache_limit_gib * 1024**3))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.prompt_text:
        prompt = structured_prompt(args.prompt_text, height=args.height, width=args.width)
    else:
        prompt_path = args.prompt or args.model / "assets" / "example_caption.json"
        prompt = json.loads(prompt_path.read_text(encoding="utf-8"))
    prompt["resolution"] = {"H": args.height, "W": args.width}
    prompt["aspect_ratio"] = "1,1"

    pipeline_kind = resolve_pipeline(args)
    num_inference_steps = args.num_inference_steps or (4 if pipeline_kind == "distilled" else 35)
    guidance_scale = (
        args.guidance_scale
        if args.guidance_scale is not None
        else (1.0 if pipeline_kind == "distilled" else 6.0)
    )

    load_started = time.perf_counter()
    bridge = MLXCosmos3TransformerBridge(args.checkpoint).to("mps")
    bridge.configure_progress(
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
    )
    pipe = (
        load_distilled_pipeline(args, bridge)
        if pipeline_kind == "distilled"
        else load_omni_pipeline(args, bridge)
    )
    load_seconds = time.perf_counter() - load_started

    if args.latents is not None:
        initial_latents = load_file(args.latents, device="cpu")["latents"]
        latents_sha256 = hashlib.sha256(args.latents.read_bytes()).hexdigest()
    else:
        latent_shape = (
            1,
            int(bridge.config.latent_channel),
            1,
            args.height // pipe.vae_scale_factor_spatial,
            args.width // pipe.vae_scale_factor_spatial,
        )
        initial_latents = torch.randn(
            latent_shape,
            generator=torch.Generator(device="cpu").manual_seed(args.seed),
            dtype=torch.bfloat16,
        )
        latents_sha256 = None

    generation_started = time.perf_counter()
    call_args = {
        "prompt": json.dumps(prompt, ensure_ascii=False),
        "num_frames": 1,
        "height": args.height,
        "width": args.width,
        "add_resolution_template": False,
        "latents": initial_latents,
        "generator": torch.Generator(device="cpu").manual_seed(args.seed),
    }
    if pipeline_kind == "distilled":
        images = pipe(**call_args, output="videos")
        image = images[0]
    else:
        result = pipe(
            **call_args,
            negative_prompt=args.negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            output_type="pil",
            enable_safety_check=False,
        )
        image = result.video[0]
    mx.synchronize()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    generation_seconds = time.perf_counter() - generation_started
    temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")
    image.save(temporary_output, format="PNG")
    temporary_output.replace(args.output)
    output_sha256 = hashlib.sha256(args.output.read_bytes()).hexdigest()

    report = {
        "runtime": "mlx-transformer+mps-vae",
        "pipeline": pipeline_kind,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "transformer_forward_calls": bridge._forward_count,
        "transformer_seconds": bridge._forward_seconds,
        "mean_transformer_forward_seconds": (
            bridge._forward_seconds / bridge._forward_count if bridge._forward_count else None
        ),
        "load_seconds": load_seconds,
        "generation_seconds": generation_seconds,
        "mlx_peak_memory_gib": mx.get_peak_memory() / 1024**3,
        "seed": args.seed,
        "prompt": str(args.prompt) if args.prompt is not None else "generated-or-default",
        "prompt_sha256": (
            hashlib.sha256(args.prompt.read_bytes()).hexdigest()
            if args.prompt is not None
            else None
        ),
        "latents": str(args.latents) if args.latents is not None else "cpu-generator",
        "latents_sha256": latents_sha256,
        "height": args.height,
        "width": args.width,
        "output": str(args.output),
        "output_sha256": output_sha256,
    }
    report_path = args.output.with_suffix(".json")
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(report_path)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
