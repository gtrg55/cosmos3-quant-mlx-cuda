#!/usr/bin/env python3
"""Compare one small mixed-bit Cosmos3 decoder layer in PyTorch and MLX."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3VLTextMoTDecoderLayer


def load_local_model_module():
    path = Path(__file__).with_name("model.py")
    spec = importlib.util.spec_from_file_location("cosmos3_mlx_model", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    if not mx.metal.is_available():
        raise SystemExit("Metal is required")
    mlx_model = load_local_model_module()
    torch.manual_seed(23)
    mx.random.seed(23)
    config = {
        "hidden_size": 128,
        "intermediate_size": 256,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
    }
    reference = Cosmos3VLTextMoTDecoderLayer(
        hidden_size=128,
        head_dim=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
        attention_bias=False,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        qk_norm_for_text=True,
        use_und_k_norm_for_gen=False,
    ).to(dtype=torch.bfloat16, device="cpu")

    allocation: dict[str, int] = {}
    for index, (name, parameter) in enumerate(reference.named_parameters()):
        if parameter.ndim == 2:
            allocation[f"layers.0.{name}"] = 4 if index % 2 == 0 else 6
    candidate = mlx_model.DecoderLayer(
        mlx_model.LayerFactory(allocation, 64), 0, config
    )

    mlx_weights: list[tuple[str, mx.array]] = []
    with torch.no_grad():
        for index, (name, parameter) in enumerate(reference.named_parameters()):
            full_name = f"layers.0.{name}"
            if parameter.ndim == 2:
                values = (mx.random.normal(tuple(parameter.shape)) * 0.02).astype(
                    mx.bfloat16
                )
            else:
                values = (1.0 + mx.random.normal(tuple(parameter.shape)) * 0.02).astype(
                    mx.bfloat16
                )
            if parameter.ndim == 2:
                bits = allocation[full_name]
                packed, scales, biases = mx.quantize(
                    values, group_size=64, bits=bits, mode="affine"
                )
                dequantized = mx.dequantize(
                    packed,
                    scales,
                    biases,
                    group_size=64,
                    bits=bits,
                    mode="affine",
                )
                mx.eval(packed, scales, biases, dequantized)
                load_prefix = name.removesuffix(".weight")
                mlx_weights.extend(
                    [
                        (name, packed),
                        (f"{load_prefix}.scales", scales),
                        (f"{load_prefix}.biases", biases),
                    ]
                )
                parameter.copy_(
                    torch.from_numpy(np.asarray(dequantized.astype(mx.float32))).to(
                        torch.bfloat16
                    )
                )
            else:
                mx.eval(values)
                mlx_weights.append((name, values))
                parameter.copy_(
                    torch.from_numpy(np.asarray(values.astype(mx.float32))).to(
                        torch.bfloat16
                    )
                )
    candidate.load_weights(mlx_weights, strict=True)

    und_np = np.random.default_rng(31).standard_normal((5, 128), dtype=np.float32)
    gen_np = np.random.default_rng(32).standard_normal((7, 128), dtype=np.float32)
    angle_und = np.random.default_rng(33).standard_normal((5, 32), dtype=np.float32)
    angle_gen = np.random.default_rng(34).standard_normal((7, 32), dtype=np.float32)
    torch_und = torch.from_numpy(und_np).to(torch.bfloat16)
    torch_gen = torch.from_numpy(gen_np).to(torch.bfloat16)
    torch_rotary = tuple(
        torch.from_numpy(value).to(torch.bfloat16)
        for value in (
            np.cos(angle_und),
            np.sin(angle_und),
            np.cos(angle_gen),
            np.sin(angle_gen),
        )
    )
    with torch.no_grad():
        torch_outputs = reference(torch_und, torch_gen, torch_rotary)
    mlx_outputs = candidate(
        mx.array(und_np).astype(mx.bfloat16),
        mx.array(gen_np).astype(mx.bfloat16),
        tuple(mx.array(np.asarray(value.float())).astype(mx.bfloat16) for value in torch_rotary),
    )
    mx.eval(mlx_outputs)

    for pathway, torch_output, mlx_output in zip(
        ("understanding", "generation"), torch_outputs, mlx_outputs
    ):
        torch_np = torch_output.float().numpy()
        mlx_np = np.asarray(mlx_output.astype(mx.float32))
        difference = np.abs(torch_np - mlx_np)
        print(
            {
                "pathway": pathway,
                "mae": float(difference.mean()),
                "max_abs_error": float(difference.max()),
            }
        )
        if not np.allclose(torch_np, mlx_np, atol=0.125, rtol=0.03):
            raise SystemExit(f"Layer equivalence failed for {pathway}")


if __name__ == "__main__":
    main()
