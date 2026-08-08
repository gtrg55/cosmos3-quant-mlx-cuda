#!/usr/bin/env python3
"""Compare Cosmos3 multimodal rotary embeddings between PyTorch and MLX."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import torch
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3VLTextRotaryEmbedding

from model import Cosmos3Transformer


class RotaryState:
    head_dim = 128
    rope_theta = 5_000_000.0
    rope_axes_dim = (24, 20, 20)
    inv_freq = 1.0 / (
        rope_theta
        ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim)
    )


def main() -> None:
    length = 913
    positions = torch.stack(
        (
            torch.arange(length),
            torch.arange(length) % 61,
            torch.arange(length) % 67,
        )
    )
    reference = Cosmos3VLTextRotaryEmbedding(
        RotaryState.head_dim,
        RotaryState.rope_theta,
        RotaryState.rope_axes_dim,
    )
    torch_cos, torch_sin = reference(
        positions.unsqueeze(1), device=torch.device("cpu"), dtype=torch.bfloat16
    )
    mlx_cos, mlx_sin = Cosmos3Transformer.rotary(
        RotaryState(), mx.array(positions.numpy()), mx.bfloat16
    )
    mx.eval(mlx_cos, mlx_sin)

    max_errors = []
    for expected, actual in ((torch_cos[0], mlx_cos), (torch_sin[0], mlx_sin)):
        difference = np.abs(
            expected.float().numpy() - np.asarray(actual.astype(mx.float32))
        )
        max_errors.append(float(difference.max()))
    print({"length": length, "max_abs_errors": max_errors})
    if any(not math.isclose(error, 0.0, abs_tol=1 / 128) for error in max_errors):
        raise SystemExit("Rotary embedding equivalence failed")


if __name__ == "__main__":
    main()
