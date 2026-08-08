#!/usr/bin/env python3
"""Verify Cosmos3 vision patch layout and reconstruction in MLX."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import torch

from model import Cosmos3Transformer


class LayoutState:
    config = {"latent_patch_size": 2, "latent_channel": 48}


def main() -> None:
    rng = np.random.default_rng(41)
    latent_np = rng.standard_normal((1, 48, 1, 48, 48), dtype=np.float32)
    latent_torch = torch.from_numpy(latent_np).to(torch.bfloat16)
    latent_mlx = mx.array(latent_np).astype(mx.bfloat16)

    packed_mlx, original = Cosmos3Transformer._patchify(LayoutState(), latent_mlx)
    packed_torch = torch.einsum(
        "cthpwq->thwpqc",
        latent_torch.squeeze(0).reshape(48, 1, 24, 2, 24, 2),
    ).reshape(-1, 192)
    mx.eval(packed_mlx)
    packed_error = float(
        np.abs(packed_torch.float().numpy() - np.asarray(packed_mlx.astype(mx.float32))).max()
    )

    unpacked_mlx = Cosmos3Transformer._unpatchify(
        LayoutState(),
        packed_mlx,
        [(1, 24, 24)],
        [mx.array([0])],
        [original],
    )[0]
    mx.eval(unpacked_mlx)
    round_trip_error = float(
        np.abs(latent_torch.float().numpy() - np.asarray(unpacked_mlx.astype(mx.float32))).max()
    )
    time_embeddings = mx.arange(2 * 24 * 24 * 4, dtype=mx.float32).reshape(-1, 4)
    conditioned = Cosmos3Transformer._time_condition(
        LayoutState(),
        mx.zeros((3 * 24 * 24, 4), dtype=mx.float32),
        time_embeddings,
        mx.array([0, 2]),
        (3, 24, 24),
    )
    mx.eval(conditioned)
    conditioned_np = np.asarray(conditioned)
    time_condition_exact = bool(
        np.array_equal(conditioned_np[: 24 * 24], np.asarray(time_embeddings[: 24 * 24]))
        and np.count_nonzero(conditioned_np[24 * 24 : 2 * 24 * 24]) == 0
        and np.array_equal(conditioned_np[2 * 24 * 24 :], np.asarray(time_embeddings[24 * 24 :]))
    )
    print(
        {
            "packed_max_abs_error": packed_error,
            "round_trip_max_abs_error": round_trip_error,
            "time_condition_exact": time_condition_exact,
        }
    )
    if packed_error != 0.0 or round_trip_error != 0.0 or not time_condition_exact:
        raise SystemExit("Vision tensor layout equivalence failed")


if __name__ == "__main__":
    main()
