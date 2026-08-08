#!/usr/bin/env python3
"""PyTorch-facing bridge for the MLX Cosmos3 transformer.

Diffusers keeps prompt preparation, the distilled scheduler, and VAE decoding
on PyTorch/MPS. Only the 64-layer denoiser crosses this bridge and executes via
MLX mixed W4/W6 kernels.
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import torch
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3OmniTransformerOutput


def _load_mlx_module():
    path = Path(__file__).with_name("model.py")
    spec = importlib.util.spec_from_file_location("cosmos3_mlx_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load MLX model implementation from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _to_mlx(tensor: torch.Tensor, *, dtype: mx.Dtype | None = None) -> mx.array:
    value = tensor.detach().to("cpu")
    if value.dtype == torch.bfloat16:
        value = value.to(torch.float32)
        result = mx.array(value.numpy()).astype(mx.bfloat16)
    else:
        result = mx.array(value.numpy())
    return result.astype(dtype) if dtype is not None else result


def _to_torch(value: mx.array, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # NumPy has no portable bfloat16 dtype, so cross the host boundary as FP32.
    host = np.asarray(value.astype(mx.float32))
    return torch.from_numpy(host).to(device=device, dtype=dtype)


class MLXCosmos3TransformerBridge(torch.nn.Module):
    """Expose the MLX T2I transformer through the Diffusers forward contract."""

    def __init__(self, checkpoint: str | Path) -> None:
        super().__init__()
        checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        config = json.loads((checkpoint / "config.json").read_text())
        self.config = SimpleNamespace(**config)
        self._mlx_module = _load_mlx_module()
        self._mlx_model = self._mlx_module.load_model(checkpoint)
        self._forward_count = 0
        self._forward_seconds = 0.0
        self._expected_forward_calls = 4
        self._calls_per_step = 1
        # Lets ModularPipeline infer an MPS execution device while the actual
        # transformer parameters remain owned by MLX/Metal.
        self.register_buffer("_execution_anchor", torch.empty(0), persistent=False)

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def device(self) -> torch.device:
        return self._execution_anchor.device

    def configure_progress(
        self,
        *,
        num_inference_steps: int,
        guidance_scale: float,
        reset_counters: bool = False,
    ) -> None:
        """Describe the host scheduler so bridge progress reflects actual work."""
        if reset_counters:
            self._forward_count = 0
            self._forward_seconds = 0.0
        self._calls_per_step = 2 if guidance_scale != 1.0 else 1
        self._expected_forward_calls = num_inference_steps * self._calls_per_step

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        text_indexes: torch.Tensor,
        position_ids: torch.Tensor,
        und_len: int,
        sequence_length: int,
        vision_tokens: list[torch.Tensor],
        vision_token_shapes: list[tuple[int, int, int]],
        vision_sequence_indexes: torch.Tensor,
        vision_mse_loss_indexes: torch.Tensor,
        vision_timesteps: torch.Tensor,
        vision_noisy_frame_indexes: list[torch.Tensor],
        sound_tokens: list[torch.Tensor] | None = None,
        sound_token_shapes: list[tuple[int, int, int]] | None = None,
        sound_sequence_indexes: torch.Tensor | None = None,
        sound_mse_loss_indexes: torch.Tensor | None = None,
        sound_timesteps: torch.Tensor | None = None,
        sound_noisy_frame_indexes: list[torch.Tensor] | None = None,
        action_tokens: list[torch.Tensor] | None = None,
        action_token_shapes: list[tuple[int, int, int]] | None = None,
        action_sequence_indexes: torch.Tensor | None = None,
        action_mse_loss_indexes: torch.Tensor | None = None,
        action_timesteps: torch.Tensor | None = None,
        action_noisy_frame_indexes: list[torch.Tensor] | None = None,
        action_domain_ids: list[torch.Tensor] | None = None,
        return_dict: bool = True,
        **_: Any,
    ) -> Cosmos3OmniTransformerOutput | tuple[list[torch.Tensor], None, None]:
        if sound_tokens is not None or action_tokens is not None:
            raise NotImplementedError("The initial MLX bridge supports vision-only Cosmos3 generation")
        if not vision_tokens:
            raise ValueError("vision_tokens must contain at least one latent tensor")

        self._forward_count += 1
        started = time.perf_counter()
        denoising_step = (self._forward_count - 1) // self._calls_per_step + 1
        pass_kind = (
            "conditional" if self._calls_per_step == 1 or self._forward_count % 2 == 1 else "unconditional"
        )
        print(
            f"MLX transformer pass {self._forward_count}/{self._expected_forward_calls} "
            f"(denoising step {denoising_step}, {pass_kind}) started",
            flush=True,
        )
        outputs = self._mlx_model(
            input_ids=_to_mlx(input_ids),
            text_indexes=_to_mlx(text_indexes),
            position_ids=_to_mlx(position_ids),
            und_len=int(und_len),
            sequence_length=int(sequence_length),
            vision_tokens=[_to_mlx(value, dtype=mx.bfloat16) for value in vision_tokens],
            vision_token_shapes=[tuple(map(int, shape)) for shape in vision_token_shapes],
            vision_sequence_indexes=_to_mlx(vision_sequence_indexes),
            vision_mse_loss_indexes=_to_mlx(vision_mse_loss_indexes),
            vision_timesteps=_to_mlx(vision_timesteps, dtype=mx.float32),
            vision_noisy_frame_indexes=[_to_mlx(value) for value in vision_noisy_frame_indexes],
        )
        mx.eval(outputs)
        device = vision_tokens[0].device
        dtype = vision_tokens[0].dtype
        torch_outputs = [_to_torch(value, device=device, dtype=dtype) for value in outputs]
        elapsed = time.perf_counter() - started
        self._forward_seconds += elapsed
        remaining = self._expected_forward_calls - self._forward_count
        eta_seconds = remaining * self._forward_seconds / self._forward_count
        print(
            f"MLX transformer pass {self._forward_count}/{self._expected_forward_calls} finished in "
            f"{elapsed:.2f}s; peak={mx.get_peak_memory() / 1024**3:.2f} GiB; "
            f"transformer ETA={eta_seconds / 60:.1f} min",
            flush=True,
        )
        if not return_dict:
            return torch_outputs, None, None
        return Cosmos3OmniTransformerOutput(sample=torch_outputs, sound=None, action=None)
