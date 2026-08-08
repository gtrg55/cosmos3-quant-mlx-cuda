#!/usr/bin/env python3
"""MLX implementation of the Cosmos3 Super text-to-image transformer.

The surrounding tokenizer, distilled scheduler, and VAE can remain in the
Diffusers host pipeline. This module owns the 64-layer BF16 or quantized transformer.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


class QuantizedLinear(nn.Module):
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        *,
        bits: int,
        group_size: int,
        bias: bool,
    ) -> None:
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.weight = mx.zeros((output_dims, input_dims * bits // 32), dtype=mx.uint32)
        self.scales = mx.ones((output_dims, input_dims // group_size), dtype=mx.bfloat16)
        self.biases = mx.zeros((output_dims, input_dims // group_size), dtype=mx.bfloat16)
        if bias:
            self.bias = mx.zeros((output_dims,), dtype=mx.bfloat16)

    def __call__(self, value: mx.array) -> mx.array:
        output = mx.quantized_matmul(
            value,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        )
        if hasattr(self, "bias"):
            output = output + self.bias
        return output


class SVDQuantizedLinear(QuantizedLinear):
    """Affine quantized residual plus a BF16 low-rank correction branch."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        *,
        bits: int,
        group_size: int,
        rank: int,
        bias: bool,
    ) -> None:
        super().__init__(
            input_dims,
            output_dims,
            bits=bits,
            group_size=group_size,
            bias=bias,
        )
        self.svd_up = mx.zeros((output_dims, rank), dtype=mx.bfloat16)
        self.svd_down = mx.zeros((rank, input_dims), dtype=mx.bfloat16)

    def __call__(self, value: mx.array) -> mx.array:
        output = super().__call__(value)
        correction = mx.matmul(mx.matmul(value, self.svd_down.T), self.svd_up.T)
        return output + correction


class SDNQInt8Linear(nn.Module):
    """Signed SDNQ INT8, either row-wise/transposed or grouped."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        *,
        group_size: int,
        bias: bool,
    ) -> None:
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.group_size = group_size
        if group_size > 0:
            self.weight = mx.zeros(
                (output_dims, input_dims // group_size, group_size), dtype=mx.int8
            )
            self.scale = mx.ones(
                (output_dims, input_dims // group_size, 1), dtype=mx.float32
            )
        else:
            # Quantized-matmul row-wise SDNQ saves [input, output].
            self.weight = mx.zeros((input_dims, output_dims), dtype=mx.int8)
            self.scale = mx.ones((1, output_dims), dtype=mx.float32)
        if bias:
            self.bias = mx.zeros((output_dims,), dtype=mx.bfloat16)

    def __call__(self, value: mx.array) -> mx.array:
        # Match SDNQ's dequantize_fp32=True path before the BF16 linear.
        weight = (
            self.weight.astype(mx.float32) * self.scale.astype(mx.float32)
        ).astype(mx.bfloat16)
        if self.group_size > 0:
            weight = weight.reshape(self.output_dims, self.input_dims).T
        output = mx.matmul(value, weight)
        if hasattr(self, "bias"):
            output = output + self.bias
        return output


class SDNQInt4Linear(nn.Module):
    """Packed signed grouped SDNQ INT4 with FP32 dequantization scales."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        *,
        group_size: int,
        bias: bool,
    ) -> None:
        super().__init__()
        if group_size <= 0 or input_dims % group_size:
            raise ValueError("Grouped SDNQ INT4 requires a positive divisible group size")
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.group_size = group_size
        self.weight = mx.zeros((output_dims * input_dims // 2,), dtype=mx.uint8)
        self.scale = mx.ones(
            (output_dims, input_dims // group_size, 1), dtype=mx.float32
        )
        if bias:
            self.bias = mx.zeros((output_dims,), dtype=mx.bfloat16)

    def __call__(self, value: mx.array) -> mx.array:
        # SDNQ packs q-min, so signed INT4 is unpacked nibble minus 8.
        low = mx.bitwise_and(self.weight, mx.array(15, dtype=mx.uint8))
        high = mx.right_shift(self.weight, mx.array(4, dtype=mx.uint8))
        unpacked = mx.stack((low, high), axis=-1).reshape(
            self.output_dims, self.input_dims // self.group_size, self.group_size
        )
        unpacked = unpacked.astype(mx.int16) - 8
        weight = (
            unpacked.astype(mx.float32) * self.scale.astype(mx.float32)
        ).astype(mx.bfloat16)
        output = mx.matmul(value, weight.reshape(self.output_dims, self.input_dims).T)
        if hasattr(self, "bias"):
            output = output + self.bias
        return output


class QuantizedEmbedding(nn.Module):
    def __init__(self, vocab_size: int, dims: int, *, bits: int, group_size: int) -> None:
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.dims = dims
        self.weight = mx.zeros((vocab_size, dims * bits // 32), dtype=mx.uint32)
        self.scales = mx.ones((vocab_size, dims // group_size), dtype=mx.bfloat16)
        self.biases = mx.zeros((vocab_size, dims // group_size), dtype=mx.bfloat16)

    def __call__(self, input_ids: mx.array) -> mx.array:
        packed = self.weight[input_ids]
        scales = self.scales[input_ids]
        biases = self.biases[input_ids]
        shape = packed.shape[:-1]
        return mx.dequantize(
            packed.reshape(-1, packed.shape[-1]),
            scales.reshape(-1, scales.shape[-1]),
            biases.reshape(-1, biases.shape[-1]),
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        ).reshape(*shape, self.dims)


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float) -> None:
        super().__init__()
        self.weight = mx.ones((dims,), dtype=mx.bfloat16)
        self.eps = eps

    def __call__(self, value: mx.array) -> mx.array:
        input_dtype = value.dtype
        value_float = value.astype(mx.float32)
        variance = mx.mean(mx.square(value_float), axis=-1, keepdims=True)
        normalized = value_float * mx.rsqrt(variance + self.eps)
        return (normalized * self.weight.astype(mx.float32)).astype(input_dtype)


def rotate_half(value: mx.array) -> mx.array:
    half = value.shape[-1] // 2
    return mx.concatenate((-value[..., half:], value[..., :half]), axis=-1)


class MLP(nn.Module):
    def __init__(self, factory: "LayerFactory", prefix: str, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = factory.linear(f"{prefix}.gate_proj", hidden, intermediate, bias=False)
        self.up_proj = factory.linear(f"{prefix}.up_proj", hidden, intermediate, bias=False)
        self.down_proj = factory.linear(f"{prefix}.down_proj", intermediate, hidden, bias=False)

    def __call__(self, value: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(value)) * self.up_proj(value))


class Attention(nn.Module):
    def __init__(
        self,
        factory: "LayerFactory",
        prefix: str,
        hidden: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        eps: float,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.to_q = factory.linear(f"{prefix}.to_q", hidden, heads * head_dim, bias=False)
        self.to_k = factory.linear(f"{prefix}.to_k", hidden, kv_heads * head_dim, bias=False)
        self.to_v = factory.linear(f"{prefix}.to_v", hidden, kv_heads * head_dim, bias=False)
        self.to_out = factory.linear(f"{prefix}.to_out", heads * head_dim, hidden, bias=False)
        self.add_q_proj = factory.linear(f"{prefix}.add_q_proj", hidden, heads * head_dim, bias=False)
        self.add_k_proj = factory.linear(f"{prefix}.add_k_proj", hidden, kv_heads * head_dim, bias=False)
        self.add_v_proj = factory.linear(f"{prefix}.add_v_proj", hidden, kv_heads * head_dim, bias=False)
        self.to_add_out = factory.linear(f"{prefix}.to_add_out", heads * head_dim, hidden, bias=False)
        self.norm_q = RMSNorm(head_dim, eps)
        self.norm_k = RMSNorm(head_dim, eps)
        self.norm_added_q = RMSNorm(head_dim, eps)
        self.norm_added_k = RMSNorm(head_dim, eps)

    def __call__(
        self,
        und: mx.array,
        gen: mx.array,
        rotary: tuple[mx.array, mx.array, mx.array, mx.array],
    ) -> tuple[mx.array, mx.array]:
        q_und = self.to_q(und).reshape(-1, self.heads, self.head_dim)
        k_und = self.to_k(und).reshape(-1, self.kv_heads, self.head_dim)
        v_und = self.to_v(und).reshape(-1, self.kv_heads, self.head_dim)
        q_gen = self.add_q_proj(gen).reshape(-1, self.heads, self.head_dim)
        k_gen = self.add_k_proj(gen).reshape(-1, self.kv_heads, self.head_dim)
        v_gen = self.add_v_proj(gen).reshape(-1, self.kv_heads, self.head_dim)

        q_und = self.norm_q(q_und)
        k_und = self.norm_k(k_und)
        q_gen = self.norm_added_q(q_gen)
        k_gen = self.norm_added_k(k_gen)
        cos_und, sin_und, cos_gen, sin_gen = rotary
        q_und = q_und * cos_und[:, None, :] + rotate_half(q_und) * sin_und[:, None, :]
        k_und = k_und * cos_und[:, None, :] + rotate_half(k_und) * sin_und[:, None, :]
        q_gen = q_gen * cos_gen[:, None, :] + rotate_half(q_gen) * sin_gen[:, None, :]
        k_gen = k_gen * cos_gen[:, None, :] + rotate_half(k_gen) * sin_gen[:, None, :]

        causal = mx.fast.scaled_dot_product_attention(
            q_und.transpose(1, 0, 2)[None, ...],
            k_und.transpose(1, 0, 2)[None, ...],
            v_und.transpose(1, 0, 2)[None, ...],
            scale=self.scale,
            mask="causal",
        )[0].transpose(1, 0, 2)
        all_k = mx.concatenate((k_und, k_gen), axis=0)
        all_v = mx.concatenate((v_und, v_gen), axis=0)
        full = mx.fast.scaled_dot_product_attention(
            q_gen.transpose(1, 0, 2)[None, ...],
            all_k.transpose(1, 0, 2)[None, ...],
            all_v.transpose(1, 0, 2)[None, ...],
            scale=self.scale,
        )[0].transpose(1, 0, 2)
        return (
            self.to_out(causal.reshape(causal.shape[0], -1)),
            self.to_add_out(full.reshape(full.shape[0], -1)),
        )


class DecoderLayer(nn.Module):
    def __init__(self, factory: "LayerFactory", layer_index: int, config: dict[str, Any]) -> None:
        super().__init__()
        prefix = f"layers.{layer_index}"
        hidden = int(config["hidden_size"])
        intermediate = int(config["intermediate_size"])
        eps = float(config["rms_norm_eps"])
        self.self_attn = Attention(
            factory,
            f"{prefix}.self_attn",
            hidden,
            int(config["num_attention_heads"]),
            int(config["num_key_value_heads"]),
            int(config["head_dim"]),
            eps,
        )
        self.mlp = MLP(factory, f"{prefix}.mlp", hidden, intermediate)
        self.mlp_moe_gen = MLP(factory, f"{prefix}.mlp_moe_gen", hidden, intermediate)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.input_layernorm_moe_gen = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm_moe_gen = RMSNorm(hidden, eps)

    def __call__(
        self,
        und: mx.array,
        gen: mx.array,
        rotary: tuple[mx.array, mx.array, mx.array, mx.array],
    ) -> tuple[mx.array, mx.array]:
        und_attn, gen_attn = self.self_attn(
            self.input_layernorm(und), self.input_layernorm_moe_gen(gen), rotary
        )
        und = und + und_attn
        gen = gen + gen_attn
        return (
            und + self.mlp(self.post_attention_layernorm(und)),
            gen + self.mlp_moe_gen(self.post_attention_layernorm_moe_gen(gen)),
        )


class LayerFactory:
    def __init__(
        self,
        allocation: dict[str, int],
        group_size: int,
        method: dict[str, Any] | None = None,
    ) -> None:
        self.allocation = allocation
        self.group_size = group_size
        self.method = method or {}
        self.use_svd = bool(self.method.get("use_svd", False))
        self.svd_rank = int(self.method.get("svd_rank", 0))
        self.is_sdnq_int8 = self.method.get("format") == "sdnq-int8"
        self.is_sdnq_int4 = self.method.get("format") == "sdnq-int4"

    def linear(
        self, prefix: str, input_dims: int, output_dims: int, *, bias: bool
    ) -> nn.Module:
        weight_name = f"{prefix}.weight"
        bits = self.allocation.get(weight_name)
        if bits is None:
            return nn.Linear(input_dims, output_dims, bias=bias)
        if self.is_sdnq_int8:
            return SDNQInt8Linear(
                input_dims, output_dims, group_size=self.group_size, bias=bias
            )
        if self.is_sdnq_int4:
            return SDNQInt4Linear(
                input_dims, output_dims, group_size=self.group_size, bias=bias
            )
        if self.use_svd:
            return SVDQuantizedLinear(
                input_dims,
                output_dims,
                bits=bits,
                group_size=self.group_size,
                rank=self.svd_rank,
                bias=bias,
            )
        return QuantizedLinear(
            input_dims,
            output_dims,
            bits=bits,
            group_size=self.group_size,
            bias=bias,
        )

    def embedding(self, prefix: str, vocab_size: int, dims: int) -> nn.Module:
        weight_name = f"{prefix}.weight"
        bits = self.allocation.get(weight_name)
        if bits is None:
            return nn.Embedding(vocab_size, dims)
        return QuantizedEmbedding(
            vocab_size,
            dims,
            bits=bits,
            group_size=self.group_size,
        )


class TimestepEmbedding(nn.Module):
    def __init__(self, factory: LayerFactory, hidden: int) -> None:
        super().__init__()
        self.linear_1 = factory.linear("time_embedder.linear_1", 256, hidden, bias=True)
        self.linear_2 = factory.linear("time_embedder.linear_2", hidden, hidden, bias=True)

    def __call__(self, value: mx.array) -> mx.array:
        return self.linear_2(nn.silu(self.linear_1(value)))


def timestep_projection(timesteps: mx.array, dims: int = 256) -> mx.array:
    half = dims // 2
    exponent = -math.log(10000.0) * mx.arange(half, dtype=mx.float32) / half
    frequencies = mx.exp(exponent)
    arguments = timesteps.astype(mx.float32)[:, None] * frequencies[None, :]
    # Diffusers Timesteps(..., flip_sin_to_cos=True).
    return mx.concatenate((mx.cos(arguments), mx.sin(arguments)), axis=-1)


class Cosmos3Transformer(nn.Module):
    def __init__(self, config: dict[str, Any], quantization_map: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        allocation = {str(k): int(v) for k, v in quantization_map["allocation"].items()}
        method = quantization_map["method"]
        group_size = int(method["group_size"])
        factory = LayerFactory(allocation, group_size, method)
        hidden = int(config["hidden_size"])
        self.embed_tokens = factory.embedding(
            "embed_tokens", int(config["vocab_size"]), hidden
        )
        self.layers = [
            DecoderLayer(factory, index, config)
            for index in range(int(config["num_hidden_layers"]))
        ]
        self.norm = RMSNorm(hidden, float(config["rms_norm_eps"]))
        self.norm_moe_gen = RMSNorm(hidden, float(config["rms_norm_eps"]))
        self.proj_in = factory.linear(
            "proj_in", int(config["patch_latent_dim"]), hidden, bias=True
        )
        self.proj_out = factory.linear(
            "proj_out", hidden, int(config["patch_latent_dim"]), bias=True
        )
        self.time_embedder = TimestepEmbedding(factory, hidden)
        self.inv_freq = 1.0 / (
            float(config["rope_theta"])
            ** (mx.arange(0, int(config["head_dim"]), 2, dtype=mx.float32) / int(config["head_dim"]))
        )
        self.rope_axes_dim = tuple(config.get("rope_axes_dim", [24, 20, 20]))

    def rotary(self, position_ids: mx.array, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        if position_ids.ndim == 1:
            position_ids = mx.broadcast_to(position_ids[None, :], (3, position_ids.shape[0]))
        frequencies = position_ids.astype(mx.float32)[:, :, None] * self.inv_freq[None, None, :]
        mixed = frequencies[0]
        for axis, offset in ((1, 1), (2, 2)):
            length = self.rope_axes_dim[axis] * 3
            indexes = mx.arange(offset, length, 3)
            replacement = frequencies[axis][:, indexes]
            mixed = mixed.at[:, indexes].add(replacement - mixed[:, indexes])
        embedding = mx.concatenate((mixed, mixed), axis=-1)
        return mx.cos(embedding).astype(dtype), mx.sin(embedding).astype(dtype)

    def _patchify(self, latent: mx.array) -> tuple[mx.array, tuple[int, int, int]]:
        patch = int(self.config["latent_patch_size"])
        channels = int(self.config["latent_channel"])
        latent = latent.squeeze(0)
        _, frames, height, width = latent.shape
        if height % patch or width % patch:
            raise ValueError("Initial MLX T2I runtime requires patch-aligned latent dimensions")
        packed = latent.reshape(channels, frames, height // patch, patch, width // patch, patch)
        packed = mx.einsum("cthpwq->thwpqc", packed).reshape(-1, patch * patch * channels)
        return packed, (frames, height, width)

    def _time_condition(
        self,
        packed: mx.array,
        timestep_embeddings: mx.array,
        noisy_frame_indexes: mx.array,
        token_shape: tuple[int, int, int],
    ) -> mx.array:
        spatial = math.prod(token_shape[1:])
        spatial_indexes = mx.arange(spatial)
        indexes = (noisy_frame_indexes[:, None] * spatial + spatial_indexes[None, :]).reshape(-1)
        return packed.at[indexes].add(timestep_embeddings)

    def _unpatchify(
        self,
        packed: mx.array,
        token_shapes: list[tuple[int, int, int]],
        noisy_indexes: list[mx.array],
        original_shapes: list[tuple[int, int, int]],
    ) -> list[mx.array]:
        patch = int(self.config["latent_patch_size"])
        channels = int(self.config["latent_channel"])
        outputs: list[mx.array] = []
        start = 0
        for token_shape, indexes, original in zip(token_shapes, noisy_indexes, original_shapes):
            frames, height, width = original
            if indexes.shape[0] != frames:
                raise NotImplementedError("The initial MLX runtime supports fully noisy T2I frames only")
            count = frames * (height // patch) * (width // patch)
            patches = packed[start : start + count].reshape(
                frames, height // patch, width // patch, patch, patch, channels
            )
            latent = mx.einsum("thwpqc->cthpwq", patches).reshape(channels, frames, height, width)
            outputs.append(latent[None, ...])
            start += count
        return outputs

    def __call__(
        self,
        *,
        input_ids: mx.array,
        text_indexes: mx.array,
        position_ids: mx.array,
        und_len: int,
        sequence_length: int,
        vision_tokens: list[mx.array],
        vision_token_shapes: list[tuple[int, int, int]],
        vision_sequence_indexes: mx.array,
        vision_mse_loss_indexes: mx.array,
        vision_timesteps: mx.array,
        vision_noisy_frame_indexes: list[mx.array],
    ) -> list[mx.array]:
        text = self.embed_tokens(input_ids)
        dtype = text.dtype
        hidden = mx.zeros((sequence_length, int(self.config["hidden_size"])), dtype=dtype)
        hidden = hidden.at[text_indexes].add(text)

        packed_parts: list[mx.array] = []
        originals: list[tuple[int, int, int]] = []
        for latent in vision_tokens:
            packed, original = self._patchify(latent)
            packed_parts.append(packed)
            originals.append(original)
        packed_vision = self.proj_in(mx.concatenate(packed_parts, axis=0))
        projected_time = timestep_projection(
            vision_timesteps * float(self.config["timestep_scale"])
        ).astype(dtype)
        time_embeddings = self.time_embedder(projected_time)
        offset = 0
        conditioned_parts: list[mx.array] = []
        for token_shape, indexes in zip(vision_token_shapes, vision_noisy_frame_indexes):
            count = math.prod(token_shape)
            part = packed_vision[offset : offset + count]
            conditioned_parts.append(self._time_condition(part, time_embeddings, indexes, token_shape))
            offset += count
        hidden = hidden.at[vision_sequence_indexes].add(mx.concatenate(conditioned_parts, axis=0))

        cos, sin = self.rotary(position_ids, dtype)
        und = hidden[:und_len]
        gen = hidden[und_len:]
        rotary = (cos[:und_len], sin[:und_len], cos[und_len:], sin[und_len:])
        for layer in self.layers:
            und, gen = layer(und, gen, rotary)
        output = mx.concatenate((self.norm(und), self.norm_moe_gen(gen)), axis=0)
        predictions = self.proj_out(output[vision_mse_loss_indexes])
        return self._unpatchify(
            predictions,
            vision_token_shapes,
            vision_noisy_frame_indexes,
            originals,
        )


def load_model(checkpoint: str | Path) -> Cosmos3Transformer:
    started = time.perf_counter()
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    mixed_index_path = checkpoint / "model.safetensors.index.json"
    sdnq_index_path = checkpoint / "diffusion_pytorch_model.safetensors.index.json"
    if mixed_index_path.is_file():
        quantization_map = json.loads((checkpoint / "quantization_map.json").read_text())
        index = json.loads(mixed_index_path.read_text())
    elif sdnq_index_path.is_file():
        index = json.loads(sdnq_index_path.read_text())
        sdnq_config_path = checkpoint / "quantization_config.json"
        if sdnq_config_path.is_file():
            sdnq_config = json.loads(sdnq_config_path.read_text())
            weights_dtype = str(sdnq_config["weights_dtype"])
            if weights_dtype not in {"int4", "int8"}:
                raise ValueError(f"Unsupported MLX SDNQ weights dtype: {weights_dtype}")
            allocation = {
                f"{name.removesuffix('.scale')}.weight": int(weights_dtype.removeprefix("int"))
                for name in index["weight_map"]
                if name.endswith(".scale")
            }
            quantization_map = {
                "method": {
                    "format": f"sdnq-{weights_dtype}",
                    "group_size": int(sdnq_config["group_size"]),
                },
                "allocation": allocation,
            }
        else:
            quantization_map = {
                "method": {"format": "bf16", "group_size": 64},
                "allocation": {},
            }
    else:
        raise FileNotFoundError(f"No supported safetensors index in {checkpoint}")
    model = Cosmos3Transformer(config, quantization_map)
    ignored_prefixes = ("lm_head.", "audio_proj_in.", "audio_proj_out.", "audio_modality_embed")
    model_names = {name for name, _ in tree_flatten(model.parameters())} - {"inv_freq"}
    checkpoint_names = {
        name for name in index["weight_map"] if not name.startswith(ignored_prefixes)
    }
    if model_names != checkpoint_names:
        missing = sorted(model_names - checkpoint_names)
        unexpected = sorted(checkpoint_names - model_names)
        raise ValueError(
            f"MLX/checkpoint mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}"
        )
    shard_names = sorted(set(index["weight_map"].values()))
    for shard_number, shard_name in enumerate(shard_names, start=1):
        print(f"Loading MLX shard {shard_number}/{len(shard_names)}: {shard_name}", flush=True)
        weights = mx.load(str(checkpoint / shard_name))
        filtered = [(name, value) for name, value in weights.items() if not name.startswith(ignored_prefixes)]
        model.load_weights(filtered, strict=False)
    mx.eval(model.parameters())
    print(
        f"MLX transformer ready in {time.perf_counter() - started:.1f}s; "
        f"active={mx.get_active_memory() / 1024**3:.2f} GiB",
        flush=True,
    )
    return model
