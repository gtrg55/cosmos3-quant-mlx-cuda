#!/usr/bin/env python3
"""Smoke-test the PyTorch/MPS ↔ MLX tensor boundary without model weights."""

from __future__ import annotations

import torch

from torch_bridge import MLXCosmos3TransformerBridge


def main() -> None:
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is required")

    bridge = MLXCosmos3TransformerBridge.__new__(MLXCosmos3TransformerBridge)
    torch.nn.Module.__init__(bridge)
    bridge._forward_count = 0
    bridge._mlx_model = lambda **kwargs: [kwargs["vision_tokens"][0] * 2]
    bridge.register_buffer("_execution_anchor", torch.empty(0), persistent=False)

    latent = torch.ones((1, 2, 1, 2, 2), device="mps", dtype=torch.bfloat16)
    output, sound, action = bridge(
        input_ids=torch.tensor([1], device="mps"),
        text_indexes=torch.tensor([0], device="mps"),
        position_ids=torch.zeros((3, 2), device="mps", dtype=torch.int64),
        und_len=1,
        sequence_length=2,
        vision_tokens=[latent],
        vision_token_shapes=[(1, 1, 1)],
        vision_sequence_indexes=torch.tensor([1], device="mps"),
        vision_mse_loss_indexes=torch.tensor([1], device="mps"),
        vision_timesteps=torch.tensor([1.0], device="mps"),
        vision_noisy_frame_indexes=[torch.tensor([0], device="mps")],
        return_dict=False,
    )
    torch.mps.synchronize()
    if sound is not None or action is not None:
        raise SystemExit("Vision-only bridge returned unexpected modalities")
    if output[0].device.type != "mps" or output[0].dtype != torch.bfloat16:
        raise SystemExit("Bridge did not preserve MPS/BF16 output placement")
    if not torch.equal(output[0].cpu(), (latent * 2).cpu()):
        raise SystemExit("Bridge tensor round-trip changed values")
    print("MPS -> MLX -> MPS bridge: exact")


if __name__ == "__main__":
    main()
