<div align="center">

# Cosmos3 Super Quant

### Reproducible INT4 and INT8 inference for Apple MLX and NVIDIA CUDA

[![Model](https://img.shields.io/badge/model-Cosmos3%20Super%20Text2Image-5B5BD6)](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image-4Step)
[![Apple MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%20validated-111111?logo=apple&logoColor=white)](https://github.com/ml-explore/mlx)
[![CUDA](https://img.shields.io/badge/CUDA-validation%20pending-76B900?logo=nvidia&logoColor=white)](#cuda-status)
[![License](https://img.shields.io/badge/license-OpenMDW--1.1-blue)](LICENSE)

Weight-only INT4 and INT8 quantization of
[`nvidia/Cosmos3-Super-Text2Image-4Step`](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image-4Step),
with a tested Apple MLX runtime, deterministic benchmarks, checkpoint verification,
and a CUDA reference runner.

**Independent community project — not an official NVIDIA release.**

</div>

## Highlights

- **35.70 GiB INT4** and **64.77 GiB INT8** transformers, down from 119.21 GiB BF16.
- **MLX validated** end to end on an Apple M4 Max with 128 GB unified memory.
- **Deterministic comparison:** identical structured prompt, serialized latent, seed,
  resolution, scheduler, and four-step diffusion trajectory.
- **Simple, auditable format:** signed symmetric G64 weights with BF16 activations;
  no SVD, Hadamard transform, or dynamic bit allocation.
- **Reproducibility artifacts included:** exact source revision, SHA-256 hashes,
  reports, reference images, verification tools, and a 32-pixel grid diagnostic.
- **CUDA-ready tooling:** exporter, structural verifier, BF16 baseline runner, and
  quantized-checkpoint runner are included for hardware validation.

The exports are pinned to source revision
[`0573a4b`](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image-4Step/commit/0573a4b26b8e15d13d416e51f4680c8bc8b8c33d).

## Controlled visual comparison

All three images below were generated through the same MLX transformer and MPS VAE
path on the same M4 Max, using the same prompt and serialized starting latent.

| BF16 reference | INT8 G64 | INT4 G64 |
| :---: | :---: | :---: |
| ![BF16 reference](benchmarks/results/BF16.png) | ![INT8 output](benchmarks/results/sdnq-int8-g64-bf16io-mlx.png) | ![INT4 output](benchmarks/results/sdnq-int4-g64-bf16io-mlx.png) |

| Variant | Weight format | Transformer | Size reduction | Generation | Peak memory | Difference from BF16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **BF16** | BF16 | 119.21 GiB | — | 730.96 s | 118.55 GiB | Reference |
| **INT8 G64** | W8A16, BF16 I/O | 64.77 GiB | 45.7% | 70.54 s | 67.63 GiB | PSNR 28.77 dB · MAE 0.0125 |
| **INT4 G64** | W4A16, BF16 I/O | 35.70 GiB | 70.1% | 75.43 s | 38.97 GiB | PSNR 15.37 dB · MAE 0.0977 |

> These are controlled results from one Apple Silicon configuration, not universal
> throughput claims. The BF16 run operates near the machine's memory ceiling.

In this sample, INT8 stays visually and numerically close to BF16. INT4 provides
the largest memory reduction, but introduces meaningful image and composition
changes. The complete measurements are available in
[`benchmarks/results`](benchmarks/results).

## Released checkpoints

| Variant | Exact format | Quantized matrices | Status |
| --- | --- | ---: | --- |
| **[INT4 G64 BF16IO](https://huggingface.co/JuliaML/Cosmos3-Super-Text2Image-4Step-INT4-G64-BF16)** | Signed symmetric W4A16; BF16 `proj_in`/`proj_out` | 898 | MLX validated |
| **[INT8 G64 BF16IO](https://huggingface.co/JuliaML/Cosmos3-Super-Text2Image-4Step-INT8-G64-BF16)** | Signed symmetric W8A16; BF16 `proj_in`/`proj_out` | 898 | MLX validated |

The original VAE, tokenizer, text encoder, and scheduler are reused from NVIDIA's
base model. Each Hugging Face repository contains only its quantized transformer
and reproducibility assets, so users download only the precision they need.

## What INT4, INT8, W4A16, and G64 mean

- **INT4 / INT8** describe the stored signed transformer weights.
- **W4A16 / W8A16** mean 4-bit or 8-bit weights with BF16 activations and compute.
- **G64** means one scale is shared by every group of 64 consecutive weights.
- **BF16IO** means sensitive input/output projection layers remain in BF16.

This is weight-only quantization, not end-to-end integer inference. See
[`docs/format.md`](docs/format.md) for the tensor schema and packing details.

## Quick start on Apple Silicon

### Requirements

- Apple Silicon Mac
- macOS with Metal support
- Python 3.12 recommended
- Approximately 40 GiB available memory for INT4 or 69 GiB for INT8

```bash
python3 -m venv .venv-mac
source .venv-mac/bin/activate
pip install -r mlx/requirements-macos.txt

hf download nvidia/Cosmos3-Super-Text2Image-4Step \
  --revision 0573a4b26b8e15d13d416e51f4680c8bc8b8c33d \
  --local-dir models/Cosmos3-Super-Text2Image-4Step
```

After the Hugging Face releases are live, download either quantized transformer:

```bash
hf download JuliaML/Cosmos3-Super-Text2Image-4Step-INT4-G64-BF16 \
  --local-dir checkpoints/Cosmos3-INT4
```

Generate the reproducibility image:

```bash
python mlx/run_pipeline.py \
  --model models/Cosmos3-Super-Text2Image-4Step \
  --checkpoint checkpoints/Cosmos3-INT4/transformer \
  --prompt prompts/winter-spruce-tall-1024.json \
  --latents benchmarks/latents/cpu-seed1143-1024x1024-bf16.safetensors \
  --output outputs/int4.png \
  --height 1024 --width 1024 --seed 1143
```

Use the INT8 repository and checkpoint path for the INT8 run. On a 128 GB Mac,
run only one large model process at a time.

## CUDA status

CUDA packaging and tensor structure are verified. End-to-end CUDA performance is
**not yet published**, so this repository deliberately makes no CUDA speed or VRAM
claim. The validation runner favors reference equivalence before optimized kernels.

Install the PyTorch build recommended for the target CUDA image, then:

```bash
pip install -r requirements-cuda.txt

python cloud/run_sdnq_cuda.py \
  --model models/Cosmos3-Super-Text2Image-4Step \
  --transformer checkpoints/Cosmos3-INT4/transformer \
  --prompt prompts/winter-spruce-tall-1024.json \
  --latents benchmarks/latents/cpu-seed1143-1024x1024-bf16.safetensors \
  --output outputs/cuda-int4.png \
  --height 1024 --width 1024 --seed 1143
```

Add `--use-quantized-matmul` only as a separately measured optimized experiment.
Before reporting CUDA numbers, complete
[`docs/release-checklist.md`](docs/release-checklist.md).

## Reproducibility contract

Every published comparison uses:

- the same versioned structured prompt;
- seed `1143`;
- the same serialized BF16 latent;
- 1024 × 1024 resolution;
- the original four distilled steps;
- guidance scale `1.0`.

| Artifact | SHA-256 |
| --- | --- |
| Prompt | `3271fe4b38b1882cde4d3c87a4d4ae260c568cf4ab2d35c5d0f32bb12b1ba936` |
| Latent | `6504206b2452a23680cac73d5763e3796260f7582f40ff59e6613cdb33f0aca6` |
| BF16 MLX PNG | `f1d1c1ff1cd64c2ddd35d88c0c8b4bd4f4874043d97d5e1f7848d856271fb6ad` |
| INT8 MLX PNG | `22e3724df99afa953699f46c6529c042b4d37e505d39fef99da6c03c1f59b8b9` |
| INT4 MLX PNG | `23980b0c076f30915c71ec515de8d1e0d3b18138a6b797d9edb683703278c121` |

The automated phase and FFT-based 32-pixel grid analysis is stored in
[`bf16-int4-int8-grid-analysis.json`](benchmarks/results/bf16-int4-int8-grid-analysis.json).
Pixel distance alone is not treated as a perceptual quality score because small
weight perturbations can cause diffusion trajectories to diverge.

## Repository layout

```text
cloud/       exporters, verification, grid analysis and CUDA runners
mlx/         MLX transformer implementation and Metal/PyTorch bridge
prompts/     versioned structured prompt
benchmarks/  fixed latent, reference outputs, hashes and reports
docs/        format specification and release checklist
tools/       comparison-image builder
```

## Validation and tests

The repository includes tests for tensor layout, rotary embeddings, the PyTorch ↔
MLX bridge, layer equivalence, quantized checkpoint structure, and periodic grid
analysis. Checkpoint metadata records the exact quantization scheme instead of
inferring it from a directory name.

Contributions are welcome, especially independently reproduced reports for:

- additional Apple Silicon configurations;
- H200, B200, B300, and other CUDA GPUs;
- optimized quantized CUDA kernels;
- broader prompt and perceptual-quality evaluation;
- future Cosmos3 Super model variants, including image-to-video.

## Limitations

- The current releases cover the 4-Step Text2Image transformer only.
- MLX has been validated on one M4 Max 128 GB configuration.
- CUDA runtime and performance validation remain pending.
- One deterministic sample is useful for regression testing but insufficient for
  broad perceptual-quality conclusions.
- The benchmark runtime disables the safety checker for controlled technical tests;
  downstream applications should select an appropriate safety policy.

## Author

**Nikita Cheporev**

[![GitHub](https://img.shields.io/badge/GitHub-gtrg55-181717?logo=github&logoColor=white)](https://github.com/gtrg55)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Nikita%20Cheporev-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/nikita-cheporev-13869b326/)
[![Kaggle](https://img.shields.io/badge/Kaggle-niklitacheporev-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/niklitacheporev)

If you reproduce these checkpoints on new hardware, find a numerical mismatch, or
want to collaborate on efficient multimodal inference, please open an issue with
the hardware, software versions, command, and generated report.

## License and attribution

Model materials are distributed under OpenMDW-1.1. Retain [`LICENSE`](LICENSE),
[`NOTICE`](NOTICE), and all applicable notices of origin when redistributing them.
NVIDIA, Apple, CUDA, MLX, Hugging Face, and other names may be trademarks of their
respective owners; their use here does not imply endorsement or affiliation.
