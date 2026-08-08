# Apple MLX runtime

`run_pipeline.py` replaces the Cosmos3 transformer with an MLX implementation
while keeping the tokenizer and VAE integration in the base Diffusers pipeline.
The loader supports the published signed SDNQ INT4/INT8 checkpoint layout.

Install the pinned environment from `requirements-macos.txt`, then run the
command in the repository root README. The validated 1024×1024 runs used one
large process at a time on an M4 Max with 128 GB unified memory.

The runtime dequantizes with FP32 scales and casts to BF16 before matrix
multiplication. It is intended for correctness and practical local inference;
the published timings are not claims of a fused native INT4/INT8 Metal kernel.
