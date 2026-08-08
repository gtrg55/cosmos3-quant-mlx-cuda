# Checkpoint format

Each Hugging Face model repository is transformer-only and has this shape:

```text
transformer/
  config.json
  quantization_config.json
  diffusion_pytorch_model-*.safetensors
  diffusion_pytorch_model.safetensors.index.json
  export-report.json
examples/
  generation_config.json
  winter-spruce-tall-1024.json
  cpu-seed1143-1024x1024-bf16.safetensors
```

Quantized linear matrices store packed signed INT4 or signed INT8 values and
per-group scales. Group size is 64. Dequantization uses FP32 scales before BF16
matrix multiplication to match the validated path. `proj_in` and `proj_out`
remain BF16 because they were identified as sensitive transformer boundaries.

The checkpoint does not contain the base model's tokenizer, VAE or scheduler.
Those components must be loaded from the exact NVIDIA 4-Step base revision.
