# Release checklist

## Before uploading

- Confirm the GitHub owner is `gtrg55` and the Hugging Face owner is `JuliaML`.
- Confirm both model repositories contain `LICENSE`, `NOTICE` and model cards.
- Run the supplied structural verification for INT4 and INT8.
- Compare generated SHA-256 sums with the staging manifests.
- Upload each quantization to its own public Hugging Face model repository.
- Download both repositories into a clean directory and repeat one MLX run.

## RunPod / CUDA

Run one process at a time. First generate INT4 and INT8 through
`cloud/run_sdnq_cuda.py`. Then generate BF16 through
`cloud/run_bf16_baseline.py` with the exact prompt and latent. Save all JSON
reports before terminating the pod.

Do not publish CUDA performance numbers until the PNG and JSON report exist and
the output is visually valid. Keep reference and optimized quantized-matmul runs
as separate rows.

## Reddit

- Add the BF16 PNG to the prepared Reddit bundle.
- Rebuild the overview and zoom boards.
- Verify labels, crop coordinates and reported hardware.
- Link Hugging Face first and GitHub second.
- State clearly that the release is independent and transformer-only.
