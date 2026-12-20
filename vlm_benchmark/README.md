# Zero-Shot VLM Retrieval Pilot

Evaluate quantized off-the-shelf vision-language models (VLMs) via `llama.cpp` on the balanced 32-location WideUAV pilot benchmark (one UAV view per altitude x heading combination against frozen 100-tile satellite galleries).

## Models

Configured in `gguf_models.json`:
- `mimo26_distill_qwen9b` — MiMo-V2.6-Distill-Qwen 9B (`Q4_K_M`)
- `internvl35_30b_a3b` — InternVL3.5 30B-A3B (`Q4_K_M`)
- `qwen3vl_32b` — Qwen3-VL 32B (`UD-Q4_K_XL`)
- `qwen38_27b` — Qwen3.8 27B (`NVFP4-MTP-Q8attn`)
- `mistral_small32_24b` — Mistral Small3.2 24B (`UD-Q4_K_XL`)
- `gemma4_31b` — Gemma 4 31B (`UD-Q4_K_XL`)

## Protocol

For each `(UAV query, satellite tile)` pair (`256 x 256` and `768 x 432`), the model is prompted to judge whether the satellite tile contains the target at the center of the UAV view. Candidates are ranked by the first-token log-probability difference:

```text
score = log P("Yes") - log P("No")
```

Primary metrics are exact-pair `R@1`, `R@5`, `R@10`, `MRR`, online GPU occupancy (GPU-hours per 1,000 queries), per-query wall-clock latency, and peak VRAM.

## Usage

1. Build or install the `llama.cpp` runtime:

```bash
bash vlm_benchmark/setup_gguf.sh
```

2. Download quantized GGUF weights and vision projectors:

```bash
bash vlm_benchmark/download.sh mimo26_distill_qwen9b qwen3vl_32b
```

3. Run the 32-location pilot benchmark (set `CUDA_VISIBLE_DEVICES` as needed):

```bash
bash vlm_benchmark/run_frontier32.sh
# Or run MiMo specifically:
bash vlm_benchmark/run_mimo_frontier32.sh
```

4. Audit saved run logs and regenerate the accuracy-vs-compute and latency figure:

```bash
python vlm_benchmark/plot_vlm_frontier32.py \
  --root . \
  --output runs/vlm_frontier32
```

## Summary Results (32-Location Pilot)

| Model | R@1 (%) | R@5 (%) | R@10 (%) | MRR | GPU-h / 1k | VRAM (GiB) | Median (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiMo-V2.6-Distill-Qwen 9B | 25.00 | 43.75 | 62.50 | 0.359 | **6.41** | **7.79** | **22.2** |
| InternVL3.5 30B-A3B | 12.50 | 46.88 | 62.50 | 0.287 | 8.29 | 21.51 | 29.5 |
| Qwen3-VL 32B | **34.38** | **78.12** | **100.00** | **0.526** | 9.15 | 28.52 | 33.4 |
| Qwen3.8 27B | **34.38** | 59.38 | 81.25 | 0.482 | 13.26 | 21.13 | 45.5 |
| Mistral Small3.2 24B | 21.88 | 43.75 | 68.75 | 0.349 | 14.60 | 19.84 | 51.1 |
| Gemma 4 31B | 28.12 | 62.50 | 81.25 | 0.459 | 16.55 | 26.67 | 59.7 |
| UNISAG (FP32, task-trained) | 65.62 | 93.75 | 93.75 | 0.761 | -- | -- | -- |
