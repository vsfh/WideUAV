# WideUAV

**WideUAV: Cross-View Satellite-Tile Retrieval and Target-Extent Grounding**

WideUAV is a benchmark and reference implementation for *cross-view geo-grounding*: jointly retrieving the matching wide-area satellite tile for a UAV query and localizing the target bounding box within that tile. The repository implements **UNISAG** (Unified Satellite Retrieval and Grounding) with a shared SigLIP2 visual encoder, region-level soft-label retrieval, heading and altitude conditioning, heatmap supervision, YOLO-style bounding-box regression, and retrieval-gated `uIoU` evaluation. It also includes evaluation suites for protocol sensitivity, gallery-size scaling, fixed city galleries, failure diagnostics, weather/illumination robustness, crop-extent scaling, zero-shot transfer to real SUES-200 UAV queries, and zero-shot vision-language model (VLM) retrieval pilots.

![Cross-view geo-grounding pipeline](assets/figure1_cross_view.png)

## Benchmark Overview

WideUAV covers 206 universities and 13 city scenes across 6 continents, 33 countries, and 222 city labels. Raw satellite captures span approximately `2370 m × 1328 m`, evaluation tiles span `1183 m × 660 m` (resized to `768 × 432`, ~`1.534 m/px`), and UAV queries are rendered at 4 altitudes (`150, 200, 250, 300 m`) and 8 headings (`45°` intervals).

![WideUAV dataset statistics](assets/figure2_dataset.png)

| Split | Satellite Tiles | UAV Queries | Candidates / Query | Notes |
| --- | ---: | ---: | ---: | --- |
| Train | 701 | 22,432 | -- | Target-ID-disjoint split |
| Test | 2,804 | 89,728 | 100 | 32 views per target (4 altitudes × 8 headings) |
| Total | 3,505 | 112,160 | -- | Off-centered targets (mean displacement `299.94 m`) |

## Method: UNISAG

UNISAG shares a single SigLIP2 vision backbone across UAV and satellite views, pools 15 regional satellite descriptors (`3 × 5` grid) for coarse retrieval, and performs rotation-aligned dynamic convolution with FiLM-conditioned heading/altitude cues and focal heatmap supervision for fine-grained target grounding.

![UNISAG architecture](assets/figure3_method.png)

## Repository Structure

```text
WideUAV/
├── configs/
│   └── default.yaml                 # Training and evaluation configuration
├── src/
│   ├── train.py                     # UNISAG training entry point
│   ├── test.py                      # Standard retrieval, grounding, and gated evaluation
│   ├── model.py                     # Shared SigLIP2 encoder, heading conditioning, heatmap branch
│   ├── dataset.py                   # WideUAV dataset loader and augmentations
│   ├── bbox/yolo_utils.py           # Box head decoding, target assignment, IoU utilities
│   ├── hf_cache_utils.py            # Local-first Hugging Face loading helper
│   └── eval/
│       ├── candidate_sampling.py    # Deterministic exact-pair candidate sampler
│       ├── common.py                # Config, protocol, and reporting helpers
│       ├── exact_pair.py            # Exact-pair vs. inclusion-aware re-scoring
│       ├── gallery_scaling.py       # Nested random, neighboring, and full-gallery evaluation
│       ├── fixed_city_gallery.py    # 13 fixed city galleries, selective prediction, box controls
│       ├── failure_diagnostics.py   # Failure quadrants, shortlist headroom, bootstrap CIs
│       ├── crop_scaling.py          # Satellite crop-extent scaling vs. center prior
│       └── sues_transfer.py         # Zero-shot transfer to real SUES-200 UAV queries
├── weather/                         # CPU-only weather, season, and illumination generator
├── vlm_benchmark/                   # Zero-shot VLM retrieval pilot (incl. MiMo) via llama.cpp
├── scripts/
│   ├── train.sh                     # Convenience training launcher
│   └── test.sh                      # Convenience evaluation launcher
├── assets/                          # Figures and statistical plots
├── data/wideuav/                    # Expected local dataset directory (ignored by git)
└── runs/                            # Checkpoints, logs, and evaluation outputs (ignored by git)
```

## Installation

Python 3.10+ and a CUDA-enabled PyTorch installation are recommended.

```bash
pip install -r requirements.txt
```

## Data Layout

All paths in `configs/default.yaml` are resolved relative to the repository root:

```text
data/wideuav/
├── satellite/train/*.png
├── satellite/test/*.png
├── drone/<target_id>/<height>_<heading>.png
├── annotations/bboxes.json
├── annotations/include.json
└── splits/{train,val,test}.txt
```

UAV filenames follow `<height>_<heading>.png` (e.g., `150_45.png`), satellite filename stems correspond to target IDs, and `bboxes.json` maps `{target_id: {height: [x1, y1, x2, y2]}}`.

## Training and Standard Evaluation

Train UNISAG (`BBOX_LOSS_WEIGHT: 0.5`, `HEATMAP_LOSS_WEIGHT: 0.5` in `configs/default.yaml`):

```bash
bash scripts/train.sh
# or directly:
python src/train.py --config configs/default.yaml
```

Checkpoints and the resolved config are written to `runs/checkpoints/wideuav_unisag/`.

Evaluate a checkpoint under the default `exclude-included` (single-positive) candidate policy, or pass `--sampled-candidate-policy legacy` for inclusion-aware random sampling:

```bash
python src/test.py \
  --config configs/default.yaml \
  --checkpoint runs/checkpoints/wideuav_unisag/last.pth \
  --output-dir runs/eval
```

Outputs include `Recall@1/5/10`, oracle grounding `mIoU`, center distance error (`CDE`), retrieval-gated `uIoU`, `uAcc@25`, `uCDE`, and per-altitude/per-heading breakdowns. In retrieval-gated metrics, `uIoU` is set to zero whenever top-1 retrieval misses.

### Paper Main Results

| Setting | R@1 (%) | R@5 (%) | Oracle mIoU (%) | uIoU (%) | uAcc@25 (%) | uCDE (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UNISAG full (inclusion-aware) | 65.75 | 90.57 | 30.84 | 22.67 | 32.73 | 213.61 |
| UNISAG full (exact-pair, unchanged lists) | 61.38 | -- | 30.84 | 20.87 | -- | -- |
| UNISAG full (exact-pair, resampled lists) | 64.38 | 90.02 | -- | 22.27 | 32.31 | 213.96 |

## Additional Evaluation Suites

Beyond standard training and testing, this repository provides scripts for the robustness, scaling, transfer, diagnostic, and multimodal pilot evaluations described in the paper.

### 1. Exact-Pair vs. Inclusion-Aware Protocol (`src/eval/exact_pair.py`)

Re-scores saved `src/test.py` JSON outputs under both strict single-positive (`exact_pair`) and multi-tile covering (`inclusion_oracle`) acceptance rules without reloading checkpoints.

```bash
PYTHONPATH=src python -m eval.exact_pair \
  --inputs runs/eval/wideuav_unisag.json \
  --include-file data/wideuav/annotations/include.json \
  --output-dir runs/eval_exact_pair
```

### 2. Gallery-Size Scaling & Neighboring Tiles (`src/eval/gallery_scaling.py`)

Extracts normalized query/gallery features and paired-tile oracle boxes once, then scores nested random galleries (`100, 200, 400, 600, 1000, full`) and optional geographically neighboring `K`-tile galleries built from KML camera coordinates.

```bash
PYTHONPATH=src python -m eval.gallery_scaling extract \
  --config configs/default.yaml \
  --checkpoint runs/checkpoints/wideuav_unisag/last.pth \
  --output runs/features/unisag.pt

PYTHONPATH=src python -m eval.gallery_scaling score \
  --features runs/features/unisag.pt \
  --candidate-sizes 100 200 400 600 1000 full \
  --neighbor-size 100 \
  --kml-dir data/wideuav/kml \
  --output-dir runs/eval_gallery_scaling
```

![Gallery-size and crop-extent scaling curves](assets/figure_scaling_curves.png)

### 3. Satellite-Extent Crop Scaling (`src/eval/crop_scaling.py`)

Evaluates oracle grounding across satellite crop ratios (`0.4, 0.6, 0.8, 1.0`) and compares learned predictions directly against an altitude-conditioned center prior to separate context/detail effects from center-position bias.

```bash
PYTHONPATH=src python -m eval.crop_scaling \
  --config configs/default.yaml \
  --checkpoint runs/checkpoints/wideuav_unisag/last.pth \
  --ratios 0.4 0.6 0.8 1.0 \
  --output-dir runs/eval_crop_scaling
```

### 4. Fixed City Galleries, Selective Prediction & Box Diagnostics (`src/eval/fixed_city_gallery.py`)

Evaluates complete within-city galleries across 13 cities (37,248 queries over 1,165 query targets in the paper: **24.12%** micro / **24.55%** macro R@1; **6.21%** micro / **6.41%** macro uIoU). Also computes:
- **Selective prediction** ranked by top-1 minus top-2 similarity margin (`100% -> 24.12%`, `50% -> 33.27%`, `25% -> 45.33%`, `10% -> 62.93%` R@1).
- **Center vs. extent decomposition**, showing center localization dominates grounding error (replacing learned size with nominal extent raises uIoU from `6.21%` to `6.43%`, while oracle centers raise it to `19.22%`).

```bash
PYTHONPATH=src python -m eval.fixed_city_gallery \
  --features runs/features/unisag.pt \
  --kml-dir data/wideuav/city_kml \
  --city-csv data/wideuav/city_kml/city_lon_lat.txt \
  --satellite-dir data/wideuav/satellite/test \
  --output-dir runs/eval_fixed_city
```

### 5. Joint Failure Modes, Shortlist Headroom & Bootstrap CIs (`src/eval/failure_diagnostics.py`)

Computes the 2×2 retrieval × oracle-grounding outcome matrix (`IoU > 0.5`), conditional grounding accuracy on accepted vs. rejected retrievals, ideal top-K shortlist headroom (top-1 `22.67%`, top-5 `29.02%`, top-10 `30.02%`, oracle tile `30.84%` gated IoU), and target-cluster bootstrap 95% confidence intervals across one or more evaluation JSONs.

```bash
PYTHONPATH=src python -m eval.failure_diagnostics \
  --inputs runs/eval/wideuav_unisag.json \
  --output-dir runs/eval_diagnostics
```

### 6. Synthetic Weather, Seasonal & Illumination Shifts (`weather/`)

CPU-only, structure-preserving photometric perturbations (`rain`, `snow`, `fog`, `autumn`, `lowlight`, plus `spring`, `summer`, `winter`) blended at strength `0.65` without altering pixel coordinates, bounding boxes, altitude, or heading. See [weather/README.md](weather/README.md) for full options.

![Synthetic weather, seasonal, and illumination variants](assets/figure_weather_card.png)

| Query Appearance | R@1 (%) | R@5 (%) | Oracle mIoU (%) | Gated uIoU (%) |
| --- | ---: | ---: | ---: | ---: |
| Original | **65.75 ± 0.42** | **90.57 ± 0.21** | **30.84 ± 0.48** | **22.67 ± 0.43** |
| Rain | 62.34 ± 0.32 | 89.56 ± 0.20 | 29.39 ± 0.09 | 20.42 ± 0.15 |
| Snow | 60.57 ± 0.36 | 88.29 ± 0.18 | 29.53 ± 0.15 | 19.87 ± 0.27 |
| Fog | 62.56 ± 0.65 | 89.34 ± 0.38 | 30.16 ± 0.72 | 21.07 ± 0.66 |
| Autumn | 51.15 ± 1.34 | 80.40 ± 1.17 | 28.15 ± 0.59 | 16.60 ± 0.59 |
| Low light | 50.64 ± 2.43 | 82.60 ± 1.63 | 24.81 ± 0.95 | 14.18 ± 1.06 |

```bash
# Generate full perturbed test sets
bash weather/generate_all_test.sh --output runs/weather_query

# Evaluate a checkpoint on a generated scenario
python src/test.py \
  --config configs/default.yaml \
  --checkpoint runs/checkpoints/wideuav_unisag/last.pth \
  --drone-image-root runs/weather_query/rain \
  --output-dir runs/eval_weather/rain
```

### 7. Zero-Shot Transfer to Real SUES-200 UAV Queries (`src/eval/sues_transfer.py`)

Evaluates a WideUAV-trained checkpoint without fine-tuning on 93 real captured UAV queries from SUES-200 (`150 m` altitude, `45°`-quantized heading estimates) paired with wide-area Google Earth satellite tiles (reaching **30.11% R@1** and **17.52% mIoU** zero-shot vs. **24.55% R@1** and **19.36% mIoU** on the 13-city WideUAV subset).

```bash
PYTHONPATH=src python -m eval.sues_transfer \
  --config configs/default.yaml \
  --checkpoint runs/checkpoints/wideuav_unisag/last.pth \
  --sues-root data/sues200_transfer \
  --heading-file data/sues200_transfer/headings_45.json \
  --output-dir runs/eval_sues200
```

### 8. Zero-Shot VLM Retrieval Pilot (`vlm_benchmark/`)

Benchmarks six quantized off-the-shelf vision-language models via `llama.cpp` on a balanced 32-location pilot (one view per altitude × heading combination against frozen 100-tile galleries), ranking candidates by `log P("Yes") - log P("No")` at the first answer token on a single RTX 4090 GPU. Includes **MiMo-V2.6-Distill-Qwen 9B**, **InternVL3.5 30B-A3B**, **Qwen3-VL 32B**, **Qwen3.8 27B**, **Mistral Small3.2 24B**, and **Gemma 4 31B**. See [vlm_benchmark/README.md](vlm_benchmark/README.md) for setup and execution commands.

![Zero-shot VLM retrieval accuracy, GPU occupancy, and latency on the 32-location pilot](assets/figure_vlm_frontier32.png)

| Model | R@1 (%) | R@5 (%) | R@10 (%) | MRR | GPU-h / 1k | VRAM (GiB) | Median (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiMo-V2.6-Distill-Qwen 9B | 25.00 | 43.75 | 62.50 | 0.359 | **6.41** | **7.79** | **22.2** |
| InternVL3.5 30B-A3B | 12.50 | 46.88 | 62.50 | 0.287 | 8.29 | 21.51 | 29.5 |
| Qwen3-VL 32B | **34.38** | **78.12** | **100.00** | **0.526** | 9.15 | 28.52 | 33.4 |
| Qwen3.8 27B | **34.38** | 59.38 | 81.25 | 0.482 | 13.26 | 21.13 | 45.5 |
| Mistral Small3.2 24B | 21.88 | 43.75 | 68.75 | 0.349 | 14.60 | 19.84 | 51.1 |
| Gemma 4 31B | 28.12 | 62.50 | 81.25 | 0.459 | 16.55 | 26.67 | 59.7 |
| UNISAG (FP32, task-trained) | 65.62 | 93.75 | 93.75 | 0.761 | -- | -- | -- |

MiMo-V2.6-Distill-Qwen 9B achieves the lowest compute cost (`6.41 GPU-h/1k`), peak memory (`7.79 GiB`), and median latency (`22.2 s/query`), while Qwen3-VL 32B and Qwen3.8 27B reach the highest VLM R@1 (`34.38%`). By comparison, the task-trained UNISAG model achieves `65.62%` R@1 on the same 32 queries.

```bash
# Run the VLM pilot (including MiMo)
bash vlm_benchmark/run_frontier32.sh
bash vlm_benchmark/run_mimo_frontier32.sh

# Regenerate the accuracy-vs-compute and latency plot
python vlm_benchmark/plot_vlm_frontier32.py --root . --output runs/vlm_frontier32
```

## License and Citation

Please comply with the respective licenses of SigLIP2, PyTorch, `llama.cpp`, the evaluated VLM weights, and underlying imagery sources. When using WideUAV or UNISAG in research, please cite the paper:

```bibtex
@article{wideuav2026,
  title   = {WideUAV: Cross-View Satellite-Tile Retrieval and Target-Extent Grounding},
  author  = {Anonymous Authors},
  year    = {2026}
}
```
