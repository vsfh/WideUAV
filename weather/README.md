# Synthetic Weather, Seasonal, and Illumination Shifts

CPU-only, structure-preserving photometric perturbations for evaluating WideUAV robustness without modifying image coordinates, bounding boxes, altitude, or heading metadata.

## Supported Scenarios

| Scenario | Description |
| --- | --- |
| `rain` | Overcast exposure, cooler tone, translucent rain streaks |
| `snow` | Cooler tone with near/far falling snow particles |
| `fog` | Smoothly varying transmission field and atmospheric scattering |
| `autumn` | Shifts textured vegetation candidates toward ochre/autumn hues |
| `lowlight` | Reduced exposure in linear light space with mild sensor noise |
| `spring` | Shifts vegetation candidates toward brighter green |
| `summer` | Shifts vegetation candidates toward denser deep green |
| `winter` | Desaturates foliage with a subtle cool tint |

By default, the five evaluation scenarios (`rain`, `snow`, `fog`, `autumn`, `lowlight`) are generated at blend strength `0.65` with seed `43`.

## Usage

Preview a small subset:

```bash
python -m weather.generate --limit 400 --output runs/weather_preview
```

Generate the full test split (448,640 images across five scenarios, ~60-65 GiB):

```bash
bash weather/generate_all_test.sh --output runs/weather_query
```

Dry run (count queries and verify paths without writing images):

```bash
bash weather/generate_all_test.sh --dry-run
```

Evaluate a trained checkpoint on a generated scenario by overriding `--drone-image-root`:

```bash
python src/test.py \
  --config configs/default.yaml \
  --checkpoint runs/checkpoints/wideuav_unisag/last.pth \
  --drone-image-root runs/weather_query/rain \
  --output-dir runs/eval_weather/rain
```

Run unit tests:

```bash
pytest weather/test_weather.py -q
```
