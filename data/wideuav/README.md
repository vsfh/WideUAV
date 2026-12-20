# WideUAV Data Directory

Place the WideUAV dataset files in this directory. All configuration entries in `configs/default.yaml` resolve relative to the repository root:

- `satellite/train/` — Training satellite tiles named by target ID (e.g., `0000.png`)
- `satellite/test/` — Test satellite tiles
- `drone/<target_id>/` — UAV query images named `<height>_<heading>.png` (e.g., `150_45.png`)
- `annotations/bboxes.json` — Target bounding boxes `{target_id: {height: [x1, y1, x2, y2]}}`
- `annotations/include.json` — Directed mapping of covering satellite tiles per target ID
- `splits/train.txt`, `val.txt`, `test.txt` — Target-ID-disjoint split files

Raw imagery, caches, and model weights are excluded from git tracking.
