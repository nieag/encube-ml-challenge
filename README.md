# STEP-to-PNG Matching

This repository contains a complete pipeline for matching engineering drawing PNGs to their source STEP files.

The final selected approach is:
- render a multi-view reference bank from the STEP files
- augment that bank with SVG visible/hidden variants and 2D in-plane rotations
- retrieve against that bank with DINOv2 embeddings

## Result

Best current evaluation:
- `top1_accuracy = 0.5571`
- `top2_accuracy = 0.6634`
- `top5_accuracy = 0.7657`
- `mrr = 0.6383`
- `view_accuracy = 0.3425`

## Repository Layout

- [src/step_match](src/step_match): core pipeline code
- [tests](tests): test suite
- [artifacts/handin/current](artifacts/handin/current): packaged current hand-in
- [CURRENT_RESULTS.md](CURRENT_RESULTS.md): concise metric summary
- [WORKLOG.md](WORKLOG.md): approach log
- [KNOWN_ISSUES_AND_NEXT_STEPS.md](KNOWN_ISSUES_AND_NEXT_STEPS.md): limitations and follow-ups
- [CHALLENGE.md](CHALLENGE.md): original challenge brief

## Setup

```bash
uv sync
```

## Main Commands

Build a reference bank:

```bash
uv run step-match prepare-reference \
  --step-dir step_files \
  --output-dir artifacts/reference_renders_svg_both_rot \
  --view-preset aligned_v1 \
  --render-modes svg_visible svg_hidden \
  --image-size 256 \
  --inplane-rotations 0 90 180 270 \
  --jobs 8 \
  --per-render-timeout-sec 20
```

Run DINOv2 retrieval:

```bash
uv run step-match predict-dino \
  --reference-dir artifacts/reference_renders_svg_both_rot \
  --reference-archive artifacts/features/dino_reference_embeddings_svg_both_rot.npz \
  --png-dir rendered_views \
  --ground-truth ground_truth.json \
  --output artifacts/predictions/dino_svg_both_rot_solution.json \
  --bonus-output artifacts/predictions/dino_svg_both_rot_bonus_projection.json \
  --details-output artifacts/predictions/dino_svg_both_rot_details.json \
  --metrics-output artifacts/predictions/dino_svg_both_rot_metrics.json
```

Run the classical baseline:

```bash
uv run step-match evaluate-baseline \
  --reference-dir artifacts/reference_renders_svg_both_rot \
  --png-dir rendered_views \
  --ground-truth ground_truth.json \
  --output artifacts/predictions/baseline_svg_both_rot_solution.json \
  --bonus-output artifacts/predictions/baseline_svg_both_rot_bonus_projection.json \
  --details-output artifacts/predictions/baseline_svg_both_rot_details.json \
  --metrics-output artifacts/predictions/baseline_svg_both_rot_metrics.json
```

## Current Hand-In

The packaged submission candidate is:
- [solution.json](artifacts/handin/current/solution.json)
- [bonus_projection.json](artifacts/handin/current/bonus_projection.json)

The required deliverable from the challenge is `solution.json`. The bonus projection file is optional.
