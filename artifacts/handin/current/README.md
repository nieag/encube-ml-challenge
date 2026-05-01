# STEP-to-PNG Matching

This repository contains a complete pipeline for matching engineering drawing PNGs to their source STEP files.

The final selected approach is:
- render a multi-view reference bank from the STEP files
- augment that bank with SVG visible/hidden variants and 2D in-plane rotations
- retrieve against that bank with DINOv2 embeddings

## Problem Understanding

Each PNG is a 2D projection of exactly one STEP file. The task is therefore not only image retrieval, but also building a reference representation from 3D CAD that is faithful enough to compare against the query distribution.

My main assumptions were:
- every query corresponds to exactly one STEP file
- rendering mismatch would be a major source of error
- a simple baseline would be the fastest way to validate the overall approach before using a stronger retrieval model

## Approach

The work was done in three stages:

1. **Classical baseline**
   - Render a reference bank from the STEP files
   - Preprocess both queries and references into normalized binary/edge images
   - Compare them using handcrafted image features plus an edge-based Chamfer penalty

2. **Reference-bank improvements**
   - Fix incomplete multi-part STEP rendering
   - Improve view alignment
   - Replace the crude wireframe-style bank with SVG-based visible/hidden render variants
   - Add 2D in-plane rotations to account for orientation mismatch

3. **Final retrieval model**
   - Encode rendered references and queries with DINOv2
   - Retrieve by cosine similarity
   - Collapse image-level matches back to STEP-level predictions

Alternatives considered:
- direct multiclass prediction from PNG to STEP ID
- direct classical retrieval only
- direct image-to-STEP / image-to-3D matching without a rendered reference bank
- more handcrafted orientation-invariant features
- more complex reranking

I did not choose direct PNG-to-STEP prediction as the starting point because the problem structure already provides a candidate bank of known STEP files, and the available labeled data is relatively small for training a robust classifier over all STEP identities. A retrieval setup was a better fit for the task and much easier to debug.

I did not prioritize prediction-side complexity, because the biggest gains came from improving the reference bank itself.

## Evaluation Setup

There was no train/validation/test split in the usual supervised-learning sense. Instead, I used:

- a labeled validation/debug subset from `ground_truth.json` to diagnose renderer and view-bank issues
- full-dataset evaluation for the final comparisons

Main metrics:
- `top1_accuracy`: whether the correct STEP file is ranked first
- `top2_accuracy` and `top5_accuracy`: whether the correct STEP is at least in the top candidate set
- `mrr`: how high the correct STEP tends to appear in the ranking on average
- `view_accuracy`: whether the predicted projection matches the labeled projection
- true-step view benchmark: a diagnostic/debug metric used only during renderer validation; it measures whether a query aligns with the correct rendered view when the correct STEP is fixed

This evaluation setup was important because it separated two failure modes:
- poor retrieval
- poor reference-bank fidelity

## Best Result

Best current evaluation:
- `top1_accuracy = 0.5571`
- `top2_accuracy = 0.6634`
- `top5_accuracy = 0.7657`
- `mrr = 0.6383`
- `view_accuracy = 0.3425`

For reference, the classical baseline on the same final reference bank reached:
- `top1_accuracy = 0.4606`
- `top2_accuracy = 0.5138`
- `top5_accuracy = 0.5827`
- `mrr = 0.5062`
- `view_accuracy = 0.3524`

## Interpretation

The most important result is that improving the reference bank helped both methods substantially, and DINOv2 still remained clearly stronger than the classical baseline on the same final bank.

That leads to two conclusions:
- the main bottleneck was reference-bank fidelity, not just the choice of retrieval model
- once the rendered bank became a much better match to the query distribution, a pretrained image encoder was the strongest final method

## Limitations

Current limitations:
- `section_aa` is not specially modeled
- hidden-line rendering is not uniformly good across all geometries
- some residual projection ambiguity remains, especially in a few view pairs
- the rendered reference bank is still only an approximation of the unknown original rendering process

## What I Would Do Next

If I continued, the next focused steps would be:

1. improve or explicitly model `section_aa`
2. tune visible and hidden render styling separately instead of sharing one global setup
3. test a lightweight reranker on top of DINO top-k candidates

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

Build the reference bank:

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

Note:
- a small number of STEP/view combinations can hang in the SVG export path
- the `--per-render-timeout-sec` flag is there to keep the run moving
- when SVG rendering fails or times out, the pipeline falls back to a wireframe render for that item instead of aborting the full batch
- progress can also look temporarily stalled because rendering is parallelized per STEP file rather than per image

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

The required challenge deliverable is `solution.json`. The bonus projection file is optional.
