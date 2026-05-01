# Current Hand-In State

This repository contains a complete end-to-end pipeline and a packaged hand-in candidate based on the strongest DINOv2 retrieval run.

## Included Approach

The current hand-in uses:
- rendered reference bank from the provided STEP files
- SVG-based visible and hidden render variants
- 2D in-plane rotation variants
- DINOv2 retrieval over that reference bank
- bonus projection output from the predicted best-matching render

## Included Files

Packaged under `artifacts/handin/current/`:

- `solution.json`
  - required submission file
  - predicted STEP file per PNG

- `bonus_projection.json`
  - optional bonus file
  - predicted STEP file and projection per PNG

- `CURRENT_RESULTS.md`
  - concise metric summary and interpretation

- `KNOWN_ISSUES_AND_NEXT_STEPS.md`
  - current limitations and likely future improvements

- `WORKLOG.md`
  - compact log of the approach taken so far

## Why This Version

This version was selected because:
- it is the best result obtained so far
- it substantially outperforms the earlier baselines
- after rerunning the classical baseline on the same final SVG-based reference bank, DINOv2 still remained clearly stronger on the main retrieval metrics

Final metrics:
- `top1_accuracy = 0.5571`
- `top2_accuracy = 0.6634`
- `top5_accuracy = 0.7657`
- `mrr = 0.6383`
- `view_accuracy = 0.3425`

Same-bank classical comparison:
- `top1_accuracy = 0.4606`
- `top2_accuracy = 0.5138`
- `top5_accuracy = 0.5827`
- `mrr = 0.5062`
- `view_accuracy = 0.3524`

This is the version that should be handed in.
