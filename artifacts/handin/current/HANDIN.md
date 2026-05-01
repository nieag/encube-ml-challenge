# Current Hand-In State

This repository currently has a complete end-to-end pipeline and a packaged hand-in candidate based on the strongest DINOv2 retrieval run.

## Included Approach

The current hand-in is based on:
- rendered reference bank from the provided STEP files
- SVG-based visible and hidden render variants
- 2D in-plane rotation variants
- DINOv2 retrieval over that reference bank
- bonus projection output from the predicted best-matching render

## Included Files

Packaged under `artifacts/handin/current/`:

- `solution.json`
  - predicted STEP file per PNG

- `bonus_projection.json`
  - predicted STEP file and projection per PNG

- `CURRENT_RESULTS.md`
  - concise metric summary and interpretation

- `KNOWN_ISSUES_AND_NEXT_STEPS.md`
  - current limitations and likely future improvements

- `WORKLOG.md`
  - compact log of the approach taken so far

## Why This Version

The DINOv2 result was selected as the current hand-in candidate because:
- it is the best result obtained so far
- it substantially outperforms the earlier classical and DINO baselines

Final metrics:
- `top1_accuracy = 0.5571`
- `top2_accuracy = 0.6634`
- `top5_accuracy = 0.7657`
- `mrr = 0.6383`
- `view_accuracy = 0.3425`

That makes it the strongest current hand-in artifact.
