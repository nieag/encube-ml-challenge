# Current Hand-In State

This repository currently has a complete end-to-end pipeline and a packaged hand-in candidate based on the DINOv2 retrieval run.

## Included Approach

The current hand-in is based on:
- rendered reference bank from the provided STEP files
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
- it matches the classical baseline on `top1_accuracy`
- it improves `top2_accuracy`
- it improves `top5_accuracy`
- it improves `mrr`

That makes it the stronger retrieval result overall in the current setup.
