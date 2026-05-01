# Current Results

## Summary

Several iterations were evaluated. The strongest final result came from:

1. a rebuilt SVG-based reference bank
2. visible and hidden render variants
3. 2D in-plane rotation variants
4. DINOv2 retrieval over that bank

## Overall Metrics

### Earlier Improved Classical Baseline

- `top1_accuracy = 0.2520`
- `top2_accuracy = 0.2992`
- `top5_accuracy = 0.3661`
- `mrr = 0.2934`
- `view_accuracy = 0.3287`

### Earlier DINOv2 Retrieval on the Old Bank

- `top1_accuracy = 0.2520`
- `top2_accuracy = 0.3425`
- `top5_accuracy = 0.4705`
- `mrr = 0.3322`
- `view_accuracy = 0.2913`

### Classical Baseline on the Final SVG + Rotation Bank

- `top1_accuracy = 0.4606`
- `top2_accuracy = 0.5138`
- `top5_accuracy = 0.5827`
- `mrr = 0.5062`
- `view_accuracy = 0.3524`

### Final DINOv2 Retrieval on the SVG + Rotation Bank

- `top1_accuracy = 0.5571`
- `top2_accuracy = 0.6634`
- `top5_accuracy = 0.7657`
- `mrr = 0.6383`
- `view_accuracy = 0.3425`

## Interpretation

Main conclusion:

- the biggest gains came from improving the reference bank, not from changing the retrieval model alone
- once the rendered reference bank became a better match to the query distribution, both methods improved substantially
- on that same final bank, DINOv2 remained the stronger retrieval model

Compared with the earlier DINOv2 run:

- `top1_accuracy`: `0.2520 -> 0.5571`
- `top2_accuracy`: `0.3425 -> 0.6634`
- `top5_accuracy`: `0.4705 -> 0.7657`
- `mrr`: `0.3322 -> 0.6383`

This is the clearest evidence in the project that reference-bank fidelity was the main bottleneck.

Compared on the same final bank:

- DINO `top1_accuracy`: `0.5571` vs classical `0.4606`
- DINO `top2_accuracy`: `0.6634` vs classical `0.5138`
- DINO `top5_accuracy`: `0.7657` vs classical `0.5827`
- DINO `mrr`: `0.6383` vs classical `0.5062`
- classical `view_accuracy` is slightly higher: `0.3524` vs `0.3425`

## Main Lessons

1. A simple baseline was the right starting point.
   - it exposed rendering and view-bank issues that would have been hard to diagnose inside a more complex model

2. The main bottleneck was the render bank.
   - once the bank was improved with SVG-based rendering and 2D rotation variants, retrieval quality increased sharply

3. DINOv2 was the right final retrieval model for this setup.
   - the main gains first came from giving the model better candidates
   - once both methods were run on the same final bank, DINOv2 still outperformed the classical baseline on the main retrieval metrics

## Final Selected Artifact

The current best submission artifact is:
- `artifacts/predictions/dino_svg_both_rot_solution.json`

It is paired with:
- `artifacts/predictions/dino_svg_both_rot_bonus_projection.json`

This is the version that should be used for the current hand-in.
