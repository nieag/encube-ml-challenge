# Current Results

## Summary

Multiple iterations were evaluated, but the strongest final result came from:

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

### Final DINOv2 Retrieval on the SVG + Rotation Bank

- `top1_accuracy = 0.5571`
- `top2_accuracy = 0.6634`
- `top5_accuracy = 0.7657`
- `mrr = 0.6383`
- `view_accuracy = 0.3425`

## Interpretation

The main conclusion is:

- the biggest gains came from improving the reference bank, not from changing the retrieval model alone
- once the rendered reference bank became a better match to the query distribution, DINOv2 performance improved dramatically

Compared with the earlier DINOv2 run:

- `top1_accuracy`: `0.2520 -> 0.5571`
- `top2_accuracy`: `0.3425 -> 0.6634`
- `top5_accuracy`: `0.4705 -> 0.7657`
- `mrr`: `0.3322 -> 0.6383`

This is the clearest evidence in the project that the reference-bank fidelity was the main bottleneck.

## Main Lessons

1. A simple baseline was still the right starting point.
   - it exposed rendering and view-bank issues that would have been hard to diagnose inside a more complex model

2. The main bottleneck was the render bank.
   - once the bank was improved with SVG-based rendering and 2D rotation variants, retrieval quality increased sharply

3. DINOv2 was a good final retrieval model.
   - the main gains did not come from replacing the model
   - they came from giving the model better candidates

## Final Selected Artifact

The current best submission artifact is:
- `artifacts/predictions/dino_svg_both_rot_solution.json`

It is paired with:
- `artifacts/predictions/dino_svg_both_rot_bonus_projection.json`

This is the version that should be used for the current hand-in.
