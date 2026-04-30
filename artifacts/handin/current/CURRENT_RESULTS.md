# Current Results

## Summary

Two approaches were evaluated on the rebuilt render bank:

1. classical image-matching baseline
2. DINOv2 retrieval over the same reference bank

The two methods have the same final `top1_accuracy`, but DINOv2 improves ranking quality meaningfully.

## Overall Metrics

### Classical Baseline

- `top1_accuracy = 0.2520`
- `top2_accuracy = 0.2992`
- `top5_accuracy = 0.3661`
- `mrr = 0.2934`
- `view_accuracy = 0.3287`

### DINOv2 Retrieval

- `top1_accuracy = 0.2520`
- `top2_accuracy = 0.3425`
- `top5_accuracy = 0.4705`
- `mrr = 0.3322`
- `view_accuracy = 0.2913`

## Interpretation

The main conclusion is:

- DINOv2 does not improve final rank-1 accuracy over the classical baseline
- but it does improve retrieval quality substantially

This shows up most clearly in:
- `top2_accuracy`
- `top5_accuracy`
- `mrr`

That suggests the DINO embedding is better at retrieving the correct candidate neighborhood, but final rank-1 accuracy is still limited by the fidelity of the render bank.

## View-Dependent Behavior

The two methods fail differently.

### Classical Baseline

The classical approach is strongest on:
- `left`
- `right`
- `top`
- `bottom`

It is much weaker on:
- `front`
- `back`
- `iso`
- `section_aa`

### DINOv2

DINOv2 improves most on:
- `iso`
- `front`
- `back`
- `section_aa`

But it is weaker than the classical method on:
- `left`
- `right`

## Key Takeaway

The current bottleneck is no longer just the retrieval model.

The evidence points to a remaining mismatch between the rendered reference bank and the query images:
- some cases appear to have in-plane 2D orientation mismatch
- some cases appear to need cleaner visible-edge rendering
- some cases are simply hard fine-grained retrieval problems between similar parts

That is why DINOv2 improves ranking quality without improving top-1.

## Selected Final Artifact

For the current hand-in state, the DINOv2 output is the better candidate to package:
- same `top1_accuracy` as the classical baseline
- better `top2_accuracy`
- better `top5_accuracy`
- better `mrr`

This makes it the stronger retrieval result overall, even though its `view_accuracy` is slightly lower.
