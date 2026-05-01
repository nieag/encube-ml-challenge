# STEP Match Log

## Problem Framing

The task is to match each PNG in `rendered_views/` to the correct STEP file in `step_files/`.

I treated this as a retrieval problem:
- query: 2D line drawing
- candidate set: 184 known STEP files
- output: nearest matching STEP file

An alternative would have been to try a more direct image-to-STEP matching setup, for example by learning from raw STEP structure or tokenized STEP text without rendering.
I did not start there because it felt like a weaker first approach:
- it adds cross-modal modeling complexity immediately
- it is harder to debug
- it makes it harder to tell whether failures come from representation, rendering assumptions, or the model itself

Rendering the STEP files into an image bank first gives a much cleaner retrieval setup.

## Phase 1: Classical Baseline

I started with a simple image-matching baseline rather than a learned model.

Reasoning:
- establish a working end-to-end pipeline quickly
- validate the bridge from STEP to image space
- get an interpretable lower bound
- debug rendering and preprocessing before adding a stronger model

### Baseline Setup

Reference bank:
- render each STEP file into `front`, `back`, `top`, `bottom`, `left`, `right`, `iso`

Preprocessing:
- grayscale
- threshold white background
- crop to foreground
- center on square canvas
- resize
- edge map

Features:
- foreground occupancy
- edge density
- Hu moments
- projection histograms
- contour descriptors

Scoring:
- cosine similarity over handcrafted features
- Chamfer-like edge distance

### Initial Result

The first full classical run was weak:

- `top1_accuracy = 0.1122`
- `top2_accuracy = 0.1437`
- `top5_accuracy = 0.1890`
- `view_accuracy = 0.1693`

This was enough to show that the baseline was useful as a diagnostic, but not strong enough as a final method.

### Selected Metrics

The main metrics used throughout the project are:

- `top1_accuracy`
  - the main task metric
  - measures whether the correct STEP file is ranked first

- `top2_accuracy` and `top5_accuracy`
  - useful retrieval metrics for understanding whether the correct part is at least in the right neighborhood
  - especially useful when comparing a weaker baseline to a stronger retrieval model

- `view_accuracy`
  - measures whether the predicted projection matches the labeled projection
  - this is useful because some failures come from view mismatch rather than part mismatch

- `true_step_view_top1`, `true_step_view_top2`, `true_step_view_mrr`
  - used only in the renderer/view benchmark as a diagnostic/debug metric
  - these isolate the question: if the correct STEP is known, does the query match the correct rendered view of that STEP?
  - this was important for separating render-bank problems from retrieval problems

These metrics were chosen because they cover both:
- final task quality: correct STEP retrieval
- pipeline diagnosis: whether errors come from view alignment or from cross-part matching

## Phase 2: Rendering Validation and Fixes

The classical baseline made it clear that the main issue was not only the matcher. The render bank itself needed work.

### What Was Added

To debug the render bank, I added:
- benchmark subset evaluation
- true-step view benchmark
- visual comparison sheets
- sample manifests with exact STEP paths

### Main Findings

1. The original view convention was misaligned with the dataset.
   - I added a better global preset: `aligned_v1`

2. Some STEP files contain multiple imported shapes, and the renderer originally used only the first one.
   - this was fixed by combining all imported shapes before rendering

These fixes improved the subset true-step view benchmark materially.

Before multi-shape fix:
- `true_step_view_top1 = 0.2500`
- `true_step_view_top2 = 0.3750`
- `true_step_view_mrr = 0.4254`

After multi-shape fix:
- `true_step_view_top1 = 0.4167`
- `true_step_view_top2 = 0.5417`
- `true_step_view_mrr = 0.5456`

### Current Renderer Status

What is fixed:
- better global view convention
- multi-part STEP handling
- more robust reference rendering

What is still approximate:
- rendered views are projected edge drawings, not full drafting-style views
- hidden-line handling is limited
- `section_aa` is not implemented

## Phase 3: DINOv2 Retrieval

Once the render bank was no longer obviously broken, the next step was to replace the handcrafted similarity with a stronger image representation.

The DINOv2 setup now:
- encodes rendered references into embeddings
- encodes query PNGs into embeddings
- retrieves nearest neighbors by cosine similarity
- writes predictions, contender details, and metrics

This keeps the same retrieval setup as the classical baseline, but swaps in a modern pretrained image encoder.

## Current Status

We now have:

1. a working classical baseline
2. a substantially improved render bank
3. a DINOv2 retrieval path ready to evaluate

## Bonus Output

The bonus task of predicting the render angle or view should largely come for free from the retrieval setup.

Both the classical baseline and the DINO retrieval path already identify:
- the predicted STEP file
- the best matching rendered view

So the natural bonus output is a second submission file that includes:
- `step_file`
- `predicted_view`

If we later use rotation-jittered reference renders, this can be extended to a slightly finer-grained angle estimate as well.

## Next Step

The next milestone is:
- finish the rebuilt full reference bank
- run DINOv2 retrieval on it
- compare DINOv2 against the classical baseline on the same metrics
