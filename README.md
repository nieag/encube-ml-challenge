# STEP ↔ PNG Matching Challenge

## Background

You are given a set of STEP (CAD) files and a set of rendered PNG images.
Each PNG is a 2D orthographic or isometric projection of exactly one STEP file.
The STEP files are random samples from the [ABC Dataset](https://deep-geometry.github.io/abc-dataset/).

## Examples

A rendered PNG (2D projection):

![Example rendering](images/example_rendering.png)

The corresponding STEP file opened in FreeCAD:

![Example STEP file](images/example_step.png)

## Task

Match each PNG in `rendered_views/` to the STEP file in `step_files/` that
it was rendered from.

**Key facts:**
- Each PNG is one view of one STEP file.
- One STEP file can map to **many** PNGs (different views and rendering styles).
- Every STEP file has at least one corresponding PNG.
- The PNGs vary in view angle, zoom, offset, line weight, resolution,
  background color, and whether hidden lines are shown.
- The only projections used are: **front**, **back**, **top**, **bottom**,
  **right**, **left**, **iso** (isometric), and **section_aa** (cross-section).
  No other view angles are used.
- The cross-section (section_aa) is cut along the Y axis at the position
  that intersects the most features, then projected looking along -Y.

## Approach

Use whatever technology you like — geometry-based methods, classic computer
vision, a trained model, or any combination. There is no single "right"
approach. We are not looking for 100% accuracy; this challenge is primarily
a way for us to understand how you think about the problem, what trade-offs
you consider, and how you validate your results.

If you want to generate additional training data, the STEP files come from
the ABC Dataset and more can be downloaded from there.

## Ground Truth

`ground_truth.json` contains an array of objects, one per PNG, with the
correct STEP file mapping and the full set of rendering parameters used to
generate it:

```json
{
    "png_filename": "a1b2c3d4.png",
    "step_file": "part_001.step",
    "view_name": "iso",
    "scale": 0.48,
    "offset_x_frac": -0.03,
    "offset_y_frac": -0.01,
    "line_weight_mult": 1.45,
    "hidden_lines_included": true,
    "dpi": 265,
    "background_color": "white",
    "line_color": "#0d0d0d",
    "canvas_size": 1736
}
```

You can use this to understand the transformations applied, generate more
examples, or validate your approach on a subset before running on the full set.

## Deliverable

Provide **one** of the following:

### Option A: `solution.json`

A JSON object mapping each PNG filename (without path) to the STEP filename
(without path) it was rendered from:

```json
{
    "a1b2c3d4.png": "part_001.step",
    "e5f6a7b8.png": "part_002.step"
}
```

### Option B: A Python script

A script that reads the `step_files/` and `rendered_views/` directories and
produces `solution.json` automatically.

## Evaluation

Please spend no more than 5 hours on this. We don't care too much about accuracy. We care about your methodology, reasoning,
and how you communicate your approach.

**Bonus points:** predict which projection of the STEP file yielded each PNG.

Good luck!
