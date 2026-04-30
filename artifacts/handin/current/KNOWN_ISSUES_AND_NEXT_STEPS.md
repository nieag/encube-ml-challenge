# Known Issues and Next Steps

## Known Issues

### 1. Render-Bank Fidelity

The main remaining issue is that the rendered reference bank is still only an approximation of the query distribution.

Likely causes:
- residual mismatch in view convention
- in-plane 2D orientation mismatch on some projections
- too much or too little visible detail in some renders
- lack of faithful hidden-line behavior

### 2. `section_aa` Is Not Implemented

`section_aa` is currently unsupported in the reference renderer.

This affects a known subset of the data and likely contributes to the remaining accuracy ceiling.

### 3. View-Specific Ambiguity

Some projection pairs remain visibly ambiguous:
- `top` vs `bottom`
- `left` vs `right`

This appears both in the metrics and in the visual case-pack inspection.

### 4. Fine-Grained Similar Parts

Even when the correct render bank candidate is plausible, retrieval remains difficult for visually similar parts.

This is where DINOv2 helps more than the classical baseline, but not enough to improve final top-1.

## Most Likely Next Improvements

If more work is done later, the most promising next changes are:

1. **2D rotation variants in the render bank**
   - simple to add
   - directly targets in-plane orientation mismatch

2. **Cleaner render style / visible-edge rendering**
   - likely important for cases where the bank looks too cluttered compared with the query

3. **`section_aa` rendering**
   - targeted improvement for the unsupported section subset

## What I Would Not Prioritize Next

- more global CAD orientation tweaking
- more prediction-side complexity

The current evidence suggests the next gains are more likely to come from improving the reference bank than from adding a more complex ranking stack.
