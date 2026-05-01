Run PCA to algin in plane oreintation

Mention that we could just cluster the queries and then match clusters to the step

Add some oreintation invariant features, radial projection, fourier magnitue spectrum etc.

Chek per view accuracy

    section_aa?

1. More aggressive binarization
Make both query and reference as sparse and binary as possible before any comparison. If your current preprocessing still has grey pixels or anti-aliased edges, threshold more aggressively. The goal is to reduce both to pure black lines on white — removing any renderer-specific style signal entirely.
2. Render with hidden lines on
The ground truth shows some queries have hidden_lines_included: true. If your reference renders don't include hidden lines, those queries will never match well regardless of view angle. Rendering two versions of each view — with and without hidden lines — doubles your bank but likely gives a meaningful accuracy lift.
3. Canny on both sides
Run Canny edge detection on both the query PNGs and your reference renders before computing any similarity. This is what the SHREC2023 paper did explicitly. It normalizes line weight, DPI, and anti-aliasing differences into a single sparse edge representation that's much more style-invariant.
4. Distance transform normalization
Instead of comparing binary edge images directly, compute the distance transform of each edge image before matching. This makes the comparison softer — nearby edges contribute to the score rather than requiring exact pixel alignment. Very cheap to compute with scipy, and directly addresses small misalignments from style differences.
The order matters — I'd do 1 and 3 together first since they're essentially free, then add hidden lines, then distance transform if you still have headroom.a