# Brief R5 — Where can differentiable interpolation avoid work?

Status (2026-12-16) — Proposed experiments. Sections C and E include Phase 2C and
Phase 2A review observations respectively. Track results in `docs/research/R5-interpolation-efficiency.md` using the
[research template](../_template.md). Keep the [CPU baseline](../../decisions/0015-cpu-interpolation.md)
until comparisons justify changes.

## Evidence so far

**Measured workload.** One [M-CRIB run](../../knowledge/samseg-runs.md) had 1,953,380
masked-in voxels in a 158 × 177 × 148 image crop. The mesh connectivity stayed fixed between
the recorded endpoints. The crop and the atlas template grid use different coordinates.

**Measured raster timings.** With reused outputs on the adult atlas, the
[CUDA measurements](../../knowledge/rasteriser-cuda.md#public-python-timings-2026-12-15)
give median float32 times of 5.279 ms for rasterisation and 5.484 ms for setup plus
rasterisation. Neither timing includes interpolation, a cost or its backward pass.

**Measured reduced route (2026-12-16).** On a real 7-class samseg snapshot, a reduced SAMSEG
kernel on the existing CUDA raster took 8.4 ms per evaluation in float32 against 13.2 ms for
the generic chain, and 20.8 against 70.4 ms with 44 synthetic classes. The CUDA prototype took
11.4–12.9 and 23.8 ms. Rasterising the whole grid was 4.2 ms of each tetvox evaluation, with
half the image masked out. See the
[benchmark](../../knowledge/samseg-data-term-benchmark.md). On CUDA, the fused route with
internal rasterisation and mask-aware rasterisation remain unmeasured. The
[native CPU follow-up](../../knowledge/samseg-data-term-benchmark.md#native-cpu-operation)
measured the fused route at 39–41 ms in float64 for the seven-class snapshot and
83–116 ms for the 44-class synthetic workload.

**Verified mathematics.** The [pilot tests](../../../tests/test_interpolation.py) check
the generic gradient against finite differences and the SAMSEG vertex-likelihood formula.
This establishes a correctness reference for comparing implementations.

## Derived estimates

The M-CRIB mask occupies 47.2% of the crop. The other 52.8% includes any unowned voxels.
Only owned voxels outside the mask represent potentially avoidable interpolation. Measure
that intersection on a common grid before attributing any saving to masking.

For a dense 256³ grid, one int32 or float32 component takes 64 MiB. The following is
storage arithmetic for the generic position-gradient path.

| Buffer | 8 channels | 16 channels | 44 channels |
|---|---:|---:|---:|
| Simplex IDs | 64 | 64 | 64 |
| Stored barycentrics | 192 | 192 | 192 |
| Field | 512 | 1,024 | 2,816 |
| Field gradient | 512 | 1,024 | 2,816 |
| Reduced barycentric gradient | 192 | 192 | 192 |
| **Sum if all live together (MiB)** | **1,472** | **2,496** | **6,080** |

The sum excludes likelihoods, mesh and setup, moments, masks, outputs and scratch buffers.
Lifetimes and reuse determine peak memory. Measure peak allocation and memory traffic separately.

## Experiments to run

Treat proposed speedups as hypotheses. Record when an alternative loses as well as
when it wins. Start with one change at a time.

### A. Mask placement

Compare identical active sets `image_mask & (simplex_id >= 0)` and the same summed objective.

| Candidate | Work it could avoid | Costs to include |
|---|---|---|
| Dense field, mask in cost (baseline) | Inactive cost evaluations and zero-gradient updates | Interpolation of every owned sample and full field writes |
| Dense IDs with inactive entries set to −1 | Vertex gathers and arithmetic at inactive samples | Copying or updating IDs, scanning the grid and writing dense outputs |
| Caller gathers compact samples | Full-size channel fields and downstream scans | Index construction, gathering IDs, weights and voxel data, any mapping back to the grid |
| Early mask in a later fused kernel | Inactive likelihood and attribute work | Mask reads, divergent execution and remaining row traversal |

For a fixed image mask, cache only its indices and unchanged voxel data. Refresh owners and
weights after each geometry change and recheck ownership at those indices. Preserve the
original raster for other consumers. Compare fixed and changing masks, clustered and scattered
patterns, empty and full masks, and intermediate densities including 47.2%. Label synthetic
masks explicitly. Report the density ranges where each approach wins on each backend.

The first three candidates use a dense raster. Consider masking during rasterisation only
if profiling identifies substantial avoidable raster work. Caller-side gathers can test
compaction without adding a compact raster API or changing [ADR 0005](../../decisions/0005-scope-and-contracts.md).

### B. Reuse across evaluations

Compare recomputation with explicit reuse over a fixed-geometry loop and a deformation loop.
Include the first evaluation and the steady state. Check cached outputs against fresh results
after changing each dependency.

| Candidate for reuse | Refresh when |
|---|---|
| Connectivity validation | Connectivity or vertex count changes. Investigate immutable ownership or versioning before trusting mutable arrays. |
| Setup | Positions, connectivity, precision or snap bits change |
| Raster | Setup or grid shape changes |
| Interpolated field | Raster, vertex values or sample selection changes |
| Vertex alphas and merged classes | Atlas parameters or class mapping change |
| Sample indices and gathered likelihoods | Grid or mask changes, and for likelihoods also image data or intensity model changes |
| Caller-owned `out=` storage | Shape, layout, dtype or device changes, or previous consumers still need the contents |

Time validation separately, including synchronisation. Keep the public validation guarantees
of [ADR 0008](../../decisions/0008-rasteriser-sub-decisions.md). Reusing storage still
requires writing fresh results.

### C. Selective and shared backward passes

- Compare computing both derivatives with requesting only vertex values (op 8) or only
  positions (ops 9–11). Measure the cost of checking for zero gradients at different sparsities.
- The [Phase 2C implementation](../../../csrc/src/interpolation_cpu.cpp) forms the inverse
  for every valid simplex before checking its corner rows. In the [Adult sample](../../knowledge/snapping-and-interpolation-error.md#native-cpu-geometry-gradients-phase-2c),
  at most 8,192 of 338,993 tetrahedra own a sample, so at least 97.5% have zero moments.
  Compare the baseline with deferring the inverse until the first nonzero corner.
  Measure op 11 and the full backward pass on sparse samples and dense rasters,
  including the cost of checking moments. Keep connectivity validation, skip invalid
  records before reading moments, and treat a NaN component as active.
- For two losses on the same field with fixed scalar coefficients, compare two backward
  passes with one using `u = λ₁ u₁ + λ₂ u₂`. Include the cost of combining field gradients.
  Check both vertex gradients against the weighted sum of separate results. Keep separate
  passes when the caller needs individual derivatives.

### D. Generic, reduced and fused costs

Use Phase 5 profiling to choose workloads. In Phase 6, test the reduced route before fusion.
Compare the same position-gradient objective with fixed vertex values.

| Route | Computation |
|---|---|
| Generic | Raster → field → cost and field gradient → reduced barycentric gradient → moments → vertex gradient |
| Reduced | Raster → cost and reduced barycentric gradient directly → moments → vertex gradient |
| Fused | Setup and grid → `accumulate<Cost>` with internal rasterisation → cost and moments → vertex gradient |

For the reduced SAMSEG candidate compute `l_j = Σ_k l_k α_{j,k}`, `Z = Σ_j π_j l_j`,
`D = −log Z` and `ḡ_m = −(l_m − l_0) / Z` for m = 1…d. See the
[derivation](../../knowledge/samseg-math.md#swapping-costs). A streaming implementation
can avoid storing both channel fields. Check whether extra contractions, gathers or repeated
rasterisation outweigh the saved traffic, especially with several consumers of one raster.
Compare single-use and reused raster cases. Record which routes support value gradients.

### E. Vertex and field layout

The [Phase 2A CPU loop](../../../csrc/src/interpolation_cpu.cpp) iterates over samples
first and channels inside each sample for both layouts. The Phase 2A review measured
about 4.2× the time for `ChannelLayout::first` compared with `last` on a 256³ grid
with 44 float32 channels and about 1.4× on the adult atlas.

With channels first, successive writes for one sample are a full grid apart (64 MiB
at 256³ in float32). On power-of-two grids this stride can map many channels to the
same cache set. Test for cache-set conflicts by varying the grid size and comparing
the current loop with reversed loop order and sample-block tiling for
`ChannelLayout::first` before drawing conclusions about layout.

Compare contiguous vertex values `(N,C)` and `(C,N)` independently of voxel fields
`(*grid,C)` and `(C,*grid)`. Try all four combinations on the same samples. Time forward
gathers, value-gradient scatters, position-only backward and a full Adam iteration.
Include conversion costs when inputs or the optimiser use another layout. Compare a fixed
raster with a moving mesh. Report CPU and GPU results separately. The current mesh contract
uses `(N,C)` ([ADR 0010](../../decisions/0010-dimension-generic-rasteriser.md)).

## How to report results

- Check values and requested gradients against the float64 reference first. Include shared
  faces, unowned and masked samples, and the same invalid-mixture policy. Report errors,
  dtype and tolerances alongside timings.
- Start with reproducible synthetic inputs. Include real meshes when available, distinguish
  synthetic likelihoods from recorded data, and test 8, 16 and 44 channels in both layouts.
  Record grid, ownership, active fraction, seed, revision, hardware and thread count.
- Measure individual ops and end-to-end evaluations. Include allocation, validation, gathers,
  layout conversions and synchronisation. Report warm-up and repeat counts, median and p95,
  CPU wall time, CUDA event and host times where applicable, and peak temporary memory.
  Record memory-limited cases and distinguish estimates from profiler counters.
- Link each result to a reproducible command and state the workloads it supports. Record
  any resulting API or default change separately in an ADR.
