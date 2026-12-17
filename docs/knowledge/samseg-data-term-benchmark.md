# SAMSEG data term: tetvox against the prototype rasterisers (measured 2026-12-16)

The owner's bar for tetvox: one evaluation of the SAMSEG data term (cost and vertex-position
gradient) must be at least as fast as in the two prototype rasterisers, or there is little point.
This file records the first measurement against that bar.

**Result.** With the cost computed straight from tetvox's raster (the *reduced* route of
[R5 §D](../research/briefs/R5-interpolation-efficiency.md#d-generic-reduced-and-fused-costs)),
tetvox takes 8.4 ms per evaluation in float32 against 11.4–12.9 ms for the CUDA prototype on a
real 7-class SAMSEG snapshot, and its gradient is the more accurate of the two. The generic
chain of ops 7–11 around a separate cost op only ties the prototype in float32 and is 1.7× slower
with ADR 0015's double arithmetic; at 44 classes it is 3–4× slower. On the CPU, the NumPy cost
is three quarters of the original generic evaluation. In a [follow-up](#cpu-follow-up), combining the
channel computations on the existing raster beat the CPU prototype in float64. Accumulating
moments during rasterisation took 39 ms. The [native CPU operation](#native-cpu-operation)
now exposes this path in C++ and Python.

Tags: **[M]** measured here, **[V]** verified by reading the cited source, **[I]** inferred.
Every number in the timing and accuracy tables is measured; "What this means for the plan" is
inference.
For the CPU interface see [ADR 0016](../decisions/0016-cpu-accumulation.md). The original
[experiment choices](#experiment-choices-not-library-decisions) apply to the timing comparisons.

## Inputs

The "real-life" snapshot of `~/git/samseg-rasterization/test_realistic_optimizers.py` (local
only): `snapshot3.npz` (alphas, mask, affine grabbed from inside samseg at the full-resolution
level), `likelihood_image.npz` (the likelihood tensor that script saves) and
`atlas/atlas_level2.npz` (the adult level-2 mesh). **[V]**

| Quantity | Value |
|---|---|
| Image grid | 246 × 170 × 176 = 7,360,320 voxels |
| Image mask | 3,688,638 voxels (50.1 %) |
| Mesh | 54,598 vertices, 338,993 tetrahedra, same connectivity as the adult atlas |
| Classes | 7 (samseg's merged classes); the atlas file also holds the 44-class alphas |
| Mesh in image space | positions × `affine` (det of the 3×3 part +0.738, no orientation swap needed) |
| Mesh extent | −10.6 … 253.7 voxels, so it overhangs the grid; the largest tetrahedron spans 94 voxels along one axis |
| tetvox raster at k = 14 | 0 skipped simplices, 5,029,023 owned voxels, 3,688,637 owned and in the mask |

For the 44-class case the likelihoods are synthetic: uniform random float32 inside the mask
(seed 0), zero outside. It is a timing and conditioning case, not real data.

Low mixtures are common in the real data **[M]**: of the 3,688,637 active voxels, 7,612 have a
mixture `Σ_k l_k α_k` below 1e-7, 27,608 below 1e-4 and 181,973 below 1e-2. This matters for the
[gradient](#the-gradient-is-ill-conditioned-where-the-mixture-is-almost-zero).

## What was compared

The target is the data cost and its gradient with respect to image-space positions.
The CPU prototype's wrapper also applies the affine and returns template-space gradients.
Its prior has zero weight but still costs time. See the [CPU control](#cpu-follow-up).

### The prototypes

- **`meshing_cu`** (CUDA; `~/git/samseg_standalone/meshing_cu/serious_rast9.cu`, prebuilt
  `libsimplex_counts.so`, called through ctypes exactly as `POC_samseg_torch/rasterisers.py`
  does). **[V]**
  - Three steps bin tetrahedra into 4 × 4 × 4-voxel cells (count, prefix offsets, assign).
  - One kernel then runs one block per cell and one thread per voxel. A masked-out voxel exits
    before any geometry. An active voxel walks its cell's list and tests each tetrahedron with
    integer plane tests on vertices rounded to 1/256 voxel (`SUBPIX`), with a top-left style
    tie-break.
  - On a hit it computes float32 barycentrics and `A⁻¹` from the **unsnapped** vertices, clamps
    the barycentrics to [0, 1], forms `l_j = Σ_k l_k α_{j,k}` and the evidence `Σ_j π_j l_j`,
    writes `−logf(evidence + FLT_EPSILON)` to a per-voxel cost image and adds
    `π_j · A⁻ᵀ r̄` to each of the four vertices with float32 `atomicAdd` (12 per voxel).
  - The cost is the float64 torch sum of the cost image. The library was built with
    `--use_fast_math`. At most 44 classes (`RAST_KMAX`).
- **`meshing_cxx`** (CPU; prebuilt `wrap.cpython-314` module, `DeformationCost_3d`; see
  [the review](meshing-cxx-reference.md)). Float64, OpenMP over tetrahedra. Per voxel it adds
  `r_j π_i` into a 4 × 4 statistic of the tetrahedron, then maps it to vertices once per
  tetrahedron. Evidence starts at `DBL_EPSILON`. Called with `kappa = 0`; the per-tetrahedron
  prior arithmetic still runs. **[V]**

### tetvox routes

The original runs start from the public ops `setup_simplices` and `rasterize` (CUDA or CPU) and
finish with experiment code in `benchmarks/samseg_data_term/`. Float32 in and out on the GPU.

- **Generic** (what Phase 3 plans to ship, plus a cost op): `interpolate` → SAMSEG cost and
  field gradient → `interpolate_vjp_bary` → `simplex_moments` → `vertex_grad`. It materialises
  the field and its gradient, each (X, Y, Z, C).
- **Reduced**: one kernel per voxel computes `l_j`, `Z = Σ_j π_j l_j`, the cost `−log Z` and
  `ḡ_m = −(l_m − l_0) / Z`, and scatters `π_j ḡ_m` into the owner's moments; `vertex_grad`
  follows. No (X, Y, Z, C) array exists. Masked-out voxels exit after reading the mask.
  ([Derivation](samseg-math.md#swapping-costs).)
- **Precision variants.** `f32`: float32 sums; `f64`: operands widened to double as in
  [ADR 0015](../decisions/0015-cpu-interpolation.md). For the reduced kernel the label is
  arithmetic type then atomic type: `f32_f32`, `f32_f64` (float32 per-voxel arithmetic, double
  moment atomics) and `f64_f64`. `vertex_grad` always uses double arithmetic and double atomics.
- **Generic CPU** uses the native CPU ops with either the NumPy
  [`SamsegDataTerm`](../../examples/python/_costs.py) or a small C++/OpenMP version of it.
- **Fused CPU** uses the public `setup_simplices → accumulate_samseg → vertex_grad`
  path added in `86b7ef5`. It evaluates the reduced formula inside the simplex traversal
  and only stores the completed moments. The CUDA results below use experiment kernels.

## GPU timings

RTX PRO 1000 Blackwell laptop GPU (`sm_120`), nvcc 13.5 `-O3 -arch=native`, torch CUDA tensors
with preallocated outputs, default stream for tetvox and the prototype's own stream for the
prototype. Each number is the wall time of one evaluation including the final read of the cost,
median / p95 over 50 runs after 1.5 s of warm-up.

| Route | 7 classes, real | 44 classes, synthetic |
|---|---|---|
| Prototype `meshing_cu` | 12.95 / 14.04 (11.4 in two later runs) | 23.83 / 29.00 |
| tetvox reduced `f32_f32` | **8.42 / 8.54** | 20.77 / 21.34 |
| tetvox reduced `f32_f64` | 8.68 / 8.77 | **20.63 / 20.80** |
| tetvox reduced `f64_f64` | 12.08 / 12.34 | 28.86 / 29.26 |
| tetvox generic `f32` | 13.21 / 13.44 | 70.35 / 71.23 |
| tetvox generic `f64` | 21.39 / 21.69 | 89.25 / 91.31 |
| tetvox generic `f64`, cost in torch | 25.96 / 28.76 | 115.13 / 116.92 |

The prototype's median moved between sessions (12.95, 12.87, 11.36, 11.39 ms); the tetvox
medians stayed within 0.05 ms (8.38–8.42 ms for `f32_f32`).

Stage medians in ms, each timed alone with a synchronisation after it (so they do not sum
exactly to the totals):

| Stage | 7 classes `f32` / `f64` | 44 classes `f32` / `f64` |
|---|---|---|
| `setup_simplices` | 0.56 | 0.57 |
| `rasterize` | 4.2 | 4.2 |
| Reduced kernel + `vertex_grad` | 3.77 (`f32_f32`), 4.02 (`f32_f64`), 7.41 (`f64_f64`) | 16.18, 15.91, 24.12 |
| Generic: `interpolate` | 2.21 / 4.82 | 20.33 / 29.01 |
| Generic: SAMSEG cost + field gradient | 2.20 / 4.75 (torch: 9.30) | 24.63 / 27.51 (torch: 49.49) |
| Generic: `interpolate_vjp_bary` | 1.45 / 4.18 | 17.27 / 24.85 |
| Generic: `simplex_moments` | 2.61 / 2.97 | 2.63 / 2.97 |
| Generic: `vertex_grad` | 0.46 | 0.46 |
| Prototype: cell lists | 0.76 | 0.75 |
| Prototype: raster + cost kernel | 11.71 | 24.00 |

Other measurements:

- **Fast-math.** Building the experiment kernels with the prototype's `--use_fast_math` changed
  no median by more than noise (reduced `f32_f32` 8.41 against 8.42 ms).
- **Memory.** Peak torch allocation for all routes of one run: 1,192 MiB at 7 classes and
  5,357 MiB at 44. The generic route's field and field gradient are 2 × 197 MiB and
  2 × 1,235 MiB; the reduced route allocates neither.
- **Kernels.** 14 kernels, 0 bytes of stack and no spills; 48 registers for the reduced kernel,
  30–48 for the generic ones.

Reading the numbers **[I]**:

- Rasterising is half of the reduced evaluation (4.2 of 8.4 ms). tetvox rasterises the whole
  grid although half of it is masked out; the prototype skips masked voxels before any geometry.
  Mask placement is experiment A of the R5 brief.
- Float32 arithmetic with double atomics costs 0.25 ms more than all-float32 at 7 classes and
  nothing at 44. All-double arithmetic costs 3.4 ms (7 classes) and 8 ms (44 classes) more. This
  matches R6's finding that double atomics are cheap on this GPU while double arithmetic is not.
- The generic route pays for writing and reading two (X, Y, Z, C) arrays, and it interpolates
  all 5.03 M owned voxels although only 3.69 M are in the mask.

## CPU timings

Intel Core Ultra 5 235H, 14 threads (OpenMP default), median / p95 over 10 runs after 2 warm-up
runs, in ms. Two sessions are given because the laptop's CPU times vary.

| Route | Session 1 | Session 2 |
|---|---|---|
| Prototype `meshing_cxx` (float64) | 103.2 / 103.7 | 105.8 / 106.8 |
| tetvox float64, NumPy cost (today) | 658.4 / 815.6 | 585.5 / 808.7 |
| tetvox float64, C++ cost | 137.4 / 141.2 | 143.6 / 162.4 |
| tetvox float32, C++ cost | 103.2 / 114.4 | 121.0 / 131.5 |

Stage medians of session 1, float64 NumPy / float64 C++ / float32 C++: `setup_simplices`
8.3 / 4.6 / 4.6, `rasterize` 27.2 / 24.3 / 18.9, `interpolate` 26.3 / 22.6 / 14.2, **cost
502.7 / 25.7 / 13.2**, `interpolate_vjp_bary` 36.7 / 16.3 / 10.8, `simplex_moments`
63.3 / 37.6 / 35.8, `vertex_grad` 7.2 / 5.6 / 5.5. In session 2 the NumPy cost took 442.5 of
585.5 ms. In both sessions the stages after the NumPy cost ran slower than after the C++ cost;
the NumPy cost returns a freshly allocated gradient array, which may be why **[I]**.

### CPU follow-up

**[M]** The standalone raster was faster in tetvox on this snapshot. Including setup and
output allocation, float64 `rasterize` took 32.0 ms against 126.3 ms for `rasterize_mesh_3d`.
The prototype writes five doubles per voxel and tetvox writes an int32 and three doubles.
The int32 coverage counter took 20.7 ms in tetvox and 64.2 ms in the prototype. Its single-thread
counter found no double claims. These timings do not isolate the cost of the plane tests.

**[M]** End-to-end time for cost and position gradient, all float64, on the same seven-class
input and 14 threads. Each tetvox run includes fresh setup and the public `vertex_grad`.
Three warm-ups, then 20 runs per variant in shuffled order (seed 42), buffers reused.
The prototype ran separately. Times are median / p95 in ms.

| Route | Time |
|---|---:|
| Prototype `DeformationCost_3d` | 105.7 / 109.5 |
| tetvox generic, native cost | 135.7 / 151.9 |
| Change only the moment loop to dynamic scheduling | 124.0 / 134.3 |
| Dynamic scheduling for interpolation, cost, barycentric gradient and moments | 117.9 / 121.9 |
| Combine interpolation, cost and barycentric gradient on the raster, original static scheduling | 87.8 / 93.8 |
| Same combined pass with dynamic scheduling for it and moments | 74.3 / 77.0 |
| Reduced formula and atomic moments in one pass on the raster, dynamic | 62.8 / 66.6 |
| Accumulate local moments in the raster loop, original per-voxel formula | 41.0 / 44.4 |
| Same local accumulation, reduced formula | 38.6 / 40.9 |

**Where the time goes**

- **Channel arrays.** [V] The generic chain writes `field` and `grad_field` (393 MiB each),
  then reads them in later passes. It interpolates 1,340,386 owned voxels outside the mask.
  The combined pass checks the mask first and computes the same channel sums and derivatives
  locally, writing only `grad_bary`. The 87.8 ms variant keeps the public raster, `simplex_moments` and
  `vertex_grad`. The time saved includes fewer scans and validation passes.
- **Load imbalance.** [M] The 14 contiguous static partitions contain between 311 and 406,044
  nonzero `grad_bary` vectors each. Dynamic chunks of 2,048 samples cut the median time of
  `simplex_moments` from 36.9 to 29.6 ms with that loop alone changed.
  [V] The [generic loops](../../csrc/src/interpolation_cpu.cpp) split by sample.
  The [raster loop](../../csrc/src/cpu.cpp) already hands out tetrahedra dynamically.
- **Moment atomics.** [M] After the zero-vector shortcut, 3,469,850 samples × 12 components
  give 41,638,200 double atomic additions. [V] The prototype's `DataCostHelper` accumulates
  locally and locks once per tetrahedron to update vertices. The fused experiment reuses
  `for_each_owned`, reconstructs π₀ as in the public path and writes one 4 × 3 block per
  tetrahedron. [M] Forcing atomic adds even on its private block raised 38.6 to 52.8 ms.
  That control measures uncontended atomics only.

**Checks and scope.** [M] Against generic tetvox with the same floor, all variants differed by
less than 4e−8 in absolute cost and 2e−16 in relative gradient L2 at the first warm-up.
This held with both the benchmark's `FLT_EPSILON` (table) and the prototype's `DBL_EPSILON`
(generic 131.9 ms, fused reduced 38.8 ms). Passing image-space positions and an identity
affine to the prototype gave 105.5 ms. Its snapping and barycentrics still differ.
A second session at `FLT_EPSILON` reproduced the ordering (prototype 106.1 ms with its own
floor, generic 133.0 ms, combined static 87.7 ms, fused reduced 39.2 ms).
The scratch kernels trust this single-owner raster and only compute the position gradient.
The intermediate scheduling and atomic controls used temporary kernels against
`683c9d2` plus the original benchmark sources. The local script `scratch/cpu_gap/run.sh`
is ignored and tied to the source layout. A fresh checkout can reproduce the generic
and fused endpoints using the [committed benchmark](#reproducing).

### Native CPU operation

**[M]** Measured through the Python API after implementing
[`accumulate_samseg`](../decisions/0016-cpu-accumulation.md). Both routes include fresh
setup, public validation, the data term and `vertex_grad`. The generic comparison uses
the benchmark's C++ cost. Same additive `FLT_EPSILON`, 14 OpenMP threads, channels last,
two warm-ups and ten timed runs per route, buffers reused. The last column compares
position gradients with the generic route at the same input dtype.

| Input | Generic median / p95 (ms) | Fused median / p95 (ms) | Gradient relative L2 |
|---|---:|---:|---:|
| 7 real, float64 | 138.1 / 183.9 | 40.5 / 42.8 | 1.8e−16 |
| 7 real, float32 | 105.3 / 128.7 | 38.6 / 41.6 | 3.8e−8 |
| 44 synthetic, float64 | 448.9 / 461.0 | 82.6 / 103.1 | 2.6e−16 |
| 44 synthetic, float32 | 238.6 / 248.5 | 64.5 / 69.9 | 5.7e−8 |

Another 20-run session on seven classes gave 38.9 ms in float64 and 36.8 ms in float32.
For scale, the CPU prototype took 103–106 ms with different snapping and evidence floor.
The 44-class run uses the same synthetic likelihoods as the CUDA comparison. A repeat
through the benchmark CLI gave 39.4 ms at seven classes and **116.0 ms** at 44 in
float64 (generic 140.2 and 445.8 ms). At 44 classes the median accumulation rose
from 69.0 to 98.9 ms, setup from 5.9 to 8.0 ms and `vertex_grad` from 6.4 to 8.8 ms.
Use the range across sessions. The cause of the variation was not isolated.

**[V]** The new path never allocates IDs, barycentrics, fields, field gradients or
barycentric gradients. Together those buffers would occupy 1.12 GiB at seven classes
and 5.18 GiB at 44 in float64 (array sizes, not peak memory). It keeps the setup,
moments and vertex gradient. Reusing the same raster for several objectives or requesting
value gradients still favours retaining the generic interface.

**[M]** A separate unfloored check on the real input found 67 zero active mixtures on
the generic float32 path. Fused float32 also rejected that evaluation. Float64 had no
zero active mixtures and the unfloored gradient agreed to 1.1e−16 relative L2. The
explicit floor changes the objective and is independent of the execution strategy.

Use the `native` and `fused` routes of [bench_cpu.py](../../benchmarks/samseg_data_term/bench_cpu.py)
with `OMP_NUM_THREADS=14 OPENBLAS_NUM_THREADS=1`. Run with `--channels 44` for the
synthetic comparison.

### CUDA forward precision

On 2026-12-17 the public Phase 3A CUDA `interpolate` reproduced the experimental
native float32 field on the seven-class snapshot. The following comparison isolates
op 7. Both runs use the same float32 inputs, owners and weights, the benchmark's
additive `FLT_EPSILON`, and the same widened cost and backward kernels.

| Change from widened op 7 | Cost difference | Position gradient relative L2 | Maximum absolute gradient difference |
|---|---:|---:|---:|
| Public CUDA op 7, channels last | −0.000739 | 1.343e−8 | 2.441e−4 |

With the floor removed **for the diagnostic only**, the double-precision dot product
of each field row with its likelihoods gave 67 zero active mixtures after widening
and 70 after native interpolation. None were negative. The three changed mixtures
were 3.26e−50 to 6.20e−48 before the change. Tiny contributions can round to zero
in a float32 weighted sum. Both routes already have zeros without a floor.
These results measure one snapshot and leave the objective to the caller.

To reproduce using the [GPU driver](../../benchmarks/samseg_data_term/bench_gpu.py)
after its build step, create `data = Data(None)` and `tv = Tetvox(data, False)`,
call `tv.dense()`, then evaluate `tv.route(tv.generic_stages("f64"))()`. Save a copy
of the gradient before reusing the buffers. In a second copy of the stages, replace
only the `"interpolate"` callback with
`lambda: tetvox.interpolate(tv.ids, tv.bary, data.simplices, data.alphas, out=tv.field)`.
Evaluate the modified route. For either field count zeros in
`(tv.field.double() * data.likelihoods.double()).sum(-1)` where
`(tv.ids >= 0) & data.mask.bool()`.

## Accuracy

### The experiment kernels reproduce tetvox's CPU ops

On identical float32 inputs (`diagnose_gradients.py`, part 1) the CUDA raster equals the CPU
raster bit for bit, and against the CPU ops with the C++ cost:

| GPU route | Cost difference | Gradient rel. L2 | Max abs |
|---|---|---|---|
| generic `f64` | 0 | 0 (bit-identical) | 0 |
| reduced `f64_f64` | −0.002 | 3.8e-8 | 9.8e-4 |
| reduced `f32_f64` | +0.008 | 9.0e-8 | 2.0e-3 |
| reduced `f32_f32` | +0.008 | 1.3e-7 | 3.9e-3 |
| generic `f32` | +0.010 | 1.1e-7 | 2.0e-3 |

(Cost ≈ 3.81e6, gradient norm ≈ 3.6e4.) Float32 inputs and float64 inputs snap to slightly
different meshes: the same routes differ from the float64-input CPU result by 1.0e-3 rel. L2.

### Against an independent float64 referee

`arbitrate.py` evaluates the data term in float64 with torch from the same float32 inputs:
unsnapped geometry, barycentrics from a 3 × 3 inverse per voxel, the closed form of
[§2.3](samseg-math.md#data-term-2) and a float64 scatter. It takes voxel ownership from tetvox.

| Case | Implementation | Cost rel. diff. | Gradient rel. L2 | Cosine | Vertices off by > 1 % |
|---|---|---|---|---|---|
| 44 classes, synthetic | prototype | −1.0e-5 | 9.5e-2 | 0.99548 | 4,706 |
| | tetvox reduced (all three) | ≤ 2e-9 | 3.0e-4 | 0.99999995 | 0 |
| 7 classes, mixture ≥ 1e-2 only | prototype | −1.5e-5 | 1.7e-2 | 0.99985 | 3,094 |
| | tetvox reduced (all three) | ≤ 1.7e-8 | 1.7e-4 | 0.99999999 | 0 |
| 7 classes, full mask | prototype | +1.3e-7 | 8.4 | 0.021 | 405 |
| | tetvox reduced (all three) | −5.2e-7 | 0.88 | 0.903 | 32 |

("Off by > 1 %" counts vertices whose gradient differs from the referee's by more than 1 % of
its norm plus 0.1 % of the largest gradient component.)

- In both well-conditioned cases tetvox's remaining error is the snapping of the geometry, and
  it is the same for the three precision variants. Float32 arithmetic, and even float32 moment
  atomics, lose nothing measurable here.
- The prototype is 1.7 % and 9.5 % off in the same cases. The cause was not isolated. Candidates
  **[I]**: float32 atomics accumulated directly into vertices (a high-degree vertex receives tens
  of thousands of updates), the clamped unsnapped barycentrics combined with ownership decided
  at 1/256 voxel, and `--use_fast_math`.

### The gradient is ill-conditioned where the mixture is almost zero

On the full real data no implementation matches the referee, and the prototype and tetvox do
not match each other (cosine −0.02; per-vertex gradient norms up to 1.6e6 in the prototype
against 2.8e4 in tetvox). **[M]**

- The costs still agree: prototype and tetvox differ by 6.6e-7 relative.
- The disagreement disappears as low-mixture voxels are removed from the mask
  (`diagnose_gradients.py`, part 2): cosine −0.02 with all voxels, −0.17 for mixture ≥ 1e-4,
  0.995 for ≥ 1e-3, 0.99985 for ≥ 1e-2. **[M]**
- Reason **[I]**: where three corners of a tetrahedron give the voxel no likelihood, the cost is
  `−log(π_j l_j)` and its slope grows like `1/π_j` towards the opposite face. Near such a face
  the result depends on the last bits of the barycentrics (snapped at 2⁻¹⁴ in tetvox, unsnapped
  float32 and clamped in the prototype) and on the evidence floor, which caps the slope at
  `l / floor` (8.4e6 · l for `FLT_EPSILON`).
- The reported cost depends strongly on the floor: 3,808,992 (tetvox with `FLT_EPSILON`),
  3,902,763 (CPU prototype, `DBL_EPSILON`) and 3,940,420 (tetvox with the NumPy
  `SamsegDataTerm`, no floor). **[M]**

An optimiser on this data therefore sees a gradient dominated by a few thousand voxels in every
implementation. Whether tetvox should floor, clamp or do neither is open (ROADMAP).

### Watertightness of the CUDA prototype

`diagnose_gradients.py`, part 3, runs the prototype's own coverage counter on this mesh.

| | Voxels |
|---|---|
| tetvox claims: 0 / 1 | 2,331,297 / 5,029,023 (no voxel claimed twice) |
| Prototype covers: 0 / 1 | 2,331,309 / 5,029,011 (no voxel covered twice) |
| Owned by tetvox, uncovered by the prototype | 65 |
| … of which the whole 5 × 5 × 5 neighbourhood is owned by tetvox | 20, all inside the image mask |
| Covered by the prototype, unowned by tetvox | 53 |

The 20 voxels are holes inside the mesh. The others lie within two voxels of the mesh surface
or of the grid border, where the two snapping grids (1/256 and 2⁻¹⁴ voxel) can place the hull
differently **[I]**. The cause of the holes was not isolated.

## What this means for the plan

These are observations for the owner's decisions, recorded as open items in the ROADMAP.

1. **The reduced CUDA route meets the bar.** It is planned for Phase 6
   ([R5 §D](../research/briefs/R5-interpolation-efficiency.md#d-generic-reduced-and-fused-costs)).
   The generic chain of Phase 3 does not meet it once double arithmetic or 44 classes are used.
2. **Precision.** For this cost, float32 per-voxel arithmetic with double atomics gave the
   accuracy of all-double at the speed of all-float32. R6's decision D1 recommends all-double
   for ops 7–11 and defers a float32 mode to Phase 5; this measurement is evidence for deciding
   the policy of a reduced cost kernel separately.
3. **CPU integration.** Replacing the NumPy cost with a separate native cost took the
   float64 evaluation from 586–658 ms to 137–144 ms. The public fused path took 39–41 ms.
4. **Masks.** Rasterising only where the mask is set could remove up to half of the 4.2 ms
   raster on this image (not measured).
5. **Internal rasterisation** was tested in the [CPU follow-up](#cpu-follow-up) only.
   The reduced CUDA route already beats the CUDA prototype at seven classes in float32.

## Experiment choices (not library decisions)

- **Evidence floor.** The timing drivers add `FLT_EPSILON` to match the CUDA prototype,
  except for the unfloored NumPy reference. The public CPU operation requires the caller
  to specify the additive constant ([samseg-math.md](samseg-math.md#swapping-costs)).
- **Active voxels** are those owned by a simplex and inside the image mask. The reduced kernel
  and the cost kernel take the mask and `simplex_id` directly.
- **Cost reduction.** Each warp sums its costs and adds them to one of 1,024 double slots; the
  host sums the slots. The float32 variants sum a warp in float32.
- **Validation.** The experiment kernels trust their inputs. The public CPU operations
  include validation in the timings. R6 measured 0.15–0.27 ms for a device validation pass.
- **Float32 moments in `f32_f32`** use float32 atomics. R6 measured large errors for float32
  atomics on *vertex* scatters; per-simplex moments have far fewer terms and showed none here.
- 128 threads per block, as in the library kernels.

## Limits

- One mesh placement, one image, one GPU and one CPU. The mesh is the undeformed atlas under the
  snapshot's affine.
- The 44-class likelihoods are synthetic, so that column says nothing about real conditioning.
- End-to-end tetvox timings exclude uploads, the prior and the affine pull-back.
  The NumPy cost allocates a field gradient. Other tetvox routes reuse caller outputs.
  The standalone raster comparison includes allocation. The CPU prototype still evaluates
  the affine and zero-weight prior.
- The prototype was run from its prebuilt binaries, not rebuilt.

## Reproducing

For a fresh clone without the snapshot, run the [synthetic correctness checks](build.md#fused-cpu-costs).
The following timings use [the local inputs](#inputs) and an installed tetvox from this
branch. The benchmark sources live in [`benchmarks/samseg_data_term/`](../../benchmarks/samseg_data_term/).
Keep the data, shared libraries and generated results out of version control.

### CPU only

Start at the repository root. Only the generic baseline needs the extra shared library.
The fused operation is part of tetvox. The snapshot is required for both channel counts.

```bash
conda activate tetvox-dev
export OMP_NUM_THREADS=14 OPENBLAS_NUM_THREADS=1
mkdir -p scratch/samseg_bench
g++ -std=c++20 -O3 -fopenmp -shared -fPIC \
    benchmarks/samseg_data_term/samseg_cost_cpu.cpp -o scratch/samseg_bench/libsamseg_cost_cpu.so
python benchmarks/samseg_data_term/bench_cpu.py
python benchmarks/samseg_data_term/bench_cpu.py --channels 44
```

In `scratch/samseg_bench/`, `results_cpu.json` contains median and p95 end-to-end times,
stage medians, costs and the relative L2 error against the generic C++ baseline in the
same dtype. `reference.npz` holds the generic float64 cost and gradient. The 44-class run
skips NumPy and writes `results_cpu_c44.json` and `reference_c44.npz`. Repeat runs replace
these files. Compare costs only with matching evidence floors, masks and coordinates.

### Including prototypes and CUDA

Start at the repository root in `tetvox-dev`. The external prebuilt modules are under
`~/git/samseg_standalone/`. The CPU prototype driver uses a separate Python 3.14 environment.

```bash
cd benchmarks/samseg_data_term
./build.sh                                   # nvcc and g++; prints the spill check
python bench_cpu.py                          # tetvox CPU routes; writes the float64 reference
python bench_cpu.py --channels 44            # synthetic, skips NumPy, separate _c44 outputs
~/miniconda3/envs/bda3/bin/python bench_proto_cpu.py   # needs Python 3.14 and NumPy
python bench_gpu.py                          # 7 classes; add --channels 44 or --fastmath
python diagnose_gradients.py                 # kernel parity, low-mixture masks, coverage
python arbitrate.py                          # float64 referee
```

The default GPU run reads the seven-class CPU reference if present. Use
`python bench_gpu.py --channels 44` for the synthetic workload. The timing scripts
run separately from `scripts/check.sh`.
