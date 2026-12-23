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
now exposes this path in C++ and Python. Phase 5A then compared
[complete CUDA candidates](#cuda-candidates-for-accumulate_samseg-phase-5a-measured-2026-12-21)
for the same operation: a fused traversal takes 6.7 ms against 8.9 ms for the reduced route
and 12.0 ms for the prototype.
[Phase 5A.1](#layouts-class-counts-and-float64-phase-5a1-measured-2026-12-21) nearly halved that
traversal's shared memory. On the laptop it now also wins with channels first at seven and eight
classes, and with channels last at every class count tried.
[Phase 5B](#the-shipped-operation-phase-5b-measured-2026-12-23) ships it as CUDA
`accumulate_samseg`: through the public Python API 7.3 ms against 13.6 ms for the prototype, and 29.3
against 58.4 ms on the same head at 0.5 mm.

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

**The likelihood of the seventh class is not samseg's. [V]** The script assigns each Gaussian of a class
(`=`) instead of adding it, and leaves out the mixture weights. The first six classes have one Gaussian
and are right. The seventh has three and keeps only the last, unweighted. Every contender gets the same
input, so the comparisons hold, but costs and mixture counts on this file are not those of samseg. The
[moving-mesh runs](#a-moving-mesh-and-the-prototype-on-every-gpu) use the full weighted mixture instead.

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

- **`meshing_cu`** (CUDA; `~/git/samseg_standalone/meshing_cu/`, prebuilt `libsimplex_counts.so`,
  called through ctypes exactly as `POC_samseg_torch/rasterisers.py` does). **[V]**
  - The prebuilt library was compiled from `serious_rast8.cu`, not from `serious_rast9.cu` as this
    note said until 2026-12-23. The two differ only in the prior, and a library built from
    `serious_rast9.cu` [runs at the same speed](#a-moving-mesh-and-the-prototype-on-every-gpu).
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

## CUDA candidates for `accumulate_samseg` (Phase 5A, measured 2026-12-21)

[Brief I5](../briefs/I5-cuda-samseg-cost.md), Phase 5A, for the open questions of
[ADR 0018](../decisions/0018-cuda-samseg-cost.md). Everything here was benchmark code under
`benchmarks/samseg_data_term/` (`candidates.cu`, `candidates_common.cuh`, `fused.cuh`,
`fast_row_span.hpp`, drivers `candidates.py` and `bench_candidates.py`). Phase 5B removed it after the
last comparison. Commit `49424b8` preserves it as measured
([commands](#phase-5a-and-5a1-candidates)). The library was not changed.

**Result.** A fused traversal (F3 below) is the fastest complete evaluation on the real snapshot:
6.7 ms against 8.9 ms for the reduced kernel on the shipped raster (R) and 12.0 ms for the
CUDA prototype in the same session **[M]**. On the adult template it takes 7.9 ms against 12.2 ms
on the laptop, 4.7 against 7.5 ms on a V100 and 3.5 against 6.3 ms on an A100 **[M]**. At 44
synthetic classes it is 10–14 % slower than R on the laptop, 2 % slower on the A100 and 27 %
faster on the V100 **[M]**. Against R_fast, the better raster route, it is 15–21 % slower on the
laptop, 9 % slower on the A100 and 25 % faster on the V100. Two things carry most of the gain and
neither is the fusion as such: a row solver without 64-bit divisions (exact, 1.2 ms of the
3.3 ms traversal), and keeping every warp full in the per-voxel code. A naive fusion, with the
cost as K3's row procedure, is slower than R.

**Superseded in part.** [Phase 5A.1](#layouts-class-counts-and-float64-phase-5a1-measured-2026-12-21)
found that F3 falls behind R_fast from nine classes on the laptop, not only at 44, and that the
reason was its shared memory. The variant F3s, which stores the row spans in 16 bits, beats R_fast
there with channels last at every class count tried. The rest of this section describes F3 as
measured in Phase 5A.

### Complete evaluations

One evaluation is: public `setup_simplices` from the current positions; the candidate (rejection
of skipped simplices, data term, moments `(S, 4, 3)` in `T`, cost as a host `double` with the
evidence test of ADR 0018); public `vertex_grad`; wait. Every operation allocates its own
temporaries from the default pool. Candidates are interleaved in a new random order each
round, after 1.5 s of warm-up, 50 rounds. Separate runs on the laptop differ by up to 15 %
with the clock state of the GPU, so only numbers from one table row compare **[M]**.

Laptop (RTX PRO 1000 Blackwell, `sm_120`), float32, floor `FLT_EPSILON`, median / p95 ms **[M]**:

| Case | R | R_fast | M_fast | F1_row | F2_sync | F3 | prototype |
|---|---|---|---|---|---|---|---|
| **Real snapshot, 7 classes** | 8.86 / 9.55 | 7.50 / 8.37 | 7.93 / 8.63 | 10.14 / 11.19 | 18.79 / 20.76 | **6.75 / 7.50** | 11.95 / 13.45 |
| Snapshot, 44 synthetic classes | 20.41 / 23.03 | 19.13 / 22.97 | 19.40 / 23.05 | **17.68 / 19.48** | 23.65 / 25.86 | 23.23 / 25.56 | 24.45 / 28.07 |
| Snapshot, 7 classes, no mask | 10.45 / 11.64 | 9.11 / 10.52 | 9.26 / 10.57 | 11.83 / 14.23 | 18.17 / 21.69 | **6.67 / 7.72** | |
| Snapshot, 7 classes, empty mask | 5.72 / 6.64 | 4.63 / 5.46 | 4.40 / 5.24 | **3.58 / 4.15** | 7.10 / 8.73 | 3.75 / 4.40 | |
| Adult template grid, 7 classes | 12.21 / 14.35 | 11.09 / 12.40 | 11.13 / 13.12 | 15.70 / 18.46 | 23.32 / 28.47 | **7.94 / 9.11** | |
| Adult template grid, 44 classes | 32.27 / 38.92 | 30.81 / 34.17 | 31.42 / 35.02 | **29.28 / 31.85** | 31.65 / 36.02 | 35.40 / 39.93 | |
| 6 tetrahedra on 256³, 7 classes | 99.36 / 99.49 | 98.88 / 99.03 | 98.97 / 99.12 | 64.31 / 64.43 | 50.17 / 50.27 | **25.49 / 25.53** | |
| 48 tetrahedra on 256³, 7 classes | 58.31 / 59.55 | 57.86 / 58.91 | 57.81 / 59.14 | 14.63 / 14.87 | 9.37 / 9.60 | **6.21 / 6.28** | |

`setup_simplices` and `vertex_grad` alone take 1.01 ms of each snapshot row. The adult and
coarse cases have no mask and synthetic likelihoods; the coarse cases are the two meshes of the
K3 benchmark. The old protocol (`bench_gpu.py`, sequential, reusing buffers) still gives 8.73 ms
for the first experiment's reduced route and 13.0 ms for the prototype **[M]**.

Other complete evaluations on the real snapshot, same session **[M]**:

| Variant | ms | What it shows |
|---|---|---|
| R without the skip check | 8.47 / 9.66 | The wait before the raster costs R 0.39 ms |
| R_fast, mixture, log and division in double | 11.71 / 13.24 | +4.2 ms |
| F3, mixture, log and division in double | 10.11 / 11.19 | +3.2 ms |
| F (F3 up to 8 classes, F1_row beyond) | 6.89 / 7.39 | Same kernel as F3 here |
| R, float64 inputs | 14.70 / 17.72 | |
| R_fast, float64 inputs | 13.22 / 16.17 | |
| F3, float64 inputs | 11.32 / 13.95 | |

Peak of the default pool over complete evaluations, one process per candidate **[M]**: 143.4 MiB
for R, R_fast and M (112 MiB raster, 31 MiB double sums), 31.0 MiB for every fused candidate,
1.2 MiB for setup and gradient alone. Allocating the raster takes 0.12 ms on the laptop and
0.41 ms on the V100 (stage events).

### The candidates

- **R.** The shipped `rasterize` into temporaries, then one thread per voxel with twelve double
  atomics per selected voxel. Rejects skipped simplices first, with a wait.
- **R_fast.** R with the [fast row solver](#an-exact-row-solver-without-64-bit-divisions) and
  without clearing the weights (the voxel kernel reads them only where it finds an owner).
- **M, M_fast.** R_fast whose raster reads the mask and stores nothing outside it.
- **F1.** K3 unchanged, with the cost as its row procedure: per-voxel atomics (`F1`, `F1_fast`),
  or twelve register sums per row flushed with twelve atomics at the end of the row (`F1_row`).
- **F2.** Persistent lanes: a lane claims rows of the batch from a shared counter, keeps the sums
  of its current simplex in registers and flushes when it moves to another simplex. `F2_sync`
  adds a warp vote before the per-voxel code.
- **F3.** Each batch in two passes that both keep the warps full. Pass 1: every lane solves an
  equal run of consecutive rows and stores per row its first selected voxel and the number of
  selected voxels (shared memory). Pass 2: the selected voxels of the round are numbered in row
  order and dealt in equal consecutive shares, so every lane runs the per-voxel code the same
  number of times, behind a warp barrier. A lane keeps the sums of its current simplex in
  registers, and up to `held_channels = 8` classes also the four alpha rows.
- **F.** F3 up to eight classes, F1_row beyond. Built because F3 loses at 44 classes on the
  laptop; it loses on the V100 and the A100 (F1_row's column), where F3 alone is better.

All fused candidates detect a skipped simplex while counting rows and add `+inf` to the cost,
so there is no separate pass and no wait. They store nothing per voxel.

### Where R spends its time

Device time between stream events, real snapshot, median of 30 profiled calls interleaved
with the other candidates **[M]**:

| Stage | R | R_fast | M_fast | F1_row | F3 |
|---|---|---|---|---|---|
| Skip check and its wait | 0.11 | 0.11 | 0.11 | | |
| Allocate the raster | 0.12 | 0.12 | 0.12 | | |
| Raster (with clears) or fused traversal | 3.48 | 2.44 | 2.67 | 8.20 | 5.10 |
| Zero the double sums and cost slots | 0.10 | 0.10 | 0.11 | 0.15 | 0.15 |
| Voxel kernel | 3.01 | 3.00 | 3.00 | | |
| Narrow the sums to `T` | 0.13 | 0.13 | 0.13 | 0.13 | 0.13 |
| Read the cost | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |

At 44 classes the voxel kernel of R takes 14.3 ms and the traversal of F3 21.4 ms, of F1_row
16.1 ms. On the adult template R spends 4.04 + 6.14 ms and F3 6.49 ms.

**The K3 traversal** on the snapshot, ablated cumulatively (caller buffers, interleaved, 60
rounds, median ms) **[M]**: row counts and scan 0.18; the row loop and its search 0.40;
`load_record` 0.69; row indices 0.78; **`row_span` 2.81**; id stores 3.03; weights 3.31. The
four exact divisions per row are 2.0 ms, 61 % of `locate` and a quarter of the whole evaluation.
With the fast solver the same stage takes 1.59 ms. The traversal solves 8,163,987 rows, of which
2,430,530 (30 %) hold an owned voxel; 5,029,023 voxels are owned and 3,688,637 selected.

**The voxel kernel** (3.0 ms), by removing parts (sequential runs, ±0.3 ms) **[M]**: the 44.3 M
double atomics about 1.5 ms; the twelve double products about 0.8 ms; six of the seven classes
0.25 ms. The remainder is the mixture, the logarithm, three divisions and the warp cost sum.

### An exact row solver without 64-bit divisions

`row_span` solves each face with one `int64` division. `fast_row_span.hpp` estimates the
quotient in float32 from a reciprocal, takes its floor and corrects it with one `int64`
multiplication and one conditional step each way, without branches. Quotients beyond 2¹⁹ in
magnitude saturate (they lie outside any box the fast path accepts); boxes of 2¹⁹ voxels or more
along the row, and plane values or normals of 2⁴⁷ or more, fall back to `row_span`. The integer
to float conversions use two exact 32-bit halves, because a conversion from `int64` runs at the
rate of double arithmetic on this GPU. The same split gives `static_cast<float>(t_j)` for the
weights with identical bits.

A device kernel compares every row with `row_span`, and every walked weight with
`barycentric`, bit for bit. Mismatches **[M]**: 0 on the snapshot (8.2 M rows, 5.0 M voxels), the
adult template, 6 and 48 tetrahedra on 256³, three jittered snapshots (±0.3 voxel, 235–294
inverted tetrahedra each) and the snapshot scaled by 0.25 and 3; 0 on the V100 and the A100
for the adult and coarse meshes. The fallback path was not reached by any of these meshes.

The review therefore compared the two solvers on the CPU, on 120 million random rows in 1D–3D
with normals up to 2⁴⁶, plane values up to 2⁵⁰ and boxes up to 2²¹ voxels. 7.2 million of them
took the fallback path. There were no mismatches, and the undefined-behaviour sanitizer reported
nothing **[M]**. The integer to float conversion and the quotient, tried separately on up to 50
million values each including those next to their limits, had no mismatches either. Phase 5A.1
replaced that local program with a [check in the repository](#checks-of-phase-5a1), which runs on
the device and on the host.

It is benchmark code. Using it in the library's `rasterize` and `locate` would change no
result and remove about 1.2 of their 3.3 ms on the snapshot (at most 0.3 ms on the V100);
that is a separate decision for the owner.

### What limits each candidate

- **R and R_fast:** the atomics (twelve per selected voxel), the double products in warps
  that are half idle, and the raster's stores and clears. On coarse meshes the atomics of all
  threads hit a few dozen addresses: 99 ms for 6 tetrahedra.
- **M:** reading the mask in the raster costs more than the stores it saves (2.67 against
  2.44 ms), and the voxel kernel is unchanged. It wins only with an empty mask, and not against F1_row.
- **F1:** in K3 a warp steps through the voxel code as often as its longest row needs. The
  data term alone took 14.5 ms with per-voxel atomics and `row_span`, 11.8 ms with the fast
  solver and 8.4 ms with per-row register sums, when R took 7.1 and R_fast 6.7 ms **[M]**. Its
  alpha loads coincide within a warp (the lanes are on the same simplex), which is why it is
  the fastest at 44 classes on the laptop.
- **F2:** nothing makes the lanes of a warp meet at the per-voxel code. Counted in the kernel,
  that code ran 517,320 times for 3,688,637 voxels: 7 of 32 lanes (5.5 on the V100). With a
  warp vote it ran 279,200 times (13 lanes), but the lanes then wait for the slowest search, and
  the row code ran 1.7 M times instead of 0.76 M. 30 % of the rows are filled, so a lane solves
  2.2 rows per selected voxel.
- **F3:** the per-voxel code ran 127,297 times (29 of 32 lanes) and the row code 265,379 times
  (30.8 lanes) **[M]**. 1,018,996 flushes, 12.2 M atomics. What remains, from ablations inside the
  kernel in one session (data term 6.12 ms, R_fast 6.92 ms, R 8.03 ms) **[M]**: pass 1 about
  2.0 ms; walking the shares in pass 2 (row starts, mask) 1.3 ms; likelihood loads and the
  contraction 0.5 ms; mixture, logarithm, divisions and weights 1.1 ms; the twelve double sums
  and the flushes 0.85 ms; fixed work outside the kernel 0.4 ms. Every lane is on another
  simplex, so loads do not coincide: with the alphas read from memory per voxel (28 loads) the
  data term took 6.91 ms. Phase 5A blamed these loads for the loss at 44 classes. Most of it
  was the L1 cache that F3's shared memory displaces
  ([Phase 5A.1](#what-limited-f3)). The kernel uses 167 registers in float32 (157 is the variant
  F3_h0, which holds no alphas) and 254 of 255 in float64, without spills. Three blocks fit per
  multiprocessor in float32 and two in float64 **[M]**, against about six for K3 with its 80
  registers **[I]**.

Sizes of F3, data term on the snapshot in the same session **[M]**: 16 rows per lane and round
6.12 ms, 8 rows 6.66, 32 rows 7.80; batches of 128 simplices 6.38, 256 simplices 6.68; 64 threads
per block 6.07 (within the noise of 128), 256 threads 9.54. The shipped K3 sizes (128 threads,
64 simplices) stay. With `row_span` in place of the fast solver F3 took 9.10 ms, more than R:
on the laptop F3 needs the solver to win.

### V100 and A100

One GPU each on Triton, `-arch=native`, adult template and coarse mesh only (no subject data
left the workstation), same driver, 50 rounds, median / p95 ms **[M]**:

| GPU, case | R | R_fast | M_fast | F1_row | F2_sync | F3 |
|---|---|---|---|---|---|---|
| V100, adult, 7 classes | 7.55 / 8.25 | 7.24 / 8.07 | 7.29 / 7.81 | 6.40 / 6.69 | 15.71 / 16.07 | **4.69 / 4.78** |
| V100, adult, 44 classes | 13.12 / 13.84 | 12.88 / 13.59 | 12.93 / 13.43 | 14.71 / 15.27 | 19.86 / 20.24 | **9.62 / 10.01** |
| V100, 48 tetrahedra on 256³ | 56.93 / 58.14 | 56.74 / 57.13 | 56.89 / 57.86 | 13.87 / 14.38 | 12.62 / 12.95 | **5.05 / 5.29** |
| A100, adult, 7 classes | 6.30 / 15.29 | 5.77 / 8.90 | 5.80 / 12.30 | 5.99 / 8.98 | 11.64 / 12.98 | **3.50 / 4.48** |
| A100, adult, 44 classes | 7.48 / 14.56 | **7.05 / 17.77** | 7.09 / 15.65 | 15.39 / 17.26 | 15.42 / 17.59 | 7.66 / 9.90 |
| A100, 48 tetrahedra on 256³ | 86.53 / 94.95 | 86.62 / 101.20 | 86.45 / 97.28 | 22.16 / 22.94 | 13.35 / 16.03 | **5.32 / 6.59** |

The A100 node was shared and its p95 values are noisy; the medians were stable across the three
cases.

V100 stages on the adult template, 7 classes **[M]**: R skip check 0.22, raster allocation 0.41,
raster 2.64, voxel kernel 2.88 ms; R_fast raster 2.30 ms; F3 traversal 3.50 ms; F1_row 5.22 ms.
At 44 classes the voxel kernel of R takes 8.45 ms and F3's traversal 8.63 ms, so F3 wins there
by what it saves on the raster. R_fast's raster (fast solver, weights not cleared) is 0.3 ms
shorter than R's on the V100, against 1.0 ms on the laptop. A100 stages, 7 classes: R raster 1.58 and voxel kernel 3.27 ms, R_fast raster
1.13 ms, F3 traversal 2.72 ms; at 44 classes R's voxel kernel 4.54 ms and F3's traversal 6.90 ms,
which is the tie in the table.

### Accuracy

Against CPU `accumulate_samseg` on identical inputs, then `vertex_grad` **[M]**. Every float32
candidate gives the same figures to the digits shown: they do the same per-voxel arithmetic.

| Case | cost − CPU | Moments rel. L2 | Moments max abs | Gradient rel. L2 | Gradient max abs |
|---|---|---|---|---|---|
| Snapshot, 7 classes, float32 | +9.9e−3 of 3,808,991.9 | 5.4e−8 | 2.0e−3 | 5.9e−8 | 2.0e−3 |
| Same, mixture in double | +5.2e−4 | 4.4e−8 | 9.8e−4 | 1.8e−8 | 2.4e−4 |
| Snapshot, 44 synthetic classes, float32 | +9.6e−3 of 3,384,947.8 | 8.0e−8 | 7.6e−6 | 6.8e−8 | 3.8e−6 |
| Adult template, 7 classes, float32 (V100) | +2.5e−2 of 6,799,073.6 | 3.5e−7 | 1.1e−4 | 9.3e−8 | 5.8e−6 |
| Snapshot, 7 classes, float64 (R, R_fast, F3) | −3e−9 | ≤ 9.2e−17 | ≤ 1.6e−12 | ≤ 1.4e−16 | ≤ 3.6e−12 |

The first experiment's reduced kernel had a gradient error of 9.0e−8 against the same reference.

**Twenty launches** on the snapshot in float32 **[M]**: R, R_fast and M return the same cost and
the same moments every time. The fused candidates return the same moments and a cost that varies
by at most 1.7e−8 (4e−15 relative): lanes add their cost sums to the slots in varying order.
In float64 the moments of every candidate vary in their last bits
([both dtypes](#checks-of-phase-5a1)): nothing rounds the double sums afterwards.

**Rejection** **[M]**: with one inverted tetrahedron every candidate returns `+inf` and zero moments.

**Two claims per voxel** (every tetrahedron listed twice, the case ADR 0014 excludes) **[M]**:
F3 returns exactly twice the cost and gives both copies the moments of the single mesh, in all
twenty launches. R returns the single cost and gives all moments to one copy; on this GPU it
was the second copy every time, but nothing guarantees which store lands last.

**Low evidence** **[M]**. Without a floor the CPU operation itself returns `+inf` on the real
snapshot: some selected voxels have a mixture of exactly zero. Scaling the likelihoods down in
float32 and varying the floor (cost; gradient relative L2 against the CPU):

| Likelihood scale | Floor | CPU cost | Mixture in float32 | Mixture in double |
|---|---|---|---|---|
| 1 | `FLT_EPSILON` | 3.808992e6 | same; 5.9e−8 | same; 1.8e−8 |
| 1e−20, 1e−30, 1e−38 | `FLT_EPSILON` | 5.880567e7 | same; ≤ 4.4e−8 | same; ≤ 4.2e−8 |
| 1e−42 (subnormal inputs) | `FLT_EPSILON` | 5.880567e7 | same; 2.3e−4 | same; 2.3e−4 |
| 1 | 1e−45 | 3.937348e6 | 3.937323e6; 3.4e−6 | 3.937348e6; 4.5e−6 |
| 1e−30 | 1e−45 | 2.587011e8 | 2.587003e8; 5.0e−5 | 2.587011e8; 1.2e−5 |
| 1e−38 | 1e−45 | 3.265598e8 | 3.265572e8; 4.6e−2 | 3.265598e8; 2.1e−4 |
| 1 | 1e−300 | 3.964315e6 | `+inf` | 3.979046e6; 1.2e−3 |
| 1e−30 | 1e−300 | 2.596288e8 | `+inf` | 2.601786e8; 0.18 |
| any | 0 | `+inf` | `+inf` | `+inf` |

With a floor that float32 represents as a normal number, the float32 mixture is as accurate as
the double one. A positive floor below the float32 range acts as zero, as ADR 0018 expected,
and the trial is rejected. The double mixture does not rescue that case: the corner
likelihoods are contracted in float32 either way (decision 2), and their underflow alone moves
the gradient by 1e−3 to 0.75.

### What the measurements say about the GPU

Microbenchmarks on the laptop GPU, all lanes active, time per lane and operation **[M]**:
float FMA 0.20 ps; `int64` add 0.5, multiply 1.6; float division 2.9; `logf` 4.5; `int64`
division 6.6–10.4 with small operands and 23.9 with operands of 2⁴⁰–2⁵⁰; double add or FMA 10.9
(55 times the float FMA); conversions between `int64`, float and double about 10; double division
110; double `log` 337; a global double `atomicAdd` 40.

- **Cost is per warp instruction, not per lane [M].** The same loop took the same time with 32,
  8 or 1 active lanes per warp. Code that runs with few active lanes costs as if all were.
- **A global double `atomicAdd` is the exception [M]:** 58 ps for a single active lane. It is
  the cheapest way to add doubles from sparse lanes.
- **Lanes do not meet on their own [M].** After divergent loops the hardware runs the following
  block for whichever lanes arrive (F2). A `__syncwarp()` or `__ballot_sync` makes them meet.
- **Loads that coincide across a warp are cheap; loads that differ are not [M]** (F3 with the
  alphas loaded per voxel: 6.91 against 6.12 ms; F3 against F1_row at 44 classes).
- **More resident blocks through spills did not help [M].** Forcing F3 to 4, 5, 6, 8 and 12
  blocks per multiprocessor with `__launch_bounds__` gave 7.44, 7.56, 8.27, 9.06 and 13.7 ms
  against 7.2–7.3 ms at three blocks (an experiment since removed from the source).
- On the V100 and the A100 double arithmetic and `int64` division are not the bottleneck: on
  the adult template at 44 classes R's voxel kernel takes 8.5 and 4.5 ms there, and R_fast's
  raster is 0.3 and 0.4 ms shorter than R's against 1.0 ms on the laptop **[M]**.

### Ideas that lost, and ideas not tried

Lost **[M]**: the mask-aware raster (M); naive fusion (F1); persistent lanes without and with a
warp vote (F2); dealing F3's pass-1 rows as K3 does so that record loads coincide (6 % slower:
a search per row and a second pass over the counts); larger batches, blocks or rounds for F3;
spilling registers for occupancy; switching to F1_row above eight classes (F): 17.7 against
23.2 ms at 44 classes on the laptop, but 14.7 against 9.6 ms on the V100 and 15.4 against
7.7 ms on the A100.

Not tried: `locate` followed by recomputed weights; sums in block-shared memory with no global
atomics (a flush from a few lanes would pay for twelve double adds per warp, see the cost
model); double-float sums in place of double registers (a change of numerics, about 0.8 ms on
the laptop only); reusing the plane values of pass 1 in pass 2 instead of recomputing row
indices with two divisions per row start; `ncu` (not permitted on the laptop) and `nsys`.

### Independent rerun

The launching session rebuilt the candidates and repeated `verify`, `accuracy snapshot7`,
`properties`, `spread snapshot7` and the four snapshot and adult timing cases on the laptop
(2026-12-21). Medians were within 3 % of the tables above for every candidate, and the accuracy
figures were the same **[M]**: on the real snapshot F3 6.74, R_fast 7.53, R 8.87 and the
prototype 12.17 ms.

An external review then ran `accuracy` on `coarse6`, `coarse48`, `snapshot7_nomask`,
`snapshot7_emptymask` and `adult44` (gradient relative L2 at most 6.6e−8), and memcheck and
synccheck on F3 without errors. It found two defects, both fixed in Phase 5A.1: F3 returned 0
instead of `+inf` for a skipped simplex on a grid without voxels, and the operand test of the
fast solver overflowed `int64_t` next to its limits.

### Limits

- One real mesh placement and image. The 44-class likelihoods and all adult-template
  likelihoods are synthetic and uniform, so they say nothing about real conditioning.
- The laptop throttles double arithmetic; the ranking at 44 classes differs between the laptop,
  the V100 and the A100. The cluster ran only meshes without subject data.
- Laptop timings drift by up to 15 % between runs. Rows of the tables are single sessions.
- The stage splits of F3 come from ablations that let the compiler remove code, so they do not
  add up exactly.
- The candidates trust their inputs. The library operation will add the host checks of ADR 0017.

## Layouts, class counts and float64 (Phase 5A.1, measured 2026-12-21)

[Phase 5A.1](../briefs/I5-cuda-samseg-cost.md#phase-5a1--follow-up-before-the-strategy-decision)
answers the questions the review of 5A left open. Same protocol, machine and code locations as
above. The library was not changed.

**Result.** F3 stored two 32-bit numbers per row in shared memory, 17.9 KB per block, and that
memory comes out of the L1 cache. With 16-bit numbers it is 9.8 KB (**F3s**), with the same
moments bit for bit. One kernel, F3s holding the first eight classes in registers (`F3s_p8`), then
gives, for complete evaluations in float32:

- **Channels last:** faster than the raster route R_fast at every class count from 7 to 44 on the
  laptop and the V100, and up to 32 on the A100, where the two are level at 44.
- **Channels first, 7 and 8 classes:** faster on the laptop (8.4 against 9.1 ms on the real
  snapshot, where F3 took 10.1 ms) and on the A100 (3.5 against 5.9 ms). On the V100 it wins at 7
  and is 4 % slower at 8.
- **Channels first, more classes:** the raster route wins, from 12 classes on the snapshot, 24 on
  the adult template (laptop and A100) and 8 on the V100. At 44 it is 1.5 to 4.7 times as fast.

In float64 the variant that holds no alphas is the fastest on the laptop.

The laptop ran slower than in the session of the 5A tables (F3 7.5–8.0 instead of 6.7 ms), so
compare only within a table.

### Variants

F3 is the candidate of Phase 5A and F3s the same traversal with 16-bit row spans. A grid whose
rows are longer than 65,535 voxels gets the 32-bit kernel, chosen at launch. The suffix says
which alphas a lane keeps in registers:

| Suffix | Alphas held | With more classes |
|---|---|---|
| none | up to 8 classes (Phase 5A) | reads all from memory, decided inside the kernel |
| `_h0` | none | reads all from memory |
| `_c12`, `_c16` | up to 12 or 16 classes | another kernel, `_h0`, chosen at launch |
| `_p8`, `_p4` | the first 8 or 4 classes | reads only the others from memory |

### Both layouts

Laptop, float32, median / p95 ms of 100 rounds. Both layouts of a case ran interleaved **[M]**:

| Case | Channels | R | R_fast | F3 | F3_h0 | F3s_h0 | F3s_p8 |
|---|---|---|---|---|---|---|---|
| Real snapshot, 7 classes | last | 10.51 / 11.07 | 9.15 / 9.78 | 8.04 / 8.53 | 9.07 / 9.71 | 8.25 / 8.81 | **7.84 / 8.35** |
| Real snapshot, 7 classes | first | 10.44 / 11.04 | 9.12 / 9.64 | 10.05 / 10.61 | 10.85 / 11.44 | 8.77 / 9.26 | **8.40 / 8.96** |
| Snapshot, 8 synthetic | last | 10.51 / 11.13 | 9.13 / 9.64 | 8.20 / 8.81 | 8.62 / 9.16 | 8.14 / 8.60 | **8.02 / 8.46** |
| Snapshot, 8 synthetic | first | 10.56 / 11.17 | 9.16 / 9.74 | 10.63 / 11.45 | 11.60 / 12.34 | 8.87 / 9.58 | **8.72 / 9.25** |
| Snapshot, 44 synthetic | last | 23.50 / 28.49 | 22.07 / 28.11 | 25.38 / 30.34 | 25.83 / 29.97 | **13.25 / 17.13** | 13.28 / 16.84 |
| Snapshot, 44 synthetic | first | 15.67 / 21.05 | **14.02 / 16.59** | 44.74 / 48.05 | 46.42 / 49.62 | 29.39 / 30.59 | 29.55 / 30.78 |
| Adult template, 8 | last | 14.86 / 15.54 | 13.49 / 14.42 | 9.63 / 10.14 | 10.36 / 10.92 | 9.56 / 10.09 | **9.32 / 9.99** |
| Adult template, 8 | first | 14.99 / 15.89 | 13.52 / 14.24 | 13.25 / 14.05 | 14.38 / 15.21 | 10.36 / 11.02 | **10.09 / 10.78** |
| Adult template, 44 | last | 36.67 / 43.77 | 35.03 / 40.94 | 38.99 / 44.38 | 38.19 / 43.28 | **18.59 / 23.16** | 19.00 / 23.12 |
| Adult template, 44 | first | 22.17 / 27.92 | **20.63 / 24.95** | 62.87 / 68.27 | 64.80 / 68.92 | 33.24 / 38.50 | 33.68 / 37.04 |

The raster routes gain from channels first at 44 classes, probably because the 32 neighbouring
voxels of a warp then share their sectors **[I]**. At 7 and 8 classes the layout makes no
difference to them.

The cases of the 5A table with channels last, one session per row **[M]**:

| Case | R | R_fast | F3 | F3s_p8 | prototype |
|---|---|---|---|---|---|
| Real snapshot, 7 | 9.68 / 10.33 | 8.55 / 9.09 | 7.50 / 8.05 | **7.28 / 7.82** | 13.18 / 14.01 |
| Snapshot, 44 | 22.14 / 24.46 | 20.78 / 22.27 | 24.35 / 25.86 | **12.29 / 13.11** | 26.39 / 28.56 |
| Real snapshot, no mask | 11.64 / 12.27 | 10.54 / 11.11 | 7.37 / 7.76 | **7.11 / 7.52** | |
| Real snapshot, empty mask | 6.61 / 6.89 | 5.50 / 5.65 | 4.13 / 4.44 | **4.06 / 4.38** | |
| Adult template, 7 | 13.87 / 14.58 | 12.76 / 13.40 | 8.92 / 9.64 | **8.52 / 9.16** | |
| 6 tetrahedra on 256³, 7 | 97.76 / 97.86 | 97.02 / 97.14 | 24.59 / 24.63 | **22.94 / 22.98** | |
| 48 tetrahedra on 256³, 7 | 58.50 / 61.49 | 57.01 / 61.33 | 7.21 / 7.48 | **7.09 / 7.40** | |

F3s needs the same pool memory as F3: 31.0 MiB, against 143.4 MiB for R_fast **[M]**.

### Number of classes

Median ms, synthetic classes except the snapshot's seven, 60 rounds on the snapshot and 50 on the
adult template **[M]**. The p95 is 5–14 % higher up to 16 classes and up to 41 % beyond. An empty
cell means that the launch would pick the `_h0` kernel. Bold is the fastest per layout.

Real mesh and mask, laptop:

| Classes | R_fast | F3 | F3_h0 | F3_c12 | F3_c16 | F3s_h0 | F3s_p8 | F3s_c12 | *first:* R_fast | F3s_h0 | F3s_p8 | F3s_c12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 8.93 | 7.88 | 8.90 | 7.82 | 9.92 | 8.09 | **7.65** | 7.76 | 8.80 | 8.51 | **8.15** | 8.21 |
| 8 | 8.93 | 7.95 | 8.43 | 7.93 | 10.09 | 7.97 | **7.79** | 7.90 | 8.91 | 8.61 | **8.42** | 8.49 |
| 9 | 9.22 | 9.39 | 9.18 | 8.03 | 10.26 | 8.14 | 8.05 | **8.02** | 9.08 | 9.12 | 9.03 | **8.85** |
| 12 | 9.55 | 10.11 | 9.82 | 8.39 | 10.48 | 8.61 | 8.50 | **8.27** | **9.40** | 10.12 | 10.04 | 9.96 |
| 16 | 10.45 | 11.15 | 11.12 | | 10.78 | 9.41 | **9.20** | | **9.86** | 11.57 | 11.72 | |
| 24 | 13.81 | 14.43 | 14.38 | | | 10.38 | **10.11** | | **10.99** | 16.01 | 15.95 | |
| 32 | 17.31 | 18.71 | 18.79 | | | 14.32 | **13.98** | | **13.66** | 20.55 | 20.74 | |
| 44 | 22.32 | 25.76 | 25.67 | | | **13.26** | 13.70 | | **14.28** | 29.25 | 29.46 | |

Adult template, laptop:

| Classes | R_fast | F3 | F3_h0 | F3_c12 | F3_c16 | F3s_h0 | F3s_p8 | F3s_c12 | *first:* R_fast | F3s_h0 | F3s_p8 | F3s_c12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 13.32 | 9.49 | 11.54 | 9.48 | 11.55 | 10.18 | **9.19** | 9.40 | 13.40 | 10.56 | **9.75** | 9.79 |
| 8 | 13.40 | 9.58 | 10.26 | 9.55 | 11.59 | 9.60 | **9.28** | 9.45 | 13.41 | 10.31 | **10.01** | 10.10 |
| 9 | 13.77 | 12.35 | 11.90 | 9.72 | 12.01 | 10.19 | 9.98 | **9.60** | 13.73 | 11.07 | 10.97 | **10.61** |
| 12 | 14.50 | 13.25 | 12.64 | 10.17 | 12.30 | 10.74 | 10.45 | **9.90** | 14.14 | 12.18 | 11.93 | **11.72** |
| 16 | 15.80 | 15.04 | 14.95 | | 12.92 | 11.94 | **11.59** | | 14.90 | 13.78 | **13.72** | |
| 24 | 21.49 | 20.44 | 20.15 | | | 13.49 | **13.39** | | **16.74** | 18.00 | 18.15 | |
| 32 | 25.87 | 27.39 | 27.93 | | | 20.63 | **20.19** | | **19.10** | 23.07 | 23.18 | |
| 44 | 34.91 | 39.26 | 38.99 | | | **19.03** | 19.73 | | **21.58** | 32.96 | 33.25 | |

- The crossover the review reported is there: F3 falls behind R_fast at nine classes on the
  snapshot, where its cache stops working. F3s has none with channels last.
- **Holding the first eight** (`_p8`) is within 6 % of the fastest fused variant at every count on
  the laptop and the A100, in one kernel without a choice at launch.
- **A cache of 12** keeps 168 registers and three blocks per multiprocessor on the laptop. It is up
  to 5 % faster than `_p8` at 9–12 classes and 1–2 % slower at 7 and 8. On the V100 and the A100 it
  needs 206–208 registers and one block less. With channels last it is then slower, but with
  channels first on the V100 it is 7–13 % faster than `_p8`.
- **A cache of 16** needs 188 registers and leaves two blocks. F3s_c16, not in the tables, took
  9.7 to 10.8 ms on the snapshot at 7 to 16 classes, 1.6–2.1 ms more than `_p8`.

### What limited F3

A simplex of the snapshot owns eleven selected voxels on average, in rows of 1.5. The lanes of a
warp are on different rows, so they rarely share a likelihood sector. An offline count on the
snapshot gives 157 MiB of 32-byte sectors with channels last and 509 MiB with channels first,
counting each sector once per simplex, for 98 MiB of data **[M]**. The raster route reads voxels
in memory order and touches almost every sector once.

Ablations, complete evaluations on the laptop, median ms of 60 rounds in one session per case
**[M]**:

| Variant | Snapshot, 7 | Snapshot, 44 | Adult, 8 |
|---|---|---|---|
| F3 | 7.78 | 23.92 | 9.50 |
| F3s_p8 | 7.61 | 12.23 | 9.16 |
| F3s_p8 with 800 unused bytes per block | 7.75 | 20.81 | 9.36 |
| F3s_p8 with 8,192 unused bytes | 7.73 | 20.81 | 9.29 |
| F3, channels first | 9.70 | 43.37 | 13.01 |
| F3, channels first, `one_class` | 7.73 | 10.97 | 9.35 |
| F3, channels first, `window` | 8.03 | 23.01 | 10.51 |
| F3s_p8, channels first | 8.16 | 29.24 | 9.92 |
| the same with 800 unused bytes | 9.61 | 43.07 | 12.94 |
| the same with 8,192 unused bytes | 9.68 | 43.38 | 12.92 |

- **`one_class`** reads all classes from the volume of the first (wrong results, same
  instructions). Channels first then costs the same as channels last or less, so the loss is the
  extra sectors.
- **`window`** folds the reads into 16,384 voxels per class (0.4 MiB at seven classes, 2.8 MiB at
  44). That removes 60–90 % of the loss. The expensive part is therefore what misses the L2 cache,
  or the address translation, which this does not separate.
- **The L1 cache is a step, not a slope.** `pad800` and `pad8192` add unused shared memory. 800
  bytes per block undo the gain of the 16-bit spans, and 8,192 cost no more. Three blocks of 9,752
  bytes take 28.6 KiB per multiprocessor and are fast. All nine configurations tried from 30.1 to
  52.6 KiB, with other paddings, block, batch and round sizes, were slow at 44 classes **[M]**.
  The hardware seems to split the memory shared with L1 in coarse steps, with one near 32 KiB
  including some rounding per block **[I]**. A smaller size did not help: 4,880 bytes per block gave
  the same or slower times at 7 classes.
- **On the other GPUs** the padding changes at most 5 % **[M]**, so there F3s gains little over F3.
  At 44 classes the window brings channels first from 43.4 to 10.9 ms on the V100 and from 16.7 to
  6.7 ms on the A100, close to channels last.

Remedies tried in throwaway copies of the kernel, data term with channels first on the snapshot at 7
classes, one session **[M]**:

| Change to F3 with a cache of 8 (8.65 ms) | ms |
|---|---|
| 16-bit spans | **7.06** |
| 8 rows per lane and round (also 9.8 KB) | 7.92 |
| 8 rows per lane and 16-bit spans | 7.96 |
| Load the row's next voxel together with the current one | 8.15 |
| The same with 16-bit spans | 7.03 |
| Two thirds of the resident blocks | 10.39 |
| First copy the selected likelihoods to channels last | 9.49 |
| For comparison: R_fast, channels first | 7.77 |

### Registers and float64

Laptop, no spills or stack in any kernel **[M]**. Blocks are those resident per multiprocessor:

| Alphas held | float32: registers, blocks | float64: registers, blocks |
|---|---|---|
| none (`_h0`) | 157 (first: 146), 3 | 164, 3 |
| 4 (`_p4`) | | 168, 3 |
| 8, branch in the kernel (F3) | 167 (first: 168), 3 | 254 (first: 250), 2 |
| 8, others from memory (`_p8`) | 168, 3 | 254 (first: 252), 2 |
| 12 (`_c12`) | 168, 3 | |
| 16 (`_c16`) | 188, 2 | |

In float32 the V100 and the A100 also fit three blocks with up to eight alphas and two with 12 or
16. In float64 the A100 is like the laptop, and the V100 fits only two blocks already with four
(206 registers) **[M]**. Shared memory per block is 17,944 bytes with 32-bit spans and 9,752 with
16-bit ones.

Float64, complete evaluations on the laptop, median ms, with the p95 in the first two rows **[M]**.
`F3_h4` is F3 with a cache of four, so with seven classes it reads all alphas from memory:

| Case | Channels | R_fast | F3 | F3_h4 | F3_p4 | F3_h0 | F3s_p8 | F3s_p4 | F3s_h0 |
|---|---|---|---|---|---|---|---|---|---|
| Real snapshot, 7 classes | last | 15.75 / 17.07 | 13.37 / 14.57 | 12.35 / 13.04 | 12.28 / 13.59 | 11.66 / 12.84 | 13.26 / 13.88 | 12.20 / 13.05 | **11.38 / 12.41** |
| Real snapshot, 7 classes | first | 15.70 / 16.63 | 13.88 / 14.68 | 12.84 / 13.32 | 12.63 / 13.61 | 12.25 / 13.08 | 13.42 / 14.33 | 12.22 / 13.13 | **11.54 / 12.47** |
| Snapshot, 8 synthetic | last | 15.99 | 13.63 | 12.82 | 12.74 | 12.06 | 13.67 | 12.65 | **11.80** |
| Snapshot, 8 synthetic | first | 16.09 | 14.35 | 13.41 | 13.17 | 12.73 | 13.85 | 12.71 | **12.04** |
| Adult template, 8 | last | 21.66 | 19.44 | 19.97 | 19.90 | 18.51 | 19.29 | 19.93 | **18.22** |
| Adult template, 8 | first | 21.62 | 19.80 | 20.41 | 20.27 | 19.05 | 19.52 | 19.72 | **18.35** |
| Snapshot, 44 synthetic | last | 27.53 | 28.10 | 31.82 | 32.14 | 31.00 | 24.05 | 23.05 | **22.37** |
| Snapshot, 44 synthetic | first | **27.16** | 47.87 | 48.91 | 47.69 | 47.91 | 32.50 | 35.23 | 34.16 |

Holding alphas does not pay in float64 on the laptop. Eight classes cost a resident block. Four
fit, but the kernel is still slower than with none. The per-voxel arithmetic is double, so the
loads it saves probably matter less **[I]**.

Float64 on the adult template with 8 classes on the other GPUs, median ms of 50 rounds **[M]**:

| GPU | Channels | R_fast | F3 | F3_h4 | F3_p4 | F3_h0 | F3s_p8 | F3s_p4 | F3s_h0 |
|---|---|---|---|---|---|---|---|---|---|
| V100 | last | 9.06 | 6.01 | 6.27 | 6.19 | 5.79 | 5.88 | 6.08 | **5.66** |
| V100 | first | **8.61** | 9.24 | 9.66 | 9.67 | 10.07 | 8.75 | 9.27 | 9.81 |
| A100 | last | 5.97 | 4.23 | 4.12 | 4.03 | 4.07 | 4.12 | **3.92** | 3.97 |
| A100 | first | 5.95 | 4.46 | 4.55 | 4.50 | 4.43 | **4.30** | 4.31 | 4.30 |

There `_h0` is within 2 % of the best, except with channels first on the V100, where it is 12 %
slower than `_p8` and 14 % slower than R_fast.

### V100 and A100 in both layouts

One GPU each on Triton, adult template and synthetic likelihoods only, 50 rounds, median / p95 ms
**[M]**:

| GPU, classes | Channels | R | R_fast | F3 | F3_h0 | F3s_h0 | F3s_p8 |
|---|---|---|---|---|---|---|---|
| V100, 8 | last | 7.57 / 9.03 | 7.15 / 8.36 | 5.11 / 5.92 | 5.11 / 5.52 | 5.07 / 5.86 | **4.99 / 6.13** |
| V100, 8 | first | 7.70 / 8.85 | **7.26 / 8.12** | 8.37 / 9.53 | 8.22 / 8.78 | 7.96 / 9.46 | 7.51 / 8.38 |
| V100, 44 | last | 14.15 / 15.40 | 13.57 / 15.11 | 11.05 / 11.44 | 10.82 / 11.80 | 10.44 / 11.46 | **10.16 / 10.86** |
| V100, 44 | first | 9.66 / 10.90 | **9.34 / 10.94** | 43.85 / 44.71 | 43.93 / 45.42 | 43.84 / 45.43 | 43.97 / 45.02 |
| A100, 8 | last | 6.39 / 10.57 | 5.93 / 12.04 | 3.55 / 4.74 | 3.63 / 5.05 | 3.58 / 4.76 | **3.42 / 4.72** |
| A100, 8 | first | 6.39 / 12.35 | 5.96 / 12.03 | 3.84 / 4.75 | 4.00 / 4.72 | 3.90 / 4.73 | **3.62 / 4.78** |
| A100, 44 | last | 7.58 / 9.79 | **7.14 / 12.57** | 7.65 / 8.65 | 7.58 / 9.00 | 7.55 / 8.71 | 7.15 / 8.42 |
| A100, 44 | first | 6.86 / 11.06 | **6.44 / 13.12** | 16.93 / 17.94 | 16.90 / 17.76 | 16.73 / 18.08 | 16.45 / 17.12 |

Class sweep on the V100, median ms **[M]**:

| Classes | R_fast | F3 | F3_h0 | F3_c12 | F3_c16 | F3s_h0 | F3s_p8 | F3s_c12 | *first:* R_fast | F3s_h0 | F3s_p8 | F3s_c12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 7.21 | 4.90 | 5.33 | 5.30 | 5.47 | 5.21 | **4.79** | 5.21 | 7.17 | 7.36 | 6.67 | **6.21** |
| 8 | 7.21 | 4.97 | 5.12 | 5.36 | 5.55 | 5.01 | **4.86** | 5.28 | 7.18 | 7.90 | 7.50 | **6.87** |
| 9 | 7.25 | 5.51 | 5.53 | 5.39 | 5.55 | 5.41 | **5.15** | 5.29 | **7.26** | 8.94 | 8.88 | 7.71 |
| 12 | 7.90 | 5.74 | 5.75 | 5.54 | 5.68 | 5.61 | **5.39** | 5.42 | **7.38** | 11.61 | 11.55 | 10.34 |
| 16 | 8.13 | 6.08 | 6.04 | | 6.02 | 5.98 | **5.78** | | **7.48** | 15.53 | 15.37 | |
| 24 | 9.68 | 7.09 | 7.21 | | | 6.88 | **6.77** | | **7.95** | 23.45 | 23.32 | |
| 32 | 11.42 | 9.16 | 9.25 | | | 8.92 | **8.62** | | **8.87** | 31.54 | 31.46 | |
| 44 | 13.71 | 10.52 | 10.86 | | | 10.32 | **9.86** | | **9.31** | 44.12 | 44.00 | |

Class sweep on the A100, median ms **[M]**:

| Classes | R_fast | F3 | F3_h0 | F3_c12 | F3_c16 | F3s_h0 | F3s_p8 | F3s_c12 | *first:* R_fast | F3s_h0 | F3s_p8 | F3s_c12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 5.91 | 3.44 | 3.90 | 3.81 | 3.86 | 3.82 | **3.32** | 3.73 | 5.93 | 3.95 | **3.48** | 3.86 |
| 8 | 5.93 | 3.51 | 3.63 | 3.89 | 3.94 | 3.54 | **3.38** | 3.81 | 5.93 | 3.89 | **3.57** | 3.91 |
| 9 | 5.94 | 4.00 | 4.00 | 3.87 | 3.92 | 3.92 | **3.59** | 3.78 | 5.95 | 4.21 | **3.92** | 3.98 |
| 12 | 5.99 | 4.17 | 4.18 | 3.97 | 4.00 | 4.09 | **3.75** | 3.87 | 5.97 | 4.54 | 4.26 | **4.23** |
| 16 | 6.03 | 4.50 | 4.48 | | 4.33 | 4.39 | **4.13** | | 6.01 | 5.70 | **5.33** | |
| 24 | 6.20 | 5.05 | 5.11 | | | 4.93 | **4.77** | | **6.10** | 9.10 | 8.88 | |
| 32 | 7.21 | 7.50 | 7.48 | | | 7.46 | **6.90** | | **6.43** | 12.08 | 11.91 | |
| 44 | **7.13** | 7.59 | 7.62 | | | 7.50 | 7.17 | | **6.39** | 16.54 | 16.42 | |

- The V100 suffers most from channels first. F3s_p8 is 3–4 % slower than R_fast at 8 classes there,
  in both the table and the sweep, and 22 % at 9.
- On the A100 the p95 of the raster routes at 8 classes is about twice the median, that of the
  fused ones up to 40 % higher. The cause is not known. Other jobs on the node are one candidate.

### Checks of Phase 5A.1

- **Empty grid.** Every candidate returns 0, or `+inf` with a skipped simplex, and zero moments on
  grids with an extent of zero on each axis in turn, as the CPU does. The Phase 5A library returned
  0 for the skipped simplex. The kernel now also runs on an empty grid, where it finds no rows.
  Part of `properties`.
- **Operand test.** `is_fast_operand` compares unsigned and accepts exactly |v| < 2⁴⁷. The change
  costs no measurable time (F3 7.91 against 7.95 ms, 100 rounds).
- **Row solver.** `verify` compares `fast_row_span` with `row_span` on 2²⁶ random rows in each of
  1D, 2D and 3D, on the device and on the host, where the undefined-behaviour sanitizer aborts on an
  overflow. It also checks the operand test, the conversion and the quotient by themselves. No
  mismatch **[M]**, and host and device agree on every count and on a hash of all spans. Of the
  201 million rows, 94 million took the fallback path (box or operands), 47 million had a quotient
  beyond 2¹⁹ and 35 thousand ended at a quotient within 12 of it. A quarter of the boxes are drawn
  within 3 voxels of the longest one of the fast path, and one face in eight has an operand next to
  2⁴⁷ or the `int64_t` limits. The V100 and the A100 passed with 2²⁴ rows per dimension.
- **Meshes.** With the corrected operand test the solver and the weights still equal `row_span` and
  `barycentric` on the snapshot, three jittered and two scaled versions of it, the adult template,
  both coarse meshes and the long grid **[M]**.
- **Would they notice?** Four faults put into a copy of the solver were all reported: the old
  operand test (by the sanitizer on the host and as mismatches on the device), one correction step
  removed, the box limit raised by six voxels, and operands up to 2⁴⁹ **[M]**.
- **Accuracy.** Eleven cases in both layouts and both dtypes against the CPU operation in the same
  layout, including a grid with rows of 70,400 voxels, which takes the 32-bit kernel. The float32
  moments and gradients of all candidates of a case agree. The largest gradient relative L2 is
  9.3e−8 in float32 (`adult7`; 5.9e−8 on the real snapshot) and 5e−14 in float64 (`coarse6`; 3e−16
  on the snapshot and the adult template) **[M]**.
- **Failures are now loud.** A candidate that throws returns NaN and leaves the moments of the one
  before it. `accuracy` printed those with a NaN cost when two candidates ran out of memory at 44
  classes in float64. The driver now raises, and it releases the memory torch caches, so that every
  case fits on 8 GB. The affected case was measured again. No other run reported such an error.
- **Sanitizer.** memcheck and synccheck report no errors for F3s_p8 in float32 and F3s_h0 in
  float64, in both layouts, on the snapshot, 48 coarse tetrahedra and the long grid **[M]**.

**Twenty launches** on the snapshot, both layouts alike **[M]**:

| Candidate | dtype | Cost range | Moments that vary, of 4,067,916 | Largest range |
|---|---|---|---|---|
| R, R_fast | float32 | 0 | 0 | 0 |
| F3, F3s | float32 | ≤ 1.6e−8 | 0 | 0 |
| R_fast | float64 | 0 | 1.44 million | 1.8e−12 |
| F3, F3s | float64 | ≤ 1.3e−8 | 47 thousand | 4.5e−13 |

In float32 rounding the double sums once hides their varying last bits. That is an observation
on this input, not a guarantee.

**Independent rerun.** The launching session rebuilt the candidates and repeated both layouts on
the laptop at 7, 8 and 44 classes on the snapshot and 8 on the adult template. Medians were within
3 % of the table above and no ranking of R_fast, F3 and F3s_p8 changed. In a session with the
prototype on the real snapshot F3s_p8 took 7.43 ms, R_fast 8.88 and the prototype 13.49. The solver
check passed on 2²⁴ rows per dimension from another seed, and `properties` and `accuracy` (four
cases) passed **[M]**. The V100 and A100 numbers and the sanitizer runs were not repeated.

### Recommendations for ADR 0018

The owner accepted these on 2026-12-21, with option A for the last question
([decisions 13–17](../decisions/0018-cuda-samseg-cost.md#decided-at-the-phase-5a1-gate-2026-12-21)).

| Question | Recommendation | Why |
|---|---|---|
| Strategy | F3s alone, in both layouts | See the comparison with R_fast below. On the real snapshot it takes 45 % less time than the prototype, and 31 instead of 143 MiB |
| More than eight classes | The same kernel, holding the first eight classes and reading the others from memory (`_p8`) | No second kernel. A separate kernel without the cache, the current recommendation, is 1–9 % slower with channels last from 9 to 32 classes on the three GPUs, and 3–4 % faster at 44 on the laptop only. A cache of 12 gains at most 5 % on the laptop |
| Alphas held in float64 | None | On the snapshot 11.4 ms against 12.2 with four and 13.3 with eight; 164 registers instead of 254, three blocks instead of two. On the V100 with channels first eight would be 11 % faster |
| Floor that overflows `T` | The same error as decision 10 | With a floor of 1e39 the CUDA kernel rejects every trial, while the CPU returns a finite cost (−3.31e8 on the snapshot). 3.4e38 still works in both |

Time of a complete evaluation with F3s_p8 relative to R_fast, float32 **[M]**:

| Case | 7 classes, last | 7, first | 8, last | 8, first |
|---|---|---|---|---|
| Snapshot, laptop | −14 % | −8 % | −12 % | −5 % |
| Adult template, laptop | −31 % | −27 % | −31 % | −25 % |
| Adult template, V100 | −34 % | −7 % | −30 % | **+3 %** |
| Adult template, A100 | −44 % | −41 % | −42 % | −39 % |

One question is new. **Channels first with many classes** is where F3s alone is slow: 29 ms at 44
classes on the snapshot, more than the prototype (26 ms, which reads channels last), when R_fast
takes 14 ms.

| Option | For | Against |
|---|---|---|
| A. F3s alone, and document that channels last is faster above eight classes (recommended) | One kernel to test. Both local shared-GMM files merge to eight classes. The interface does not change, so B can follow later | With channels first at 44 classes 1.5–2.1 times the time of R_fast on the laptop, 2.6 on the A100 and 4.7 on the V100 |
| B. The raster route as well, chosen at launch for channels first above a class threshold | Best time everywhere | A second kernel and its tests, 112 MiB more memory, a wait for the skip check, and a threshold that differs between meshes and GPUs (8 to 24 here) |

### For Phase 5B

- **Shared memory.** Keep a block at or below 9,752 bytes, which is the exact sum of its arrays.
  800 more bytes cost 70 % at 44 classes with channels last on the laptop, 18 % on the real snapshot
  with channels first and 2 % there with channels last. On the V100 and the A100 at most 5 %. A test
  cannot see this.
- **Registers.** 168 is the last count that leaves three blocks per multiprocessor on the laptop
  (65,536 registers, 128 threads per block, steps of eight), and the float32 kernels use all of them.
- **Long rows.** The 16-bit spans need another storage for rows longer than 65,535 voxels. In 1D
  such rows are plausible. Without a fallback the long grid gave `+inf`. Three storages in one
  session, complete evaluations in float32, median ms of 50 rounds, laptop, channels last / first
  **[M]**:

| Spans | Shared bytes, blocks | Long grid (rows of 70,400 voxels) | Real snapshot, 7 |
|---|---|---|---|
| 16 bits, 32-bit fallback (F3s_p8) | 9,752, 3 | 1.90 / 2.03 | 6.91 / 7.42 |
| `uint32_t` | 17,944, 3 | 1.90 / 2.04 | 7.05 / 8.81 |
| `int64_t` | 34,328, 2 | 2.12 / 2.23 | 8.88 / 10.45 |
| For comparison: R_fast | | 4.69 / 4.78 | 7.90 / 7.98 |

  A 64-bit fallback costs 10–12 % on the long grid and has no limit on the row length. Unsigned 32
  bits only move the limit from 2³¹ to 2³² voxels. All of them gave the same gradient error on the
  long grid (7.5e−8). The two extra storages were built in a throwaway copy.
- **No classes.** With C = 0 the mixture is the floor alone. R_fast and F3s_p8 agree with the CPU to
  float32 rounding, and reject the trial for a floor of zero **[M]**.
- **Floors.** The largest float32 value works as a floor. 3.4028236e38, 1e39 and 1e−300 reject the
  trial where the CPU returns a finite cost **[M]**. ADR 0018 makes them errors.
- `verify`, `properties` and `accuracy` contain the cases a test needs.

### Limits of Phase 5A.1

- All class counts except the snapshot's seven use synthetic, uniform likelihoods. The values do
  not steer the kernels, so the timings should hold **[I]**, but the accuracy figures at other
  counts say nothing about real conditioning.
- The step in the L1 cache was found on one GPU generation. Whether others have one elsewhere was
  not tried.
- The remedies and the sizes of shared memory were tried in throwaway copies of the kernel that
  are not in the repository.
- 3D only, as in 5A.

## The shipped operation (Phase 5B, measured 2026-12-23)

CUDA `accumulate_samseg` is the fused traversal F3s of Phase 5A.1 in one, two and three dimensions:
[`accumulate_kernels.cuh`](../../csrc/src/accumulate_kernels.cuh), launched from
[`accumulate_cuda.cu`](../../csrc/src/accumulate_cuda.cu). [ADR 0018](../decisions/0018-cuda-samseg-cost.md)
is its contract. [`bench_accumulate.py`](../../benchmarks/samseg_data_term/bench_accumulate.py) times it
through the public Python API ([commands](#the-cuda-operation-phase-5b)).

**Result.** On the real snapshot in float32 a complete evaluation takes 7.3 ms against 13.6 ms for the
CUDA prototype in the same session, and 29.3 against 58.4 ms with half the voxel size **[M]**. It
needs 31 MiB of pool memory at both sizes. There the moments and the gradient differ from the CPU
operation by 6e−8 relative L2 in float32 and 6e−16 in float64. In 1D and 2D it is 2.5 to 7.0 times
as fast as the chain of generic operations. With 44 classes and channels first a raster route would
be faster, as [decided](../decisions/0018-cuda-samseg-cost.md) (17).

**Which kernel.** Numbers are for the *shipped kernel*, the one in the library, unless they are marked
*earlier kernel*. That was the first complete version, a few hours older. It differs in how it reads
the classes beyond the first eight ([Loads per voxel](#loads-per-voxel)). Up to eight classes in
float32 the two took the same time within 1 % **[M]**.

**Protocol.** As in [Phase 5A](#complete-evaluations): `setup_simplices`, `accumulate_samseg` and
`vertex_grad` with reused outputs and the cost on the host, contenders in a new random order each
round, 1.5 s of warm-up, median / p95 in ms. On the laptop another process held an idle CUDA context
open, so that the GPU did not suspend between programs ([why](build.md#gotchas)). One table is one
session or, where it says so, one session per row. The clock differs between sessions: `setup_simplices`,
which does not depend on the layout, took 0.61 ms in one and 0.81 ms in another. So do not compare
the two layouts of a table with one session per row.

### Against the candidate and the prototype

One session of 150 rounds on the snapshot, laptop. The last column repeats the whole session twice.
The candidates are those of commit `49424b8`, `F3s_p8` in float32 and `F3s_h0` in float64 **[M]**:

| Case | Channels | Public | Candidate | Public / candidate, three sessions |
|---|---|---|---|---|
| Real snapshot, 7 classes, float32 | last | 7.31 / 8.82 | 7.30 / 9.25 | 1.001, 0.986, 0.986 |
| Real snapshot, 7 classes, float32 | first | 7.79 / 9.07 | 7.89 / 10.47 | 0.987, 0.975, 0.974 |
| Snapshot, 8 synthetic, float32 | last | 7.42 / 8.99 | 7.37 / 8.47 | 1.008, 1.016, 1.017 |
| Snapshot, 8 synthetic, float32 | first | 7.90 / 10.03 | 8.06 / 10.03 | 0.981, 0.972, 0.976 |
| Snapshot, 44 synthetic, float32 | last | 11.66 / 14.81 | 11.54 / 14.03 | 1.010, 1.010, 1.010 |
| Snapshot, 44 synthetic, float32 | first | 26.82 / 27.65 | 27.20 / 28.27 | 0.986, 0.986, 0.985 |
| Real snapshot, 7 classes, float64 | last | 12.12 / 14.79 | 12.44 / 15.37 | 0.975, 0.966, 0.982 |
| Real snapshot, 7 classes, float64 | first | 12.35 / 15.21 | 12.16 / 14.58 | 1.016, 1.013, 1.003 |

The prototype took 13.63 / 16.77 ms on the first case, so the public operation takes 0.536, 0.536 and
0.534 of its time in the three sessions.

### The same head at 0.5 mm

The same mesh and volume on twice as many voxels per axis. Voxel centres are integers, so the vertices
move by x′ = 2x + 0.5 on each axis, composed with the affine of the case and applied on the GPU in its
dtype. The snapshot's likelihoods and mask are repeated 2 × 2 × 2. The adult template has synthetic
likelihoods of the full size. Laptop, one session per row of 60 rounds in float32 and 50 in float64,
1 mm → 0.5 mm **[M]**:

| Case | Channels | Public | Ratio | Candidate | R_fast | Prototype | ns per selected voxel |
|---|---|---|---|---|---|---|---|
| Real snapshot, 7, float32 | last | 6.82 / 7.45 → 29.32 / 31.60 | 4.30 | 6.95 → 29.46 | 7.81 → 52.87 | 12.66 → 58.39 | 1.85 → 1.00 |
| Real snapshot, 7, float32 | first | 8.37 / 9.43 → 38.55 / 43.02 | 4.61 | 8.28 → 38.00 | 9.19 → 55.24 | | 2.27 → 1.31 |
| Adult template, 8, float32 | last | 8.27 / 9.08 → 38.17 / 41.69 | 4.62 | 8.22 → 38.51 | 11.81 → 85.79 | | 1.18 → 0.68 |
| Adult template, 8, float32 | first | 10.43 / 11.84 → 53.32 / 60.40 | 5.11 | 10.22 → 52.58 | 13.56 → 87.65 | | 1.49 → 0.95 |
| Real snapshot, 7, float64 | last | 9.81 / 10.70 → 56.41 / 60.24 | 5.75 | 9.89 → 57.17 | 13.56 → 90.90 | | 2.66 → 1.92 |
| Real snapshot, 7, float64 | first | 11.19 / 12.27 → 64.68 / 69.74 | 5.78 | 10.75 → 64.78 | 14.82 → 92.88 | | 3.03 → 2.20 |
| Adult template, 8, float64 | last | 15.51 / 16.89 → 107.25 / 111.96 | 6.91 | 15.82 → 105.78 | 18.23 → 139.76 | | 2.22 → 1.92 |
| Adult template, 8, float64 | first | 16.65 / 17.87 → 119.56 / 125.83 | 7.18 | 16.70 → 121.07 | 18.95 → 138.80 | | 2.38 → 2.14 |

- The snapshot has 3,688,637 selected voxels at 1 mm and 29,462,798 at 0.5 mm, the adult template
  6,998,400 and 55,987,200.
- **What grows.** Eight times the voxels cost 4.3 to 7.2 times as much. On the snapshot in float32,
  channels last, the data term grows from 5.85 to 28.20 ms. The rest depends on the mesh only:
  `setup_simplices` 0.61 → 0.61, `vertex_grad` 0.50 → 0.49, the affine on the vertices 0.09 → 0.09 and
  the pull-back Aᵀg 0.11 → 0.11. With the last two the evaluation takes 6.99 → 29.43 ms. Rows get
  twice as long but only about four times as many, so solving them costs less per voxel **[I]**.
- The raster route grows faster, 6.0 to 7.7 times, since it clears and writes the whole grid.
- In float64 with channels first, 7 classes at 1 mm, the public operation took 1.041 times as long as
  the candidate in this session. Two sessions of 200 rounds with this case alone gave 0.990 and 0.991.

### Many classes and the raster route

44 synthetic classes in float32 with both layouts in one session, laptop, 60 rounds **[M]**:

| Case | Public, last | R_fast, last | Public, first | R_fast, first | Public: first / last | First: public / R_fast |
|---|---|---|---|---|---|---|
| Snapshot | 12.30 / 18.25 | 21.45 / 37.21 | 27.12 / 29.82 | 13.53 / 21.29 | 2.20 | 2.00 |
| Adult template | 17.69 / 22.15 | 35.26 / 44.10 | 30.78 / 37.20 | 20.83 / 28.28 | 1.74 | 1.48 |

### 1D and 2D

Regular Kuhn grids that cover 4,194,304 samples, 8 synthetic classes, no mask, laptop, 50 rounds, one
session per mesh, layout and dtype. The generic chain is `setup_simplices`, `rasterize`, `interpolate`,
the cost and its field gradient in Torch, `interpolate_vjp_bary`, `simplex_moments` and `vertex_grad`. It
agrees with the CPU operation to 1.1e−6 relative L2 in float32 and 2.7e−15 in float64. Public
operation, median / p95, and median of the chain **[M]**:

| Mesh | float32, last | chain | float32, first | chain | float64, last | chain | float64, first | chain |
|---|---|---|---|---|---|---|---|---|
| 1D, 65,536 segments | 1.54 / 1.99 | 7.71 | 2.42 / 3.48 | 6.59 | 5.06 / 6.90 | 14.60 | 4.84 / 7.13 | 12.57 |
| 1D, 4,096 segments | 1.58 / 1.70 | 11.11 | 2.41 / 2.70 | 10.01 | 4.81 / 5.20 | 20.46 | 4.28 / 4.93 | 18.89 |
| 2D, 131,072 triangles | 2.18 / 2.32 | 9.42 | 2.43 / 2.71 | 8.27 | 6.16 / 6.66 | 18.09 | 6.33 / 6.92 | 15.73 |
| 2D, 2,048 triangles | 1.81 / 1.87 | 10.14 | 2.71 / 2.81 | 9.21 | 5.97 / 6.55 | 17.84 | 6.27 / 6.63 | 16.12 |

One simplex is handled by one block. A grid covered by a few very long segments therefore gets no
parallelism across blocks: two segments over 2.15 billion voxels, without classes, took 3.5 s in float32
and 14.1 s in float64 (one call each) **[M]**.

### V100 and A100 at both sizes

One Tesla V100-PCIE-32GB and one A100-SXM4-80GB on Triton, adult template with synthetic likelihoods,
60 rounds with 8 classes in float32 and 50 otherwise, one session per row, 1 mm → 0.5 mm, shipped kernel
([recipe](build.md#cluster-checks-triton)) **[M]**:

| GPU | Classes, dtype | Channels | Public | Ratio | R_fast | Public / R_fast |
|---|---|---|---|---|---|---|
| V100 | 8, float32 | last | 4.82 / 5.07 → 21.52 / 22.64 | 4.46 | 7.24 → 63.64 | 0.67 → 0.34 |
| V100 | 8, float32 | first | 7.45 / 8.58 → 71.28 / 76.85 | 9.57 | 7.20 → 65.31 | 1.04 → 1.09 |
| V100 | 8, float64 | last | 5.63 / 6.04 → 26.55 / 28.18 | 4.72 | 9.08 → 78.21 | 0.62 → 0.34 |
| V100 | 8, float64 | first | 9.75 / 12.01 → 81.03 / 90.50 | 8.31 | 8.72 → 78.48 | 1.12 → 1.03 |
| V100 | 44, float32 | last | 9.06 / 10.36 → 53.81 / 59.70 | 5.94 | 13.62 → 100.62 | 0.67 → 0.53 |
| V100 | 44, float32 | first | 43.27 / 48.52 → 419.79 / 426.44 | 9.70 | 9.31 → 78.74 | 4.65 → 5.33 |
| A100 | 8, float32 | last | 3.39 / 4.45 → 15.77 / 17.21 | 4.66 | 5.85 → 38.05 | 0.58 → 0.41 |
| A100 | 8, float32 | first | 3.56 / 5.27 → 19.60 / 21.46 | 5.51 | 5.86 → 38.15 | 0.61 → 0.51 |
| A100 | 8, float64 | last | 3.83 / 6.18 → 18.49 / 19.31 | 4.82 | 6.09 → 42.98 | 0.63 → 0.43 |
| A100 | 8, float64 | first | 4.34 / 4.95 → 26.69 / 29.04 | 6.15 | 6.07 → 43.34 | 0.72 → 0.62 |
| A100 | 44, float32 | last | 6.23 / 7.38 → 36.02 / 37.38 | 5.78 | 7.19 → 50.11 | 0.87 → 0.72 |
| A100 | 44, float32 | first | 15.67 / 17.06 → 145.06 / 148.33 | 9.26 | 6.45 → 43.28 | 2.43 → 3.35 |

- **Against the candidate** the public operation took 0.975 to 1.001 times as long with 8 classes
  in float32. With 44 classes and channels last it took 0.90 → 0.92 on the V100 and 0.87 → 0.83 on the A100,
  because it reads the classes [in chunks](#loads-per-voxel). The *earlier kernel* was level with the
  candidate there (0.96 to 1.00).
- With channels last it beats the raster route in every row.
- **Channels first gets worse on larger grids.** On the V100 it costs 8.3 to 9.7 times as much at 0.5 mm,
  more than the eightfold voxels. In float32 it then takes 3.3 times as long as channels last with 8
  classes and 7.8 times with 44. On the A100 these are 1.2 and 4.0 times. Against the raster route it
  takes 5.3 times as long on the V100 at 44 classes and 0.5 mm. ADR 0018, decision 17, says 1.5 to 4.7
  times, which was measured at 1 mm. The cause was not isolated. The [ablation](#what-limited-f3) of
  Phase 5A.1 had tied the loss to reads that miss the L2 cache or to address translation, and a larger
  grid moves the classes of a voxel further apart **[I]**.
- In 1D and 2D (8 classes, float32, channels last, the four meshes [above](#1d-and-2d)) it is 3.5 to 7.0
  times as fast as the generic chain on the V100 and 3.0 to 6.8 times on the A100.
- **Accuracy** against the CPU at 8 classes: gradients within 9.5e−8 relative L2 in float32 at both sizes
  and 4.6e−16 in float64 at 0.5 mm. No simplex was skipped and no voxel claimed twice. The pool memory is
  that of the laptop.

### Loads per voxel

A lane keeps the alphas of the first eight classes in registers (float32) and reads the others from
memory, one likelihood and D + 1 alphas per class. At 44 classes in 3D that is 8 + 36 · 5 = 188 loads
per voxel.

The *earlier kernel* had the source loop, the registers and the shared memory of its candidate, and was
still slower at 44 classes: 1.075 to 1.084 times the candidate with channels first on the adult
template, 1.033 to 1.037 on the snapshot, and 1.007 to 1.017 with channels last (three sessions of 200
rounds each) **[M]**.

**Cause.** A lane issues instructions in order and stalls at the first one that needs a value still on
its way. The time depends on how many groups the loads form, not on how many loads there are. In the
device code (`cuobjdump -sass`) nvcc had unrolled the loop over the classes four times in the library
and eight times in the candidate, and with channels first it had split each unrolled body into two
groups. That made 19 waits per voxel in the library and 10 in the candidate. With channels last both
had 10, which fits the smaller difference. Why nvcc chose differently is not known.

**What ships.** Classes are read in chunks of one 32-byte cache sector, eight floats or four doubles
(`classes_at_once`). The chunk's loop is unrolled completely, and the compiler then issues 37 or 38 of
the 40 loads of a float32 chunk before the first addition, and all 20 in float64. The one to seven
classes left over form a last chunk with every class under its own condition. Its loads become
predicated instructions and also issue together. With 16-bit spans the kernel counts in narrower
integer types. Without the registers this frees, the compiler does not keep a whole chunk in flight.
At 44 classes the shipped kernel takes 0.985 to 1.010 times the candidate's time on the snapshot
([above](#against-the-candidate-and-the-prototype)) and 0.945 (last) and 0.963 (first) on the adult
template **[M]**.

**What else was tried**, in throwaway copies of the *earlier kernel* that are not in the repository.
Times relative to the candidate, float32, 44 classes, laptop, mostly 60 rounds. Where a variant was
timed in several sessions the range is given. Differences below 1 to 2 % are noise **[M]**:

| Variant | Adult, first | Snapshot, first | Adult, last | Snapshot, last |
|---|---|---|---|---|
| Earlier kernel | 1.057–1.085 | 1.013–1.063 | 0.998–1.022 | 0.996–1.025 |
| `#pragma unroll` with 8 | 1.046–1.052 | 1.011–1.029 | 1.010–1.012 | 0.999–1.022 |
| Narrower integers | 1.024 | 1.009 | 1.011 | 1.018 |
| Both | 1.053 | 1.025 | 0.976 | 0.993 |
| Both, unrolled 12 times | 1.004–1.009 | 0.987–0.998 | 0.954–0.956 | 0.968–0.976 |
| Both, unrolled 16 times | 1.028 | 1.010 | 0.979 | 1.000 |
| Every class under a condition, chunks of 8 | 1.039 | 1.013 | 0.988 | 1.002 |
| Every class under a condition, chunks of 4 | 0.995 | 0.996 | 1.016 | 1.024 |
| Whole chunks of 8, then one of 1 to 7 | 0.972–0.979 | 0.963–0.977 | 0.940–0.942 | 0.959–0.991 |
| **The same, skipped when no class is left** (ships) | 0.975 | 0.963 | 0.941 | 0.963 |
| Whole chunks of 8, then 4 + 2 + 1 classes | 0.956–0.978 | 0.967–0.994 | 0.939–0.952 | 0.960–0.985 |

- Without the skip the adult template with 8 classes, channels first, took 5 % longer, because the
  switched-off instructions of the last chunk still issue.
- 4 + 2 + 1 is as good at 44 classes, but at 15 it took 0.986 to 0.995 (first) and 0.991 to 0.999
  (last) of the candidate's time, against 0.965 and 0.954 for the shipped loop.
- Eight doubles at once are too many: 1.038 to 1.042 (last) and 1.020 to 1.025 (first) in float64 at 44
  classes. Four gave 0.997 and 1.006.
- Padding a missing class with a zero alpha changed the last bits of the moments, because the compiler
  then split the fused multiply-add.

### Registers and shared memory

`build/cpp/core/benchmarks/accumulate resources` prints this for the GPU it runs on. No kernel uses
local memory. A block shares 9,752 bytes with 16-bit spans and 34,328 with the 64-bit ones that rows
beyond 65,535 voxels need. Registers with channels last / first, and resident blocks per
multiprocessor **[M]**:

| dtype, D | Laptop, 16-bit | blocks | Laptop, 64-bit | blocks |
|---|---|---|---|---|
| float32, 1 | 95 / 95 | 5 | 95 / 96 | 2 |
| float32, 2 | 144 / 148 | 3 | 158 / 156 | 2 |
| float32, 3 | 167 / 168 | 3 | 167 / 168 | 2 |
| float64, 1 | 72 / 72 | 7 | 72 / 80 | 2 |
| float64, 2 | 128 / 126 | 4 | 126 / 124 | 2 |
| float64, 3 | 158 / 166 | 3 | 156 / 164 | 2 |

In 3D with 16-bit spans the V100 uses 166 / 166 registers in float32 and 168 / 167 in float64, the A100
168 / 166 and 168 / 168, with three blocks each. The 64-bit spans leave two on the V100 and three on the
A100 **[M]**.

### Accuracy and memory

Against the CPU operation on identical arrays, 1 mm → 0.5 mm. No simplex was skipped and no voxel
claimed twice at either size. Both layouts agree to the digits shown, except in float64, where the
larger value is given **[M]**:

| Case | Cost, relative | Moments, relative L2 | Gradient, relative L2 |
|---|---|---|---|
| Real snapshot, 7, float32 | 2.6e−9 → 2.6e−9 | 5.4e−8 → 4.9e−8 | 6.0e−8 → 5.0e−8 |
| Adult template, 8, float32 | 3.7e−9 → 3.7e−9 | 3.4e−7 → 5.8e−7 | 9.7e−8 → 8.5e−8 |
| Real snapshot, 7, float64 | 1.2e−15 → 2.2e−15 | 1.3e−16 → 6.2e−16 | 1.6e−16 → 2.7e−16 |
| Adult template, 8, float64 | 4.1e−16 → 9.6e−16 | 1.6e−16 → 3.5e−16 | 2.6e−16 → 2.9e−16 |

Most of the default memory pool in use during one data term, 1 mm → 0.5 mm: 31.0 → 31.0 MiB in float32
(the double sums of 338,993 simplices) and 8 KiB in float64 at both sizes. R_fast needs 143 → 930 MiB
on the snapshot and 140 → 899 on the adult template. The prototype uses 48 → 52 MiB of the pool and
keeps 246 → 872 MiB of device memory outside it **[M]**.

### A moving mesh, and the prototype on every GPU

Every other timing in these notes evaluates the **same vertex positions** in every round, and compares
with `meshing_cu` on the laptop only. Neither code keeps anything between evaluations, so this should not
matter, and it does not. Here both get the same new positions before every evaluation, untimed: a smooth
random warp of the starting mesh, on average 3.3 voxels away from the previous one at 1 mm. The prototype
is built from `serious_rast9.cu` with its own flags for each GPU. Float32, channels last, 25 to 60 rounds
in random order, setup to vertex gradient, no affine and no prior **[M]**:

| GPU | Case | tetvox | `meshing_cu` | tetvox / `meshing_cu` |
|---|---|---|---|---|
| Laptop | Real snapshot, 7, 1 mm | 6.75 / 6.99 | 12.41 / 12.96 | 0.54 |
| Laptop | Real snapshot, 7, 0.5 mm | 29.43 / 30.27 | 58.13 / 59.47 | 0.51 |
| Laptop | Adult template, 8, 1 mm | 9.23 / 9.88 | 17.42 / 18.81 | 0.53 |
| Laptop | Adult template, 8, 0.5 mm | 44.17 / 45.88 | 99.48 / 100.95 | 0.44 |
| Laptop | Adult template, 44, 1 mm | 17.39 / 18.52 | 34.13 / 37.40 | 0.51 |
| V100 | Adult template, 8, 1 mm | 5.69 / 6.82 | 10.58 / 10.77 | 0.54 |
| V100 | Adult template, 8, 0.5 mm | 29.26 / 30.69 | 101.50 / 102.86 | 0.29 |
| V100 | Adult template, 44, 1 mm | 10.02 / 11.11 | 15.21 / 15.37 | 0.66 |
| V100 | Adult template, 37, 0.5 mm | 56.06 / 57.73 | 109.87 / 110.98 | 0.51 |
| V100 | Adult template, 44, 0.5 mm | 63.92 / 65.08 | crashes | |
| A100 | Adult template, 8, 1 mm | 3.88 / 4.96 | 8.79 / 8.92 | 0.44 |
| A100 | Adult template, 8, 0.5 mm | 20.02 / 20.58 | 85.27 / 86.30 | 0.23 |
| A100 | Adult template, 44, 1 mm | 6.78 / 7.80 | 11.48 / 11.56 | 0.59 |
| A100 | Adult template, 37, 0.5 mm | 35.32 / 37.17 | 94.86 / 95.72 | 0.37 |
| A100 | Adult template, 44, 0.5 mm | 40.77 / 42.14 | crashes | |

- **Fixed or moving makes no difference.** Three more regimes ran in each session: fixed positions, new
  warps with the L2 cache overwritten before every call, and a descent whose next positions come from the
  last gradient. The medians of either code stay within 2.5 % of the table in all of them.
- The adult template has synthetic likelihoods and, because the prototype requires a mask, one of all
  ones. tetvox gets the same mask, so its times are not those of the tables above, which have none.
- **The prototype cannot run 44 classes at 0.5 mm.** It indexes the likelihoods with a 32-bit
  `pixel_idx * K + k` (`serious_rast9.cu:1676`), which overflows above 2^31 − 1 elements. On both cluster
  GPUs 37 classes (2.10e9) run and 38 (2.16e9) stop with an illegal memory access. tetvox ran 44 in a
  session of its own. 37 classes repeated there took 55.63 ms on the V100 and 35.92 on the A100, within
  2 % of the table, so running alone does not change its times.
- **Agreement.** Costs agree to 1.2e−5 relative, except in some descent steps at 44 classes, 1 mm, where
  they differ by up to 4.0e−3. In the three such steps checked, tetvox matched its CPU operation to 3e−9
  and the prototype did not. The cause was not isolated. After a last warp tetvox matched the CPU
  operation in every case of the table (cost 4e−9, gradient 1e−7 relative L2).
- Gradients on the whole snapshot disagree, for the [known reason](#the-gradient-is-ill-conditioned-where-the-mixture-is-almost-zero).
  Over voxels with a mixture of at least 1e−2 they agree to 2 to 4 % with a cosine of at least 0.999 on
  the starting mesh and three warped ones.
- One of the random warps inverted a tetrahedron. tetvox returned its documented infinite cost there.

The scripts and logs are local (`scratch/poc/`, gitignored).

### Limits of Phase 5B

- The moving meshes are random warps and a crude clamped descent, not the steps of a samseg run.
- The likelihoods at 0.5 mm are those of 1 mm repeated, or synthetic. The timings should hold for a
  real 0.5 mm image **[I]**, since the values do not steer the kernel except through the mask.
- 44 classes at 0.5 mm need 9.3 GiB of likelihoods and do not fit the laptop.
- The V100 and the A100 ran only the adult template, because the snapshot must stay on the laptop.

## What this means for the plan

These were observations of 2026-12-16 for the owner's decisions. Since then
[ADR 0018](../decisions/0018-cuda-samseg-cost.md) settled items 1 and 2 for CUDA, and Phase 5B ships
the fused traversal instead of the reduced route.

1. **The reduced CUDA route meets the bar.** It was planned for Phase 6
   ([R5 §D](../research/briefs/R5-interpolation-efficiency.md#d-generic-reduced-and-fused-costs)).
   The generic chain of Phase 3 does not meet it once double arithmetic or 44 classes are used.
2. **Precision.** For this cost, float32 per-voxel arithmetic with double atomics gave the
   accuracy of all-double at the speed of all-float32. R6's decision D1 recommends all-double
   for ops 7–11 and defers a float32 mode to Phase 5; this measurement is evidence for deciding
   the policy of a reduced cost kernel separately.
3. **CPU integration.** Replacing the NumPy cost with a separate native cost took the
   float64 evaluation from 586–658 ms to 137–144 ms. The public fused path took 39–41 ms.
4. **Masks.** Rasterising only where the mask is set was expected to remove up to half of the
   4.2 ms raster on this image. [Measured in Phase 5A](#what-limits-each-candidate), it does
   not: reading the mask costs more than the stores it saves.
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

### The CUDA operation (Phase 5B)

From the repository root, with nothing else on the GPU for the first four:

```bash
bench=benchmarks/samseg_data_term/bench_accumulate.py
python $bench time snapshot7 --rounds 150     # with the prototype
python $bench time snapshot44 --channels-first
python $bench large snapshot7                 # 1 mm against 0.5 mm, with the stages
python $bench time line65536 line4096 plane256 plane32   # 1D and 2D against the generic chain
python $bench accuracy snapshot7 adult8 --fine           # against the CPU
python $bench peak adult8                     # pool memory: one case per process
build/cpp/core/benchmarks/accumulate resources        # registers, shared bytes, resident blocks
build/cpp/core/benchmarks/accumulate check 67108864   # row solver, random rows per dimension
```

Cases: `snapshot<C>` and `adult<C>` for C classes (`snapshot7` is the real one), and `line<n>`, `plane<n>`
and `cube<n>` for grids of n^D Kuhn cubes in 1D, 2D and 3D. Options: `--channels-first`, `--float64`,
`--fine` for half the voxel size, `--rounds`. `adult<C>` needs only the adult template, the snapshot
cases the [local inputs](#inputs). `scripts/check.sh` builds the `accumulate` program and runs its
`check` with 2²¹ rows per dimension.

### Phase 5A and 5A.1 candidates

These sources left the repository after Phase 5B. Work in a checkout of `49424b8`, for example
`git worktree add <directory> 49424b8`.

```bash
cd benchmarks/samseg_data_term
./build.sh                          # builds everything; prints kernel counts and spills
./build.sh candidates solver_check  # only these; compiler output in build_<target>.log
python bench_candidates.py          # every part and case
python bench_candidates.py time snapshot7 snapshot44    # one part, some cases
python bench_candidates.py verify adult7 coarse6 coarse48 long3   # runs without the snapshot

# Phase 5A.1. Use --rounds to change the 50 rounds of a timing.
python bench_candidates.py layouts snapshot7 adult8 --rounds 100   # both channel layouts
python bench_candidates.py classes snapshot --rounds 60            # 7 to 44 classes, one mesh
python bench_candidates.py classes adult12                         # one class count
python bench_candidates.py float64 snapshot7
python bench_candidates.py ablation adult8
python bench_candidates.py resources       # registers, shared memory and resident blocks
python bench_candidates.py verify coarse48 --random-rows 16777216  # per dimension
compute-sanitizer --tool memcheck python bench_candidates.py accuracy coarse48 \
    --names F3s_p8 F3s_p8_first F3s_h0_f64 F3s_h0_first_f64        # also --tool synccheck
```

Parts: `verify` (fast solver against `row_span`, on random rows and on meshes), `time`, `stages`,
`counts`, `accuracy`, `properties` (rejection, empty grids, two claims per voxel), `spread`,
`evidence`, `peak`, and those of Phase 5A.1 above. The command exits with status 1 if a check of
`verify` or `properties` fails or a candidate throws. Cases: `snapshot<C>` and `adult<C>` for C
classes (`snapshot7` is the real one), `snapshot7_nomask`, `snapshot7_emptymask`, `coarse6`,
`coarse48`, `long3`. Results merge into `scratch/samseg_bench/results_candidates.json`.
The adult and coarse cases need only `atlases/adult_template/atlas_adult.npz`, which is what
ran on the cluster ([recipe](build.md#cluster-checks-triton)): build `_core` with CMake, copy
it into `src/tetvox/` and put `src` on `PYTHONPATH`.
