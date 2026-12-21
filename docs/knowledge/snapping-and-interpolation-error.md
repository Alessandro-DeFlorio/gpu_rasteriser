# Snapping and the interpolation error (facts, 2026-12-14)

What snapping the vertices to the 2⁻ᵏ lattice does to the interpolated field, its gradients and an
optimiser's cost, with measurements. Notation as in `raster.hpp` and R1 §2.2: `S = 2ᵏ`, k =
`snap_bits`; `q_i = round(v_i·S)` are the snapped vertices in lattice units, and `q_i / S` the
same in voxels; `δ_i = v_i − q_i/S` is the snapping offset of vertex i; `g_i` are the per-vertex
values; `π_i(x)` are the barycentrics that tetvox returns. Code: `csrc/include/tetvox/raster.hpp`
(`snap`, `setup_simplex`, `barycentric`). Example with figures: `examples/python/snapping_error.py`.
Measurement scripts were throwaway (scratch); their method is given with each number.

## 1. What snapping does
- `q = round(v·2ᵏ)` in double, to nearest with ties to even (ADR 0007). float32 positions are
  converted to double first, exactly. The product is exact (power of two), so this rounding is
  the only one. **[verified]** (`snap` in `raster.hpp`)
- A vertex therefore moves by `|δ_i| ≤ 2^-(k+1)` voxel per axis: 3.05e-5 at k = 14.
  **[verified]**: the maximum measured on the adult atlas and the mcrib final mesh is exactly
  3.052e-5 at k = 14 and 4.883e-4 at k = 10.
- Why: on the lattice, ownership is decided by exact integer arithmetic, which is what makes the
  rasteriser watertight (ADR 0006). Floating-point tests in float64 leave 23,166 of 6,998,400
  voxels of the adult template grid not owned exactly once (R1 §2.1).
- The lattice compared with the inputs: a float32 coordinate in [128, 256) already has a spacing
  of 2⁻¹⁶ (R1 §2.4). So stored float32 atlases often lie on the lattice at large k: at k = 19,
  96.7 % (adult) and 98.5 % (mcrib final) of the vertices have `δ = 0`, and every vertex does at
  k ≥ 23 (adult) or k ≥ 22 (mcrib). At k = 14, 12.0 % and 0.1 %. **[verified]** (measured)
  Positions computed in double by an optimiser have no such alignment.

## 2. One geometry
Ownership, the barycentrics π and `∂π/∂v` all use the snapped vertices (ADR 0006). So π is the
exact barycentric coordinate of the voxel centre in the *snapped* simplex, up to the rounding of
the dtype (§4). The backward pass treats snapping as the identity (straight-through). The result:
tetvox interpolates exactly on a mesh whose vertices moved by `δ_i`. **[verified]** (ADR 0006;
`barycentric` in `raster.hpp`)

## 3. Error of the interpolated field
Let `g` be the piecewise-linear field of the original mesh, `g_s` its linear form on simplex s
(extended to all of space), and `g̃(x) = Σ_i π_i(x) g_i` what tetvox gives at a voxel centre x
owned by s.

**Within a simplex (exact).** Let `φ` be the affine map that sends the snapped simplex onto the
original one, `φ(q_i/S) = v_i`. For x in the snapped simplex, `φ(x) = Σ_i π_i(x) v_i
= x + Σ_i π_i(x) δ_i`, and `g̃(x) = Σ_i π_i(x) g_s(v_i) = g_s(φ(x))`. Since `g_s` is linear:

    g̃(x) − g_s(x) = ∇g_s · Σ_i π_i(x) δ_i

**[inferred]** (derivation). **[verified]**: on the quickstart mesh (2D, linear field) the
measured error minus this formula is at most 2.2e-15 in float64 and 1.2e-6 in float32 for every
k = 0…24. On 200,000 random owned voxels × all classes of the adult atlas (alphas, K = 44) and the
mcrib final mesh (K = 41), float64, k = 14, it is at most 1.3e-15.

So the error is the linear interpolation of the per-vertex errors `∇g_s · δ_i`. It peaks at the
vertices that snapping moved most: the "bumps" in the error maps of the examples. **[inferred]**

**Bound.** `|Σ π_i δ_i|` is at most `2^-(k+1)` per axis (π ≥ 0, Σπ = 1), so
`|g̃(x) − g_s(x)| ≤ ‖∇g_s‖₁ · 2^-(k+1)`. Against the true field `g(x)`, x may lie in a
neighbouring simplex s′ of the original mesh. `φ(x)` lies in s, and the segment from x to
`φ(x)` is shorter than `√D · 2^-(k+1)`, so g's Lipschitz constant along it gives

    |g̃(x) − g(x)| ≤ max over the simplices around x of ‖∇g_s‖₁ · 2^-(k+1).

**[inferred]** (derivation). The measured error stays below the per-simplex bound: the largest
ratio of error to `‖∇g_s‖₁ 2⁻¹⁵` over the sampled voxels and classes is 0.935 (adult) and 0.947
(mcrib). On the quickstart mesh the bound `‖a‖₁ 2^-(k+1)` holds at every k in float64, and
in float32 until the dtype's floor (§4) exceeds it, at k ≥ 18. **[verified]**

**Real meshes** (float64, k = 14; alphas as values; method: per-tet gradients from the unsnapped
vertices, `np.linalg.solve` on the edge matrix). **[verified]**

| | adult template | mcrib final (deformed) |
|---|---|---|
| `max_K ‖∇g_s‖₁` per tet: median / p99 / max (per voxel) | 0.344 / 1.68 / 6.8 | 0.436 / 1.75 / 9.92 |
| bound at k = 14 for that max / median tet | 2.1e-4 / 1.0e-5 | 3.0e-4 / 1.3e-5 |
| sampled voxels, error vs `g_s` (max over classes): p50 / p99 / max | 9.0e-9 / 9.3e-6 / 5.5e-5 | 2.2e-16 / 1.0e-5 / 6.0e-5 |
| whole grid vs a k = 19 rasterisation: max / mean of the per-voxel max | 6.3e-5 / 7.8e-7 | 1.3e-4 / 8.3e-7 |
| voxels whose owner differs between k = 14 and k = 19 | 115 of 7.0 M | 49 of 3.4 M |

- The median error is about 0 because most voxels lie in tets whose alphas are constant (zero
  gradient). The error concentrates where the priors change, at structure boundaries.
  **[verified]** (the p50 values)
- The k = 19 reference has its own error, at most `‖∇g‖₁ 2⁻²⁰` (≤ 9.5e-6 here). k = 19 is the
  largest k at which neither mesh skips a tet (see §6).
- In exact arithmetic the snapped interpolant is a convex combination of vertex alphas.
  Stored weights are nonnegative, but rounding when reconstructing π₀ can introduce a small
  negative weight (§4). `test_barycentric_bounds` allows for this rounding.

## 4. Rounding of the dtype
- `π_j = (T(t_j) + f_j) · T(2ᵏ/D)` (ADR 0008). `t_j` is an exact int64 converted to T, `f_j` is
  exact for k ≤ 24, and `2ᵏ/D` is correctly rounded. So π_j carries a few ulps of T relative to
  its magnitude ≤ 1: about 1e-7 in float32 and 1e-16 in float64. **[inferred]** The CPU tests
  bound it by 1e-6 and 1e-12 against exact rationals. **[verified]** (`rasteriser-cpu.md`)
- The raster stores π₁…π_D. On the adult atlas at k = 14, the NumPy reconstruction
  `pi_0 = 1 - bary.sum(axis=-1)` was negative at 1,656 of 6,998,400 owned samples in float32
  (minimum −1.19e−7) and 1,374 in float64 (minimum −2.22e−16). Among these, 276 and 356
  samples respectively had at least one negative interpolated prior. **[verified 2026-12-15]**
  Rasterise the half-open grid (180, 216, 180) on the CPU and run the
  [NumPy reference](../../tests/interpolation_reference.py) function `interpolate` on
  the samples with negative π₀ using all 44 classes. The
  [SAMSEG pilot](samseg-math.md#swapping-costs) checks the active mixture before taking its log.
- The interpolation `Σ π_i g_i` adds the rounding of `g` itself in T. The quickstart field reaches
  about 10. The original NumPy sum reached a float32 floor of 7.6e-7 (about one ulp at 8–16)
  from k ≈ 19. See the [native comparison](#phase-2d-integration-and-cpu-optimisation-pilot).
  **[verified]**
- So float64 only buys accuracy when `‖∇g‖₁ 2^-(k+1)` is below float32's floor: k ≳ 18 for
  unit-size gradients. At the default k = 14 both dtypes give similar errors (1.44e-5 against
  1.39e-5 on the quickstart mesh with the NumPy sum). **[verified]**

### Native CPU forward interpolation (Phase 2A)

**[verified 2026-12-15]** On the adult atlas at k = 14, the native field matched the
[NumPy helper](../../tests/interpolation_reference.py) exactly when supplied with float64
values and the original stored weights, then cast to the input dtype. This comparison
keeps π₀ reconstruction in the input dtype while widening products and additions per
[ADR 0015](../decisions/0015-cpu-interpolation.md). Only the independent helper receives
mixed dtypes. All real arrays of a native call have one dtype.

| Input dtype | Max absolute error against the widened helper before final cast | Max absolute difference from the original same-dtype helper | Entries differing from the original |
|---|---:|---:|---:|
| float32 | 5.96e-8 | 1.19e-7 | 4,621 of 360,448 |
| float64 | 0 | 0 | 0 of 360,448 |

No sample changed its winning class. The layouts agreed after moving the channel axis.
The output bytes matched between one and four OpenMP threads in each dtype.
These observations concern this sample and build. Compiler contraction can change
the last bits of float64 sums on other builds.

The [native atlas test](../../tests/test_interpolation_cpu.py) loads the 44-class mesh
in each dtype, rasterises the half-open (180, 216, 180) grid on CPU and takes 8,192
flat indices without replacement using `np.random.default_rng(20261215)`.
Run `python -m pytest -q tests/test_interpolation_cpu.py -k adult_atlas` with
`OMP_DYNAMIC=FALSE` and `OMP_NUM_THREADS=1` or `4`. For the same-dtype comparison
pass the original mesh values to the helper instead of widening them.

### Native CPU interpolation gradients (Phase 2B)

**[verified 2026-12-16]** The [VJP tests](../../tests/test_interpolation_vjp_cpu.py)
compare each CPU call independently with the [NumPy reference](../../tests/interpolation_reference.py)
from the pilot in `94c4916`. Move the upstream channel axis to the end and widen the upstream
vector to double for both references. Leave the stored weights in their input dtype
for op 8 and widen vertex values before subtraction for op 9. The native calls use a
single real dtype. Test the provisional zero-vector shortcut separately because the
pilot evaluates every owned sample even if its upstream vector is zero.

**Comparison rule.** For finite test data, let k count the incident contributions to
a vertex component (op 8) or the channels in a dot product (op 9). Let A be the sum of
their absolute magnitudes. Use double unit roundoff u = 2⁻⁵³ and γₙ = nu/(1 − nu).
Accept the interval around the unrounded pilot result with radius 2γₖ₊₁ A, casting both
endpoints once to the output dtype. Each side allows k − 1 additions, one product and
one difference along a term's path. This tests cancellation without dividing by the
possibly tiny result. Separate exact cases catch premature rounding of weights,
products and differences. The bound is a test criterion for these fixtures.

**Workloads.** Use the default 14 snap bits, both field layouts and each input dtype.
All selected samples were owned and had a nonzero upstream vector.

- Disk uses the [example](../../examples/python/differentiable_interpolation.py) mesh
  (64 × 64, 81 vertices, 128 triangles, two channels, jitter seed 0). Cast positions
  and vertex values to the test dtype before setup and interpolation. Give the
  double-precision squared-error cost the native field widened to double and the
  example's shifted target. Cast its gradient back to the test dtype.
- Adult uses the 8,192 samples from the forward check above, with 54,598 vertices,
  338,993 tetrahedra and 44 channels. After drawing the indices, use the same generator
  for independent uniform upstream components in [−1, 1), as in `test_adult_atlas`.
- Cancellation uses the two cases in `test_cancellation_and_high_fan_in`. Pair
  4,096 random terms with their negatives, scaling upstream by 2¹². Scatter to two
  vertices for op 8 or reduce 8,192 channels of one sample for op 9.

**Maximum absolute differences.** For each layout and thread count, check 20 calls
separately from timing. The errors below compare to the unrounded double pilot.
Spread is the largest elementwise max minus min within a fixed configuration. The
table takes the maximum over both layouts and the one- and four-thread runs.

| Workload | Dtype | Op 8 error | Op 9 error | Op 8 spread |
|---|---|---:|---:|---:|
| Disk | float32 | 1.26e-6 | 2.96e-8 | 0 |
| Disk | float64 | 2.13e-14 | 0 | 7.11e-15 |
| Adult | float32 | 4.00e-7 | 5.96e-8 | 0 |
| Adult | float64 | 5.33e-15 | 2.22e-16 | 6.66e-15 |
| Cancellation | float32 | 9.34e-10 | 1.27e-11 | 4.80e-10 |
| Cancellation | float64 | 8.02e-10 | 1.26e-10 | 5.18e-10 |

Both disk and adult float32 results matched the rounded pilot exactly. Op 8 matched
the rounded pilot with one thread on all cases. With four threads its atomic updates
can arrive in different orders. Op 9 showed zero variation across repetitions,
layouts and thread counts. Its summation order can differ from NumPy's `einsum`.

**CPU timing.** Median / p95 in microseconds per Python call, with five warm-ups
and 50 timed calls using `time.perf_counter_ns()`. Reuse a disjoint `out=` and include
validation, zeroing and any scratch allocation and conversion. Exclude setup,
rasterisation, cost evaluation, layout conversion and oracle work. This was the
Phase 2B working tree on `acbc41f`, editable Release build, GCC 13.3, Python 3.12,
NumPy 2.5.5, Core Ultra 5 235H. Run separate processes with `OMP_DYNAMIC=FALSE`,
`OMP_NUM_THREADS=1` or `4`, `OMP_PROC_BIND=close`, `OMP_PLACES='{0},{1},{2},{3}'`
and `OPENBLAS_NUM_THREADS=1`. Thread affinity was CPU 0 or CPUs 0–3 respectively.
Clock speed was uncontrolled. These timings describe this run only.

| Workload | Dtype | Axis | Op 8, 1 thread | Op 8, 4 threads | Op 9, 1 thread | Op 9, 4 threads |
|---|---|---:|---:|---:|---:|---:|
| Disk | float32 | −1 | 129.7 / 140.0 | 168.6 / 211.3 | 12.1 / 12.5 | 38.4 / 49.3 |
| Disk | float32 | 0 | 132.6 / 137.3 | 165.2 / 209.9 | 13.0 / 13.8 | 26.3 / 28.8 |
| Disk | float64 | −1 | 259.5 / 297.8 | 83.2 / 93.2 | 24.2 / 24.8 | 20.5 / 30.4 |
| Disk | float64 | 0 | 261.3 / 269.4 | 81.5 / 92.5 | 26.0 / 27.3 | 20.4 / 23.0 |
| Adult | float32 | −1 | 21784 / 24066 | 4544 / 5250 | 2524 / 2966 | 563 / 961 |
| Adult | float32 | 0 | 21144 / 22449 | 4311 / 5352 | 2706 / 3047 | 604 / 881 |
| Adult | float64 | −1 | 10555 / 11688 | 3807 / 4451 | 2834 / 3246 | 694 / 973 |
| Adult | float64 | 0 | 19769 / 21659 | 3835 / 4319 | 2066 / 3406 | 761 / 1042 |

**Storage.** For nonempty samples, op 8's float32 buffer occupies 8NC bytes, calculated from its shape.
That is 1,296 bytes on the disk, 19,218,496 on the adult mesh even for the sampled
raster, and 48 for the cancellation scatter. All measurements above predate the
[empty-sample shortcut](build.md#phase-2b-review), which uses zero scratch bytes
when the sample count is zero. Float64 accumulates directly into the
output. Op 9 needs no heap buffer in either dtype and has D local double sums per
active worker. These figures exclude caller storage, allocator and runtime overhead.

### Native CPU geometry gradients (Phase 2C)

**[verified 2026-12-16]** The [geometry tests](../../tests/test_interpolation_geometry_cpu.py)
compare the two reductions with the unchanged NumPy pilot. For op 10 count the
owned samples $k_s$ per simplex and sum $|\pi_j \bar g_m|$ for each output component.
For op 11 count all incident corners $k_v$ from valid simplices, including repeated
indices. For component $d$ sum $|m_{s,j,m}| |(A_s^{-1})_{md}|$ over those corners
and $m$. Taking absolute values before the dot product preserves the scale of
cancelling terms. Apply the Phase 2B interval above with $\gamma_{k_s+1}$ for
moments and $\gamma_{D k_v+2}$ for positions, allowing for
normal scaling, multiplication and summation. The interval endpoints round once
to the public dtype. Separate exact tests cover rounding and nonfinite masking.

In float64, both unchanged costs passed continuous finite differences for positions
and values in 1D–3D and one-lattice-step position differences through the native
forward path with unchanged owners (absolute tolerance 2e-8). The direct Van Leemput
§2.1 position formula agreed within 1e-12 on synthetic meshes including face ties
and 8,192 samples of the 44-class adult atlas.

**Workloads.** Disk and Adult use the Phase 2B inputs above. Cancellation has four
cases, each using 4,096 random terms paired with their negatives, seed 20261215,
scale 2¹², and length-three segments for geometry. The synthetic cases supply
weights and owners directly.

- **Samples** puts 8,192 samples in one segment. **Corners** puts one sample in
  each of 8,192 segments sharing vertex zero, with distinct other vertices.
  The three values at vertex zero are all zero and the other vertices carry ones.
  This keeps op 9 active and isolates the two types of high fan-in.
- **Scatter** and **Channels** repeat the Phase 2B fixtures. Scatter's constant
  values make all barycentric gradients zero, exercising the shortcuts. Channels
  reduces 8,192 channels of one sample.

**Maximum absolute error / spread.** Compare op 10 using native op 9 gradients
widened to double, retaining the supplied weights for π₀. Give op 11 fixed moments
from the op 10 pilot cast to the public dtype, then widen for the op 11 reference.
For the full backward pass, propagate the same field gradient through ops 8–11
and compare both final outputs with an uninterrupted double pilot using widened
values and upstream data, the original weights and the same setup. This includes
the effects of native intermediate rounding. All references are unrounded at
the comparison point.

For each dtype, layout and thread count, check 20 calls separately from timing.
Spread is the largest elementwise range within a configuration. Report maxima
across both layouts and thread counts. All one-thread spreads were zero.

| Workload | Dtype | Op 10 | Op 11 | Chain positions | Chain values |
|---|---|---:|---:|---:|---:|
| Disk | float32 | 2.49e-7 / 0 | 1.19e-7 / 0 | 1.40e-7 / 0 | 1.26e-6 / 0 |
| Disk | float64 | 2.66e-15 / 0 | 4.44e-16 / 4.44e-16 | 4.44e-16 / 4.44e-16 | 2.13e-14 / 1.42e-14 |
| Adult | float32 | 5.86e-8 / 0 | 2.80e-8 / 0 | 6.95e-8 / 0 | 4.00e-7 / 0 |
| Adult | float64 | 6.94e-18 / 6.94e-18 | 1.11e-16 / 1.73e-18 | 1.25e-16 / 3.47e-18 | 7.11e-15 / 8.44e-15 |
| Samples | float32 | 6.95e-10 / 7.42e-10 | 3.36e-18 / 0 | 1.50e-10 / 2.03e-10 | 1.12e-9 / 5.34e-10 |
| Samples | float64 | 6.11e-10 / 7.32e-10 | 0 / 0 | 1.49e-10 / 2.55e-10 | 6.28e-10 / 4.58e-10 |
| Corners | float32 | 4.52e-4 / 0 | 1.04e-4 / 2.26e-10 | 3.08e-4 / 2.11e-10 | 1.22e-4 / 2.62e-10 |
| Corners | float64 | 0 / 0 | 4.28e-10 / 2.98e-10 | 3.30e-10 / 2.20e-10 | 5.53e-10 / 4.15e-10 |
| Scatter | float32 | 0 / 0 | 0 / 0 | 0 / 0 | 9.60e-10 / 2.91e-10 |
| Scatter | float64 | 0 / 0 | 0 / 0 | 0 / 0 | 6.42e-10 / 5.17e-10 |
| Channels | float32 | 3.74e-18 / 0 | 1.87e-18 / 0 | 2.79e-12 / 0 | 1.22e-4 / 0 |
| Channels | float64 | 0 / 0 | 0 / 0 | 2.77e-11 / 0 | 0 / 0 |

**CPU timing.** Median / p95 in microseconds per Python call or complete backward
pass. The chain runs 8, 9, 10 and 11 in order, writing both gradients and reusing
disjoint outputs for every stage. Use the same Phase 2B timing method and machine
above, working tree on `c82fae8` with GCC 13.3, Python 3.12.16 and NumPy 2.5.5.
Five warm-ups precede 50 calls timed with `time.perf_counter_ns()` per configuration.
Separate processes used `OMP_DYNAMIC=FALSE`, `OMP_NUM_THREADS=1` or `4`,
`OMP_PROC_BIND=close`, `OMP_PLACES='{0},{1},{2},{3}'` and `OPENBLAS_NUM_THREADS=1`.
Verified worker placement on CPU 0 or CPUs 0–3. Include validation, zeroing,
scratch allocation and conversion. Exclude setup, rasterisation, forward and
cost evaluation, layout conversion and oracle work. Axis applies to the upstream
field. Ops 10 and 11 themselves always take trailing D components.

| Workload | Dtype | Axis | Op 10, 1 thread | Op 10, 4 threads | Op 11, 1 thread | Op 11, 4 threads | Chain, 1 thread | Chain, 4 threads |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Disk | float32 | −1 | 123.6 / 131.9 | 110.1 / 138.9 | 6.5 / 7.1 | 28.1 / 30.4 | 267.6 / 274.4 | 245.6 / 355.6 |
| Disk | float32 | 0 | 120.3 / 131.2 | 53.7 / 59.8 | 6.4 / 6.7 | 25.3 / 33.6 | 270.1 / 281.7 | 174.2 / 227.5 |
| Disk | float64 | −1 | 120.4 / 131.4 | 55.5 / 66.0 | 6.4 / 6.6 | 14.9 / 27.7 | 263.0 / 267.9 | 170.6 / 207.3 |
| Disk | float64 | 0 | 120.2 / 125.6 | 43.3 / 45.7 | 6.5 / 6.7 | 15.4 / 27.4 | 265.8 / 273.9 | 160.0 / 196.0 |
| Adult | float32 | −1 | 4363.9 / 4804.8 | 3854.8 / 4666.4 | 4226.3 / 5473.0 | 1255.4 / 1855.2 | 22913.1 / 25281.8 | 13450.1 / 15465.5 |
| Adult | float32 | 0 | 4371.2 / 4847.1 | 4122.6 / 4852.3 | 4156.4 / 4610.6 | 1328.4 / 1894.4 | 24060.4 / 26650.3 | 13109.8 / 15389.8 |
| Adult | float64 | −1 | 2086.8 / 2417.4 | 2430.9 / 3150.7 | 5253.1 / 5965.2 | 1556.9 / 2418.6 | 21175.6 / 23707.9 | 10874.4 / 13134.1 |
| Adult | float64 | 0 | 2399.8 / 2658.8 | 2298.6 / 2978.8 | 5364.6 / 5821.5 | 1494.4 / 2309.4 | 21982.0 / 24264.3 | 10776.4 / 11702.1 |
| Samples | float32 | −1 | 88.7 / 96.1 | 837.6 / 933.0 | 2.3 / 2.5 | 17.1 / 19.5 | 370.3 / 394.9 | 2466.6 / 2517.0 |
| Samples | float32 | 0 | 87.3 / 93.7 | 761.7 / 791.8 | 2.2 / 2.4 | 18.4 / 27.0 | 370.5 / 386.4 | 2922.6 / 3007.6 |
| Samples | float64 | −1 | 90.0 / 95.3 | 898.9 / 953.9 | 2.4 / 2.6 | 12.9 / 14.2 | 362.8 / 373.9 | 2916.9 / 3050.2 |
| Samples | float64 | 0 | 88.6 / 97.4 | 746.6 / 927.3 | 2.4 / 2.5 | 12.5 / 13.1 | 362.5 / 390.5 | 2714.3 / 2978.9 |
| Corners | float32 | −1 | 90.7 / 92.9 | 48.9 / 53.2 | 90.5 / 94.2 | 514.3 / 549.6 | 477.0 / 482.6 | 1686.4 / 1725.1 |
| Corners | float32 | 0 | 90.5 / 93.4 | 47.7 / 51.2 | 90.5 / 95.7 | 560.7 / 573.1 | 482.6 / 489.2 | 1968.3 / 2020.9 |
| Corners | float64 | −1 | 87.3 / 92.3 | 42.7 / 64.7 | 88.4 / 92.0 | 516.5 / 574.0 | 465.7 / 482.7 | 2034.6 / 2078.9 |
| Corners | float64 | 0 | 87.5 / 96.6 | 43.4 / 59.4 | 88.3 / 91.2 | 523.5 / 585.7 | 467.1 / 485.9 | 1844.5 / 1883.7 |
| Scatter | float32 | −1 | 11.9 / 12.1 | 21.3 / 50.7 | 2.3 / 2.4 | 22.7 / 31.8 | 293.1 / 302.4 | 2212.6 / 2379.4 |
| Scatter | float32 | 0 | 11.8 / 12.0 | 21.1 / 48.0 | 2.4 / 2.5 | 19.2 / 46.0 | 296.4 / 316.7 | 2214.2 / 2393.3 |
| Scatter | float64 | −1 | 11.8 / 12.4 | 15.1 / 15.8 | 2.5 / 2.6 | 12.7 / 13.0 | 286.8 / 299.6 | 2014.8 / 2059.6 |
| Scatter | float64 | 0 | 12.4 / 13.1 | 15.9 / 24.3 | 2.5 / 2.6 | 13.3 / 14.5 | 290.4 / 301.0 | 2008.0 / 2125.7 |
| Channels | float32 | −1 | 2.4 / 2.6 | 23.7 / 41.5 | 2.2 / 2.4 | 22.2 / 45.6 | 96.2 / 101.0 | 163.9 / 240.5 |
| Channels | float32 | 0 | 2.5 / 2.6 | 18.7 / 44.7 | 2.2 / 2.4 | 20.2 / 46.3 | 96.2 / 100.2 | 170.9 / 251.9 |
| Channels | float64 | −1 | 2.6 / 2.8 | 13.2 / 14.6 | 2.3 / 2.6 | 12.9 / 14.0 | 93.2 / 96.4 | 142.1 / 186.7 |
| Channels | float64 | 0 | 2.7 / 2.8 | 13.4 / 15.1 | 2.4 / 2.5 | 12.9 / 14.4 | 93.5 / 98.1 | 144.6 / 167.2 |

Four threads reduced the median full backward time for Disk and Adult in both
layouts and dtypes. On Samples and Corners, four threads took longer, especially
in the scatter that updates a shared destination. Timings describe this run only.

**Double scratch bytes.** For float32, calculate 8 S (D + 1) D bytes for op 10,
8 N D for op 11 and 8 N C for op 8. The calls are sequential, so peak scratch
is the largest individual buffer. Op 9, float64 and reductions with zero inputs
need no heap scratch. Exclude caller storage, runtime and allocator overhead.
The [installed C++ probes](build.md#phase-2c-geometry-checks) checked the allocation counts.

| Workload | Op 10 | Op 11 | Op 8 | Chain peak |
|---|---:|---:|---:|---:|
| Disk | 6,144 | 1,296 | 1,296 | 6,144 |
| Adult | 32,543,328 | 1,310,352 | 19,218,496 | 32,543,328 |
| Samples | 16 | 16 | 48 | 48 |
| Corners | 131,072 | 65,544 | 196,632 | 196,632 |
| Scatter | 16 | 16 | 48 | 48 |
| Channels | 16 | 16 | 131,072 | 131,072 |

## 5. Gradients and optimisation
- `v ↦ L(snap(v))` is piecewise constant, with steps where a vertex coordinate crosses a lattice
  half-step. `examples/python/snapping_error.py` (b) shows the staircase of one pixel's value
  while a vertex slides. Its true gradient is zero almost everywhere. The native CPU path
  and NumPy reference return the straight-through gradient of the continuous interpolant at
  the snapped mesh, using the chosen owner's slope at ties. **[verified]**
  (`tests/test_interpolation.py`, `tests/test_interpolation_geometry_cpu.py`, R1 §2.4)
- To first order, the cost at the snapped mesh differs from the cost at the unsnapped one by
  `Σ_i ∂L/∂v_i · (q_i/S − v_i)`, at most `Σ_i ‖∂L/∂v_i‖₁ · 2^-(k+1)`. That is the cost
  "noise" a line search sees. An Armijo test is reliable while the predicted decrease
  `α ∇L·d` is well above it. **[inferred]**
- samseg stops deforming when the largest vertex move falls below 0.001 voxel, and its line
  search uses the same scale (R1 §2.4, verified there). That is 16 lattice steps at k = 14, so
  samseg's own tolerances stay above the staircase; at k = 10 it would be 1 step. **[inferred]**
- The geometry in `∂π/∂v` is the snapped one. Relative to the unsnapped simplex the face normals
  move by about `|δ| / h`, h being the smallest altitude: with the adult atlas's smallest
  altitude, 0.179 voxel (R1 §2.4), that is at most about 3e-5 / 0.179 ≈ 1.7e-4 relative at
  k = 14. **[inferred]**

### Phase 2D integration and CPU optimisation pilot

The [Phase 3D GPU repeat](cuda-interpolation-integration.md) includes the same disk
and adult template fits, near-zero evidence and errors propagated through the chain.

**[verified 2026-12-16]** The [disk example](../../examples/python/differentiable_interpolation.py)
now runs CPU ops 7–11. Against `6dfd436` both float64 losses matched exactly and the largest
gradient norm difference was 2.84e-14. In [snapping_error.py](../../examples/python/snapping_error.py)
the maximum float32 error changed from 1.44e-5 to 1.41e-5 at k = 14 and from 7.63e-7 to
5.72e-7 at k = 21–24. The CPU widens products and sums to double after reconstructing π₀
in float32 ([ADR 0015](../decisions/0015-cpu-interpolation.md)). The float64 curve at k = 14–24
was unchanged.

**Disk registration.** Run `python scratch/phase2d_optim_pilot.py` (local only) in
`tetvox-dev`. Use the example's float64 mesh and costs, seed 0, all 4,096 pixels, fixed
values and zero gradient on boundary vertices. Take 100 steps at rate 0.1 with GD or
NumPy Adam (β₁ = 0.9, β₂ = 0.999, ε = 1e-8). For each proposed update, halve it until
`count_skipped` reports zero, then rasterise. Retries reuse the Adam direction.
Compare data alone with adding (κ/2) Σ ‖uᵢ − uⱼ‖² over unique edges for displacements u.
Both runs gave the same losses at the recorded steps to six decimal places. Times are from
the second run and include retries and diagnostics. A stationary step left all snapped
coordinates unchanged.

| Cost | Method | κ | Data loss at steps 0 / 25 / 100 | Final total | Rejected trials | Stationary steps | Mean ms/step |
|---|---|---:|---|---:|---:|---:|---:|
| SquaredError | GD | 0 | 247.215 / 59.261 / 58.292 | 58.292 | 2,942 | 67 | 7.97 |
| SquaredError | Adam | 0 | 247.215 / 111.759 / 77.251 | 77.251 | 2,348 | 54 | 6.32 |
| SamsegDataTerm | GD | 0 | 1073.226 / 725.931 / 725.931 | 725.931 | 3,644 | 80 | 9.46 |
| SamsegDataTerm | Adam | 0 | 1073.226 / 838.375 / 838.340 | 838.340 | 3,018 | 70 | 8.58 |
| SquaredError | GD | 0.5 | 247.215 / 143.088 / 112.686 | 168.528 | 0 | 0 | 2.39 |
| SquaredError | Adam | 0.5 | 247.215 / 140.589 / 110.793 | 168.486 | 0 | 0 | 2.41 |
| SamsegDataTerm | GD | 0.5 | 1073.226 / 774.591 / 733.823 | 852.003 | 0 | 0 | 2.67 |
| SamsegDataTerm | Adam | 0.5 | 1073.226 / 844.339 / 730.106 | 851.953 | 0 | 0 | 2.76 |

Every rejected trial had one inverted triangle and zero outside the window. Data-only fits
first backtracked at steps 12–35 and eventually needed up to 47 halvings. All fits changed
owners while retaining coverage. The spring kept all trials valid here, but the regularised
Adam squared-error objective rose on four steps. Track validity, loss decrease and progress
on the snapped lattice separately in the Phase 3D GPU pilot and the Phase 4 Torch tests.

**Adult atlas.** Full 181 × 217 × 181 grid, 6,998,400 owned samples, 44 channels last,
float32, Core Ultra 5 235H, 14 CPUs, `OMP_NUM_THREADS` unset. Reuse disjoint `out=` buffers.
Fit a uniform target (1/44) on owned samples with half-squared error, summing the scalar
in float64. Use GD at 1e-5. Cache the raster for value fitting. For positions, freeze
the boundary and check every setup before rasterising. No tetrahedra were skipped.
Each run used one warm-up and ten timed updates with `perf_counter_ns`. Median / p95 in ms
below, with uncontrolled clock speed. Whole steps were timed directly.

| Operation | Fixed, run 1 | Fixed, run 2 | Moving, run 1 | Moving, run 2 |
|---|---:|---:|---:|---:|
| `setup_simplices` | — | — | 4.16 / 7.18 | 8.54 / 15.18 |
| `count_skipped` | — | — | 0.30 / 0.62 | 0.47 / 0.60 |
| `rasterize` | — | — | 21.66 / 34.90 | 24.52 / 44.57 |
| `interpolate` | 76.07 / 83.81 | 76.51 / 85.02 | 56.99 / 67.96 | 52.59 / 87.47 |
| SquaredError and gradient | 376.97 / 609.48 | 584.75 / 628.15 | 334.32 / 471.38 | 458.34 / 590.79 |
| `interpolate_vjp_values` | 1302.53 / 1524.24 | 1475.82 / 1560.99 | — | — |
| `interpolate_vjp_bary` | — | — | 54.84 / 107.73 | 98.54 / 123.58 |
| `simplex_moments` | — | — | 45.15 / 98.20 | 90.81 / 104.74 |
| `vertex_grad` | — | — | 6.13 / 10.05 | 8.70 / 20.83 |
| GD update | 2.27 / 3.62 | 3.46 / 4.24 | 0.27 / 0.41 | 0.39 / 0.45 |
| Whole step | 1764.53 / 2197.76 | 2160.44 / 2261.47 | 525.46 / 751.22 | 756.85 / 956.14 |

Each dense field took 1.165 GiB. Caller buffers totalled 2.52 GiB fixed and 2.61 GiB
moving. Process peak RSS reached 2.59 GiB after fixed fitting and 2.68 GiB after moving
in both runs. The value scatter dominated fixed fitting and the NumPy cost dominated
moving fitting. These timings include validation and native scratch allocation.

## 6. Choosing k
- A larger k shrinks the error (halved per bit) but also the window of the exact test: a simplex
  may span at most `2^L` voxels per axis, `L = window_bits<D>(k)` (ADR 0010), or it is skipped as
  `outside_window`. **[verified]** (`types.hpp`)

  | k | 14 | 15–16 | 17 | 18–19 | 20 | 21–22 | 23 | 24 |
  |---|---|---|---|---|---|---|---|---|
  | 3D: max span (voxels) | 1024 | 512 | 256 | 128 | 64 | 32 | 16 | 8 |

  In 2D the span is `2^⌊(60−k)/2⌋`: 2²³ voxels at k = 14 and 2¹⁸ at k = 24, so any k fits. In 1D
  only the snap range `|v| ≤ 2^(62−k)` limits it.
- The samseg meshes have tets spanning up to 99 voxels (adult) and 89.8 (mcrib final). So in 3D,
  k = 19 is the largest k that skips none of them: 39 adult tets are skipped at k = 20, 79,004
  at k = 24. **[verified]** (measured)
- The default k = 14 leaves room for tets up to 1024 voxels and puts the snapping error
  (≤ 3e-4 on the samseg priors, typically 1e-5 at boundaries) below what matters for priors. It
  stays 16 lattice steps under samseg's 0.001-voxel tolerance (ADR 0006).
