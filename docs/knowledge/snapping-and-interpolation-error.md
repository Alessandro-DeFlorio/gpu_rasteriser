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
  Rasterise the half-open grid (180, 216, 180) on the CPU and run `_common.interpolate` on
  the samples with negative π₀ using all 44 classes. The
  [SAMSEG pilot](samseg-math.md#swapping-costs) checks the active mixture before taking its log.
- The interpolation `Σ π_i g_i` adds the rounding of `g` itself in T. The quickstart field reaches
  about 10, so its float32 floor is 7.6e-7 (about one ulp at 8–16), reached from k ≈ 19.
  **[verified]**
- So float64 only buys accuracy when `‖∇g‖₁ 2^-(k+1)` is below float32's floor: k ≳ 18 for
  unit-size gradients. At the default k = 14 both dtypes give the same error (1.44e-5 against
  1.39e-5 on the quickstart mesh). **[verified]**

### Native CPU forward interpolation (Phase 2A)

**[verified 2026-12-15]** On the adult atlas at k = 14, the native field matched the
[NumPy helper](../../examples/python/_common.py) exactly when supplied with float64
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

## 5. Gradients and optimisation
- `v ↦ L(snap(v))` is piecewise constant, with steps where a vertex coordinate crosses a lattice
  half-step. `examples/python/snapping_error.py` (b) shows the staircase of one pixel's value
  while a vertex slides. Its true gradient is zero almost everywhere. The NumPy pilot returns
  the straight-through gradient of the continuous interpolant at the snapped mesh, using the
  chosen owner's slope at ties. **[verified]** (`tests/test_interpolation.py`, R1 §2.4)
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
