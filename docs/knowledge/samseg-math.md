# samseg tetrahedral-mesh maths

Source: K. Van Leemput, *"Working with tetrahedral meshes in samseg"* (25 Jul 2025), local copy
`literature/equations.pdf` (not in git). Section numbers below refer to that note. Use its notation
in code and docs.

## Notation

| Symbol | Meaning |
|---|---|
| `v_j`, j=0..3 | tet vertex positions (image/voxel grid coordinates) |
| `A = [v1−v0, v2−v0, v3−v0]` | 3×3 edge matrix; maps standard tet → actual tet: `x = Aπ + v0` |
| `π = (π0..π3)` | barycentric coords: `π_{1..3} = A⁻¹(x − v0)`, `π0 = 1 − π1 − π2 − π3`; inside ⇔ all `π_j ≥ 0` |
| `α_{j,k}` | prior probability of class k at vertex j (`alphas` in the npz), `Σ_k α_{j,k} = 1` |
| `l_k` | per-voxel likelihood of class k (from the intensity model, e.g. GMM) |
| `l_j = Σ_k l_k α_{j,k}` | per-voxel "vertex likelihood" |
| `s_m` | `e_m` for m=1..3, `−1 = −(1,1,1)ᵀ` for m=0 |
| `p_m = A⁻ᵀ s_m` | columns of `A⁻ᵀ` (m=1..3) and their negative sum (m=0); gradient of `π_m` w.r.t. `x` |
| `A_ref`, `J = A A_ref⁻¹` | reference (zero-penalty) shape and the affine deformation of the tet |

The closed-form 3×3 inverse (cofactors / `det`) is in §1. Shared faces/edges must be owned by exactly
one tet (top-left style rule, footnote 1 of §1). This is what our rasteriser has to guarantee.

## Data term (§2)

Per voxel inside a tet: `α_k = Σ_j α_{j,k} π_j` (piecewise-linear interpolation, eq. 4) and

    D = −log Σ_k l_k α_k = −log Σ_j l_j π_j          (eqs. 5–6)

Gradient w.r.t. vertex i (summed over the V voxels in the tet, then over tets):

    ∂D/∂v_i = A⁻ᵀ Σ_v r̄^v π_i^v,   r̄ = (r1−r0, r2−r0, r3−r0)ᵀ,   r_j = l_j / Σ_j' l_j' π_j'
            = Σ_v π_i^v Σ_m r_m^v p_m                                          (§2.3)

Note `r_j = −∂D/∂π_j` when treating all four weights as independent. The only input the
geometry needs from the cost is the derivative with respect to the weights. The raster already
provides `π_i` and the setup provides `p_j` in `∂π_j/∂v_i = −π_i p_j` (§2.1, including j = 0).

Hessian (§2.2): ignore the derivative of the EM weights `ω_j = l_j π_j / Σ l π` (EM upper-bound
curvature). Its compact form is in §2.3. It is built from `π_i π_j`, `r_m/π_m`, the outer products
`p_m p_mᵀ` and the per-tet gradients. Copy it from the PDF when implementing: the text extraction of
that equation is unreliable. Each tet contributes a 4×4 grid of 3×3 blocks (12×12), so the global Hessian is very sparse.

## Prior term (§3, Ashburner)

    P = (|A_ref| + |A|)/6 · (‖J‖²_F + ‖J⁻¹‖²_F − 6)  =  V · S

No SVD is needed. Reuse `A⁻¹` from the data term and precompute `A_ref⁻¹` and `|A_ref|` once. With
`M = J Jᵀ`:
- `∂‖J‖²/∂v_i = 2 M p_i`
- `∂‖J⁻¹‖²/∂v_i = −2 M⁻¹ p_i`
- `∂V/∂v_i = |A| p_i / 6`
- `∂P/∂v_i = V ∂S/∂v_i + S ∂V/∂v_i`

The Hessian is in §3.3. Simplified variant: `V = |A_ref|/3`, so only the first terms are needed. The
full version is needed only for the longitudinal subject-specific warp. The total prior is the sum over
tets, scaled by `κ`.

## Deformation parametrisation (§4) and atlas building (§5)

Vertices can be a linear model `v = Φθ + δ`. Gradients and Hessians map via `Φᵀ(·)` and
`Φᵀ(·)Φ`. §5 covers estimating `α` and the reference mesh itself. This is not needed for the
rasteriser.

## Differentiable interpolation

The [float64 pilot](../../examples/python/differentiable_interpolation.py) uses the generic
path of [ADR 0009](../decisions/0009-op-inventory-and-rasterize-api.md) in dimensions
`d = 1, 2, 3` (ADR 0010). Let `F_i` be the C values attached to vertex i of a sample's
owning simplex. Positions and values are independent inputs. For a cost `L` of the field,
write `u(x) = ∂L/∂f(x)`. The cost can use data at x, such as a fixed likelihood vector.

| Operation | Computation |
|---|---|
| 7. `interpolate` | `f(x) = Σ_i π_i(x) F_i` |
| 8. `interpolate_vjp_values` | Scatter `π_i(x) u(x)` to vertex i and sum over samples, giving `∂L/∂F = Wᵀu` |
| 9. `interpolate_vjp_bary` | `ḡ_m(x) = (F_m − F_0)ᵀ u(x)`, m = 1…d |
| 10. `simplex_moments` | For each simplex s and local vertex i, `m_{s,i} = Σ_{x owned by s} π_i(x) ḡ(x)` |
| 11. `vertex_grad` | Scatter `−A_s⁻ᵀ m_{s,i}` to vertex i and sum over incident simplices |

Op 9 follows by substituting `π_0 = 1 − Σ_{m=1}^d π_m` into op 7. At fixed x, differentiating
`x = Σ_i π_i v_i` while moving only vertex i gives `0 = A dπ_{1…d} + π_i dv_i`.
Thus the position gradient from this sample is `−π_i A⁻ᵀ ḡ`. The inverse is constant within
each simplex, so op 11 applies it once after summing. The rows of `A⁻¹` are already available
as `setup.normals[s, 1:] * setup.bary_scale[s]`. See
[R2 §1](../research/R2-decoupling-cost-from-rasteriser.md#1-interpolation-operator-view).

### Swapping costs

Both [cost objects](../../examples/python/_costs.py) implement `value_and_grad(field, mask)`.
The caller intersects `simplex_id >= 0` with any image mask. The cost sums over active samples
and returns a scalar and a field gradient of shape `(*grid, C)`, zero outside the mask.
An empty mask gives zero cost and gradients. Neither cost reads the mesh.

| Cost | Active sample contribution | Field gradient u |
|---|---|---|
| `SamsegDataTerm(likelihoods)` | `−log z`, where `z = lᵀ f` | `−l / z` |
| `SquaredError(target)` | `½ ‖f − target‖²` | `f − target` |

For SAMSEG set `F_j = α_j`. Equation 5 gives `z = lᵀ f = Σ_j π_j l_j` (eq. 6).
Op 9 then gives `ḡ_m = −(l_m − l_0) / z = −(r_m − r_0)`. The minus sign cancels the one
in op 11, recovering the positive `A⁻ᵀ Σ_x π_i r̄` in §2.1. Computing `r_j = l_j / z` directly
also works on faces where `ω_j / π_j` would be undefined. The pilot returns `(+inf, None)`
for a nonpositive or nonfinite active mixture. It uses no likelihood floor or weight clamp.
The prototype rasterisers do add a floor to the mixture, and on real data the choice moves the
cost by a few percent and bounds the gradient near faces
([measurements](samseg-data-term-benchmark.md#the-gradient-is-ill-conditioned-where-the-mixture-is-almost-zero)).
The fused op ([CPU](../decisions/0016-cpu-accumulation.md),
[CUDA](../decisions/0018-cuda-samseg-cost.md)) uses the same derivative with
`z = evidence_floor + Σ_j π_j l_j`. The caller supplies the additive constant explicitly.
Pass zero to match the pilot's objective.
See the [rounding measurements](snapping-and-interpolation-error.md#4-rounding-of-the-dtype).

### What the gradient means

For fixed owners the position derivative is exact for continuous vertices evaluated at their
snapped positions. Backward treats snapping as the identity. At a shared face, the two
interpolants agree for shared vertex values but can have different slopes. The pilot uses
the chosen owner's slope. A moving outer boundary can change the active set.

[The tests](../../tests/test_interpolation.py) check both mesh gradients by perturbing a
continuous linear solve at the snapped geometry, then check a position derivative through the
actual rasteriser with a step of one lattice unit and unchanged owners. They also compare the
field route with the direct §2.1 calculation on synthetic meshes and, when available, 8,192
adult atlas samples with synthetic class likelihoods.

## Generic chain rule through π (research R2; checked by finite differences, 2026-11-23)

For any per-voxel loss `L(π)` with `g = ∂L/∂π` (4 free variables), `P = [p₀ p₁ p₂ p₃]ᵀ`:
- `∂π_j/∂v_i = −π_i p_j` for all `i, j = 0..3`.
- `∂L/∂v_i = −π_i Pᵀg = −π_i A⁻ᵀ ḡ`, with `ḡ = (g₁−g₀, g₂−g₀, g₃−g₀)`. Only `ḡ` matters, since
  `Σ_m p_m = 0`. `Pᵀg` is the spatial gradient through π with voxel data held fixed. The data term
  has `g = −r`.
- `∂²π_m/∂v_i∂v_jᵀ = π_j p_m p_iᵀ + π_i p_j p_mᵀ`.
- `∂²L/∂v_i∂v_jᵀ = π_i π_j Pᵀ H^π P − p_j G_iᵀ − G_j p_iᵀ`, with `H^π = ∂²L/∂π∂πᵀ` and
  `G_i = ∂L/∂v_i`. The §2.3 EM-bound Hessian is the case `H^π = diag(r_m/π_m)`. The exact data-term
  Hessian is the case `H^π = r rᵀ`.
- `r_m/π_m` diverges as `π_m → 0` (a voxel on a face), so the EM-bound form needs a clamp. The last
  two terms are indefinite; without them the block is PSD whenever `H^π` is.

Details and the per-tet accumulation: `docs/research/R2-decoupling-cost-from-rasteriser.md`.

## Reference implementation (GEMS), verified 2026-11-23

- The GEMS C++ code is in `github.com/freesurfer/samseg` under `gems/` (read at commit `fdac5ad`).
  The main `freesurfer/freesurfer` tree only keeps an old copy in `attic/gems`.
- samseg merges the structure priors into super-structure classes before deforming the mesh
  (`samseg/merge_alphas.py`, `kvlMergeAlphas`), so the deformation cost runs on the merged classes
  (8 in `sharedGMMParameters_adult.txt`), not on all K structures.
- GEMS has no Hessian of the data term. Its deformation optimisers are L-BFGS (the default),
  conjugate gradient and gradient descent.
