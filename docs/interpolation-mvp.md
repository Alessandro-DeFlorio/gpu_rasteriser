# Differentiable interpolation as the MVP

The [roadmap](ROADMAP.md#next) tracks delivery. Phases 2A–2D are complete.
The [Python examples](../examples/python/README.md) use native CPU interpolation,
including the [full gradient chain](../README.md#compute-gradients) for vertex values,
stored weights and positions. The [installed C++ consumer](../examples/cpp/main.cpp)
checks ops 7–11 in both builds. The [independent NumPy reference](../tests/interpolation_reference.py)
lives with the tests. See the [CPU optimisation pilot](knowledge/snapping-and-interpolation-error.md#phase-2d-integration-and-cpu-optimisation-pilot)
for registration results and full-volume timings.

The [fused SAMSEG path](../README.md#fit-positions-with-the-fused-samseg-cost)
is available on CPU and CUDA for moving vertices with fixed alphas. It reuses the setup and
position gradient interfaces. Keep the explicit operations for users who need sampled fields,
multiple losses from one raster, or gradients of the values. See
[ADR 0016](decisions/0016-cpu-accumulation.md) and
[ADR 0018](decisions/0018-cuda-samseg-cost.md) for the trade-offs.

Phase 3A provides [forward interpolation on CUDA](../README.md#interpolate-on-cpu-or-cuda)
and Phase 3B its [value and barycentric gradients](../README.md#compute-gradients).
Phase 3C adds the geometry gradients. [Phase 3D](knowledge/cuda-interpolation-integration.md)
measured fixed and moving meshes with detached device arrays, explicit gradients,
costs and updates on the GPU. Use these memory measurements when deciding what the
optional Phase 4 Torch wrapper should save for backward. The Torch examples below
are **design sketches**.

## What should be easy?

A user brings a simplicial mesh, a field on its vertices and an objective. They should
be able to fit vertex values, move the mesh or optimise a small set of parameters with
an ordinary optimiser such as Adam. Changing the parametrisation should leave the
rasteriser, interpolation and cost code alone. SAMSEG is a demanding test of this goal.

| tetvox provides | The caller controls |
|---|---|
| Watertight ownership, barycentrics and diagnostics | Coordinate transforms, connectivity, valid trial meshes and the evaluation domain |
| Interpolation and independent derivatives for values and positions | Which variables to learn, which to freeze and what to reuse |
| Native C++ ops, Python bindings, reusable outputs and an optional Torch backward pass | Optimiser, parametrisation, constraints, objective, masks and regularisation |

Keep the C++ library useful without Python and keep Torch optional. The existing top-level
Python ops accept detached tensors and reject tensors requiring gradients. Preserve this
contract ([ADR 0012](decisions/0012-cuda-backend-contract.md)). Offer differentiation in
a separate Torch interface. Specialised costs can come later where measurements justify them.

## Two ways to use the same operations

The explicit path exposes intermediate results so callers can reuse the raster, inspect
ownership, share a field between costs or supply their own gradients. See the
[CPU contract](decisions/0015-cpu-interpolation.md) for the independent calls.

```python
setup = tetvox.setup_simplices(positions, simplices)
ids, bary = tetvox.rasterize(setup, shape)
field = tetvox.interpolate(ids, bary, simplices, values)  # CPU or CUDA
```

In the proposed Torch path, a user fitting values on a fixed mesh should rasterise
**once**. Here `roi` is a boolean image mask, `target` has the field shape and the active
set is nonempty. The example uses a mean loss. The CPU disk example uses a sum.

```python
import torch
import tetvox.torch as tv  # proposed Phase 4 interface

ids, bary = tv.rasterize(fixed_positions, simplices, shape)
active = roi & (ids >= 0)
values = torch.nn.Parameter(initial_values)
optim = torch.optim.Adam([values], lr=learning_rate)
for _ in range(steps):
    optim.zero_grad()
    field = tv.interpolate(ids, bary, simplices, values)
    loss = (field[active] - target[active]).square().mean()
    loss.backward()
    optim.step()
```

For a moving mesh, build positions and refresh the raster **inside** the loop. This affine
example assumes orientation-preserving trials and a fixed ROI covered throughout the fit.

```python
A = torch.nn.Parameter(torch.eye(dim, dtype=V0.dtype, device=V0.device))
t = torch.nn.Parameter(V0.new_zeros(dim))
optim = torch.optim.Adam([A, t], lr=learning_rate)
for _ in range(steps):
    optim.zero_grad()
    positions = V0 @ A.T + t
    ids, bary = tv.rasterize(positions, simplices, shape)
    field = tv.interpolate(ids, bary, simplices, fixed_values)
    loss = cost(field, roi)
    loss.backward()
    optim.step()
```

To fit positions directly, make `positions` the leaf parameter and omit the affine map.
To fit both inputs, include the vertex values in the optimiser too. For a changing
coverage domain, define the treatment of uncovered targets explicitly. Dropping them
from the loss can reward moving the mesh out of the image.

Try a convenience call `tv.sample(positions, simplices, values, shape)` in the examples.
Decide whether to expose it after comparing repeated setup work, mask access, diagnostics
and boilerplate with the explicit path. Keep both paths on the same native operations.
The convenience name and signature remain open.

## Pullbacks and validity

For `V = Φ(θ)`, tetvox supplies `G_V = ∂L/∂V`. The caller's graph computes
`∂L/∂θ = J_Φ(θ)ᵀ G_V` without building the full Jacobian. For row-wise vertices and
`V = V0 Aᵀ + 1 tᵀ`, check `G_A = G_Vᵀ V0` and `g_t = Σ_i G_V[i]` independently.
The linear case `v = Φθ + δ` is the pullback in
[Van Leemput §4](knowledge/samseg-math.md#deformation-parametrisation-4-and-atlas-building-5).

Try a user-defined QR parametrisation `A = QR` with a proper rotation Q and upper
triangular R. In 2D use an angle for Q and exponentiate the diagonal parameters of R.
This keeps the determinant positive in exact arithmetic and exposes rotation, scale and
shear separately. For a differentiable QR factorisation of a learned matrix, check sign
conventions and full rank. Also consider rigid motion, a linear deformation basis,
fixed boundary coordinates or a network predicting displacements.

The wrapper should pass non-leaf tensors through the graph, return gradients only where
requested and keep forward state intact through backward. IDs and connectivity are
discrete. Test Jacobians through a continuous solve at snapped positions and confirm
lattice-step differences with stable owners. Sub-lattice differences of the rounded
forward pass can give zero. At a face use the chosen owner's slope.
See the [gradient derivation](knowledge/samseg-math.md#what-the-gradient-means).

Adam alone cannot guarantee valid geometry. Check the snapped setup for skipped
simplices before ownership rasterisation. A positive determinant alone cannot rule out
overlap. For potentially overlapping trials, check claims before launching CUDA ownership
ops ([ADR 0014](decisions/0014-cuda-ownership.md)). The explicit setup path must remain
available. Decide how the Torch wrapper reports invalid trials before exposing a shortcut.

## Optimisation experiments

Start with reproducible 2D problems with visible trajectories, then repeat representative
cases in 3D. Generate targets from a known mesh or transform and record the seed,
initialisation, learning rate, step count and active domain. Use asymmetric fields for
registration. Compare recovered parameters only where the data identify them.

| Experiment | Learn | What to check |
|---|---|---|
| A. Field fitting | Vertex values | Reuse the raster, run only the value derivative and recover a known field |
| B. Mesh fitting | Vertex positions | Keep attributes fixed, move interior vertices and check the geometric derivative |
| C. Affine registration | A and t | Compare Torch gradients with the analytic pullback and recover a known transform |
| D. Constrained registration | Rotation, scale and shear | Use the same raster calls with a Python parametrisation and check the constraints |
| E. Joint fitting | Positions and values | Check both gradients and field recovery, accounting for non-unique solutions |
| F. SAMSEG | Positions with fixed alphas and likelihoods | Check the data term against the direct formula and exercise a realistic channel count |

For each case report gradient errors, loss trajectory, field or parameter error, invalid
trials and behaviour near ownership changes. Time a complete iteration and measure peak
memory. Record redundant calls, required copies, reshapes, manual gradient plumbing and
any need to reach into private APIs. Compare vertex storage `(N,C)` versus `(C,N)`
independently of voxel channel order. See [R5](research/briefs/R5-interpolation-efficiency.md)
for the measurement plan.

The [CUDA pilot](../benchmarks/interpolation_steps.py) repeats the CPU fits and separates
rasterisation, interpolation, the caller's cost, backward and the optimiser update.
In Phase 4, run all six experiments
through Torch on CPU and CUDA. The MVP succeeds when both direct and constrained fits
work with the same interpolation API and ordinary optimiser code, with independently
verified gradients.
