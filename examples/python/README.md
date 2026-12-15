# Python examples

Runnable examples of the tetvox Python API, with figures (ADR 0011). Each is a plain `.py` file
split into `# %%` cells.

| Example | What it shows | Needs |
|---|---|---|
| [quickstart_2d.py](quickstart_2d.py) | The basic workflow on a small 2D mesh: setup, rasterise, `simplex_id`, barycentrics, interpolation of a linear field | nothing |
| [differentiable_interpolation.py](differentiable_interpolation.py) | SAMSEG and half-squared error on one synthetic field, with a shared backward pass and vertex descent directions drawn at the same scale | nothing |
| [snapping_error.py](snapping_error.py) | What `snap_bits` costs in accuracy: interpolation error against k for float32 and float64 with its bound, the step-function response to a sliding vertex, and where the error lives | nothing |
| [watertightness.py](watertightness.py) | Claims per pixel of naive closed and open inside tests against tetvox, on a mesh full of ties; exactly-once ownership in 3D | nothing |
| [samseg_atlas.py](samseg_atlas.py) | The adult samseg atlas on its template grid: timings, slices of `simplex_id`, the most probable class and one class prior | `atlases/adult_template/atlas_adult.npz` |
| [deformation_loop.py](deformation_loop.py) | Re-rasterising a deforming mesh at every step, as an optimiser does: time per step, watertightness, skipped tets, owner changes | `data/samseg_runs/mcrib_sub-001_ses-1mo/` |

`atlases/` and `data/` are local only (ADR 0003). An example whose data is missing prints a
message and exits.

## Running

Inside the `tetvox-dev` environment (`environment.yml` installs matplotlib and ipykernel):

- **VS Code, cell by cell.** With the Python and Jupyter extensions installed, open an example,
  select the `tetvox-dev` interpreter, and click "Run Cell" above a `# %%` marker (or press
  Shift+Enter). The figures appear in the Interactive Window.
- **As a script:** `python examples/python/quickstart_2d.py`. The figures open in windows.

`scripts/check.sh` runs every example headless (`MPLBACKEND=Agg`) as a smoke test, so they keep
working as the API changes.

## Differentiable interpolation

Run `python examples/python/differentiable_interpolation.py` to compare how two costs would move
the same mesh. The blue disk is the interpolated foreground prior. The dashed line marks the
observation. Each arrow points along the negative position gradient before applying any
deformation prior or boundary conditions. The script also prints the vertex value gradient norm.

The pilot uses the native CPU rasteriser and private NumPy helpers in this directory.
[`_common.py`](_common.py) supplies the forward interpolation along with the mesh and display
helpers. [`_interpolation.py`](_interpolation.py) implements the float64 backward pass.
To try a different cost, add an object implementing `value_and_grad(field, mask)` to the example's
`costs` dictionary. [`_costs.py`](_costs.py) gives two examples. See the
[derivation and mask convention](../../docs/knowledge/samseg-math.md#differentiable-interpolation).

## Conventions

- Generated figures are not committed; commit one only for a specific need (e.g. the main README).
- Throwaway experiments go in `scratch/` at the repository root, which is gitignored. Move an
  experiment here once it is worth keeping.
