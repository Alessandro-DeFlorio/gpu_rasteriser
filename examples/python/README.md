# Python examples

Runnable examples of the tetvox Python API, with figures (ADR 0011). Each is a plain `.py` file
split into `# %%` cells.

| Example | What it shows | Needs |
|---|---|---|
| [quickstart_2d.py](quickstart_2d.py) | The basic workflow on a small 2D mesh: setup, rasterise, `simplex_id`, barycentrics, interpolation of a linear field | nothing |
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

`_common.py` holds helpers shared by the examples: synthetic meshes, the template grid shape, an
interpolation stand-in until `tetvox.interpolate` exists, and colouring. It is not part of the
tetvox API.

## Conventions

- Generated figures are not committed; commit one only for a specific need (e.g. the main README).
- Throwaway experiments go in `scratch/` at the repository root, which is gitignored. Move an
  experiment here once it is worth keeping.
