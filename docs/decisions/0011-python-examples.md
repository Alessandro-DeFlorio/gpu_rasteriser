# 0011 — Python examples with figures

Status: accepted (2026-12-12). Owner answers to the proposal of the session that added
`examples/python/`.

Context: the repo had no place to try the Python API as a user would or to look at its results.
Comparable libraries keep runnable examples in their own repo (checked 2026-12-12): nvdiffrast
`samples/`, PyTorch3D `docs/tutorials/` (notebooks), Kaolin `examples/tutorial/`, trimesh
`examples/`, Warp `warp/examples/`, which its `test_examples.py` executes, and nilearn, PyVista and
scikit-image `examples/` as `# %%` scripts that sphinx-gallery executes. MONAI keeps a separate
tutorials repo, which only pays off at its scale.

## Decision
- **Location:** `examples/python/`, next to `examples/cpp/`.
- **Format:** plain `.py` files split into `# %%` cells. They run cell by cell in VS Code (Python and
  Jupyter extensions) and as scripts, diff cleanly, and are checked by ruff and `mypy --strict`
  (`examples` is in mypy's `files`). Notebooks were rejected for their noisy diffs and because the
  linters do not check them.
- **Plotting:** matplotlib. It is declared in `environment.yml` (with `ipykernel` for VS Code cells)
  and in the `dev` extra, because `check.sh` needs it. It is not a runtime dependency of tetvox.
- **Kept working:** `scripts/check.sh` runs every example headless (`MPLBACKEND=Agg`) as a smoke
  test.
- **Script mode:** figures go to `plt.show()` only. Parameters are constants at the top of each file
  (argparse would break in interactive cells). An example whose local data (ADR 0003) is missing
  prints a message and exits 0.
- **Shared helpers:** `examples/python/_common.py` (synthetic meshes, template grid shape, an
  interpolation stand-in until op 7 exists, colouring). It is not part of the tetvox API.
- **Outputs:** generated figures are not committed, except for a specific need (e.g. one for the
  main README). Throwaway experiments go in the gitignored `scratch/` at the repository root.
- **First examples:** `quickstart_2d`, `watertightness`, `samseg_atlas`, and `deformation_loop`.
  `deformation_loop` moves the mesh linearly from the start mesh to the final mesh of the real run in
  `data/samseg_runs/`, and reports per step the timing, watertightness, skipped tets and owner
  changes.

## Deferred
- A rendered gallery (sphinx-gallery over the same files): to decide later, e.g. before the first
  release. The `# %%` format converts without rewriting.
