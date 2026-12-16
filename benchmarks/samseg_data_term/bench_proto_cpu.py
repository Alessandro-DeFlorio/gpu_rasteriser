"""Timing of the CPU prototype (meshing_cxx `wrap.DeformationCost_3d`), Python 3.14 env.

Run with an env that has Python 3.14 and NumPy, e.g.
    ~/miniconda3/envs/bda3/bin/python bench_proto_cpu.py
The prebuilt module is copied to scratch/samseg_bench/proto_cxx/ first, so nothing is built or
written in the owner's repo.
kappa = 0 switches the deformation prior's contribution off; its per-tetrahedron arithmetic
still runs (it is a small part: one small matrix product per tetrahedron, not per voxel).
"""

import json
import os
import shutil
import sys
import time
from collections import namedtuple
from pathlib import Path

import inputs
import numpy as np

PREBUILT = Path.home() / "git" / "samseg_standalone" / "meshing_cxx"
MODULE_DIR = inputs.OUT / "proto_cxx"
MODULE_DIR.mkdir(parents=True, exist_ok=True)
for module in PREBUILT.glob("wrap.cpython-*.so"):
    shutil.copy2(module, MODULE_DIR)
sys.path.insert(0, str(MODULE_DIR))
import wrap  # noqa: E402

REPS = 10
WARM_UP = 2
Mesh = namedtuple("Mesh", ["triangles", "positions", "alphas"])


def main() -> None:
    raw = inputs.load()
    print(
        f"OpenMP threads: {os.environ.get('OMP_NUM_THREADS', 'default')} of {os.cpu_count()} CPUs"
    )
    mesh = Mesh(raw.simplices.copy(), raw.template_positions.copy(), raw.alphas.copy())
    can_move = np.ones_like(mesh.positions, dtype=bool)
    evaluate = wrap.DeformationCost_3d(
        mesh, can_move, raw.likelihoods, mask_image=raw.mask, affine=raw.affine, kappa=0.0
    )
    params = evaluate.get_params()
    times = []
    for rep in range(WARM_UP + REPS):
        t0 = time.perf_counter()
        cost, grad = evaluate(params)
        if rep >= WARM_UP:
            times.append((time.perf_counter() - t0) * 1e3)
    median, p95 = inputs.summary(times)
    print(f"proto CPU (meshing_cxx): {median:.1f} ms median, {p95:.1f} ms p95   cost {cost:.6f}")
    grad = np.asarray(grad).reshape(-1, 3)
    np.savez(inputs.OUT / "proto_cpu_output.npz", cost=cost, grad=grad)
    (inputs.OUT / "results_proto_cpu.json").write_text(
        json.dumps(
            {"proto CPU (meshing_cxx)": {"median_ms": median, "p95_ms": p95, "cost": cost}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
