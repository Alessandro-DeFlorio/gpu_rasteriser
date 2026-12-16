"""Shared inputs of the SAMSEG data-term benchmark (NumPy only, so every env can import it).

The data is the "real-life" snapshot of `~/git/samseg-rasterization/test_realistic_optimizers.py`:
the level-2 adult atlas mesh, the alphas, mask and affine grabbed from inside samseg, and the
likelihood tensor that script saved.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

SOURCE = Path.home() / "git" / "samseg-rasterization"
REPO = Path(__file__).resolve().parents[2]
# Built libraries, the copied prototype module and every output go here (gitignored).
OUT = REPO / "scratch" / "samseg_bench"

# Added to the mixture before the log. The CUDA prototype adds FLT_EPSILON (`EPS` in
# serious_rast9.cu); the CPU prototype starts its evidence at DBL_EPSILON. The benchmark uses
# the CUDA prototype's value everywhere it can, so that costs are comparable.
EVIDENCE_FLOOR = float(np.finfo(np.float32).eps)


class Inputs(NamedTuple):
    """What an evaluation needs: N vertices, T tetrahedra, C classes, grid (X, Y, Z)."""

    template_positions: npt.NDArray[np.float64]  # (N, 3) atlas space
    affine: npt.NDArray[np.float64]  # (4, 4) atlas space -> image voxel space
    positions: npt.NDArray[np.float64]  # (N, 3) image voxel space
    simplices: npt.NDArray[np.int32]  # (T, 4), positively oriented in image space
    alphas: npt.NDArray[np.float64]  # (N, C)
    mask: npt.NDArray[np.bool_]  # (X, Y, Z)
    likelihoods: npt.NDArray[np.float64]  # (X, Y, Z, C)


def load() -> Inputs:
    """Load the snapshot and bring the mesh into image voxel space."""
    snapshot = np.load(SOURCE / "snapshot3.npz")
    atlas = np.load(SOURCE / "atlas" / "atlas_level2.npz")
    names = list(atlas.files)
    # io_tools.load_atlas returns (triangles, positions, alphas): pick them by shape and dtype.
    simplices = next(atlas[n] for n in names if atlas[n].ndim == 2 and atlas[n].shape[1] == 4)
    template_positions = next(
        atlas[n] for n in names if atlas[n].ndim == 2 and atlas[n].shape[1] == 3
    ).astype(np.float64)
    affine = np.ascontiguousarray(snapshot["affine"], dtype=np.float64)
    positions = template_positions @ affine[:3, :3].T + affine[:3, 3]
    simplices = np.ascontiguousarray(simplices, dtype=np.int32)
    if np.linalg.det(affine[:3, :3]) < 0:
        # Same fix as GPURasteriser: swap two corners so the image-space orientation is positive.
        simplices[:, [0, 1]] = simplices[:, [1, 0]]
    likelihoods = np.load(SOURCE / "likelihood_image.npz")["likelihood_image"]
    return Inputs(
        template_positions=np.ascontiguousarray(template_positions),
        affine=affine,
        positions=np.ascontiguousarray(positions),
        simplices=simplices,
        alphas=np.ascontiguousarray(snapshot["alphas"], dtype=np.float64),
        mask=np.ascontiguousarray(snapshot["mask"]),
        likelihoods=np.ascontiguousarray(likelihoods, dtype=np.float64),
    )


def summary(times_ms: list[float]) -> tuple[float, float]:
    """Median and 95th percentile."""
    return float(np.median(times_ms)), float(np.percentile(times_ms, 95))
