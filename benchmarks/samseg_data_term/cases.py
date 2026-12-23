"""Workloads of the SAMSEG data-term benchmark on the GPU: mesh, affine, likelihoods and mask.

Every workload also exists at half the voxel size (`fine=True`): twice the extent and eight times
the voxels in 3D, on the same mesh. Voxel centres are the integer points (ADR 0005), so the affine
that keeps the volume in place is x' = 2 x + 0.5 on each axis.

Keys: snapshot7 is the real snapshot (local only, inputs.py), snapshot<C> its mesh and mask with C
synthetic classes, adult<C> the adult template with C classes. line<n>, plane<n> and cube<n> are
meshes of n^D Kuhn cubes in 1D, 2D and 3D with 8 classes.
"""

import re
import sys
from collections.abc import Callable
from dataclasses import dataclass

import inputs
import numpy as np
import numpy.typing as npt
import torch

import tetvox

sys.path.insert(0, str(inputs.REPO / "examples" / "python"))
from _common import kuhn_grid

DEVICE = torch.device("cuda:0")
ADULT_ATLAS = inputs.REPO / "atlases" / "adult_template" / "atlas_adult.npz"
# Seed of every synthetic image and alpha. Any value does.
SEED = 0
# Extent of the Kuhn cases per axis in 1D to 3D: 4.2, 4.2 and 16.8 million voxels.
KUHN_EXTENT = {"line": 1 << 22, "plane": 1 << 11, "cube": 1 << 8}
KUHN_CLASSES = 8


@dataclass
class Case:
    """Device inputs of one workload: N vertices, S simplices of dimension D, C classes."""

    name: str
    template: torch.Tensor  # (N, D) real, template space
    affine: torch.Tensor  # (D, D + 1) real, template space -> voxel space
    simplices: torch.Tensor  # (S, D + 1) int32, positively oriented in voxel space
    alphas: torch.Tensor  # (N, C) real
    likelihoods: torch.Tensor  # (*grid, C) real, or (C, *grid) with channel_axis 0
    channel_axis: int
    mask: torch.Tensor | None  # grid, bool
    evidence_floor: float = inputs.EVIDENCE_FLOOR

    @property
    def grid(self) -> tuple[int, ...]:
        shape = tuple(self.likelihoods.shape)
        return shape[1:] if self.channel_axis == 0 else shape[:-1]


def merged_alphas(alphas: npt.NDArray[np.float32], channels: int) -> npt.NDArray[np.float32]:
    """Sum consecutive groups of classes, so that rows still add up to one."""
    groups = np.array_split(np.arange(alphas.shape[1]), channels)
    return np.stack([alphas[:, group].sum(axis=1) for group in groups], axis=1)


def _refined(image: torch.Tensor) -> torch.Tensor:
    """Each voxel repeated along every axis: nearest neighbour at half the voxel size."""
    for axis in range(image.ndim):
        image = image.repeat_interleave(2, dim=axis)
    return image


def _refining_affine(affine: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """x' = 2 x + 0.5 after an affine (D, D + 1)."""
    refined = 2 * affine
    refined[:, -1] += 0.5
    return refined


def _image(
    grid: tuple[int, ...],
    channels: int,
    channel_axis: int,
    dtype: torch.dtype,
    volume: Callable[[int], torch.Tensor],
) -> torch.Tensor:
    """Likelihoods filled class by class, so that only one layout is ever in memory."""
    shape = (channels, *grid) if channel_axis == 0 else (*grid, channels)
    image = torch.empty(shape, dtype=dtype, device=DEVICE)
    for c in range(channels):
        image.select(channel_axis, c).copy_(volume(c))
    return image


def _uniform(grid: tuple[int, ...], mask: torch.Tensor | None) -> Callable[[int], torch.Tensor]:
    """Uniform random float32 values, zero outside the mask (timing and conditioning only)."""
    generator = torch.Generator(device=DEVICE).manual_seed(SEED)

    def volume(_: int) -> torch.Tensor:
        values = torch.rand(grid, generator=generator, device=DEVICE)
        return values if mask is None else values.mul_(mask)

    return volume


def _snapshot(channels: int, channel_axis: int, dtype: torch.dtype, fine: bool) -> Case:
    raw = inputs.load()
    real = channels == raw.alphas.shape[1]
    alphas = raw.alphas
    if not real:
        atlas = np.load(inputs.SOURCE / "atlas" / "atlas_level2.npz")["alphas"]
        alphas = atlas if channels == atlas.shape[1] else merged_alphas(atlas, channels)
    mask = torch.from_numpy(raw.mask).to(DEVICE)
    mask = _refined(mask) if fine else mask
    grid = tuple(mask.shape)
    if real:
        host = torch.from_numpy(raw.likelihoods.astype(np.float32))

        def volume(c: int) -> torch.Tensor:
            values = host[..., c].to(DEVICE)
            return _refined(values) if fine else values
    else:
        volume = _uniform(grid, mask)
    affine = _refining_affine(raw.affine[:3]) if fine else raw.affine[:3]
    return Case(
        f"snapshot, {channels} {'real' if real else 'synthetic'} classes",
        torch.tensor(raw.template_positions, dtype=dtype, device=DEVICE),
        torch.tensor(affine, dtype=dtype, device=DEVICE),
        torch.from_numpy(raw.simplices).to(DEVICE),
        torch.tensor(alphas, dtype=dtype, device=DEVICE),
        _image(grid, channels, channel_axis, dtype, volume),
        channel_axis,
        mask,
    )


def _synthetic(
    name: str,
    positions: npt.NDArray[np.floating],
    simplices: npt.NDArray[np.int32],
    alphas: npt.NDArray[np.floating],
    grid: tuple[int, ...],
    channel_axis: int,
    dtype: torch.dtype,
    fine: bool,
) -> Case:
    """A mesh in voxel space with uniform random likelihoods and no mask."""
    affine = np.eye(len(grid), len(grid) + 1)
    grid = tuple(2 * extent for extent in grid) if fine else grid
    channels = alphas.shape[1]
    return Case(
        name,
        torch.tensor(positions, dtype=dtype, device=DEVICE),
        torch.tensor(_refining_affine(affine) if fine else affine, dtype=dtype, device=DEVICE),
        torch.from_numpy(simplices).to(DEVICE),
        torch.tensor(alphas, dtype=dtype, device=DEVICE),
        _image(grid, channels, channel_axis, dtype, _uniform(grid, None)),
        channel_axis,
        None,
    )


def make_case(
    key: str,
    channel_axis: int = -1,
    dtype: torch.dtype = torch.float32,
    fine: bool = False,
) -> Case:
    """The workload of a key (module docstring), with real arrays of `dtype`."""
    match = re.fullmatch(r"([a-z]+)(\d+)", key)
    if match is None or match.group(1) not in ("snapshot", "adult", *KUHN_EXTENT):
        raise SystemExit(f"unknown case {key}")
    kind, count = match.group(1), int(match.group(2))
    if kind == "snapshot":
        case = _snapshot(count, channel_axis, dtype, fine)
    elif kind == "adult":
        mesh = tetvox.load_atlas_npz(ADULT_ATLAS).mesh
        grid = tuple(int(np.floor(extent)) + 1 for extent in mesh.positions.max(axis=0))
        case = _synthetic(
            f"adult template, {count} classes",
            mesh.positions,
            mesh.simplices.astype(np.int32),
            merged_alphas(mesh.values, count),
            grid,
            channel_axis,
            dtype,
            fine,
        )
    else:
        dim = 1 + list(KUHN_EXTENT).index(kind)
        extent = KUHN_EXTENT[kind]
        positions, simplices = kuhn_grid(count, dim, scale=extent / count)
        alphas = np.random.default_rng(SEED).dirichlet(np.ones(KUHN_CLASSES), len(positions))
        case = _synthetic(
            f"{len(simplices)} simplices on {extent}^{dim}, {KUHN_CLASSES} classes",
            positions,
            np.ascontiguousarray(simplices),  # in 1D the helper returns another order
            alphas,
            (extent,) * dim,
            channel_axis,
            dtype,
            fine,
        )
    torch.cuda.empty_cache()
    return case
