"""The fused CUDA SAMSEG cost (ADR 0018) against the CPU and a widened NumPy oracle.

Per voxel the kernel computes in the input dtype, and the compiler may contract its products and
additions. So every launch is checked against an interval: `derive` bounds each rounding between
the stored weights and the output (decision 9). No term of it was fitted to a measurement.
"""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, cast
from unittest.mock import patch

import _common
import interpolation_reference as ref
import numpy as np
import numpy.typing as npt
import pytest
from conftest import kuhn_cube, kuhn_grid
from test_interpolation import DIMS, SEED
from test_interpolation_cpu import AXES, DTYPES, Array, Indices
from test_interpolation_cuda import REPEATS
from test_interpolation_geometry_cpu import GeometryCase, Setup
from test_interpolation_geometry_cuda import (
    check_multi_gpu,
    check_other_dlpack_framework,
    check_overlapping_and_adjacent_storage,
    operands,
    substitute,
    upload,
)
from test_interpolation_vjp_cuda import (
    check_explicit_writer_orders_and_records_new_output,
    new_out,
    positive_zeros,
)
from test_raster import status_mesh
from test_raster_cuda import keep_busy, to_gpu, to_host

import tetvox

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (tetvox.cuda_enabled and torch.cuda.is_available()),
    reason="needs a CUDA build of tetvox and a CUDA device",
)

Samseg = Callable[..., tuple[float, Array]]

SUM_ROUNDOFF = float(np.finfo(np.float64).eps) / 2  # The cost and the moments are double sums.
# The CUDA C++ Programming Guide ("Mathematical Functions") reports at most 1 ulp between logf or
# log and the correctly rounded value, which is up to half an ulp from the exact one.
LOG_ULPS = 1.5
ORACLE_VOXELS = 1 << 18  # Evaluated at a time, to bound the oracle's memory.
# A float32 lane holds the alphas of eight classes (ADR 0018, decision 14) and reads the others in
# chunks of eight. In float64 it holds none and a chunk has four. 15 leaves the largest last chunk
# in float32 and 16 leaves none, as 7 and 8 do in float64.
CHANNELS = (0, 1, 7, 8, 9, 15, 16, 44)
FLOOR = 0.125
ATLAS_FRACTION = 0.05  # Of the voxels, for the oracle. A separate test counts all of them.
LONG_CELL = 64  # Voxels along the last axis per cell of the long 3D mesh.


class Problem(NamedTuple):
    """The arrays of one evaluation on the host: S simplices, N vertices, C classes."""

    setup: Setup
    simplices: Indices
    alphas: Array  # (N, C)
    likelihoods: Array  # (*grid, C), whatever layout is launched
    mask: npt.NDArray[np.bool_] | None
    floor: float

    def on(self, device: str, axis: int = -1) -> Samseg:
        """The operation on these arrays, on "cpu" or "cuda". Takes out and stream."""
        gpu = device == "cuda"
        place: Callable[[Array], Array] = to_gpu if gpu else np.ascontiguousarray
        return partial(
            tetvox.accumulate_samseg,
            upload(self.setup) if gpu else self.setup,
            place(self.simplices),
            place(self.alphas),
            place(np.ascontiguousarray(np.moveaxis(self.likelihoods, -1, axis))),
            mask=None if self.mask is None else place(self.mask),
            channel_axis=axis,
            evidence_floor=self.floor,
        )


def make_problem(
    positions: Array,
    simplices: Indices,
    shape: tuple[int, ...],
    channels: int,
    dtype: type[np.floating],
    *,
    masked: bool = False,
) -> Problem:
    """Random classes and mask. Voxels that are not evaluated hold NaN."""
    simplices = np.ascontiguousarray(simplices)
    setup = tetvox.setup_simplices(positions.astype(dtype), simplices)
    rng = np.random.default_rng(SEED)
    alphas = rng.uniform(size=(len(positions), channels)).astype(dtype)
    likelihoods = rng.uniform(0.25, 1.25, (*shape, channels)).astype(dtype)
    mask = rng.random(shape) > 0.3 if masked else None
    active = tetvox.locate(setup, shape) >= 0
    likelihoods[~active if mask is None else ~(active & mask)] = np.nan
    return Problem(setup, simplices, alphas, likelihoods, mask, FLOOR)


def gamma(roundings: int | Array, roundoff: float) -> Any:  # noqa: ANN401
    """The largest relative error of that many successive roundings."""
    return roundings * roundoff / (1 - roundings * roundoff)


class VoxelErrors(NamedTuple):
    """Absolute error bounds of V voxels."""

    cost: Array  # (V,)
    pi: Array  # (V, D + 1)
    grad: Array  # (V, D)


def voxel_errors(
    pi: Array, products: Array, absolute: Array, z: Array, floor: float, channels: int
) -> VoxelErrors:
    """Bound the kernel's arithmetic per voxel, in the dtype of pi, on exact inputs.

    pi (V, D + 1) are the weights, products (V, D + 1) the l_j, absolute the sums of their absolute
    terms and z (V,) the mixtures. Next to its rounding, a product or quotient can lose up to
    `tiny` to gradual underflow. A sum cannot.
    """
    info = np.finfo(pi.dtype)
    u, tiny = float(info.eps) / 2, float(info.smallest_subnormal)
    dim = pi.shape[1] - 1
    difference = np.abs(products[:, :1] - products[:, 1:]).astype(np.float64)
    pi, products, absolute = (np.abs(a).astype(np.float64) for a in (pi, products, absolute))
    z = z.astype(np.float64)

    # l_j: C products, all but the first added to a sum.
    d_products = gamma(channels, u) * absolute + channels * tiny
    # pi_0 follows from the stored weights in D additions, as in the oracle. But where the compiler
    # contracts them, a stored weight enters without its own rounding.
    d_pi = np.zeros_like(pi)
    d_pi[:, 0] = 2 * gamma(dim + 1, u) * pi.sum(axis=1) + dim * tiny
    top_pi, top_products = pi + d_pi, products + d_products
    # z: the floor, rounded to the dtype, and D + 1 products added to it.
    d_floor = u * floor + tiny
    d_z = d_floor + (d_pi * top_products + pi * d_products).sum(axis=1)
    d_z += gamma(dim + 2, u) * (floor + d_floor + (top_pi * top_products).sum(axis=1))
    d_z += (dim + 1) * tiny
    assert (d_z < z).all()
    log, d_log = np.abs(np.log(z)), -np.log1p(-d_z / z)
    d_cost = d_log + 2 * LOG_ULPS * u * (log + d_log)
    # (l_0 - l_m) / z: a difference and a quotient.
    d_difference = d_products[:, :1] + d_products[:, 1:]
    d_difference += u * (difference + d_difference)
    grad = difference / z[:, None]
    d_grad = (d_difference + grad * d_z[:, None]) / (z - d_z)[:, None]
    d_grad += u * (grad + d_grad) + tiny
    return VoxelErrors(d_cost, d_pi, d_grad)


class Expected(NamedTuple):
    """The cost and moments of exact arithmetic on the stored weights, with their bounds."""

    cost: np.floating[Any]
    cost_error: float
    cost_spread: float  # Largest difference between the costs of two launches.
    lower: Array  # (S, D + 1, D), in the input dtype like upper
    upper: Array


def derive(problem: Problem) -> Expected:
    """Evaluate the cost in a wider dtype and bound the error of a launch in the input dtype.

    The CPU operation computes in double, so the bound covers it too. The oracle's own roundings
    are 2^11 times smaller than those it bounds, 2^29 times for float32, and are left out.
    """
    setup, simplices, alphas, likelihoods, mask, floor = problem
    dtype = alphas.dtype
    wide = np.float64 if dtype == np.float32 else np.longdouble
    dim, channels = simplices.shape[1] - 1, alphas.shape[1]
    ids, bary = tetvox.rasterize(setup, likelihoods.shape[:-1])  # the kernel's weights, bit for bit
    active = np.flatnonzero(ids >= 0 if mask is None else (ids >= 0) & mask)
    ids, bary = ids.ravel(), bary.reshape(-1, dim)
    image = likelihoods.reshape(ids.size, channels)

    cost, cost_error, cost_scale = np.longdouble(0), 0.0, 0.0
    shape = (len(simplices), dim + 1, dim)
    moments, error, scale = np.zeros(shape, wide), np.zeros(shape), np.zeros(shape)
    for part in np.array_split(active, len(active) // ORACLE_VOXELS + 1):
        pi = ref.full_bary(bary[part])
        rows, likelihood = alphas[simplices[ids[part]]].astype(wide), image[part].astype(wide)
        products = np.einsum("vc,vjc->vj", likelihood, rows)
        absolute = np.einsum("vc,vjc->vj", np.abs(likelihood), np.abs(rows))
        z = floor + (pi.astype(wide) * products).sum(axis=1)
        grad = (products[:, :1] - products[:, 1:]) / z[:, None]
        cost -= np.log(z).sum()
        d = voxel_errors(pi, products, absolute, z, floor, channels)
        cost_error += float(d.cost.sum())
        cost_scale += float((np.abs(np.log(z)) + d.cost).sum())
        # The products pi_j grad_m, their errors and their largest absolute values.
        weights, d_weights = np.abs(pi).astype(np.float64)[:, :, None], d.pi[:, :, None]
        steps, d_steps = np.abs(grad).astype(np.float64)[:, None], d.grad[:, None]
        np.add.at(moments, ids[part], pi.astype(wide)[:, :, None] * grad[:, None])
        np.add.at(error, ids[part], (weights + d_weights) * d_steps + d_weights * steps)
        np.add.at(scale, ids[part], (weights + d_weights) * (steps + d_steps))
    # A sum of n terms rounds each at most n - 1 times in any order, and a product once more.
    terms = np.bincount(ids[active], minlength=len(simplices))[:, None, None]
    error += gamma(terms, SUM_ROUNDOFF) * scale
    order = gamma(len(active), SUM_ROUNDOFF) * cost_scale
    # Rounding to the output dtype is monotonic, so the interval's rounded ends bound the output.
    lower, upper = (moments - error).astype(dtype), (moments + error).astype(dtype)
    return Expected(cost, cost_error + order, 2 * order, lower, upper)


def assert_within(cost: float, moments: Array, expected: Expected) -> None:
    difference = abs(float(cost - expected.cost))
    assert difference <= expected.cost_error, f"excess {difference - expected.cost_error!r}"
    lower, upper = expected.lower, expected.upper
    assert moments.shape == lower.shape and moments.dtype == lower.dtype
    inside = (lower <= moments) & (moments <= upper)  # false for NaN
    if not inside.all():
        index = tuple(np.argwhere(~inside)[0])
        pytest.fail(
            f"{np.count_nonzero(~inside)} moments, first at {index}: {moments[index]!r} outside "
            f"[{lower[index]!r}, {upper[index]!r}]"
        )


def check(problem: Problem, launches: int = 2) -> None:
    """Hold the CPU and every CUDA launch to the derived interval, in both layouts."""
    expected = derive(problem)
    for axis in AXES:
        assert_within(*problem.on("cpu", axis)(), expected)
        launch = problem.on("cuda", axis)
        costs = []
        out = None
        for _ in range(launches):
            cost, result = launch(out=out)
            assert isinstance(cost, float) and isinstance(result, torch.Tensor)
            assert out is None or result is out
            out = result
            assert_within(cost, to_host(out), expected)
            costs.append(cost)
            torch.as_tensor(out).fill_(torch.nan)  # the next launch must overwrite it
        assert max(costs) - min(costs) <= expected.cost_spread


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("channels", CHANNELS)
def test_grid(dim: int, dtype: type[np.floating], masked: bool, channels: int) -> None:
    # Non-cubic grid with clipped simplices and unowned voxels. The first mesh has voxel centres
    # on shared faces, the second has its inner vertices in general position.
    for mesh in (kuhn_grid(3, dim), _common.kuhn_grid(3, dim, jitter=0.2, seed=SEED)):
        positions, simplices = mesh
        shape = tuple(range(9, 9 + dim))
        check(make_problem(positions * 3 - 1, simplices, shape, channels, dtype, masked=masked))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("dim", "extent"), [(1, 5000), (2, 500), (3, 64)])
def test_coarse_mesh(dim: int, extent: int, dtype: type[np.floating]) -> None:
    # D! simplices with thousands of voxels each, over many rounds.
    positions, simplices = kuhn_cube(dim)
    check(make_problem(positions * extent, simplices, (extent,) * dim, 8, dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize(("segments", "longest"), [(300, 400), (20_000, 40)])
def test_rows_shared_by_lanes(
    segments: int, longest: int, masked: bool, dtype: type[np.floating]
) -> None:
    # A lane's share of the voxels starts and ends anywhere in a row. Few segments are taken one
    # at a time, many of them several per batch.
    lengths = np.random.default_rng(SEED).uniform(1, longest, segments)
    positions = np.concatenate(([0.0], np.cumsum(lengths)))[:, None]
    index = np.arange(segments, dtype=np.int32)
    simplices = np.stack((index, index + 1), axis=1)
    shape = (int(positions[-1, 0]) + 1,)
    check(make_problem(positions, simplices, shape, 9, dtype, masked=masked))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("extent", [2**16 - 1, 2**16, 2**16 + 5000])
@pytest.mark.parametrize("dim", [1, 3])
def test_long_rows(dim: int, extent: int, masked: bool, dtype: type[np.floating]) -> None:
    # The longest rows whose spans fit in 16 bits, and longer ones. In 1D one segment owns the row.
    if dim == 1:
        positions = np.array([[-0.5], [extent - 0.25]])
        simplices = np.array([[0, 1]], np.int32)
        shape: tuple[int, ...] = (extent,)
    else:
        corners, cube = kuhn_cube(3)
        cell = np.arange(extent // LONG_CELL + 1)[:, None, None]
        positions = ((corners + cell * [0, 0, 1]) * [2, 2, LONG_CELL]).reshape(-1, 3)
        simplices = (cube + cell * len(corners)).reshape(-1, 4).astype(np.int32)
        shape = (2, 2, extent)
    check(make_problem(positions, simplices, shape, 2, dtype, masked=masked))


def voxel_cost(dtype: type[np.floating]) -> float:
    """The cost of one voxel without classes, whose mixture is the floor."""
    positions, simplices = kuhn_cube(1)
    cost, _ = make_problem(positions, simplices, (1,), 0, dtype).on("cuda")()
    assert cost == pytest.approx(-np.log(FLOOR), rel=1e-6)
    return cost


def test_row_beyond_int32() -> None:
    # One segment beyond voxel 2^31. Without classes the image takes no memory. The mask shows
    # that the right voxels are visited, and the cost counts them.
    start, length = 2**31, 5120  # both ends are float32 numbers
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < start * 3 // 2:
        pytest.skip("needs 3 GiB of free device memory")
    selected = np.random.default_rng(SEED).random(length) > 0.3
    mask = torch.zeros(start + length, dtype=torch.bool, device="cuda")
    mask[start:] = torch.as_tensor(to_gpu(selected))
    simplices = to_gpu(np.array([[0, 1]], np.int32))
    setup = tetvox.setup_simplices(
        to_gpu(np.array([[start], [start + length]], np.float32)), simplices
    )
    cost, _ = tetvox.accumulate_samseg(
        setup,
        simplices,
        torch.empty((2, 0), device="cuda"),
        torch.empty((start + length, 0), device="cuda"),
        mask=mask,
        evidence_floor=FLOOR,
    )
    del mask
    torch.cuda.empty_cache()
    assert cost == selected.sum() * voxel_cost(np.float32)


@pytest.mark.parametrize("dtype", DTYPES)
def test_adult_atlas(adult_atlas: Path, dtype: type[np.floating]) -> None:
    mesh = tetvox.load_atlas_npz(adult_atlas, dtype=dtype).mesh
    shape = _common.template_shape(mesh.positions)
    rng = np.random.default_rng(SEED)
    alphas = np.ascontiguousarray(mesh.values[:, :9])  # one class more than a lane holds
    likelihoods = rng.random((*shape, 9), dtype=np.float32).astype(dtype)
    mask = rng.random(shape) < ATLAS_FRACTION
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    check(Problem(setup, mesh.simplices, alphas, likelihoods, mask, FLOOR))


def test_adult_atlas_visits_every_owned_voxel_once(adult_atlas: Path) -> None:
    # Without classes every voxel has the same cost, a float32. Double adds up its multiples
    # exactly in any order, so the total counts the voxels.
    mesh = tetvox.load_atlas_npz(adult_atlas, dtype=np.float32).mesh
    shape = _common.template_shape(mesh.positions)
    problem = make_problem(mesh.positions, mesh.simplices, shape, 0, np.float32)
    owned = np.count_nonzero(tetvox.locate(problem.setup, shape) >= 0)
    cost, moments = problem.on("cuda")()
    assert cost == owned * voxel_cost(np.float32)
    assert positive_zeros(to_host(moments))


@pytest.mark.parametrize("dtype", DTYPES)
def test_repeated_launches(dtype: type[np.floating]) -> None:
    positions, simplices = _common.kuhn_grid(8, 3, scale=4, jitter=0.9, seed=SEED)
    check(make_problem(positions, simplices, (33, 32, 31), 9, dtype), launches=REPEATS)


@pytest.mark.parametrize("dtype", DTYPES)
def test_moments_add_up_in_double(dtype: type[np.floating]) -> None:
    # Segments of eight voxels with pi_1 = x / 8, mixture 1 and gradient g(x), all exact in float32.
    # At corner 1 the terms of voxels 1 and 3 cancel. They leave the term of voxel 2, 26 bits below
    # them. With this many segments a lane adds four consecutive voxels before the atomics.
    segments = 1 << 17
    pi = np.arange(8) / 8
    g = np.array([0, 3 * 2.0**22, 2.0**-4, -(2.0**22), 0, 0, 0, 0])
    likelihoods = np.tile(np.stack((g * pi, -g * (1 - pi)), axis=1), (segments, 1)).astype(dtype)
    positions = (np.arange(segments)[:, None] * 8 + [0, 8]).reshape(-1, 1).astype(dtype)
    simplices = np.arange(2 * segments, dtype=np.int32).reshape(-1, 2)
    setup = tetvox.setup_simplices(positions, simplices)
    alphas = np.tile(np.eye(2, dtype=dtype), (segments, 1))
    cost, moments = Problem(setup, simplices, alphas, likelihoods, None, 1.0).on("cuda")()
    assert cost == 0
    expected = np.array([[2.0**23 + 3 * 2.0**-6], [2.0**-6]]).astype(dtype)
    np.testing.assert_array_equal(to_host(moments), np.broadcast_to(expected, moments.shape))


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_inputs(dim: int, dtype: type[np.floating]) -> None:
    positions, simplices = kuhn_grid(2, dim)
    cube = (3,) * dim
    flat = [tuple(0 if a == axis else 3 for a in range(dim)) for axis in range(dim)]
    nothing = np.zeros(cube, bool)
    cases: list[tuple[Indices, tuple[int, ...], npt.NDArray[np.bool_] | None]] = [
        (simplices[:0], cube, None),
        (simplices, cube, nothing),
        *((s, shape, None) for s in (simplices[:0], simplices) for shape in flat),
    ]
    alphas = np.full((len(positions), 2), np.nan, dtype)
    for s, shape, mask in cases:
        setup = tetvox.setup_simplices(positions.astype(dtype), s)
        image = np.full((*shape, 2), np.nan, dtype)
        out = to_gpu(np.full((len(s), dim + 1, dim), np.nan, dtype))
        cost, _ = Problem(setup, s, alphas, image, mask, 0.0).on("cuda")(out=out)
        assert cost == 0 and positive_zeros(to_host(out))


def assert_rejected(problem: Problem) -> None:
    """An infinite cost and zeros over a poisoned output, in both layouts."""
    dim = problem.simplices.shape[1] - 1
    for axis in AXES:
        out = to_gpu(np.full((len(problem.simplices), dim + 1, dim), np.nan, problem.alphas.dtype))
        cost, _ = problem.on("cuda", axis)(out=out)
        assert cost == np.inf and positive_zeros(to_host(out))


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_skipped_simplex_rejects_the_trial(dim: int, dtype: type[np.floating]) -> None:
    positions, simplices = status_mesh(dim)
    grids = [(3,) * dim] + [tuple(0 if a == axis else 3 for a in range(dim)) for axis in range(dim)]
    for bad in (0, *range(2, len(simplices))):  # simplex 1 is the only valid one
        pair = simplices[[1, bad]]
        setup = tetvox.setup_simplices(positions.astype(dtype), pair)
        assert setup.status[0] == tetvox.SimplexStatus.OK != setup.status[1]
        # The record of a skipped simplex has no readable geometry.
        for field in (setup.normals, setup.offsets, setup.box_lo, setup.box_hi):
            field[1] = np.iinfo(np.int64).max
        setup.fractions[1], setup.bary_scale[1] = np.nan, np.nan
        for shape in grids:
            alphas, image = np.ones((len(positions), 1), dtype), np.ones((*shape, 1), dtype)
            assert_rejected(Problem(setup, pair, alphas, image, None, FLOOR))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_invalid_mixture_rejects_the_trial(dtype: type[np.floating], bad: float) -> None:
    # One voxel of a mask decides. Without a floor its mixture is zero, negative or not finite.
    positions, simplices = kuhn_grid(3, 3)
    problem = make_problem(positions * 3 - 1, simplices, (9, 10, 11), 9, dtype, masked=True)
    problem = problem._replace(floor=0.0)
    cost, moments = problem.on("cuda")()
    assert np.isfinite(cost) and to_host(moments).any()
    evaluated = np.isfinite(problem.likelihoods[..., 0])
    for select, rejects in ((evaluated, True), (~evaluated, False)):
        voxel = tuple(np.argwhere(select)[select.sum() // 2])
        likelihoods = problem.likelihoods.copy()
        likelihoods[voxel] = bad
        changed = problem._replace(likelihoods=likelihoods)
        if rejects:
            assert_rejected(changed)
        else:
            assert changed.on("cuda")()[0] == pytest.approx(cost, rel=1e-12)
    if not np.isfinite(bad):
        alphas = problem.alphas.copy()
        alphas[len(alphas) // 2, -1] = bad
        assert_rejected(problem._replace(alphas=alphas))


def test_floors() -> None:
    # The floor must stay finite and positive in the dtype of the mixture (ADR 0018, decisions 10
    # and 16). The CPU computes in double and accepts every finite one.
    single = np.finfo(np.float32)
    ends = (float(single.smallest_subnormal), float(single.max))
    beyond = (1e-300, 1e39)
    positions, simplices = kuhn_cube(2)
    for dtype, accepted in ((np.float32, ends), (np.float64, (*ends, *beyond))):
        problem = make_problem(positions * 4, simplices, (4, 4), 1, dtype)
        problem.likelihoods.fill(0)
        for floor in accepted:
            cost, moments = problem._replace(floor=floor).on("cuda")()
            assert cost == pytest.approx(-16 * np.log(floor), rel=4 * float(np.finfo(dtype).eps))
            assert positive_zeros(to_host(moments))
        for floor in {*beyond} - {*accepted}:
            out = to_gpu(np.full((2, 3, 2), 7, dtype))
            with pytest.raises(ValueError, match="evidence_floor"):
                problem._replace(floor=floor).on("cuda")(out=out)
            np.testing.assert_array_equal(to_host(out), 7)
            cost, _ = problem._replace(floor=floor).on("cpu")()
            assert cost == pytest.approx(-16 * np.log(floor))


def samseg_moments(
    setup: Setup,
    simplices: Indices,
    mask: npt.NDArray[np.bool_],
    likelihoods: Array,
    alphas: Array,
    *,
    evidence_floor: float = 1.0,
    channel_axis: int = -1,
    out: Array | None = None,
    stream: int | None = None,
) -> Array:
    """The operation as the shared checks call it: a new output follows the last argument."""
    cost, moments = tetvox.accumulate_samseg(
        setup,
        simplices,
        alphas,
        likelihoods,
        mask=mask,
        evidence_floor=evidence_floor,
        channel_axis=channel_axis,
        out=out,
        stream=stream,
    )
    assert cost == pytest.approx(-2 * np.log(4), rel=1e-6)
    return moments


@pytest.fixture(params=DTYPES)
def case(request: pytest.FixtureRequest) -> GeometryCase:
    """Two evaluated voxels with mixture 4 in one segment. The other segment is masked out."""
    dtype = request.param
    simplices = np.array([[0, 1], [1, 2]], np.int32)
    setup = tetvox.setup_simplices(np.array([[0], [2], [4]], dtype), simplices)
    mask = np.array([True, True, False, False])
    likelihoods = np.array([[3, 1], [5, 1], [np.nan, 0], [0, np.nan]], dtype)
    alphas = np.array([[1, 0], [0, 1], [9, 9]], dtype)
    args = [to_gpu(a) for a in cast(list[Array], [simplices, mask, likelihoods, alphas])]
    # Voxel 0 has weights (1, 0) and gradient 1/2, voxel 1 has weights (1/2, 1/2) and gradient 1.
    return samseg_moments, upload(setup), args, np.array([[[1], [0.5]], [[0], [0]]], dtype)


def test_validation_before_writing(case: GeometryCase) -> None:
    op, setup, args, expected = case
    out = new_out(expected)
    alphas = torch.as_tensor(args[-1])
    for i, a in enumerate(operands(setup, args)):
        tensor = torch.as_tensor(a)
        strided = torch.stack((tensor, tensor), dim=1)[:, 0]
        for bad in (tensor.to(torch.float16), strided):
            record, inputs = substitute(setup, args, i, bad)
            with pytest.raises(TypeError):
                op(record, *inputs, out=out)
        if tensor is not alphas:  # any number of vertices is possible
            record, inputs = substitute(setup, args, i, tensor[:1])
            for dest in (None, out):
                with pytest.raises(ValueError):
                    op(record, *inputs, out=dest)
        if tensor.is_floating_point():
            record, inputs = substitute(setup, args, i, tensor.clone().requires_grad_())
            for dest in (None, out):
                with pytest.raises(TypeError, match="requires grad"):
                    op(record, *inputs, out=dest)
    likelihoods = torch.as_tensor(args[2])
    for bad in (likelihoods.ravel(), likelihoods[:, None], likelihoods[:, :1].contiguous()):
        with pytest.raises(ValueError, match="likelihoods"):
            op(setup, *args[:2], bad, args[-1], out=out)
    for floor in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="evidence_floor"):
            op(setup, *args, evidence_floor=floor, out=out)
    with pytest.raises(ValueError, match="channel_axis"):
        op(setup, *args, channel_axis=1, out=out)
    with pytest.raises(ValueError, match="moments"):
        op(setup, *args, out=out[:1])
    with pytest.raises(TypeError):
        op(setup, *args, out=torch.as_tensor(out).to(torch.float16))
    with pytest.raises(TypeError, match="out requires grad"):
        op(setup, *args, out=torch.as_tensor(out).detach().requires_grad_())
    np.testing.assert_array_equal(to_host(out), 7)
    assert op(setup, *args, out=out) is out
    np.testing.assert_array_equal(to_host(out), expected)


def test_mixed_devices_rejected(case: GeometryCase) -> None:
    op, setup, args, expected = case
    out = new_out(expected)
    with patch("tetvox.interpolation._empty") as empty:
        for i, a in enumerate(operands(setup, args)):
            record, inputs = substitute(setup, args, i, to_host(a))
            for dest in (None, out):
                with pytest.raises(TypeError):
                    op(record, *inputs, out=dest)
        empty.assert_not_called()
    with pytest.raises(TypeError):
        op(setup, *args, out=to_host(out))
    np.testing.assert_array_equal(to_host(out), 7)


def test_overlapping_and_adjacent_storage(case: GeometryCase) -> None:
    check_overlapping_and_adjacent_storage(case)


def test_other_dlpack_framework(case: GeometryCase) -> None:
    check_other_dlpack_framework(case)


@pytest.mark.parametrize("explicit", [False, True])
def test_follows_and_waits_for_its_stream(case: GeometryCase, explicit: bool) -> None:
    op, setup, args, expected = case
    out = new_out(expected)
    alphas = torch.as_tensor(args[-1])
    values = alphas.clone()
    alphas.fill_(torch.nan)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    keep_busy(stream)
    with torch.cuda.stream(stream):
        alphas.copy_(values)
    written = stream.record_event()
    assert not written.query()
    if explicit:
        op(setup, *args, out=out, stream=stream.cuda_stream)
    else:
        with torch.cuda.stream(stream):
            op(setup, *args, out=out)
    assert written.query()
    stream.synchronize()  # float32 moments are rounded after the wait
    np.testing.assert_array_equal(to_host(out), expected)


def test_explicit_writer_orders_and_records_new_output(case: GeometryCase) -> None:
    op, setup, args, expected = case
    check_explicit_writer_orders_and_records_new_output((partial(op, setup), args, expected))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_multi_gpu(case: GeometryCase) -> None:
    check_multi_gpu(case)
