"""Asynchronous CUDA forward interpolation (ADR 0017), including native float32 arithmetic."""

from pathlib import Path
from typing import cast
from unittest.mock import patch

import interpolation_reference as ref
import numpy as np
import numpy.typing as npt
import pytest
from conftest import kuhn_grid
from test_interpolation import ATLAS_SAMPLES, DIMS, SEED
from test_interpolation_cpu import AXES, DTYPES, Array, DLPackArray, Indices, Inputs
from test_raster_cuda import active_bytes, collect_dropped_blocks, keep_busy, to_gpu, to_host

import tetvox

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (tetvox.cuda_enabled and torch.cuda.is_available()),
    reason="needs a CUDA build of tetvox and a CUDA device",
)

REPEATS = 20  # Concurrency spread check, ADR 0017 D5.
# Channel counts on both sides of the widths from which channels-last kernels share a sample
# between lanes of a warp (interpolation_cuda.cu): 8 for float32 op 7, 12 for float64 op 7
# and 16 for float32 op 9. Above them the counts leave one, two, three or no lanes of a
# sample with a last channel that the others lack.
LANE_CHANNELS = (0, 1, 2, 3, 4, 7, 8, 9, 11, 12, 13, 15, 16, 17, 18, 19, 44)
# With up to four lanes per sample these end inside the first warp, inside the second warp
# and inside the second block of 128 threads.
LANE_SAMPLES = (1, 9, 33)


def native_bound(magnitude: Array, operations: int, dtype: npt.DTypeLike) -> Array:
    """Bound two evaluations in `dtype` with `operations` rounded steps along each term's path."""
    # Include both reductions, and a smallest subnormal per rounded operation for gradual
    # underflow, for example in very small atlas priors.
    info = np.finfo(dtype)
    nu = operations * float(info.eps) / 2
    bound: Array = 2 * nu / (1 - nu) * magnitude + 2 * operations * float(info.smallest_subnormal)
    return bound


def check_field(ids: Indices, bary: Array, simplices: Indices, values: Array, axis: int) -> None:
    """Compare with the CPU and a widened NumPy oracle on the same weights."""
    inputs = tuple(to_gpu(a) for a in (ids, bary, simplices, values))
    result = tetvox.interpolate(*inputs, channel_axis=axis)
    assert isinstance(result, torch.Tensor)
    assert result.device == torch.as_tensor(inputs[-1]).device
    field = to_host(result)
    cpu = tetvox.interpolate(ids, bary, simplices, values, channel_axis=axis)
    assert field.shape == cpu.shape and field.dtype == cpu.dtype and field.flags.c_contiguous
    actual = np.moveaxis(field, axis, -1)
    owned = ids >= 0
    assert (actual[~owned] == 0).all() and not np.signbit(actual[~owned]).any()
    assert np.isfinite(actual).all()

    wide = values.astype(np.float64)
    expected = ref.interpolate(wide, simplices, ids, bary)
    weights = ref.full_bary(bary[owned]).astype(np.float64)
    terms = weights[:, :, None] * wide[simplices[ids[owned]]]
    magnitude = np.abs(terms).sum(axis=1)
    # A product and at most D adds per path.
    bound = native_bound(magnitude, simplices.shape[1], values.dtype)
    for target in (expected, np.moveaxis(cpu, axis, -1)):
        assert (np.abs(actual[owned].astype(np.float64) - target[owned]) <= bound).all()

    out = torch.full_like(result, torch.nan)
    assert tetvox.interpolate(*inputs, channel_axis=axis, out=out) is out
    assert to_host(out).tobytes() == field.tobytes()


def lane_gather(dtype: type[np.floating], samples: int) -> tuple[Indices, Array, Indices, int]:
    """Random samples of a 3D raster, with repeats and every fourth one unowned.

    Returns simplex_id (samples,), bary (samples, 3), simplices and the vertex count.
    """
    positions, simplices = kuhn_grid(2, 3)
    setup = tetvox.setup_simplices((positions * 3).astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7, 6, 5))
    take = np.random.default_rng(SEED).choice(ids.size, samples)
    taken = ids.ravel()[take]
    taken[3::4] = -1
    return taken, bary.reshape(-1, 3)[take], simplices, len(positions)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("channels", LANE_CHANNELS)
def test_lane_dispatch_boundaries(dtype: type[np.floating], channels: int) -> None:
    rng = np.random.default_rng(SEED)
    for samples in LANE_SAMPLES:
        ids, bary, simplices, vertices = lane_gather(dtype, samples)
        values = rng.uniform(-1, 1, (vertices, channels)).astype(dtype)
        for axis in AXES:
            check_field(ids, bary, simplices, values, axis)
        # Each channel is the same sum whatever the thread mapping, so the lanes of
        # channels last must repeat the one thread per sample of channels first bit for bit.
        inputs = tuple(to_gpu(a) for a in (ids, bary, simplices, values))
        last, first = (to_host(tetvox.interpolate(*inputs, channel_axis=axis)) for axis in AXES)
        assert np.moveaxis(first, 0, -1).tobytes() == last.tobytes()


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("channels", [0, 1, 7, 44])
def test_full_grid(dim: int, dtype: type[np.floating], axis: int, channels: int) -> None:
    positions, simplices = kuhn_grid(2, dim)
    positions = (positions * 3).astype(dtype)
    shape = (7,) * dim
    setup = tetvox.setup_simplices(to_gpu(positions), to_gpu(simplices))
    ids, bary = tetvox.rasterize(setup, shape)
    values = np.random.default_rng(SEED).uniform(-1, 1, (len(positions), channels)).astype(dtype)
    check_field(to_host(ids), to_host(bary), simplices, values, axis)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
def test_slice_and_gather(dtype: type[np.floating], axis: int) -> None:
    positions, simplices = kuhn_grid(2, 3)
    setup = tetvox.setup_simplices((positions * 3).astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7, 6, 5))
    values = np.random.default_rng(SEED).normal(size=(len(positions), 5)).astype(dtype)
    check_field(ids[2], bary[2], simplices, values, axis)
    sample = [4, 0, 4, -1]
    check_field(ids.ravel()[sample], bary.reshape(-1, 3)[sample], simplices, values, axis)


@pytest.mark.parametrize("dtype", DTYPES)
def test_adult_atlas(adult_atlas: Path, dtype: type[np.floating]) -> None:
    mesh = tetvox.load_atlas_npz(adult_atlas, dtype=dtype).mesh
    shape = tuple(int(v) + 1 for v in mesh.positions.max(axis=0))
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    ids, bary = tetvox.rasterize(setup, shape)
    idx = np.random.default_rng(SEED).choice(ids.size, ATLAS_SAMPLES, replace=False)
    for axis in AXES:
        check_field(ids.ravel()[idx], bary.reshape(-1, 3)[idx], mesh.simplices, mesh.values, axis)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("shape", [(3, 0), (0,), (2, 4)])
def test_empty_and_unowned(shape: tuple[int, ...], axis: int) -> None:
    check_field(
        np.full(shape, -1, np.int32),
        np.full((*shape, 2), np.nan),
        np.empty((0, 3), np.int32),
        np.empty((0, 3)),
        axis,
    )


def test_native_float32() -> None:
    # Each quarter of a smallest subnormal rounds to zero. The second channel has
    # 2^24 + 1 - 2^24. Widening before the product or sum would preserve both residuals.
    tiny = np.finfo(np.float32).smallest_subnormal
    values = np.array([[tiny, 2**26], [tiny, 4], [tiny, -(2**26)], [tiny, 0]], np.float32)
    ids = np.array([0], np.int32)
    bary = np.full((1, 3), 0.25, np.float32)
    simplices = np.array([[0, 1, 2, 3]], np.int32)
    np.testing.assert_array_equal(tetvox.interpolate(ids, bary, simplices, values), [[tiny, 1]])
    result = tetvox.interpolate(to_gpu(ids), to_gpu(bary), to_gpu(simplices), to_gpu(values))
    np.testing.assert_array_equal(to_host(result), [[0, 0]])


@pytest.mark.parametrize("dtype", DTYPES)
def test_weight_reconstruction_and_nonfinite_data(dtype: type[np.floating]) -> None:
    eps = np.finfo(dtype).eps
    ids = to_gpu(np.array([0, 0, -1], np.int32))
    bary = np.array([[0.5, 0.5, eps / 4], [0.5, 0.5, eps], [np.nan] * 3], dtype)
    simplices = to_gpu(np.array([[0, 1, 2, 3]], np.int32))
    values = np.column_stack((np.eye(4, dtype=dtype), np.full(4, np.nan, dtype)))
    field = to_host(tetvox.interpolate(ids, to_gpu(bary), simplices, to_gpu(values)))
    np.testing.assert_array_equal(field[:2, 0], [0, -eps])
    np.testing.assert_array_equal(field[:2, 1:4], bary[:2])
    assert np.isnan(field[:2, 4]).all()
    assert (field[2] == 0).all() and not np.signbit(field[2]).any()


def segment(device: str = "cuda") -> Inputs:
    """One segment, two owned samples and one unowned sample."""
    return (
        to_gpu(np.array([0, 0, -1], np.int32), device),
        to_gpu(np.array([[0.25], [0.75], [0]], np.float32), device),
        to_gpu(np.array([[0, 1]], np.int32), device),
        to_gpu(np.array([[1], [5]], np.float32), device),
    )


def test_validation_before_writing() -> None:
    ids, bary, simplices, values = segment()
    out = to_gpu(np.full((3, 1), 7, np.float32))
    with pytest.raises(ValueError, match="channel_axis"):
        tetvox.interpolate(ids, bary, simplices, values, channel_axis=1, out=out)
    with pytest.raises(ValueError, match="field"):
        tetvox.interpolate(ids, bary, simplices, values, channel_axis=0, out=out)
    with pytest.raises(ValueError, match="bary"):
        tetvox.interpolate(ids, bary[:2], simplices, values, out=out)
    with pytest.raises(ValueError, match="dimension"):
        tetvox.interpolate(ids, bary, simplices[:, :1], values, out=out)
    with pytest.raises(TypeError):
        tetvox.interpolate(ids, bary, simplices, torch.as_tensor(values).double(), out=out)
    with pytest.raises(TypeError):
        tetvox.interpolate(ids, bary, simplices, torch.empty((2, 2), device="cuda")[:, :1], out=out)
    for arg in (bary, values, out):
        torch.as_tensor(arg).requires_grad_()
        with pytest.raises(TypeError, match="requires grad"):
            tetvox.interpolate(ids, bary, simplices, values, out=out)
        torch.as_tensor(arg).requires_grad_(False)
    np.testing.assert_array_equal(to_host(out), 7)


def test_overlapping_and_adjacent_storage() -> None:
    ids, bary, simplices, values = segment()
    for source in (bary, torch.as_tensor(ids).view(torch.float32).reshape(-1, 1)):
        original_bytes = to_host(source).tobytes()
        with pytest.raises(ValueError, match="overlap"):
            tetvox.interpolate(ids, bary, simplices, values, out=source)
        assert to_host(source).tobytes() == original_bytes
    storage = to_gpu(np.arange(8, dtype=np.float32).reshape(-1, 1))
    before = to_host(storage)
    for offset in (1, 4):
        with pytest.raises(ValueError, match="overlap"):
            tetvox.interpolate(ids, bary, simplices, storage[3:5], out=storage[offset : offset + 3])
        np.testing.assert_array_equal(to_host(storage), before)
    tetvox.interpolate(ids, bary, simplices, storage[3:5], out=storage[5:])
    np.testing.assert_array_equal(to_host(storage[5:]), [[3.25], [3.75], [0]])


def test_other_dlpack_framework() -> None:
    args = [cast(Array, DLPackArray(a)) for a in segment()]
    out = cast(Array, DLPackArray(to_gpu(np.empty((3, 1), np.float32))))
    assert tetvox.interpolate(*args, out=out) is out
    np.testing.assert_array_equal(to_host(cast(DLPackArray, out).array), [[2], [4], [0]])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
def test_determinism(dtype: type[np.floating], axis: int) -> None:
    positions, simplices = kuhn_grid(2, 3)
    setup = tetvox.setup_simplices((positions * 3).astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7, 6, 5))
    values = np.random.default_rng(SEED).normal(size=(len(positions), 44)).astype(dtype)
    inputs = tuple(to_gpu(a) for a in (ids, bary, simplices, values))
    expected = to_host(tetvox.interpolate(*inputs, channel_axis=axis)).tobytes()
    for _ in range(REPEATS - 1):
        assert to_host(tetvox.interpolate(*inputs, channel_axis=axis)).tobytes() == expected


@pytest.mark.parametrize("explicit", [False, True])
def test_asynchronous_stream(explicit: bool) -> None:
    inputs = segment()
    out = tetvox.interpolate(*inputs)
    torch.as_tensor(out).fill_(7)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    keep_busy(stream)
    if explicit:
        tetvox.interpolate(*inputs, out=out, stream=stream.cuda_stream)
    else:
        with torch.cuda.stream(stream):
            tetvox.interpolate(*inputs, out=out)
    before = to_host(out)
    assert not stream.query()
    np.testing.assert_array_equal(before, 7)
    stream.synchronize()
    np.testing.assert_array_equal(to_host(out), [[2], [4], [0]])


def test_explicit_writer_orders_and_records_new_output() -> None:
    inputs = segment()
    writer, allocator = torch.cuda.Stream(), torch.cuda.Stream()
    collect_dropped_blocks()
    with torch.cuda.stream(allocator):
        # Warm up both streams, then arrange a pending fill in recycled storage.
        tetvox.interpolate(*inputs, stream=writer.cuda_stream)
        writer.synchronize()
        old = torch.empty((3, 1), device="cuda")
        pointer = old.data_ptr()
        keep_busy(allocator)
        old.fill_(7)
        del old
        result = tetvox.interpolate(*inputs, stream=writer.cuda_stream)
        reused = torch.as_tensor(result).data_ptr() == pointer
        allocator.synchronize()
        writer.synchronize()
        np.testing.assert_array_equal(to_host(result), [[2], [4], [0]])
        held = active_bytes()
        del result
        assert active_bytes() == held
        collect_dropped_blocks()
        assert active_bytes() < held
    if not reused:
        pytest.skip("torch did not recycle the storage with a pending fill")


def test_capture_and_replay() -> None:
    inputs = segment()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = tetvox.interpolate(*inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            tetvox.interpolate(*inputs, out=out)
        torch.as_tensor(inputs[-1]).mul_(2)
        torch.as_tensor(out).fill_(7)
        graph.replay()
        np.testing.assert_array_equal(to_host(out), [[4], [8], [0]])


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_multi_gpu() -> None:
    with torch.cuda.device(0):
        inputs = segment("cuda:1")
        other = segment("cuda:0")
        with patch("tetvox.interpolation._empty") as empty:
            with pytest.raises(ValueError, match="different CUDA devices"):
                tetvox.interpolate(*inputs[:3], other[-1])
            empty.assert_not_called()
        out = to_gpu(np.full((3, 1), 7, np.float32), "cuda:0")
        # A wrong shape must fail before Scope even checks the arrays' device IDs.
        with pytest.raises(ValueError, match="field shape"):
            tetvox.interpolate(*inputs, out=out[:2])
        with pytest.raises(ValueError, match="different CUDA devices"):
            tetvox.interpolate(*inputs, out=out)
        np.testing.assert_array_equal(to_host(out), 7)
        np.testing.assert_array_equal(to_host(tetvox.interpolate(*inputs)), [[2], [4], [0]])
        assert torch.cuda.current_device() == 0
