"""Native CPU interpolation against the independent NumPy pilot (ADR 0015)."""

import dataclasses
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import _common
import interpolation_reference as ref
import numpy as np
import numpy.typing as npt
import pytest
from conftest import kuhn_grid
from test_interpolation import ATLAS_SAMPLES, DIMS, FORMULA_ATOL, SEED

import tetvox

DTYPES = (np.float32, np.float64)
AXES = (-1, 0)
Indices = npt.NDArray[np.int32]
Array = npt.NDArray[Any]
Inputs = tuple[Indices, Array, Indices, Array]


def check_field(ids: Indices, bary: Array, simplices: Indices, values: Array, axis: int) -> None:
    """Keep weight reconstruction in the input dtype and widen the oracle's value arithmetic."""
    expected = ref.interpolate(values.astype(np.float64), simplices, ids, bary)
    if axis == 0:
        expected = np.moveaxis(expected, -1, 0)
    field = tetvox.interpolate(ids, bary, simplices, values, channel_axis=axis)
    assert field.dtype == values.dtype
    assert field.shape == expected.shape
    assert field.flags.c_contiguous
    if values.dtype == np.float32:
        # Products of two float32 operands are exact in double. Round once after the sum.
        np.testing.assert_array_equal(field, expected.astype(np.float32))
    else:
        # Allow contraction of double products and sums on the pilot's bounded inputs.
        np.testing.assert_allclose(field, expected, rtol=0, atol=FORMULA_ATOL)

    out = np.full_like(field, np.nan)
    result = tetvox.interpolate(ids, bary, simplices, values, channel_axis=axis, out=out, stream=0)
    assert result is out
    np.testing.assert_array_equal(result, field)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("channels", [0, 1, 7])
def test_full_grid(dim: int, dtype: type[np.floating], axis: int, channels: int) -> None:
    # Ties on faces and vertices, repeated owners and far unowned layers. With seven
    # channels all extents coincide, so shape alone cannot identify the channel axis.
    positions, simplices = kuhn_grid(2, dim)
    setup = tetvox.setup_simplices((positions * 3).astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7,) * dim)
    values = np.random.default_rng(SEED).uniform(-1, 1, (len(positions), channels)).astype(dtype)
    check_field(ids, bary, simplices, values, axis)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
def test_slice_and_gather(dtype: type[np.floating], axis: int) -> None:
    positions, simplices = _common.kuhn_grid(2, 3, scale=3, jitter=0.5, seed=SEED)
    setup = tetvox.setup_simplices(positions.astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7, 6, 5))
    values = np.random.default_rng(SEED).uniform(-1, 1, (len(positions), 4)).astype(dtype)
    check_field(ids[2], bary[2], simplices, values, axis)
    # Gather samples in a different order with repetition, preserving the trailing D axis.
    sample = [4, 0, 4, -1]
    check_field(ids.ravel()[sample], bary.reshape(-1, 3)[sample], simplices, values, axis)


@pytest.mark.parametrize("dtype", DTYPES)
def test_adult_atlas(adult_atlas: Path, dtype: type[np.floating]) -> None:
    mesh = tetvox.load_atlas_npz(adult_atlas, dtype=dtype).mesh
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    shape = tuple(int(v) for v in mesh.positions.max(axis=0))
    ids, bary = tetvox.rasterize(setup, shape)
    sample = np.random.default_rng(SEED).choice(ids.size, ATLAS_SAMPLES, replace=False)
    for axis in AXES:
        check_field(
            ids.ravel()[sample], bary.reshape(-1, 3)[sample], mesh.simplices, mesh.values, axis
        )


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("shape", [(3, 0), (0,), (2, 4)])
def test_empty_mesh(shape: tuple[int, ...], axis: int) -> None:
    ids = np.full(shape, -1, np.int32)
    bary = np.full((*shape, 2), np.nan)
    check_field(ids, bary, np.empty((0, 3), np.int32), np.empty((0, 3)), axis)


def test_empty_tensor_with_large_leading_extents() -> None:
    torch = pytest.importorskip("torch")
    # The first two extents multiply to 2**63, but the full sample count is zero.
    shape = (2**31, 2**32, 0)
    ids = torch.empty(shape, dtype=torch.int32)
    bary = torch.empty((*shape, 3), dtype=torch.float32)
    simplices = torch.empty((0, 4), dtype=torch.int32)
    values = torch.empty((0, 2), dtype=torch.float32)
    assert ids.is_contiguous() and ids.numel() == 0
    field = tetvox.interpolate(ids, bary, simplices, values)
    assert field.shape == (*shape, 2)


def test_rounding_and_negative_weights() -> None:
    # One quarter ulp at one disappears when added to one in float32. A full ulp
    # gives a negative pi_0. Subtracting each weight separately would fail here.
    eps = np.finfo(np.float32).eps
    bary = np.array([[0.5, 0.5, eps / 4], [0.5, 0.5, eps]], np.float32)
    values = np.eye(4, dtype=np.float32)
    field = tetvox.interpolate(
        np.zeros(2, np.int32), bary, np.array([[0, 1, 2, 3]], np.int32), values
    )
    np.testing.assert_array_equal(field[:, 0], [0.0, -eps])
    np.testing.assert_array_equal(field[:, 1:], bary)


def test_widen_before_multiplication_and_addition() -> None:
    # The first channel sums 2^24 + 1 - 2^24. In the second, the low product bits
    # of (0.25 + eps) * (1 + eps) would disappear in a float32 intermediate.
    eps = np.finfo(np.float32).eps
    ids = np.zeros(2, np.int32)
    bary = np.array([[0.25, 0.5], [0.25 + eps, 0.5]], np.float32)
    simplices = np.array([[0, 1, 2]], np.int32)
    values = np.array([[2**26, 0], [4, 1 + eps], [-(2**25), -(0.5 + 2.5 * eps)]], np.float32)
    field = tetvox.interpolate(ids, bary, simplices, values)
    assert field[0, 0] == 1
    assert field[1, 1] == eps * eps


def test_unowned_ignores_nonfinite_data() -> None:
    ids = np.array([-1, 0, 1], np.int32)
    bary = np.array([[np.nan], [0.5], [0.5]])
    values = np.array([[1.0], [3.0], [np.nan]])
    simplices = np.array([[0, 1], [1, 2]], np.int32)
    field = tetvox.interpolate(ids, bary, simplices, values)
    np.testing.assert_array_equal(field[:, 0], [0, 2, np.nan])


def test_skipped_segment_and_unused_vertex() -> None:
    # The inverted second segment leaves the right half unowned. Only the first two
    # values may be gathered, including when reusing the raster with different values.
    positions = np.array([[0.0], [2.0], [4.0], [5.0]])
    simplices = np.array([[0, 1], [2, 1]], np.int32)
    setup = tetvox.setup_simplices(positions, simplices)
    assert tetvox.count_skipped(setup) == (1, 0)
    ids, bary = tetvox.rasterize(setup, (5,))
    values = np.array([[1.0], [3.0], [np.nan], [np.nan]])
    for array in (ids, bary, simplices, values):
        array.flags.writeable = False
    out = tetvox.interpolate(ids, bary, simplices, values)
    np.testing.assert_array_equal(out[:, 0], [1, 2, 0, 0, 0])
    assert tetvox.interpolate(ids, bary, simplices, -values, out=out) is out
    np.testing.assert_array_equal(out[:, 0], [-1, -2, 0, 0, 0])


@pytest.fixture
def inputs() -> Inputs:
    return (
        np.array([0, -1, 0], np.int32),
        np.array([[0.25], [0], [0.75]]),
        np.array([[0, 1], [1, 2]], np.int32),
        np.array([[0.0, 4.0], [4.0, 0.0], [8.0, 8.0]]),
    )


@pytest.mark.parametrize("bad_index", [-1, 3])
def test_invalid_unused_connectivity(inputs: Inputs, bad_index: int) -> None:
    ids, bary, simplices, values = inputs
    simplices[1, 1] = bad_index  # No sample uses the second segment.
    out = np.full((3, 2), 7.0)
    with pytest.raises(ValueError, match="simplex index"):
        tetvox.interpolate(ids, bary, simplices, values, out=out)
    np.testing.assert_array_equal(out, 7)
    with pytest.raises(ValueError, match="simplex index"):
        tetvox.interpolate(ids[:0], bary[:0], simplices, values)


@pytest.mark.parametrize("bad_id", [-2, 2])
def test_invalid_owners(inputs: Inputs, bad_id: int) -> None:
    ids, bary, simplices, values = inputs
    ids[-1] = bad_id
    out = np.full((3, 2), 7.0)
    with pytest.raises(ValueError, match="simplex_id"):
        tetvox.interpolate(ids, bary, simplices, values, out=out)
    np.testing.assert_array_equal(out, 7)
    with pytest.raises(ValueError, match="simplex_id"):
        tetvox.interpolate(ids, bary, simplices, np.empty((3, 0)))


@pytest.mark.parametrize("axis", [-2, 1])
def test_invalid_axis_before_allocation(inputs: Inputs, axis: int) -> None:
    with patch("tetvox.interpolation._empty") as empty:
        with pytest.raises(ValueError, match=r"^channel_axis must be -1 or 0$"):
            tetvox.interpolate(*inputs, channel_axis=axis)
        empty.assert_not_called()


def test_invalid_shapes_and_layout(inputs: Inputs) -> None:
    ids, bary, simplices, values = inputs
    out = np.full((3, 2), 7.0)
    for bad_axis in (-2, 1):
        with pytest.raises(ValueError, match="channel_axis"):
            tetvox.interpolate(*inputs, channel_axis=bad_axis, out=out)
    for width in (0, 1, 5):
        with pytest.raises(ValueError, match="dimension"):
            tetvox.interpolate(ids, bary, np.zeros((2, width), np.int32), values, out=out)
    for bad_ids in (ids[:1].reshape(()), ids[:, None]):
        with pytest.raises(ValueError, match="simplex_id"):
            tetvox.interpolate(bad_ids, bary, simplices, values, out=out)
    for bad_bary in (bary[:, 0], bary.T, bary[:2], np.zeros((3, 2))):
        with pytest.raises(ValueError, match="bary"):
            tetvox.interpolate(ids, bad_bary, simplices, values, out=out)
    for bad_out in (out.reshape(2, 3), out[:2], out.ravel()):
        with pytest.raises(ValueError, match="field"):
            tetvox.interpolate(*inputs, out=bad_out)
    with pytest.raises(ValueError, match="field"):
        tetvox.interpolate(*inputs, channel_axis=0, out=out)
    np.testing.assert_array_equal(out, 7)


def test_no_implicit_conversions(inputs: Inputs) -> None:
    ids, bary, simplices, values = inputs
    out = np.full((3, 2), 7.0)
    for index, array in enumerate(inputs):
        bad = list(inputs)
        bad[index] = array.astype(np.int64 if array.dtype == np.int32 else np.float32)
        with pytest.raises(TypeError):
            tetvox.interpolate(*bad, out=out)
        bad[index] = array[::-1]
        with pytest.raises(TypeError):
            tetvox.interpolate(*bad, out=out)
    with pytest.raises(TypeError):
        tetvox.interpolate(ids, bary.astype(np.float32), simplices, values)
    with pytest.raises(TypeError):
        tetvox.interpolate(ids, bary, simplices, values.astype(np.float32))
    with pytest.raises(TypeError):
        tetvox.interpolate(ids, bary, simplices, np.asfortranarray(values))
    with pytest.raises(TypeError):
        tetvox.interpolate(ids[::2], bary[::2].copy(), simplices, values)
    with pytest.raises(TypeError):
        tetvox.interpolate(ids[::2].copy(), bary[::2], simplices, values)
    with pytest.raises(TypeError):
        tetvox.interpolate(np.broadcast_to(ids[:1], ids.shape), bary, simplices, values)

    positions, tets = kuhn_grid(1, 3)
    grid, weights = tetvox.rasterize(tetvox.setup_simplices(positions, tets), (2, 2, 2))
    with pytest.raises(TypeError):
        tetvox.interpolate(grid[:, 1, :], weights[:, 1, :].copy(), tets, positions)

    with pytest.raises(TypeError):
        tetvox.interpolate(ids, bary, simplices, values.ravel())
    with pytest.raises(TypeError):
        tetvox.interpolate(*inputs, out=out.astype(np.float32))
    with pytest.raises(TypeError):
        tetvox.interpolate(*inputs, out=out[::-1])
    out.flags.writeable = False
    with pytest.raises(TypeError):
        tetvox.interpolate(*inputs, out=out)
    np.testing.assert_array_equal(out, 7)


def test_cpu_tensors(inputs: Inputs) -> None:
    torch = pytest.importorskip("torch")
    ids, bary, simplices, values = inputs
    expected = tetvox.interpolate(*inputs)
    tensors = [torch.from_numpy(a) for a in inputs]
    result = tetvox.interpolate(*tensors)
    assert isinstance(result, torch.Tensor)
    np.testing.assert_array_equal(np.asarray(result), expected)
    mixed = tetvox.interpolate(ids, bary, simplices, tensors[3], channel_axis=0)
    assert isinstance(mixed, torch.Tensor)
    np.testing.assert_array_equal(np.asarray(mixed), expected.T)
    out = torch.full_like(result, torch.nan)
    assert tetvox.interpolate(*inputs, out=out) is out
    np.testing.assert_array_equal(np.asarray(out), expected)
    with pytest.raises(TypeError, match="out requires grad"):
        tetvox.interpolate(*inputs, out=torch.clone(out).requires_grad_())
    with pytest.raises(TypeError, match="bary requires grad"):
        tetvox.interpolate(ids, tensors[1].requires_grad_(), simplices, values)
    with pytest.raises(TypeError, match="values requires grad"):
        tetvox.interpolate(ids, bary, simplices, tensors[3].requires_grad_())


class DLPackArray:
    """Offer only the DLPack protocol and shape, with no NumPy conversion hooks."""

    def __init__(self, array: Array) -> None:
        self.array = array
        self.shape = array.shape

    def __dlpack__(self) -> object:
        return self.array.__dlpack__()

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.array.__dlpack_device__()


def test_other_dlpack_framework(inputs: Inputs) -> None:
    arrays = [cast(Array, DLPackArray(a)) for a in inputs]
    with pytest.raises(TypeError, match="pass out="):
        tetvox.interpolate(*arrays)
    storage = np.full((3, 2), np.nan)
    out = cast(Array, DLPackArray(storage))
    assert tetvox.interpolate(*arrays, out=out) is out
    expected = tetvox.interpolate(*inputs)
    np.testing.assert_array_equal(storage, expected)
    mixed = tetvox.interpolate(arrays[0], arrays[1], arrays[2], inputs[3])
    np.testing.assert_array_equal(mixed, expected)


def test_reject_mixed_devices_before_allocation(inputs: Inputs) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    gpu = [torch.from_numpy(a).cuda() for a in inputs]
    with patch("tetvox.interpolation._empty") as empty:
        for index, tensor in enumerate(gpu):
            mixed = list(inputs)
            mixed[index] = tensor
            with pytest.raises(TypeError):
                tetvox.interpolate(*mixed)
        with pytest.raises(TypeError):
            tetvox.interpolate(cast(Array, DLPackArray(gpu[0])), *inputs[1:])
        if not tetvox.cuda_enabled:
            with pytest.raises(TypeError):
                tetvox.interpolate(*gpu)
        empty.assert_not_called()
    out = np.full((3, 2), 7.0)
    with pytest.raises(TypeError):
        tetvox.interpolate(*gpu, out=out)
    np.testing.assert_array_equal(out, 7)
    cuda_out = torch.from_numpy(out).cuda()
    with pytest.raises(TypeError):
        tetvox.interpolate(*inputs, out=cuda_out)
    np.testing.assert_array_equal(cuda_out.cpu().numpy(), 7)


@pytest.mark.parametrize("dtype", DTYPES)
def test_output_ranges(dtype: type[np.floating]) -> None:
    ids = np.array([0, 0, 0], np.int32)
    bary = np.array([[0.0], [0.25], [0.5]], dtype)
    simplices = np.array([[0, 1]], np.int32)
    storage = np.arange(9, dtype=dtype).reshape(9, 1)
    values = storage[3:6]
    original = storage.copy()
    for offset in (1, 3, 5):
        with pytest.raises(ValueError, match="overlap"):
            tetvox.interpolate(ids, bary, simplices, values, out=storage[offset : offset + 3])
        np.testing.assert_array_equal(storage, original)
    for out in (storage[:3], storage[6:]):
        assert tetvox.interpolate(ids, bary, simplices, values, out=out) is out
        np.testing.assert_array_equal(out[:, 0], [3, 3.25, 3.5])
    assert tetvox.interpolate(ids[:0], bary[:0], simplices, values, out=values[:0]).size == 0

    # Aliased arrays are still invalid when the scatter uses separate double scratch.
    before = values.copy()
    with pytest.raises(ValueError, match="overlap"):
        tetvox.interpolate_vjp_values(ids, bary, simplices, values, num_vertices=3, out=values)
    with pytest.raises(ValueError, match="overlap"):
        tetvox.interpolate_vjp_bary(ids, simplices, values, bary, out=values)
    np.testing.assert_array_equal(values, before)


def test_output_overlaps_integer_inputs() -> None:
    ids = np.array([0, -1], np.int32)
    simplices = np.array([[0, 1]], np.int32)
    bary = np.zeros((2, 1), np.float32)
    values = np.ones_like(bary)
    for source in (ids, simplices, bary):
        before = source.copy()
        with pytest.raises(ValueError, match="overlap"):
            tetvox.interpolate(
                ids, bary, simplices, values, out=source.view(np.float32).reshape(2, 1)
            )
        np.testing.assert_array_equal(source, before)


@pytest.mark.parametrize("name", [field.name for field in dataclasses.fields(tetvox.SimplexSetup)])
def test_geometry_outputs_disjoint_from_whole_setup(name: str) -> None:
    # Reuse the same bytes across different dtypes, even for setup fields an op never reads.
    simplices = np.array([[0, 1]], np.int32)
    setup = tetvox.setup_simplices(np.array([[0.0], [1.0]]), simplices)
    original = getattr(setup, name)
    out = np.full((1, 2, 1), 7.0)
    alias = out.view(original.dtype).ravel()[: original.size].reshape(original.shape)
    alias[...] = original
    setup = dataclasses.replace(setup, **{name: alias})
    before = out.tobytes()
    ids = np.empty(0, np.int32)
    bary = np.empty((0, 1))
    with pytest.raises(ValueError, match="overlap"):
        tetvox.simplex_moments(setup, ids, bary, bary, out=out)
    with pytest.raises(ValueError, match="overlap"):
        tetvox.vertex_grad(setup, simplices, np.zeros_like(out), num_vertices=2, out=out[0])
    assert out.tobytes() == before
