"""CUDA rasterisation ops (ADR 0012) on torch CUDA tensors, in 1D-3D: every output against the CPU
backend bit for bit, the same errors, streams, devices and output reuse.

tetvox's static types are numpy's (ADR 0009), so the helpers annotate a tensor as the array it
stands for.
"""

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import numpy as np
import numpy.typing as npt
import pytest
from conftest import kuhn_cube, kuhn_grid
from test_raster import (
    DIMS,
    DTYPES,
    SMALL,
    K,
    assert_box_raster,
    assert_sampled_pi,
    assert_tensors_requiring_grad_rejected,
    atlas_grid_shape,
    bit_budget_cube,
    jittered_kuhn_grid,
    next_beyond_snap_range,
    one_lattice_unit_wider,
    snap_range_segment,
    status_mesh,
)

import tetvox
from tetvox import SimplexSetup, SimplexStatus

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (tetvox.cuda_enabled and torch.cuda.is_available()),
    reason="needs a CUDA build of tetvox and a CUDA device",
)

S = TypeVar("S", bound=np.generic)

# Cycles of `torch.cuda._sleep` that keep a stream busy for about 0.1 s on the dev GPU (0.4 ns per
# cycle, measured): a thousand times longer than the few host statements a test runs meanwhile.
BUSY_CYCLES = 250_000_000

# Enough failures to set the same validation flag from several 128-thread blocks (ADR 0013).
INVALID_ENTRIES = 512


def to_gpu(array: npt.NDArray[S], device: str = "cuda") -> npt.NDArray[S]:
    """`array` as a torch tensor on a CUDA device."""
    tensor: npt.NDArray[S] = torch.from_numpy(array).to(device)
    return tensor


def to_host(tensor: npt.NDArray[S]) -> npt.NDArray[S]:
    """A torch tensor as a numpy array."""
    array: npt.NDArray[S] = torch.as_tensor(tensor).cpu().numpy()
    return array


def gpu_kuhn_cube(dim: int = 3) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int32]]:
    """`kuhn_cube` on the GPU."""
    positions, simplices = kuhn_cube(dim)
    return to_gpu(positions), to_gpu(simplices)


def keep_busy(stream: object) -> None:
    """Queues about 0.1 s of work on a torch stream; returns at once."""
    with torch.cuda.stream(stream):
        torch.cuda._sleep(BUSY_CYCLES)


def active_bytes() -> int:
    """Bytes of torch's CUDA memory blocks that are in use or held back from reuse."""
    current: int = torch.cuda.memory_stats()["active_bytes.all.current"]
    return current


def collect_dropped_blocks() -> None:
    """Waits for every stream, then lets torch take back the dropped blocks it held for a stream:
    it looks for them only when it allocates."""
    torch.cuda.synchronize()
    torch.empty(1, device="cuda")


class Outputs(NamedTuple):
    """The outputs of every op on one mesh and grid."""

    setup: SimplexSetup[Any]
    skipped: tetvox.SkippedSimplices
    claims: npt.NDArray[np.int32]
    located: npt.NDArray[np.int32]
    chained: npt.NDArray[Any]  # barycentrics(setup, located)
    simplex_id: npt.NDArray[np.int32]
    bary: npt.NDArray[Any]


def run_ops(
    positions: npt.NDArray[np.floating],
    simplices: npt.NDArray[np.int32],
    shape: tuple[int, ...],
    snap_bits: int = K,
    stream: int | None = None,
) -> Outputs:
    """Every op, on the backend of the arrays."""
    setup = tetvox.setup_simplices(positions, simplices, snap_bits=snap_bits, stream=stream)
    located = tetvox.locate(setup, shape, stream=stream)
    simplex_id, bary = tetvox.rasterize(setup, shape, stream=stream)
    return Outputs(
        setup,
        tetvox.count_skipped(setup, stream=stream),
        tetvox.count_claims(setup, shape, stream=stream),
        located,
        tetvox.barycentrics(setup, located, stream=stream),
        simplex_id,
        bary,
    )


def assert_same_bits(actual: npt.NDArray[Any], expected: npt.NDArray[Any]) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)  # a readable report of different values
    assert actual.tobytes() == expected.tobytes()


def assert_outputs_match(gpu: Outputs, cpu: Outputs) -> None:
    """Every GPU output equals the CPU one bit for bit. For a skipped simplex only the status is
    compared: its other fields are unspecified."""
    ok = cpu.setup.status == SimplexStatus.OK
    for field in dataclasses.fields(SimplexSetup):
        on_gpu = to_host(getattr(gpu.setup, field.name))
        on_cpu = getattr(cpu.setup, field.name)
        assert on_gpu.shape == on_cpu.shape
        rows = slice(None) if field.name == "status" else ok
        assert_same_bits(on_gpu[rows], on_cpu[rows])
    assert gpu.skipped == cpu.skipped
    for name in ("claims", "located", "chained", "simplex_id", "bary"):
        assert_same_bits(to_host(getattr(gpu, name)), getattr(cpu, name))


def assert_ops_match_cpu(
    positions: npt.NDArray[np.floating],
    simplices: npt.NDArray[np.int32],
    shape: tuple[int, ...],
    snap_bits: int = K,
) -> None:
    gpu = run_ops(to_gpu(positions), to_gpu(simplices), shape, snap_bits)
    assert_outputs_match(gpu, run_ops(positions, simplices, shape, snap_bits))


@pytest.mark.parametrize("name", list(SMALL))
@pytest.mark.parametrize("dtype", DTYPES)
def test_small_meshes_match_cpu(name: str, dtype: type[np.floating]) -> None:
    positions, simplices, shape = SMALL[name]
    assert_ops_match_cpu(positions.astype(dtype), simplices, shape)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("scale", [1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
def test_kuhn_grid_on_voxel_centres_matches_cpu(
    dim: int, scale: int, dtype: type[np.floating]
) -> None:
    """Every vertex on a voxel centre: the most ties."""
    positions, simplices = kuhn_grid(3, dim)
    assert_ops_match_cpu((positions * scale).astype(dtype), simplices, (3 * scale + 2,) * dim)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_jittered_kuhn_grid_matches_cpu(dim: int, dtype: type[np.floating]) -> None:
    positions, simplices, shape = jittered_kuhn_grid(dim)
    assert_ops_match_cpu(positions.astype(dtype), simplices, shape)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_statuses_and_counts_match_cpu(dim: int, dtype: type[np.floating]) -> None:
    """One simplex of each kind, non-finite positions included."""
    positions, simplices = status_mesh(dim)
    gpu = run_ops(to_gpu(positions.astype(dtype)), to_gpu(simplices), (4,) * dim)
    assert gpu.skipped == tetvox.SkippedSimplices(inverted=2, outside_window=len(simplices) - 3)
    assert_outputs_match(gpu, run_ops(positions.astype(dtype), simplices, (4,) * dim))


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
def test_bit_budget_boundary_matches_cpu(dim: int, dtype: type[np.floating]) -> None:
    positions, simplices, shape = bit_budget_cube(dim, dtype)
    assert_ops_match_cpu(positions, simplices, shape)
    assert_ops_match_cpu(one_lattice_unit_wider(positions), simplices, shape)


@pytest.mark.parametrize("dtype", DTYPES)
def test_snap_range_boundary_matches_cpu(dtype: type[np.floating]) -> None:
    positions, segment, shape = snap_range_segment(dtype)
    assert_ops_match_cpu(positions, segment, shape)
    assert_ops_match_cpu(next_beyond_snap_range(positions), segment, shape)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("snap_bits", [0, tetvox.MAX_SNAP_BITS])
def test_snap_bits_range_ends_match_cpu(dim: int, snap_bits: int) -> None:
    positions, simplices = kuhn_grid(2, dim)
    assert_ops_match_cpu(positions * 0.83 + 0.11, simplices, (3,) * dim, snap_bits)


@pytest.mark.parametrize("dim", DIMS)
def test_empty_mesh_and_empty_grid_match_cpu(dim: int) -> None:
    positions, simplices = kuhn_grid(2, dim)
    assert_ops_match_cpu(positions, simplices[:0], (3,) * dim)
    assert_ops_match_cpu(positions, simplices, (0,) * dim)
    assert_ops_match_cpu(positions, simplices, (3,) * (dim - 1) + (0,))


@pytest.mark.parametrize("dim", DIMS)
def test_count_claims_counts_overlapping_simplices(dim: int) -> None:
    """Many simplices adding to the same voxels at once: the counts are exact."""
    positions, simplices = kuhn_grid(2, dim)
    copies = 50
    shape = (5,) * dim
    setup = tetvox.setup_simplices(to_gpu(positions * 2.0), to_gpu(np.tile(simplices, (copies, 1))))
    expected = np.zeros(shape, np.int32)
    expected[(slice(0, 4),) * dim] = copies
    np.testing.assert_array_equal(to_host(tetvox.count_claims(setup, shape)), expected)


def test_atlas_owned_exactly_once(distinct_atlas: Path) -> None:
    """Exhaustive, on the GPU: on its template grid, every voxel centre of the half-open box is
    owned by exactly one tet and the far layers by none; and every output equals the CPU's."""
    mesh = tetvox.load_atlas_npz(distinct_atlas).mesh
    shape = atlas_grid_shape(mesh.positions)
    gpu = run_ops(to_gpu(mesh.positions), to_gpu(mesh.simplices), shape)
    assert gpu.skipped == tetvox.SkippedSimplices(0, 0)
    assert_box_raster(to_host(gpu.claims), to_host(gpu.simplex_id), to_host(gpu.bary))
    assert_outputs_match(gpu, run_ops(mesh.positions, mesh.simplices, shape))


@pytest.mark.parametrize("dtype", DTYPES)
def test_mcrib_raster(mcrib_mesh: Path, dtype: type[np.floating]) -> None:
    """Check both endpoints against exact geometry and compare all six ops byte for byte."""
    mesh = tetvox.load_atlas_npz(mcrib_mesh, dtype=dtype).mesh
    shape = atlas_grid_shape(mesh.positions)
    gpu = run_ops(to_gpu(mesh.positions), to_gpu(mesh.simplices), shape)
    assert gpu.skipped == tetvox.SkippedSimplices(0, 0)
    simplex_id, bary = to_host(gpu.simplex_id), to_host(gpu.bary)
    assert_box_raster(to_host(gpu.claims), simplex_id, bary)
    assert_sampled_pi(mesh.positions, mesh.simplices, simplex_id, bary)
    assert_outputs_match(gpu, run_ops(mesh.positions, mesh.simplices, shape))


def test_outputs_are_tensors_on_the_device_of_the_inputs() -> None:
    positions, simplices = kuhn_cube()
    outputs = run_ops(to_gpu(positions), to_gpu(simplices), (3, 3, 3))
    tensors = [*dataclasses.astuple(outputs.setup), *outputs[2:]]
    assert all(isinstance(t, torch.Tensor) and t.device == torch.device("cuda:0") for t in tensors)


def test_out_tensors_are_reused() -> None:
    """With `out=`, the same tensors come back, torch allocates nothing and every element is
    written."""
    positions, simplices = gpu_kuhn_cube()
    shape = (3, 3, 3)
    setup = tetvox.setup_simplices(positions, simplices)
    out = (to_gpu(np.full(shape, 7, np.int32)), to_gpu(np.full((*shape, 3), 7, np.float32)))
    claims = to_gpu(np.full(shape, 7, np.int32))
    allocated = torch.cuda.memory_allocated()
    assert tetvox.setup_simplices(positions, simplices, out=setup) is setup
    assert tetvox.count_claims(setup, shape, out=claims) is claims
    assert tetvox.locate(setup, shape, out=out[0]) is out[0]
    assert tetvox.barycentrics(setup, out[0], out=out[1]) is out[1]
    simplex_id, bary = tetvox.rasterize(setup, shape, out=out)
    assert simplex_id is out[0] and bary is out[1]
    assert torch.cuda.memory_allocated() == allocated
    assert (to_host(simplex_id)[2] == -1).all() and not to_host(bary)[2].any()
    assert not to_host(claims)[2].any()


def test_ops_follow_the_current_torch_stream() -> None:
    """Inside `with torch.cuda.stream(s)` the ops run on s, where the outputs are read back."""
    positions, simplices, shape = SMALL["3d_rotated_partly_outside"]
    cpu = run_ops(positions, simplices, shape)
    with torch.cuda.stream(torch.cuda.Stream()):
        assert_outputs_match(run_ops(to_gpu(positions), to_gpu(simplices), shape), cpu)


def test_ops_take_an_explicit_stream() -> None:
    positions, simplices, shape = SMALL["3d_rotated_partly_outside"]
    stream = torch.cuda.Stream()
    gpu = run_ops(to_gpu(positions), to_gpu(simplices), shape, stream=stream.cuda_stream)
    stream.synchronize()  # the outputs are read back on another stream
    assert_outputs_match(gpu, run_ops(positions, simplices, shape))


def test_explicit_stream_waits_for_previous_use_of_output_storage() -> None:
    """A pending fill on the allocation stream must finish before locate reuses its storage."""
    positions = np.array([[0], [8]], np.float32)
    simplices = np.array([[0, 1]], np.int32)
    shape = (262144,)
    expected = tetvox.locate(tetvox.setup_simplices(positions, simplices), shape)
    setup = tetvox.setup_simplices(to_gpu(positions), to_gpu(simplices))
    torch.cuda.current_stream().synchronize()  # setup is ready for either stream

    allocation_stream, writer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(allocation_stream):
        # Warm up both kernels and the allocator before delaying the old write.
        tetvox.locate(setup, shape, stream=writer.cuda_stream)
        torch.empty(shape, dtype=torch.int32, device="cuda").fill_(77)
        allocation_stream.synchronize()
        writer.synchronize()

        previous = torch.empty(shape, dtype=torch.int32, device="cuda")
        pointer = previous.data_ptr()
        keep_busy(allocation_stream)
        previous.fill_(77)
        del previous
        result = tetvox.locate(setup, shape, stream=writer.cuda_stream)
        reused = torch.as_tensor(result).data_ptr() == pointer
        allocation_stream.synchronize()
        writer.synchronize()

    if not reused:
        pytest.skip("torch's CUDA allocator did not reuse the block with the pending fill")
    assert_same_bits(to_host(result), expected)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("op", ["count_claims", "locate", "rasterize"])
def test_async_op_is_queued_on_the_stream(explicit: bool, op: str) -> None:
    """On a busy stream the call returns before touching its output (ADR 0012, 0013)."""
    cube, simplices = kuhn_cube()
    shape = (3, 3, 3)
    setup = tetvox.setup_simplices(to_gpu(cube * 3.0), to_gpu(simplices))
    out = to_gpu(np.full(shape, 7, np.int32))
    bary = to_gpu(np.zeros((*shape, 3), np.float32))

    def submit(handle: int | None = None) -> None:
        if op == "count_claims":
            tetvox.count_claims(setup, shape, out=out, stream=handle)
        elif op == "locate":
            tetvox.locate(setup, shape, out=out, stream=handle)
        else:
            tetvox.rasterize(setup, shape, out=(out, bary), stream=handle)

    # Warm up lazy kernel loading before keeping a stream busy (rasteriser-cuda.md).
    submit()
    cpu = tetvox.setup_simplices(cube * 3.0, simplices)
    expected = (
        tetvox.count_claims(cpu, shape) if op == "count_claims" else tetvox.locate(cpu, shape)
    )
    torch.as_tensor(out).fill_(7)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    keep_busy(stream)
    if explicit:
        submit(stream.cuda_stream)
    else:
        with torch.cuda.stream(stream):
            submit()
    untouched = to_host(out)  # the default stream does not wait for the busy stream
    assert not stream.query()
    assert (untouched == 7).all()
    stream.synchronize()
    np.testing.assert_array_equal(to_host(out), expected)


@pytest.mark.parametrize(
    "op", ["setup_simplices", "locate", "barycentrics", "rasterize", "count_claims"]
)
def test_outputs_allocated_for_an_explicit_stream_are_recorded_on_it(op: str) -> None:
    """With an explicit stream, torch is told that the outputs tetvox allocates are written on it
    (`Tensor.record_stream`): dropped, their memory is held back until that stream has run. On
    torch's own stream nothing is recorded and the memory is free at once."""
    positions, simplices = gpu_kuhn_cube()
    shape = (3, 3, 3)
    setup = tetvox.setup_simplices(positions, simplices)
    simplex_id = tetvox.locate(setup, shape)
    ops: dict[str, Callable[[int | None], object]] = {
        "setup_simplices": lambda s: tetvox.setup_simplices(positions, simplices, stream=s),
        "locate": lambda s: tetvox.locate(setup, shape, stream=s),
        "barycentrics": lambda s: tetvox.barycentrics(setup, simplex_id, stream=s),
        "rasterize": lambda s: tetvox.rasterize(setup, shape, stream=s),
        "count_claims": lambda s: tetvox.count_claims(setup, shape, stream=s),
    }
    stream = torch.cuda.Stream()
    collect_dropped_blocks()
    free = active_bytes()

    out = ops[op](None)
    del out
    assert active_bytes() == free

    out = ops[op](stream.cuda_stream)
    held = active_bytes()
    assert held > free
    del out
    assert active_bytes() == held
    collect_dropped_blocks()
    assert active_bytes() == free


@pytest.mark.parametrize("default_is_explicit", [False, True])
def test_an_explicit_stream_handle_names_the_stream_torch_waits_for(
    default_is_explicit: bool,
) -> None:
    """A dropped output is held back while the stream of the call is busy, for a stream torch made
    and for the default stream, whose handle is 0 (`torch.cuda.ExternalStream(0)` would be a new
    stream)."""
    positions, simplices = gpu_kuhn_cube()
    shape = (3, 3, 3)
    setup = tetvox.setup_simplices(positions, simplices)
    streams = [torch.cuda.Stream(), torch.cuda.default_stream()]
    current, explicit = streams if default_is_explicit else reversed(streams)
    collect_dropped_blocks()
    free = active_bytes()
    with torch.cuda.stream(current):
        claims = tetvox.count_claims(setup, shape, stream=explicit.cuda_stream)
        held = active_bytes()
        keep_busy(explicit)
        del claims
        torch.empty(1, device="cuda")  # torch looks for blocks to take back, and finds none
        assert active_bytes() == held > free
    collect_dropped_blocks()
    assert active_bytes() == free


def test_tensors_requiring_grad_rejected() -> None:
    assert_tensors_requiring_grad_rejected("cuda")


@pytest.mark.parametrize("snap_bits", [-1, tetvox.MAX_SNAP_BITS + 1])
def test_snap_bits_out_of_range_rejected(snap_bits: int) -> None:
    positions, simplices = gpu_kuhn_cube()
    with pytest.raises(ValueError, match="snap_bits"):
        tetvox.setup_simplices(positions, simplices, snap_bits=snap_bits)


@pytest.mark.parametrize("dim", DIMS)
def test_simplex_index_out_of_range_rejected_before_writing(dim: int) -> None:
    positions, simplices = kuhn_cube(dim)
    out = tetvox.setup_simplices(to_gpu(positions), to_gpu(simplices))
    before = [to_host(a).copy() for a in dataclasses.astuple(out)]
    for bad_value in (1 << dim, -1):
        bad = simplices.copy()
        bad[-1, -1] = bad_value
        with pytest.raises(ValueError, match="simplex index"):
            tetvox.setup_simplices(to_gpu(positions * 2.0), to_gpu(bad), out=out)
    for array, expected in zip(dataclasses.astuple(out), before, strict=True):
        assert_same_bits(to_host(array), expected)


def test_many_invalid_vertex_indices_leave_every_setup_field_untouched() -> None:
    positions, simplices = kuhn_grid(INVALID_ENTRIES, dim=1)
    vertices = to_gpu(positions)
    out = tetvox.setup_simplices(vertices, to_gpu(simplices))
    for field in dataclasses.fields(out):
        getattr(out, field.name).fill_(77)
    bad = to_gpu(np.full_like(simplices, -1))
    with pytest.raises(ValueError, match="simplex index"):
        tetvox.setup_simplices(vertices, bad, out=out)
    for field in dataclasses.fields(out):
        assert (to_host(getattr(out, field.name)) == 77).all(), field.name


@pytest.mark.parametrize("dim", DIMS)
def test_barycentrics_rejects_invalid_simplex_id_before_writing(dim: int) -> None:
    """Provisional (ROADMAP open question 2), as on the CPU: ids outside [-1, T), or whose box
    misses the voxel."""
    positions, simplices = kuhn_cube(dim)
    setup = tetvox.setup_simplices(to_gpu(positions), to_gpu(simplices))
    shape = (3,) * dim
    simplex_id = to_host(tetvox.locate(setup, shape))
    out = to_gpu(np.full((*shape, dim), 7, np.float32))
    origin, far = (0,) * dim, (2,) * dim
    for bad_value, voxel in [(len(simplices), origin), (-2, origin), (0, far)]:
        bad = simplex_id.copy()
        bad[voxel] = bad_value
        with pytest.raises(ValueError, match="simplex_id"):
            tetvox.barycentrics(setup, to_gpu(bad), out=out)
    assert (to_host(out) == 7).all()


def test_many_invalid_simplex_ids_leave_barycentrics_untouched() -> None:
    setup = tetvox.setup_simplices(*gpu_kuhn_cube(dim=1))
    bad = to_gpu(np.full((INVALID_ENTRIES,), -2, np.int32))
    out = to_gpu(np.full((INVALID_ENTRIES, 1), 77, np.float32))
    with pytest.raises(ValueError, match="simplex_id"):
        tetvox.barycentrics(setup, bad, out=out)
    assert (to_host(out) == 77).all()


def test_barycentrics_rejects_a_skipped_simplex() -> None:
    positions, simplices = status_mesh(3)
    setup = tetvox.setup_simplices(to_gpu(positions), to_gpu(simplices))
    simplex_id = np.full((4, 4, 4), -1, np.int32)
    simplex_id[0, 0, 0] = 0  # the inverted simplex
    with pytest.raises(ValueError, match="simplex_id"):
        tetvox.barycentrics(setup, to_gpu(simplex_id))


def test_dimension_mismatches_rejected() -> None:
    positions, simplices = gpu_kuhn_cube()
    with pytest.raises(ValueError, match="dimension"):
        tetvox.setup_simplices(
            to_gpu(np.zeros((16, 4), np.float32)), to_gpu(np.zeros((1, 5), np.int32))
        )
    with pytest.raises(ValueError, match="D \\+ 1 columns"):
        tetvox.setup_simplices(positions, to_gpu(np.zeros((1, 3), np.int32)))
    setup = tetvox.setup_simplices(positions, simplices)
    with pytest.raises(ValueError, match="D dimensions"):
        tetvox.rasterize(setup, (3, 3))
    out = (to_gpu(np.zeros((3, 3, 3), np.int32)), to_gpu(np.zeros((3, 3, 3, 2), np.float32)))
    with pytest.raises(ValueError, match="bary"):
        tetvox.rasterize(setup, (3, 3, 3), out=out)


def test_mixed_dtypes_rejected() -> None:
    positions, simplices = kuhn_cube()
    setup32 = tetvox.setup_simplices(to_gpu(positions), to_gpu(simplices))
    with pytest.raises(TypeError):
        tetvox.setup_simplices(  # type: ignore[misc]
            to_gpu(positions.astype(np.float64)), to_gpu(simplices), out=setup32
        )
    with pytest.raises(TypeError):
        tetvox.setup_simplices(to_gpu(positions), to_gpu(simplices.astype(np.int64)))


def test_cpu_and_cuda_arrays_together_rejected() -> None:
    positions, simplices = kuhn_cube()
    with pytest.raises(TypeError):
        tetvox.setup_simplices(to_gpu(positions), simplices)
    with pytest.raises(TypeError):
        tetvox.setup_simplices(positions, to_gpu(simplices))
    on_gpu = tetvox.setup_simplices(to_gpu(positions), to_gpu(simplices))
    on_cpu = tetvox.setup_simplices(positions, simplices)
    with pytest.raises(TypeError):
        tetvox.locate(on_gpu, (3, 3, 3), out=np.empty((3, 3, 3), np.int32))
    with pytest.raises(TypeError):
        tetvox.locate(on_cpu, (3, 3, 3), out=to_gpu(np.empty((3, 3, 3), np.int32)))


def test_arrays_on_two_cuda_devices_rejected() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    positions, simplices = kuhn_cube()
    with pytest.raises(ValueError, match="different CUDA devices"):
        tetvox.setup_simplices(to_gpu(positions, "cuda:0"), to_gpu(simplices, "cuda:1"))


def test_ops_on_another_cuda_device_restore_the_current_one() -> None:
    """Arrays on a device other than the thread's current one: the ops run there, and afterwards
    the thread is back on its own device, which is in use (ADR 0012)."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    positions, simplices, shape = SMALL["3d_rotated_partly_outside"]
    torch.zeros(1, device="cuda:0")  # device 0 has a context, so it is restored
    current = torch.cuda.current_device()
    gpu = run_ops(to_gpu(positions, "cuda:1"), to_gpu(simplices, "cuda:1"), shape)
    assert torch.cuda.current_device() == current
    assert_outputs_match(gpu, run_ops(positions, simplices, shape))
