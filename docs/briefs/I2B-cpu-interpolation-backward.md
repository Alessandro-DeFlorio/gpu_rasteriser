# Phase 2B handoff — CPU interpolation gradients

**Completed and reviewed on 2026-12-16.** This brief preserves the original
instructions and Phase 2A baseline. The three choices below are resolved in
[ADR 0015](../decisions/0015-cpu-interpolation.md). See the
[audit and final checks](../knowledge/build.md#phase-2b-review) and
[gradient measurements](../knowledge/snapping-and-interpolation-error.md#native-cpu-interpolation-gradients-phase-2b).
The [Phase 2 plan](I2-cpu-interpolation.md#implementation-sequence) continues with 2C.

## Launch instructions

> Implement only ops 8 and 9 on CPU. Keep the two vector-Jacobian products independently
> callable in C++ and Python. Preserve the NumPy pilot from `94c4916` as the oracle.
> Read [CLAUDE.md](../../CLAUDE.md), the [architecture](../architecture.md),
> [ADR 0015](../decisions/0015-cpu-interpolation.md), the
> [derivation](../knowledge/samseg-math.md#differentiable-interpolation) and the
> [build notes](../knowledge/build.md). Resolve the open choices below before coding.
> Stop after verification and the review report. Leave Phase 2C, example migration,
> autograd, CUDA, layout tuning and the deferred 1D setup overflow for their own phases.

Run from the repository root. Check for local edits before starting.

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tetvox-dev
git status --short --branch
git log -1 --oneline
git diff --exit-code 94c4916 -- examples/python tests/test_interpolation.py
python -m pytest -q -rs tests/test_interpolation.py tests/test_interpolation_cpu.py
```

The Phase 2A baseline is 19 pilot tests and 64 native forward tests with local data,
torch and one CUDA device. Missing optional fixtures can cause skips.

## Agreed contract

For sample shape G and dimension D from the width of `simplices`, let `u` be the
upstream field gradient. Both calls also take keyword-only `out=None` and `stream=None`.

| Python call | Result for owned samples |
|---|---|
| `interpolate_vjp_values(simplex_id, bary, simplices, grad_field, *, num_vertices, channel_axis=-1)` | Sum `π_i u` into each incident vertex row of an `(N, C)` array. Require N even with `out=`. |
| `interpolate_vjp_bary(simplex_id, simplices, values, grad_field, *, channel_axis=-1)` | Write `(F_m − F_0) · u` for m = 1…D to `(*G, D)`. This operation reads no weights. |

Only `grad_field` changes layout, from `(*G, C)` for −1 to `(C, *G)` for 0. Keep
vertex arrays channel-last. Preserve all axes for C = 0 or 1. Validate all indices
before zeroing outputs, even for empty arrays. Unowned samples contribute zero.
An **entirely zero** upstream vector provisionally skips arithmetic even when other
operands are nonfinite. With a partially zero vector apply ordinary arithmetic.
Overwrite reused storage, including zero rows for unused vertices.

## Original choices for review

ADR 0015 fixes the Python signatures and CPU arithmetic. The following recommendations
are proposals. Check for newer decisions before asking.

- **C++ argument order.** Mirror op 7 with `ConnectivityView<D>`, flat counts, layout
  and the output pointer last. Use `(ids, bary, connectivity, grad_field, samples,
  channels, layout, grad_values)` and `(ids, connectivity, values, grad_field, samples,
  channels, layout, grad_bary)`. Grouping connectivity first in both calls is another
  option. Mirroring Python keeps the order of array arguments consistent.
- **Mixed NumPy and torch inputs with automatic allocation.** Op 7 allocates like
  `values`. For both VJPs consider allocating like `grad_field`, the shared real input.
  Alternatively follow `bary` for op 8 and `values` for op 9. This affects the returned
  framework. Explicit `out=` already selects the destination.
- **Numerical test thresholds.** Agree how to calibrate named tolerances by dtype
  for atomic scatter and dot products. Measure cancellation and high fan-in first.
  The pilot's `FORMULA_ATOL` covers small float64 formula comparisons. A single
  absolute threshold may miss scale-dependent error in long reductions.

## Implementation and review checklist

1. Extend [cpu.hpp](../../csrc/include/tetvox/cpu.hpp) and
   [interpolation_cpu.cpp](../../csrc/src/interpolation_cpu.cpp) for float and double
   in D = 1, 2, 3. Reuse connectivity checks, `check_owners`, `check_size` and
   `ChannelStrides`. Parallelise over samples, retaining the serial path.
2. Op 8 reconstructs π₀ in the input dtype using
   [reconstruct_barycentrics](../../csrc/include/tetvox/interpolation.hpp). Widen both
   operands before multiplication. Use relaxed atomic additions to zeroed double
   storage. Accumulate directly into float64 output. For float32, check the **double**
   scratch size against `PTRDIFF_MAX`, allocate one `(N, C)` buffer and cast once
   after reduction. Op 9 widens before subtraction and accumulates in double.
3. Reuse `sample_count` and `require_sample_shape` in
   [module.cpp](../../csrc/bindings/module.cpp). Keep zero-extent detection before
   multiplication. Mirror [interpolation.py](../../src/tetvox/interpolation.py) for
   detached tensors, pre-allocation checks, no copies and output identity. Check
   `num_vertices` against explicit output shape. Export both calls in `__init__.py`.
4. Compare independently with [the backward pilot](../../examples/python/_interpolation.py).
   Move channel-first upstream data to channels last for the oracle. For float32 op 8
   retain the stored weight dtype and widen the upstream vector. For op 9 widen values
   before differencing. Test the provisional zero-vector rule separately because the
   pilot evaluates owned samples even when their upstream gradient vanishes.
5. Cover both layouts and dtypes in every D, shared vertices, repeated samples,
   slices, empty grids, zero channels, trailing unused vertices, unowned and nonfinite
   cases. Check invalid inputs leave prefilled outputs intact. Include strided views,
   mixed devices, grad-tracked tensors, CPU allocation and explicit output reuse.
   Use the [Phase 2 plan](I2-cpu-interpolation.md#acceptance) for broader coverage.

## Verification and handback

```bash
python -m nanobind.stubgen -m tetvox._core -o src/tetvox/_core.pyi
OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1 python -m pytest -q -k interpolation
OMP_DYNAMIC=FALSE OMP_NUM_THREADS=4 python -m pytest -q -k interpolation
scripts/check.sh -rs
git diff --check
git status --short --branch
```

Generate stubs in the default CUDA-enabled development build. Exercise the new C++
entry points against both installed packages. The permanent C++ consumer still tests
rasterisation through Phase 2B. Keep temporary probes in `scratch/` and remove them
after use. Include an isolated CPU-only build without OpenMP when checking serial
execution. See the [Phase 2A validation notes](../knowledge/build.md#cpu-interpolation-checks).

Report max errors by dtype, reduction variability, timings and scratch bytes for
synthetic and available atlas cases. Record thread counts and the measurement method.
Update the knowledge notes, architecture and roadmap. Hand back for review before
commit or Phase 2C.
