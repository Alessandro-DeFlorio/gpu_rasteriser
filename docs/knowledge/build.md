# Build and toolchain notes

Verified on the dev machine (2026-11-23):
- nvcc 13.5 (`/usr/local/cuda`), driver 580, GPU RTX PRO 1000 Blackwell laptop (`sm_120`).
- conda env `tetvox-dev`: Python 3.12, nanobind 2.x, scikit-build-core 1.1.

## How the build works
- `CMakeLists.txt` builds two things (ADR 0004):
  - the C++ package. `tetvox_core` is a static library (`csrc/src/*.cu`, public headers in
    `csrc/include/tetvox`). It is exported as `tetvox::tetvox` (file `libtetvox.a`), with
    `tetvoxConfig.cmake` from `cmake/tetvoxConfig.cmake.in`. The install rules are in component
    `cpp`.
  - the nanobind module `tetvox._core`, only with `TETVOX_BUILD_PYTHON`. The option defaults to ON
    when `SKBUILD` is defined and to OFF in a plain CMake build, which then needs neither Python nor
    nanobind. The module links `tetvox_core` and is installed into the `tetvox` package, in
    component `python`.
- Python build: `pyproject.toml` → scikit-build-core → `CMakeLists.txt`.
  `install.components = ["python"]` keeps headers, the static lib and the CMake config out of the
  wheel.
- The version is set once, in `project(tetvox VERSION ...)`. `pyproject.toml` reads it from there
  with the scikit-build-core regex metadata provider.
- Public headers are globbed (`CONFIGURE_DEPENDS`) into a `FILE_SET HEADERS`, so a new header is
  installed without editing CMake. Sources are listed explicitly.
- C++20 reaches consumers through `target_compile_features(... PUBLIC cxx_std_20 cuda_std_20)`.
  There are no global `CMAKE_CXX_STANDARD` variables.
- Editable install (`pip install --no-build-isolation -ve .`) uses `editable.rebuild = true`. Importing
  `tetvox` re-runs `cmake --build` in `build/<wheel_tag>/editable`, so edits to C++/CUDA are picked up on the
  next `import tetvox` without reinstalling. Reinstall only after changing `pyproject.toml` or
  adding/removing CMake targets in a way the existing build dir cannot handle.
- `--no-build-isolation` reuses nanobind and scikit-build-core from the env (fast, offline).
- CUDA architectures default to `native`. Pass
  `-Ccmake.define.CMAKE_CUDA_ARCHITECTURES="..."` for portable builds. CUDA 13 supports `sm_75`
  and newer only.
- cudart: only `_core` sets `CUDA_RUNTIME_LIBRARY Static`, to avoid clashing with torch's bundled
  runtime (ADR 0001). The C++ target leaves the choice to consumers (ADR 0004).

## CUDA or CPU-only (ADR 0007/0008)
- CUDA-enabled Python builds require **CUDA Toolkit 12.5 or newer**. The binding's `DeviceScope`
  uses `cudaGetDriverEntryPointByVersion`, absent from the
  [12.4.1 runtime API](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-runtime-api/group__CUDART__DRIVER__ENTRY__POINT.html)
  and present in [12.5](https://docs.nvidia.com/cuda/archive/12.5.0/cuda-runtime-api/group__CUDART__DRIVER__ENTRY__POINT.html).
  The root build requests `find_package(CUDAToolkit 12.5 REQUIRED)` only when both
  `TETVOX_ENABLE_CUDA` and `TETVOX_BUILD_PYTHON` are on. Standalone CUDA C++ builds and installed
  consumers still request the toolkit without this minimum. CPU-only builds skip CUDA discovery.
  On 2026-12-15 the CUDA builds passed with 13.5. No toolkit below 12.5 was installed. With a
  simulated version passed to CMake's `FindCUDAToolkit`, CUDA Python configuration rejected
  12.4.1 and accepted 12.5.0. Standalone C++ and the installed consumer accepted 12.4.1.
- `TETVOX_ENABLE_CUDA` (default ON). `project()` lists only CXX; CUDA is enabled under the option.
  With ON and no CUDA compiler, configuration stops with CMake's own error (provisional; owner
  question pending, see ROADMAP). OFF builds `csrc/src/device_cpu_only.cpp` instead of
  `device.cu`, so `device_count()` returns 0.
- `cmake/config.hpp.in` → `<build>/include/tetvox/config.hpp`, installed with the other headers:
  `TETVOX_CUDA_ENABLED` (0/1, `#cmakedefine01`) and `tetvox::cuda_enabled`. Python reads
  `tetvox.cuda_enabled` from `_core`.
- CPU-only Python build: `pip install . -Ccmake.define.TETVOX_ENABLE_CUDA=OFF`. (Verified
  2026-11-24) the module then imports, reports `cuda_enabled False`, `device_count() 0`, and links
  no CUDA library.
- The committed `_core.pyi` records the default (CUDA) build: stubgen writes
  `cuda_enabled: bool = True`. A CPU-only build would generate `= False`; the stub gate runs only on
  the default build.

## OpenMP (ADR 0007/0008)
- `find_package(OpenMP COMPONENTS CXX)`; when found, `tetvox_core` links `OpenMP::OpenMP_CXX`
  PRIVATE. CMake exports a static library's private dependencies as `$<LINK_ONLY:...>`, so
  consumers link `libgomp` but compile without `-fopenmp`. `tetvoxConfig.cmake` then calls
  `find_dependency(OpenMP COMPONENTS CXX)`. Without OpenMP the pragmas are ignored and the ops run
  serially with the same results.
- (Verified 2026-11-24) gcc 13.3 finds OpenMP (`-fopenmp`, `gomp;pthread`); the example links
  against the installed package in both the CUDA and the CPU-only configuration.

## C++ consumers
- `scripts/check.sh` builds the library with plain CMake in `build/cpp/core`, installs component
  `cpp` into `build/cpp/install`, then builds and runs `examples/cpp` against it
  (`-DCMAKE_PREFIX_PATH=<prefix>`). It repeats this CPU-only in `build/cpp-cpu-only`.
- `tetvoxConfig.cmake` sets `tetvox_CUDA_ENABLED` before anything else. A consumer that does not
  know how tetvox was built does what `examples/cpp` does: `find_package(tetvox QUIET)` to read the
  flag, `enable_language(CUDA)` if it is set, then `find_package(tetvox REQUIRED)`.
- (Verified 2026-11-23) A consumer of a CUDA build must enable the CUDA language. Then CMake links the CUDA runtime
  it asks for: static by default, shared with `-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared`. In a CXX-only
  project the link fails with `undefined reference to __cudaRegisterFatBinary`. `tetvoxConfig.cmake`
  therefore refuses, with a readable message, when CUDA is not enabled.
- (Verified 2026-11-23) `add_subdirectory(<tetvox>)` from a CUDA project works through the
  `tetvox::tetvox` alias. The parent's `CMAKE_CUDA_ARCHITECTURES` takes precedence.

## CUDA interpolation checks

Verified 2026-12-17 for Phase 3A. From the repository root in `tetvox-dev` with
the editable install, run the focused tests and all gates with

```bash
python -m pytest -q -rs tests/test_interpolation_cpu.py tests/test_interpolation_cuda.py
scripts/check.sh -rs
python scripts/kernel_stats.py build/cpp/core/CMakeFiles/tetvox_core.dir/csrc/src/interpolation_cuda.cu.o
for tool in memcheck initcheck synccheck; do
  /usr/local/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 10 build/cpp/example/tetvox_example
done
/usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 10 \
  python -m pytest -q -rs tests/test_interpolation_cuda.py
```

The full check passed both installed consumers, all 30 K3 cases at both batch sizes,
the Python examples and 602 tests. Three tests require a second GPU and skipped.
Compute Sanitizer reported zero errors for the installed CUDA consumer. A separate
C++ probe using the installed headers exercised both backends, both dtypes and
1D–3D, including invalid counts, layout, byte-size limits and overlap before writes.
The [serial build procedure](#phase-2a-baseline) without CUDA or OpenMP passed the
installed CPU consumer and all 414 applicable Python tests (omit the `-k` filter).

To reproduce the [forward measurements](rasteriser-cuda.md#forward-interpolation)
and compiler register and spill diagnostics, use a separate build directory.

```bash
cmake -S . -B build/phase3a -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTETVOX_BUILD_BENCHMARKS=ON -DCMAKE_CUDA_FLAGS="-Xptxas=-v"
cmake --build build/phase3a --target interpolation
OMP_NUM_THREADS=14 build/phase3a/benchmarks/interpolation
```

The synthetic cases always run. The optional adult atlas uses a full 44-channel
field, about 2.33 GiB on device in float64 plus two fields on the host for comparison.
The release build also produces this executable under `build/cpp/core/benchmarks/`
when running the project checks. Timings are separate from the checks.

### Phase 3A review

The independent review of `12c7f72` approved the implementation with two corrections.
The [binding](../../csrc/bindings/module.cpp) now validates the sample dimensions,
layout and shapes before constructing the device guard. A rejected call used to
be able to select another device when the previous one had no primary context
([ADR 0012, amendment 2](../decisions/0012-cuda-backend-contract.md)).
The installed [CUDA header](../../csrc/include/tetvox/cuda.hpp) now lists
`interpolate` among the calls that enqueue work without waiting.

The reviewer also checked an unaligned one-byte overlap, ranges near `UINTPTR_MAX`,
empty calls with null pointers, invalid counts and overflowing byte sizes.
Python probes covered huge empty extents, adjacent and empty output ranges,
overlap with integer connectivity, nonfinite values, mixed pinned host and CUDA
arrays, and explicit stream 0 inside a non-default torch stream. These were
one-off checks. The permanent [multi-GPU test](../../tests/test_interpolation_cuda.py)
passes a wrong-shaped output on another device to detect a device check before
shape validation. It also checks the device error with a correctly shaped output.

After both corrections, the full and serial suites repeated the counts above.
All three sanitizer tools reported zero errors on the installed consumer. Python
memcheck reported zero errors with 74 passes and one two-GPU skip. The single GPU
available here leaves device switching and the new validation-order assertion
unverified on hardware. CMake repeated its existing conda `libgomp.so.1` search-path
warning for the benchmarks. Both targets built and the K3 comparison passed.
The kernels were unchanged. The [register counts](rasteriser-cuda.md#forward-interpolation)
matched the earlier build. See the [Phase 3B handoff](../briefs/I3B-cuda-interpolation-backward.md).

### Phase 3B checks

Verified 2026-12-17 on `differentiable-interpolation` at `db62a11` plus the Phase 3B
working changes (CUDA ops 8–9). The commands of the Phase 3A block above apply with
the new test file added.

```bash
python -m pytest -q -rs tests/test_interpolation*.py
scripts/check.sh -rs
/usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 10 \
  python -m pytest -q -rs tests/test_interpolation_vjp_cuda.py
cmake -S . -B build/phase3b -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTETVOX_BUILD_BENCHMARKS=ON -DCMAKE_CUDA_FLAGS="-Xptxas=-v"
cmake --build build/phase3b --target interpolation
OMP_NUM_THREADS=14 build/phase3b/benchmarks/interpolation
```

- **Tests.** The interpolation files passed 323 tests with one two-GPU skip before the
  change and 437 with four skips after it, with `OMP_DYNAMIC=FALSE` and
  `OMP_NUM_THREADS=1` and `4`. The 114 new passes and three skips are the
  [CUDA gradient tests](../../tests/test_interpolation_vjp_cuda.py). The full check
  passed both installed consumers, all 30 K3 cases at both batch sizes, the Python
  examples and 716 tests. Its six skips all need a second GPU, so device switching and
  the validation order across devices remain unverified on hardware for ops 8–9.
- **Sanitizer.** memcheck, initcheck and synccheck reported zero errors on the installed
  CUDA consumer, which now runs CUDA ops 8–9 and compares them with the CPU. Python
  memcheck reported zero errors with 114 passes and three skips.
- **CPU results unchanged.** A scratch script hashed the outputs of CPU ops 7–9 on 240
  cases (1D–3D, both dtypes and layouts, C in 0, 1, 7 and 44) with `OMP_NUM_THREADS=1`.
  The SHA-256 digests were identical before and after sharing the op 9 body and the
  op 8 host checks.
- **Serial build.** The [isolated procedure](#phase-2a-baseline) without CUDA or OpenMP
  passed the installed CPU consumer and 414 tests (omit the `-k` filter). `ldd` showed
  no OpenMP or CUDA dependency. Only this build runs the branch of
  `test_reject_mixed_devices_before_allocation` that rejects all-CUDA calls to ops 8–9.
- **Mutations.** Three temporary changes each failed the new tests and were reverted:
  a float product in op 8 (elementwise interval), no whole-vector test for nonfinite
  weights in op 8 (eight masking tests) and double accumulators in CUDA op 9 (the
  native arithmetic test).
- **Installed C++ probe.** A temporary Debug consumer of `build/cpp/install` passed 282
  checks over both dtypes and 1D–3D. Use fake disjoint addresses 2⁴⁴ bytes apart for
  the arrays that a rejected call never touches.
  - With C = 256 and M C one item above `128 (2³¹ − 1)`, op 8 threw the launch error
    in both layouts and left a real poisoned output unchanged. With N = 2³¹ − 1 it
    threw the same error for N C, in float64 too. Op 9 threw it for M above the limit.
  - Negative counts, an invalid layout, an output starting one byte inside the upstream
    gradient, an upstream array beyond `PTRDIFF_MAX` bytes and op 8's double buffer
    beyond it (also for float32) all threw `std::invalid_argument` and left poisoned
    outputs unchanged.
  - M = 0 zeroed a nonempty op 8 output from null inputs. C = 0 made op 9 write zeros
    and op 8 write nothing. Both ops agreed with the CPU in both layouts.
  - `nm -C --defined-only` showed six definitions per CUDA interpolation op in the
    installed archive, 18 in all.
- **Benchmark.** The run took 81 s. The adult float64 case frees the forward output
  before uploading the upstream gradient, so the device holds one 2.33 GiB field at a
  time. The host holds the float32 and float64 upstream fields (3.5 GiB) and, during
  the forward comparison, two more float64 fields. See the
  [results](rasteriser-cuda.md#gradient-measurements) and registers.

### Phase 3B review

The independent review on 2026-12-17 approved the kernels, host checks, bindings,
wrappers and tests of `97b7dcc` against ADRs 0015 and 0017 without changing them. That
commit includes the reviewer's three edits: the update count reworded in the
[benchmark](../../benchmarks/interpolation.cu), the comparison with the R6 timings
and one corrected figure in the Phase 3C brief. No existing CPU expectation was
weakened. The reviewer repeated these checks.

- **Gates.** `scripts/check.sh -rs` passed both installed consumers and 716 tests with
  the six two-GPU skips.
- **CPU bytes.** SHA-256 digests of CPU ops 7–9 on 156 outputs (1D–3D grids, both
  dtypes and layouts, C in 0, 1, 7 and 44, and 65,536 adult atlas samples) with
  `OMP_NUM_THREADS=1`, taken at `db62a11` before the implementation and again after
  it. All 156 were identical.
- **Randomised comparison.** 600 random cases over 1D–3D, both dtypes and layouts
  compared CUDA ops 8–9 with the CPU and the NumPy oracle, with zeros, −0.0, NaN,
  infinities and weights near overflow sprinkled in. All passed once the elements
  open to the
  [order-dependent overflow](rasteriser-cuda.md#gradient-accuracy-checks) of float64
  partial sums were left out. That overflow follows from the unordered additions of
  ADR 0017 D1. No ADR states what op 8 returns there.
- **Sanitizer.** memcheck, initcheck and synccheck reported zero errors on the
  installed CUDA consumer. Python memcheck over both CUDA interpolation test files
  reported zero errors with 188 passes and four two-GPU skips.
- **Serial build.** The isolated build without CUDA or OpenMP passed 414 tests with
  308 skips.
- **Registers and timings.** `scripts/kernel_stats.py` and the benchmark reproduced
  the [recorded values](rasteriser-cuda.md#gradient-measurements), the timings within
  about 2 %.

The mutations and the installed C++ probe above were not repeated. Five observations
remain open and none blocks Phase 3C.

- Ops 8 and 9 are slower channels last than the R6 figures, and op 8 is twice as slow
  channels first. Phase 3D profiles both.
- The float32 aggregate limits equal the measured values by construction. The
  [cosine comparison](rasteriser-cuda.md#gradient-accuracy-checks) keeps a margin of
  5.3e−5 of its limit on the fixtures.
- Op 8 tests N C against the launch limit in float64 too, although only float32
  launches the narrowing kernel. An output of that size (above 2 TB) fits no current
  GPU, so the extra rejection is unreachable.
- One GPU was available. Device switching and the validation order across devices
  remain unverified on hardware for ops 8–9.
- With float64 weights near `DBL_MAX`, CPU and CUDA op 8 can disagree on an infinity
  or NaN where a partial sum overflows. The owner settled this in the
  [Phase 3C decisions](../decisions/0017-cuda-interpolation.md#phase-3c-decisions-2026-12-21).

### Ops 7–9 kernel tuning checks

Verified 2026-12-17 on `differentiable-interpolation` at `a6cde9e` plus the
[tuning](rasteriser-cuda.md#kernel-tuning-of-ops-79) of CUDA ops 7–9. The commands of
the two blocks above apply, with both CUDA interpolation test files under the sanitizer
and a separate build directory for the timings and registers.

```bash
python -m pytest -q -rs tests/test_interpolation_cuda.py tests/test_interpolation_vjp_cuda.py
scripts/check.sh -rs
for tool in memcheck initcheck synccheck; do
  /usr/local/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 10 build/cpp/example/tetvox_example
done
/usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 10 \
  python -m pytest -q -rs tests/test_interpolation_cuda.py tests/test_interpolation_vjp_cuda.py
cmake -S . -B build/phase3t -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTETVOX_BUILD_BENCHMARKS=ON -DCMAKE_CUDA_FLAGS="-Xptxas=-v"
cmake --build build/phase3t --target interpolation
python scripts/kernel_stats.py build/phase3t/CMakeFiles/tetvox_core.dir/csrc/src/interpolation_cuda.cu.o
OMP_NUM_THREADS=14 build/phase3t/benchmarks/interpolation
```

- **Tests.** The two CUDA interpolation files passed 188 tests with four two-GPU skips
  before the change and 294 with the same skips after it. The 106 new passes are
  `test_lane_dispatch_boundaries` in both files (channel counts below, at and above
  each dispatch threshold, with every remainder of C modulo the lane count, on 1, 9
  and 33 gathered samples with unowned ones) and `test_nonfinite_masking_across_lanes`.
  The forward boundary test also requires both layouts to return the same bytes. Two
  existing tests grew: `test_cancellation_and_high_fan_in` has a five-sample case with
  8,192 cancelling channels, and `test_overlapping_and_adjacent_storage` starts the
  output inside the last element of every input in turn. The full check passed both
  installed consumers, all 30 K3 cases at both batch sizes, the Python examples and
  822 tests with the six two-GPU skips.
- **CPU results unchanged.** `interpolation_cpu.cpp` is untouched. The shared header
  `interpolation_common.hpp` now separates the host checks from the CPU bodies. The
  SHA-256 digests of CPU ops 7–9 on the 240 cases of the Phase 3B block were identical
  before and after.
- **Mutations.** Five temporary changes each failed tests and were reverted.
  - A vote per lane instead of per sample in op 9 failed only
    `test_nonfinite_masking_across_lanes`.
  - Dropping the last stage of the shuffle tree failed `test_grid`.
  - Starting every forward lane at channel 0 failed the forward
    `test_lane_dispatch_boundaries`.
  - Reading `grad_field[k]` in op 8 without the layout's strides failed `test_grid`.
  - Skipping the highest lane of the last, partial pass failed eight forward and one
    gradient case of `test_lane_dispatch_boundaries`. The gradient test then had one
    channel count with a partial pass above its threshold. It now has three (17, 18
    and 19).
- **Sanitizer.** memcheck, initcheck and synccheck reported zero errors on the installed
  CUDA consumer. It uses two channels, so it runs the one-thread kernels and the new
  op 8 order but no lane kernel. The Python tests reach every lane kernel, the ballot
  and the shuffles. memcheck and synccheck over both CUDA interpolation test files
  reported zero errors with 294 passes and four skips.
- **initcheck and asynchrony tests.** initcheck over the same two files also reported
  zero errors, but two tests failed: `test_asynchronous_stream[values-float32-*]`
  found `stream.query()` true right after queuing float32 op 8 on a busy stream, also
  with a busy period 20 times longer. Four `test_async_op_is_queued_on_the_stream`
  cases of the unchanged rasteriser (`locate`, `rasterize`) fail the same way under
  initcheck. Each failing op allocates a stream-ordered temporary. Op 7, op 9 and
  float64 op 8 allocate none and pass. The tool appears to wait for the stream around
  such allocations (inferred, not looked up). Use memcheck or synccheck for the Python
  tests, or deselect the asynchrony tests under initcheck.
- **Registers.** All 40 kernels of `interpolation_cuda.cu` have a zero-byte stack frame
  and no spills ([counts](rasteriser-cuda.md#registers-after-tuning)). The name filter
  of `scripts/kernel_stats.py` now also strips the argument list of
  `for_each_thread_kernel`.
- **Benchmark.** The Phase 3B binary in `build/phase3b`, built before the change, and
  the tuned one ran alternately, twice each. The second pair agreed within 2 % on every
  adult median ([results](rasteriser-cuda.md#public-timings-after-tuning)).
- **Candidates.** `git show a6cde9e:benchmarks/interpolation_candidates.cu` and `.cuh`
  restore the harness. Add `interpolation_candidates` to the `foreach` in
  `benchmarks/CMakeLists.txt` as that commit does. At that commit its public reference
  is the Phase 3B kernels.
- **Not repeated.** The isolated serial build without CUDA or OpenMP and the installed
  C++ probe of the Phase 3B block were not run again. The pass changed no host check
  and no CPU source.

### Phase 3D checks

Verified 2026-12-21 on `differentiable-interpolation` after `9b0c875`.
See the [measurements](cuda-interpolation-integration.md). From the root in
`tetvox-dev` run

```bash
scripts/check.sh -rs
MYPYPATH=examples/python:tests mypy benchmarks/interpolation_steps.py
for n in 1 4; do
  OMP_DYNAMIC=FALSE OMP_NUM_THREADS="$n" python -m pytest -q -rs -x tests/test_interpolation*.py
done
b=build/cpp/core/benchmarks
for tool in memcheck initcheck synccheck; do
  /usr/local/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 10 build/cpp/example/tetvox_example
  /usr/local/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 10 "$b"/interpolation_controls check
done
for tool in memcheck synccheck; do
  OMP_NUM_THREADS=1 /usr/local/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 10 \
    python -m pytest -q -rs -x tests/test_interpolation_chain_cuda.py tests/test_interpolation_geometry_cuda.py
done
export OMP_NUM_THREADS=14 OPENBLAS_NUM_THREADS=1
python benchmarks/interpolation_steps.py
python benchmarks/interpolation_steps.py adult
"$b"/interpolation
"$b"/interpolation --retain-pool
"$b"/interpolation_controls
```

- The full gate passed stub freshness, Ruff, strict mypy, clang-format, installed
  CPU and CUDA consumers, 30 K3 cases at both batch sizes, headless examples and
  937 tests. Ten cases needed a second GPU. Both OpenMP runs passed 658 tests
  with eight two-GPU skips. The [serial installation](#phase-2a-baseline) without
  CUDA or OpenMP passed 414 tests with 533 skips, with the filter removed.
- All the sanitizer runs above reported zero errors. The Python runs covered
  115 passes and four skips each. Memcheck and synccheck also passed all 34 chain
  tests after extending the smallest-normal evidence case through both gradients.
  The controls' `check` mode compares both dtypes exactly with CPU using integer
  values and dyadic weights, including an incomplete warp and unowned samples.
- Locally the benchmark-only Release build used `build/phase3d` with
  `-DTETVOX_BUILD_BENCHMARKS=ON`. With CUDA 13.5, `cuobjdump -sass` piped through `c++filt`
  on `CMakeFiles/tetvox_core.dir/csrc/src/interpolation_cuda.cu.o` gave identical
  output in the Phase 3C and 3D trees. Only the private kernel definitions moved.
  CMake repeated its existing conda `libgomp.so.1` search-path warning.
- Python pilot modes `disk`, `adult`, `audit` and `sample` run registration,
  timed full-grid fitting, 20 fixed-input evaluations against CPU and the
  8,192-sample comparisons against NumPy respectively. Without the adult template
  only the disk runs. The full-volume runs used an 8 GiB laptop GPU.
- On Triton, fresh CUDA 12.8 builds ran the public benchmark with both pool
  settings and three repetitions of the float64 calibration fixtures on
  V100-SXM2-16GB and A100-SXM4-80GB. Both passed the targeted integration and
  guard selection. The V100 run preceded the final extension of the near-zero
  evidence test. The two-GPU selection passed on a pair of V100-PCIE-32GB devices.
  The cluster pytest environment reported twice the number of distinct tests
  in each selection (250 for 125 and 20 for the ten two-GPU cases).
  To select those ten cases run

```bash
python -m pytest -q -rs tests/*cuda.py -k 'multi_gpu or two_cuda_devices or another_cuda_device'
```

For the integration tests, overlap checks and fixture-specific guards use

```bash
python -m pytest -q -rs tests/test_interpolation_chain_cuda.py \
  tests/test_interpolation_geometry_cuda.py tests/test_interpolation_vjp_cuda.py \
  -k 'chain or test_grid or adult_atlas or cancellation_and_high_fan_in or overlapping_and_adjacent_storage'
```

### Phase 3C checks

Verified 2026-12-21 at `82ec7c0` plus the Phase 3C working changes on
`differentiable-interpolation`. Run from the repository root in `tetvox-dev`.
Regenerate the [stub](#type-stubs) from the CUDA build. See the
[geometry measurements](rasteriser-cuda.md#geometry-measurements) and
[accuracy results](rasteriser-cuda.md#geometry-accuracy-checks).

```bash
for n in 1 4; do
  OMP_DYNAMIC=FALSE OMP_NUM_THREADS="$n" python -m pytest -q -rs -x tests/test_interpolation*.py
done
scripts/check.sh -rs
for tool in memcheck initcheck synccheck; do
  /usr/local/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 10 build/cpp/example/tetvox_example
done
for tool in memcheck synccheck; do
  OMP_NUM_THREADS=1 /usr/local/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 10 \
    python -m pytest -q -rs -x tests/test_interpolation_geometry_cuda.py
done
cmake -S . -B build/phase3c -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTETVOX_BUILD_BENCHMARKS=ON -DCMAKE_CUDA_FLAGS="-Xptxas=-v"
cmake --build build/phase3c --target interpolation
python scripts/kernel_stats.py build/phase3c/CMakeFiles/tetvox_core.dir/csrc/src/interpolation_cuda.cu.o
OMP_NUM_THREADS=14 build/phase3c/benchmarks/interpolation
```

- **Tests.** The interpolation suite passed 543 tests with four skips before the
  change and 624 with eight skips after it at both thread counts. The
  [CUDA geometry suite](../../tests/test_interpolation_geometry_cuda.py) contributed
  81 passes and four skips. The full gate passed the stub comparison, Ruff, mypy,
  clang-format, installed CUDA and CPU consumers, all 30 K3 cases at both batch sizes,
  headless Python examples and 903 tests. All ten skips require two CUDA devices.
  The [independent review](#phase-3c-review) covered those ten tests on a V100
  pair. CMake repeated its existing conda
  `libgomp.so.1` search-path warning for the two benchmarks.
- **CPU bytes.** Two runs before moving host checks and two after agreed with
  `OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1`. The last run included the shared test
  oracles. Wrap each top-level CPU geometry function during
  `pytest.main(["-q", "-rs", "tests/test_interpolation_geometry_cpu.py"])`.
  For every successful NumPy output `a`, immediately hash
  `(str(a.dtype) + str(a.shape)).encode() + a.tobytes()` with SHA-256. Concatenate
  the raw 32-byte digests in call order per op and SHA-256 that sequence. These
  counts include the local adult atlas. All 76 CPU tests passed each time.
  - `simplex_moments`, 191 outputs, `1989baa927736918bef787ddd426b085df362373ed53d171c17046a8026519b9`
  - `vertex_grad`, 186 outputs, `42794317b4e98a57bf25851bfe25714d7ff1ab033ce6a6fe22818b7fcb5853bf`
- **Sanitizers.** All five runs reported zero errors. The installed consumer compared
  all four gradients including the CUDA op 9 → 10 → 11 sequence with CPU in 1D–3D.
  Both Python tools passed 81 tests with four two-GPU skips, including graph capture,
  stream ordering and allocator reuse. See the [initcheck caveat](#ops-79-kernel-tuning-checks)
  for Python asynchrony tests that allocate stream-ordered temporaries.
- **Serial installation.** The [isolated procedure](#phase-2a-baseline) without CUDA
  or OpenMP passed the installed C++ consumer and 414 Python tests with 499 skips
  (omit the `-k` filter). `python -S` confirmed the isolated module path, CUDA
  disabled and zero devices. `ldd` showed neither CUDA nor OpenMP dependencies on
  the extension and consumer. This run exercised rejection of all-CUDA arguments
  in `test_geometry_cuda_rejection`.
- **Installed C++ probe.** A temporary Debug consumer of `build/cpp/install` passed
  240 checks across both dtypes and 1D–3D. It used real device output sentinels and
  disjoint placeholder addresses for oversized ranges a rejected call cannot read.
  It checked sign and count errors, disagreeing simplex counts, byte overflow
  (including float32's double buffer), unaligned overlap with every input including
  all seven setup fields, zeroing with null inputs and exact results on identity
  geometry. The temporary source and build were removed. `nm -C --defined-only`
  showed six CUDA definitions per new op in the installed archive.
  - For L = 128 (2³¹ − 1), M = L + 1 and N = floor(L / D) + 1 raised the launch
    error with the output untouched, also with empty output and empty input,
    respectively. M = L succeeded with S = 0. Both oversize checks also passed
    with S = INT32_MAX. The other two counts cannot exceed L for valid S, since
    S (D + 1) D ≤ 12 INT32_MAX. The probe checked this inequality at compile time
    and rejected S = INT32_MAX + 1 as an invalid count.
- **Negative tests.** Four changes to separate temporary builds were caught.
  Float multiplication in op 10 failed `test_float32_precision`. Dropping the
  op 10 sample mask or the op 11 corner mask each failed all six nonfinite cases.
  Reversing the position-gradient sign failed all six independent-moment cases.
  Each run checked its extension path. All temporary builds were removed.
- **Compiler and timings.** The installed and diagnostic builds gave matching
  register counts for all new kernels. The diagnostic build reported no spills.
  The public benchmark covered both layouts and dtypes on the 64³ synthetic grid
  (1, 7 and 44 channels) and the 44-channel adult atlas.

### Phase 3C review

The independent review approved ops 10–11 with no correctness findings or blockers.
On the RTX PRO 1000 (`sm_120`, CUDA 13.5), the reviewer reproduced the full gate
(903 passes, ten two-GPU skips), both CPU digests above and all five clean
Compute Sanitizer runs. The reviewer confirmed all 12 installed C++ instantiations
and the register counts for all 52 interpolation kernels, with no stack or spills.

A separate probe against the installed library passed 388 checks under memcheck
with zero errors. It covered invalid counts, double scratch overflow, launch
boundaries with empty and nonempty inputs, untouched sentinels on rejection,
positive zeros with null inputs and both directions of overlap against every input,
including all seven setup arrays.

The reviewer also ran native CMake builds on Triton with CUDA 12.8 and GCC 14.3.
The installed `tetvox_example`, `k3_launchers check` (bitwise CPU agreement) and
the geometry suite passed on both V100 (`sm_70`) and A100 (`sm_80`).
On two Tesla V100-PCIE-32GB devices, **all ten two-GPU tests passed** across
`test_raster_cuda.py`, `test_interpolation_cuda.py`, `test_interpolation_vjp_cuda.py`
and `test_interpolation_geometry_cuda.py`. This verified validation before device
selection, cross-device rejection including setup arrays, device switching and
restoration. The only 16 skips in that run required missing infant/MCRIB data.
See [cluster measurements](rasteriser-cuda.md#phase-3c-cluster-measurements).

### Phase 5B checks

Verified 2026-12-23 for CUDA `accumulate_samseg` ([ADR 0018](../decisions/0018-cuda-samseg-cost.md)) on
`cuda-samseg-cost` after `8c0bab6`. See the
[measurements](samseg-data-term-benchmark.md#the-shipped-operation-phase-5b-measured-2026-12-23). From
the root in `tetvox-dev` run

```bash
scripts/check.sh -rs
for n in 1 4; do
  OMP_DYNAMIC=FALSE OMP_NUM_THREADS="$n" python -m pytest -q -rs \
    tests/test_interpolation*.py tests/test_accumulate*.py
done
sanitizer=/usr/local/cuda/bin/compute-sanitizer
for tool in "memcheck --leak-check full" initcheck synccheck "racecheck --racecheck-report all"; do
  $sanitizer --tool $tool --error-exitcode 10 build/cpp/example/tetvox_example
done
for tool in "memcheck --leak-check full" initcheck synccheck; do
  $sanitizer --tool $tool --error-exitcode 10 build/cpp/core/benchmarks/accumulate check 65536
done
for tool in memcheck synccheck; do
  OMP_NUM_THREADS=1 $sanitizer --tool "$tool" --error-exitcode 10 \
    python -m pytest -q -rs tests/test_accumulate_cuda.py
done
```

- The full gate passed stub freshness, Ruff, strict mypy, clang-format, both installed C++ consumers,
  30 K3 cases at both batch sizes, the row solver on 2²¹ rows per dimension, the headless examples and
  1,116 tests. Twelve cases needed a second GPU. Both OpenMP runs passed 868 tests with ten two-GPU
  skips. The [serial installation](#phase-2a-baseline) without CUDA or OpenMP passed 414 tests with 714
  skips, with the filter removed.
- All sanitizer runs reported zero errors and hazards. The Python runs covered 179 passes and two
  skips. Memcheck and synccheck also passed the CUDA chain, geometry and VJP tests (301 passes, seven
  skips), whose host code now shares `reduce_in_double`. A temporary external program with 351 checks
  of the installed package passed all four tools as well.
- **Other GPUs.** The CUDA cost, geometry and VJP tests and the CPU cost tests, 486 distinct cases, all
  passed on two Tesla V100-PCIE-32GB, including the nine that need two GPUs. An A100-SXM4-80GB passed the
  other 477. pytest on the cluster reports each case twice. The row solver found no mismatch on
  2²¹ rows per dimension on either.
- **Device code of the older operations.** `cuobjdump -sass` piped through `c++filt` gave identical
  output for all kernels of `cuda.cu` and `interpolation_cuda.cu` before and after the phase.
- **CPU results.** 874 SHA-256 digests of cost and moments from CPU `accumulate_samseg` were identical
  before and after the mixture formula moved into a shared header, with one thread: 1D–3D, both
  dtypes and layouts, 0 to 44 classes, with and without a mask, five floors, a skipped simplex, the
  adult template and the real snapshot. With more threads the reduction order varies, as before. The
  header of the custom cost (`tetvox/accumulate.hpp`) is unchanged.
- **Would the tests notice?** One line at a time was broken in a copy of the operation, nine faults on
  its first version and four on the class loop that followed it. Each failed at least one test: spans in
  16 bits one voxel too far, long spans in 32 bits, class 9 left out, lane moments in T, skipped
  simplices ignored, the offset within a row dropped, the mask left out of the overlap check, a
  vanishing floor accepted, masked rows started at their first voxel, the last chunk of classes one
  short, full chunks counted with `<`, no last chunk, and row counts in 16 bits. The long spans passed
  until the test of a row beyond voxel 2³¹ was rewritten. `accumulate check` reports the row solver
  with its operand limit switched off, as mismatches and, with the undefined-behaviour sanitizer, as an
  overflow. The faults were not repeated after the last edit of the kernel, which moved the read of a
  batch's first simplex into the round.
- **Row solver with the undefined-behaviour sanitizer.** 2²⁶ random rows in each of 1D, 2D and 3D, host
  and device, no mismatch and no overflow. It takes about a minute:

```bash
/usr/local/cuda/bin/nvcc -arch=native -std=c++20 -O2 \
  -Xcompiler -fsanitize=undefined -Xcompiler -fno-sanitize-recover=undefined \
  -I csrc/include -I csrc/src -I build/cpp/core/benchmarks -I "$CONDA_PREFIX/include" \
  -o scratch/accumulate_ubsan benchmarks/accumulate.cu build/cpp/core/libtetvox.a \
  -L "$CONDA_PREFIX/lib" -Xlinker -rpath -Xlinker "$CONDA_PREFIX/lib" -lz -lgomp -lubsan
scratch/accumulate_ubsan check 67108864
```

## CPU interpolation checks

### Fused CPU costs

Verified 2026-12-16 on `differentiable-interpolation` with the implementation in
`86b7ef5`. See [ADR 0016](../decisions/0016-cpu-accumulation.md) for the interface
and the [benchmark](samseg-data-term-benchmark.md#native-cpu-operation) for the
separate end-to-end timings.

From the repository root in an editable `tetvox-dev` install, the following checks
exercise the new path without the real SAMSEG snapshot or either prototype.

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tetvox-dev
python -m pytest -q tests/test_accumulate_cpu.py tests/test_interpolation.py
scripts/check.sh -rs
```

- [The focused tests](../../tests/test_accumulate_cpu.py) cover 1D–3D, float32 and
  float64, both likelihood layouts, masked and unmasked evaluation, 7 and 44 classes,
  clipping and ties, reconstruction of π₀, invalid evidence, skipped simplices, empty
  inputs, output reuse, validation and detached CPU torch inputs. The
  [finite differences](../../tests/test_interpolation.py) compare position derivatives
  with a continuous model evaluated at the snapped geometry.
- The full check passed the stub comparison, Ruff, mypy, clang-format, installed C++
  consumers with and without CUDA, both K3 batch sizes, headless examples and 518
  tests. Two tests require a second CUDA device and skipped. The installed consumer
  supplies its own linear voxel cost in all three dimensions, checking the value and
  each moment against the generic path.
- The CPU-only package was also built in an isolated prefix with
  `-DTETVOX_ENABLE_CUDA=OFF -DTETVOX_BUILD_PYTHON=ON -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON`.
  The installed C++ consumer and 50 tests across the two focused files passed.
  When repeating this check, confirm `tetvox._core.__file__` points into the isolated
  prefix and `tetvox.cuda_enabled` is false. The editable install can otherwise shadow
  the serial build. See the [serial test procedure](#phase-2a-baseline).

### Phase 2C review

The independent review on 2026-12-16 approved the CPU geometry gradients with
no blocking findings. It repeated `scripts/check.sh -rs` (487 passed, two
multi-GPU skips), both OpenMP runs (239 passed each), the six nvcc device
compilations and the 24 public definitions across both installed archives.
It also confirmed the protected files matched `94c4916`, the temporary probes
were gone and the [adult atlas scratch sizes](snapping-and-interpolation-error.md#native-cpu-geometry-gradients-phase-2c)
matched the buffer shapes. The [implementation checks](#phase-2c-geometry-checks)
include the separate serial build and Debug consumer probes.

The review confirmed the inverse orientation and sign, validation before
shortcuts or writes, and the OpenMP barrier between atomic updates and conversion
to float32. It checked the seven setup fields, output reuse and allocation,
nonfinite masking and the independent full-chain tests. The mixed signed and
`std::size_t` offset expressions are safe on the tested 64-bit build because
the public calls check byte sizes first. The reviewed implementation stands.

The [R5 experiment](../research/briefs/R5-interpolation-efficiency.md#c-selective-and-shared-backward-passes)
will compare the current inverse calculation with skipping all-zero simplices
on sparse and dense inputs. The [Phase 2C handoff](../briefs/I2C-cpu-geometry-backward.md)
and [R6 scout brief](../research/briefs/R6-external-differentiable-mesh-libs.md)
accompany the roadmap so both references resolve in the same revision.

### Phase 2C geometry checks

Verified 2026-12-16 on `differentiable-interpolation` at `c82fae8` plus the Phase 2C
working changes. The protected pilot and examples matched `94c4916` before and
after the work. The baseline passed all 163 interpolation tests. The
[76 new geometry tests](../../tests/test_interpolation_geometry_cpu.py) brought
the total to 239 passes with `OMP_DYNAMIC=FALSE` and `OMP_NUM_THREADS=1` and `4`.
The [isolated serial procedure](#phase-2a-baseline) below also passed all 239.
The `python -S` process loaded the temporary module, which reported CUDA disabled
and zero devices. `ldd` showed no OpenMP or CUDA dependency.

The default CUDA-enabled build generated the committed stub. `scripts/check.sh -rs`
passed stub comparison, lint, formatting, strict typing, both installed C++ examples,
both K3 batch sizes, all Python examples and 487 Python tests. Two tests require
a second GPU. CMake repeated the conda `libgomp.so.1` search-path warning for the
benchmark. All 30 cases agreed with the CPU for both batch sizes.

**Shared procedures and symbols.** The temporary kernel included
`tetvox/interpolation.hpp` and instantiated all four procedures, including
`tetvox::simplex_inverse` and `tetvox::corner_position_grad`, for float and double
in 1D–3D. `"$CUDACXX" -arch=native -std=c++20` compiled all six with nvcc 13.5.
Inspect the public definitions in each installed `libtetvox.a` with
`nm -C --defined-only`. Each archive had six instantiations per new op,
12 per archive and 24 definitions across the two packages.

**Temporary Debug consumers.** Used separate CMake builds against
`build/cpp/install` and `build/cpp-cpu-only/install` with assertions enabled.
All six pairs passed both operations, shared procedures, output overwrite,
empty outputs, invalid counts and connectivity, mismatched simplex counts,
skipped owners with zero gradients, and skipped records poisoned with
`INT64_MAX` normals and NaN scales and moments. Failed calls preserved sentinels.

- For op 11 use N = floor(PTRDIFF_MAX / sizeof(double) / D) and an invalid vertex
  on a skipped row. The index error confirms the size check passed without a huge
  allocation. N + 1 fails the size check first even with S = 0 and float32 output.
- For op 10 the INT32_MAX limit on S binds before the double byte limit on this
  64-bit platform. At INT32_MAX an out-of-range owner stopped the call before
  writes. One more simplex failed the count check even with zero samples.
  The first sample count beyond either the owner or real-array byte limit also
  failed before the owner scan.
- Counted `operator new` requests matching 8 S (D + 1) D bytes for S = 3 and
  8 N D bytes for N = 101. Each nonempty float32 reduction issued one such
  request, float64 issued none, and zero samples or zero simplices respectively
  gave zero requests and fully zeroed outputs. The probes were temporary.
  See the [accuracy, timing and storage results](snapping-and-interpolation-error.md#native-cpu-geometry-gradients-phase-2c).

### Phase 2B review

The independent audit on 2026-12-16 approved the two VJPs with four optional
observations. The pre-review gate passed 409 Python tests including 161 interpolation
tests. The audit also checked the unchanged NumPy pilot, adult atlas errors, CPU
and CUDA package exports, and serial execution. Its extra probes covered repeated
vertex indices, concurrent NaN contributions, empty outputs, pinned CPU torch
inputs, NumPy integer counts and invalid counts and connectivity ranks.

All four observations were addressed.

- Include `<concepts>` directly where `std::same_as` is used.
- Convert both `values.shape(0)` arguments to `int64_t` explicitly at the binding boundary.
- Check that op 9 rejects non-matrix connectivity before automatic output allocation.
- For zero samples, validate first and zero the value gradient directly. A float32
  regression test covers unused rows and an invalid vertex with a prefilled output.
  The signed size limit still applies even when the double buffer is unnecessary.

**Post-review verification.** `scripts/check.sh -rs` passed both installed consumers, CUDA
checks, examples and 411 Python tests. Two tests require a second GPU. CMake warned
that the conda environment could shadow the system `libgomp.so.1` for `k3_launchers`.
Both benchmark batch sizes passed the CPU comparison. The 163
interpolation tests passed in the editable build with `OMP_DYNAMIC=FALSE` and
`OMP_NUM_THREADS=1` and `4`, and in the isolated serial build described below. The
serial module path was checked and `ldd` showed no CUDA or OpenMP dependency.
See the [VJP measurements](snapping-and-interpolation-error.md#native-cpu-interpolation-gradients-phase-2b).

Temporary Debug consumers against both installed packages checked the two new CPU
entry points in every D and dtype, both layouts, output overwrite, zero samples and
channels, invalid counts, layout, indices and signed byte limits. For op 8 the
vertex limit is always `PTRDIFF_MAX / sizeof(double)`, including float32. At this
limit use one channel, one sample with owner 0 and zero simplices. Expect an owner
error before any allocation or write. One more vertex must fail the size check
first. Repeat with the public dtype limit for op 9. For both operations the field
and weight limits use the public dtype as in Phase 2A. All rejected calls left
sentinels unchanged. The permanent installed consumer still covers rasterisation.

After the review, `nm -C --defined-only` showed all 12 VJP instantiations in each
installed archive. Temporary Debug consumers counted `operator new` requests of
exactly `8 × 101 × 7` bytes for N = 101 and C = 7. Both layouts and every D gave
zero such requests with zero samples, one with one float32 sample and zero with
one float64 sample. With zero samples and one channel, the first vertex count
above the double limit still failed before writes. The probes were removed.

### Phase 2A baseline

Verified on 2026-12-16 for Phase 2A. `scripts/check.sh -rs` built both C++ packages,
checked the CUDA launchers, ran the examples and passed 331 Python tests. Two tests
needed a second GPU. The installed C++ example currently exercises rasterisation.
The [native forward tests](../../tests/test_interpolation_cpu.py) exercise interpolation
through the Python binding. See the [atlas comparison](snapping-and-interpolation-error.md#native-cpu-forward-interpolation-phase-2a)
for the rounding and OpenMP results.

**Installed C++ probes.** Temporary consumers used the
[example CMake project](../../examples/cpp/CMakeLists.txt) with assertions enabled
(`CMAKE_BUILD_TYPE=Debug`). Configure a fresh consumer build for each of
`build/cpp/install` and `build/cpp-cpu-only/install` via `CMAKE_PREFIX_PATH`.
For each dtype and D, both passed the two layouts, shared procedures, invalid counts,
invalid layout and size checks. Rejected calls left the sentinel field unchanged.

For element type T, set `L = PTRDIFF_MAX / sizeof(T)`. Check vertex storage at L
elements and L + 1 with zero samples and empty connectivity. For field sizes,
use one sample with an invalid owner so validation must reach the owner error at
L channels and fail earlier with `array size overflow` at L + 1. For weights,
use invalid connectivity and zero channels with `floor(L / D)` samples and one
more. The invalid index stops the in-range case before the owner scan. These
checks require no large allocation or traversal. The probes were temporary.

**Serial Python check.** Configure an isolated build under `scratch/` with
`-DTETVOX_BUILD_PYTHON=ON -DTETVOX_ENABLE_CUDA=OFF -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=TRUE`.
Install the `python` component to a temporary prefix and copy `src/tetvox/*.py`
beside the extension in `<prefix>/tetvox/`. Run the following from the repository root
in `tetvox-dev` with `prefix` set to the install prefix. The `-S` flag bypasses
the editable import hook. Verify the actual module path before trusting the result.
All 83 interpolation tests passed in this configuration, including the pilot.

```bash
python -S - "$prefix" <<'PY'
import sys
import sysconfig
from pathlib import Path

sys.path.insert(0, sys.argv[1])
sys.path.append(sysconfig.get_paths()["purelib"])
import pytest
import tetvox

assert not tetvox.cuda_enabled
assert Path(tetvox._core.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
raise SystemExit(pytest.main(["-q", "-rs", "-k", "interpolation"]))
PY
```

## Benchmarks (`benchmarks/`, ADR 0012)
- `-DTETVOX_BUILD_BENCHMARKS=ON` (default OFF) adds `benchmarks/` to a plain CMake build. It needs
  `TETVOX_ENABLE_CUDA=ON` (a configure error otherwise) and zlib (`find_package(ZLIB REQUIRED)`;
  `zlib` is listed in `environment.yml`, and conda's CMake finds the env's copy without hints).
  Nothing of it is installed. `scripts/check.sh` turns it on in its CUDA configuration only.
- `k3_launchers` includes the private headers from `csrc/src`. Check mode instantiates K3 with
  the shipped launcher alias and a second batch size (24 kernel instantiations). Time mode calls
  the public CUDA ops. Phase 2's tuning grid and alternate solvers remain in commit `e074ced`.
- Run `build/cpp/core/benchmarks/k3_launchers check` or
  `build/cpp/core/benchmarks/k3_launchers time [launchers] [loop]`. With no section, both run.
  An unknown section prints usage and returns 2. Time mode skips cases missing local data.
  `configure_file` generates `repository.hpp` with the repository path. CMake escapes backslashes
  before double quotes so both survive in the C++ string literal (verified 2026-12-15).
- `accumulate` belongs to CUDA `accumulate_samseg`. `accumulate check [rows]` compares the fast row
  solver of its kernel with `row_span` on random rows, on the device and on the host, and exits
  with 1 on a mismatch. `accumulate resources` prints registers, local and shared memory and the
  resident blocks of every instantiation on the GPU at hand. The operation itself is timed by
  [`bench_accumulate.py`](samseg-data-term-benchmark.md#the-cuda-operation-phase-5b).
- `benchmarks/npz.hpp` reads C-order `<f4` and `<i4` arrays, stored in the mcrib run
  (`numpy.savez`) or deflated in the adult atlas (`numpy.savez_compressed`). **Both** use
  `0xffffffff` placeholders for the two local sizes despite their small files. The reader
  accepts those only when the local extra field gives both sizes and they match the 32-bit
  central directory. ZIP64 sizes and offsets in the directory are unsupported. Checking the
  local headers without accounting for NumPy's placeholders would reject all three meshes.
  A local check with AddressSanitizer and UndefinedBehaviorSanitizer accepted three valid
  archives and rejected 110 malformed ones, including truncated headers and invalid sizes.
- On this machine CMake warns that the conda library path for zlib can hide the system
  `libgomp.so.1`. The benchmark links and runs in `tetvox-dev` (also observed in phase 2).

## Type stubs
`src/tetvox/_core.pyi` is generated and committed. Regenerate after changing bindings:

    python -m nanobind.stubgen -m tetvox._core -o src/tetvox/_core.pyi

`scripts/check.sh` fails if the committed stub is stale.

## Gotchas
- (Verified 2026-11-23) `project(... CUDA)` replaces an unset `CMAKE_CUDA_ARCHITECTURES` with the
  compiler default (`75` for nvcc 13.5). The `native` default must therefore be set *before*
  `project()`. Set after it, as the bootstrap did, it only ever applied when scikit-build passed it.
- Settings under `[tool.scikit-build]` such as `editable.verbose` are baked in at install time, so
  reinstall after changing them.
- The base conda python has no numpy. Always work inside `tetvox-dev`.
- (Verified 2026-11-23, research R1.) A stand-alone `nvcc file.cu` without `-arch` builds for the
  default architecture and relies on PTX JIT. On this machine (nvcc 13.5, driver 580) the kernel
  launch then fails with `the provided PTX was compiled with an unsupported toolchain`, and
  `cudaDeviceSynchronize` still reports success. Always pass `-arch=native` (the CMake build already
  defaults to `native`) and check `cudaGetLastError()` right after a launch.
- (Verified 2026-11-23, research R1.) `__int128` works in device code with nvcc 13.5 (multiply,
  arithmetic shift, division), and so does `__mul64hi`.
- (Observed 2026-11-23, research R1; fixed the same day.) Editable and wheel builds used to share
  `build/<wheel_tag>`. A non-editable `pip install .` from another env then reconfigured that
  directory against its own interpreter, and `import tetvox` broke in `tetvox-dev`. The build dir is
  now `build/{wheel_tag}/{state}`, so `editable` and `wheel` builds are kept apart. If an editable
  import ever fails while re-running CMake, `rm -rf build` and reinstall with
  `pip install --no-build-isolation -ve .`.
- (Verified 2026-11-24, research R3.) Thrust and CUB ship with the toolkit under
  `/usr/local/cuda/include/cccl/`; nvcc 13.5 finds `<thrust/scan.h>` without an extra include
  path.
- (Verified 2026-11-24, research R3.) A `constexpr` function without `__host__ __device__` called
  from a host-device function gives nvcc warning #20013 (it asks for `--expt-relaxed-constexpr`).
  Marking the helper `TETVOX_HD constexpr` removes the warning.
- (Verified 2026-11-24, research R3.) `template <int D> void f(const std::array<int64_t, D>&)`
  does not deduce `D` (g++ 13.3: "mismatched types 'int' and 'long unsigned int'"): the size of
  `std::array` is a `std::size_t`.
- (Verified 2026-11-24, research R3.) Registers and local memory of a kernel can be read from the
  object file: `cuobjdump -elf file.o` lists `EIATTR_REGCOUNT` and `EIATTR_FRAME_SIZE` per
  function in `.nv.info`; a non-zero frame size, or `__local_depot` in `nvcc -ptx` output, means
  local memory. `cuobjdump -sass file.o` gives the instructions. `__int128` arrays in a kernel
  produced local-memory frames (496–688 B); the same code with int64 had none.
- (Verified 2026-12-12, `examples/python/`.) matplotlib 3.11 warns "FigureCanvasAgg is
  non-interactive, and thus cannot be shown" on `plt.show()` under `MPLBACKEND=Agg`. `check.sh`
  silences only that message (`PYTHONWARNINGS="ignore:FigureCanvasAgg is non-interactive"`), so
  other warnings still show.
- (Verified 2026-12-12.) With the numpy stubs in `tetvox-dev`, `mypy --strict` rejects a bare
  `arr.max()` ("All overload variants of "max" of "ndarray" require at least one argument");
  `np.max(arr)` passes. `np.stack(np.indices(shape), axis=-1)` fails too (an array is not a
  sequence to the stubs); `np.indices(shape).reshape(D, -1).T` passes. `**dict` keyword
  arguments to matplotlib's `imshow` fail its typed signature; pass `norm=Normalize(...)`.
- (Verified 2026-12-14.) torch in `tetvox-dev`. The user's conda config lists the `defaults`
  channel. Without `nodefaults` in `environment.yml`, `conda env update` mixed it in and resolved
  `pytorch-gpu` to 2.6.0 built for CUDA 12.6, whose kernels stop at sm_90: on this GPU (sm_120)
  torch warns that the device "is not compatible". conda-forge has newer builds, but those from
  2.14 on (cuda129 and cuda134) depend on `cuda-arch`, which needs a `__cuda_arch` virtual
  package that conda 26.1.1 does not provide ("nothing provides __cuda_arch >=10.0";
  `CONDA_OVERRIDE_CUDA_ARCH` does not help). The newest build that solves is
  `pytorch=2.12.*=cuda129*`: its arch list includes sm_100 and sm_120, and it needs a driver for
  CUDA ≥ 12.9 (driver 580 gives 13.0). A newer conda would allow newer torch.
- (Verified 2026-12-16.) PyTorch 2.12.1 accepts a contiguous, empty CPU tensor with
  shape `(2**31, 2**32, 0)`. The first two extents multiply to 2⁶³. The interpolation
  binding must check for a zero extent before multiplying any axes in signed 64-bit
  arithmetic. See the [regression test](../../tests/test_interpolation_cpu.py).
- (Verified 2026-12-16.) A pinned PyTorch CPU tensor reports DLPack device type
  `kDLCUDAHost` (3) and works as `simplex_id` alongside NumPy inputs. A CUDA tensor
  reports `kDLCUDA` (2) even when a wrapper exposes only the DLPack protocol and shape.
- (Verified 2026-12-14.) torch pulls `cuda-nvcc-tools` (for triton), which puts a CUDA 12.9 `nvcc`
  in `$CONDA_PREFIX/bin`, ahead of `/usr/local/cuda/bin` on PATH. A fresh CMake configure would pick
  it up. `environment.yml` therefore sets `CUDACXX=/usr/local/cuda/bin/nvcc` (conda `variables:`,
  applied on activation), which CMake reads before searching PATH. Existing build caches keep
  their compiler. Re-activate the env after `conda env update` to get the variable.
- (Verified 2026-12-14, CUDA backend.) CMake passes the toolkit's include directory to nvcc only.
  A C++ source that includes `<cuda_runtime_api.h>` (through `tetvox/cuda.hpp`: `module.cpp`, or a
  consumer's `.cpp`) fails under g++ with "cuda_runtime_api.h: No such file or directory", even in
  a project that enables CUDA. The root build therefore finds `CUDAToolkit` (version rule above)
  and links `CUDA::toolkit` PUBLIC, which carries the include and link directories and no library
  (the runtime flavour still comes from `CUDA_RUNTIME_LIBRARY`), and `tetvoxConfig.cmake` calls
  `find_dependency(CUDAToolkit)` for CUDA builds. `tetvox/cuda.hpp` is installed in every
  configuration and stops with `#error` when `TETVOX_CUDA_ENABLED` is 0 (ADR 0012).
- (Verified 2026-12-14.) The CPU and CUDA overloads of an op in `_core.pyi` have the same static
  signature (nanobind writes `device='cpu'` and `device='cuda'` inside `Annotated[NDArray[...],
  dict(...)]`, which type checkers ignore), so `mypy --strict` reports `overload-cannot-match` for
  each CUDA overload. `pyproject.toml` disables that one error code for the module `tetvox._core`
  only; the stub stays exactly what stubgen writes.
- (Verified 2026-12-14.) ruff's `ANN401` rejects `Any` as an argument annotation. The helpers of
  `raster.py` that accept numpy arrays or torch tensors are annotated `npt.NDArray[Any]`, like the
  public wrappers; the one tensor-only attribute they read (`is_cuda`) carries a
  `type: ignore[attr-defined]`.
- (Verified 2026-12-14.) nanobind 3.1.0 exports a torch tensor with `requires_grad=True` although
  `Tensor.__dlpack__()` refuses it: on that error the caster falls back to
  `torch.utils.dlpack.to_dlpack`, which does not check (`rasteriser-cuda.md`). The Python wrappers
  therefore check `requires_grad` themselves (ADR 0012, amendment 1).
- (Verified 2026-12-14.) `python scripts/kernel_stats.py [object]` prints registers, frame size
  (local memory) and SASS instruction count of every kernel in an object file, by default the
  `cuda.cu.o` of the `check.sh` build (`build/cpp/core`), using `cuobjdump` from beside the
  compiler `$CUDACXX` names, else from PATH. In `tetvox-dev` PATH alone would give the CUDA 12.9
  `cuobjdump` that torch pulls in; it reads these objects too.
- (Verified 2026-12-14.) Driver functions without linking the driver library.
  `cudaGetDriverEntryPointByVersion(name, &pointer, version, cudaEnableDefault, nullptr)` returns
  a pointer into the loaded driver (types in `<cudaTypedefs.h>`), with the static runtime and
  before any other CUDA call. `version` must not exceed the installed driver's version:
  `CUDART_VERSION` (13050) fails with `cudaErrorInvalidValue` on driver 580 (CUDA 13.0), so pass
  the version that introduced the function, which the typedef's name gives
  (`PFN_cuDevicePrimaryCtxGetState_v7000`). The older `cudaGetDriverEntryPoint` is deprecated.
  Used by the binding's device guard (`csrc/bindings/cuda_device_scope.hpp`).
- (Verified 2026-12-14.) `cudaGetDevice` creates no context; `cudaSetDevice` creates the primary
  context of the device at once (84 MiB on the dev GPU by `nvidia-smi`), as the runtime header
  says ("initializes the primary context for the specified device and makes it current to the
  calling thread").
- (Verified 2026-12-14.) CUDA loads kernels lazily. The first launch of a kernel in a process can
  make a later operation on another stream wait for a busy stream (`rasteriser-cuda.md`);
  `CUDA_MODULE_LOADING=EAGER` or one warm-up call avoids it.
- (Verified 2026-12-14.) `torch.cuda.ExternalStream(0)` does not wrap the default stream: it
  returns a new stream. Use `torch.cuda.default_stream(device)` for handle 0.
  `torch.cuda._sleep(cycles)` queues a spin kernel on torch's current stream (0.4 ns per cycle on
  the dev GPU) and returns at once; the stream tests use it to keep a stream busy.
- (Verified 2026-12-12.) mypy resolves `import _common` in `examples/python/` (no `__init__.py`)
  the same way it resolves `from conftest import ...` in `tests/`: the folder of each checked file
  is on its search path.
- (Verified 2026-12-21.) `ncu` cannot read hardware counters on the development laptop. It
  stops with `ERR_NVGPUCTRPERM`, because the driver restricts them to administrators. The
  program under test still runs and exits normally, so check the `ncu` output itself.
  CUDA events, `cuobjdump`, `compute-sanitizer` and `scripts/kernel_stats.py` are unaffected.
- (Observed 2026-12-23.) The laptop GPU dropped out once and needed a reboot. A CUDA program had just
  ended normally and the GPU idled for some seconds. The next program could not create a context
  ("CUDA-capable device(s) is/are busy or unavailable"), then `nvidia-smi` found no device and
  `power/runtime_status` of the PCI device read `error`. The driver suspends this GPU 10 to 15 s after the
  last CUDA program exits, and not while a context is open. A failed suspend or resume is the likely
  cause **[I]**, but the kernel log was not readable. Since then a second process holds an idle context
  open during longer GPU sessions, as a precaution:
  `python -c "import time, torch; torch.zeros(1, device='cuda'); time.sleep(86400)" &`.
- (Verified 2026-12-23.) nvcc 13.5 does not expand a preprocessor macro inside `#pragma unroll`. A
  `constexpr` works.

## Cluster checks (Triton)

Verified 2026-12-21. Secondary multi-GPU and cross-architecture checks can run on
Aalto's Triton cluster via `ssh triton`. The home filesystem is **not** shared with
the workstation; sync only the needed source tree and `atlases/adult_template/atlas_adult.npz`
into a temporary directory under `$WRKDIR` (e.g. `$WRKDIR/tetvox_check`) and delete it
when done.

- **Resource policy (owner rule).** Use **A100 and below only** (V100 `sm_70`, A100
  `sm_80`) — do **not** request H100/H200 GPUs. Keep jobs small, short and surgical
  (a few minutes, 1–2 GPUs, 4 CPUs, 16 GB RAM) so the cluster is not stressed.
- **Partitions.** `gpu-interactive` (`--gres=gpu:v100:2` for two-GPU tests, up to 4 h)
  and `gpu-debug` (`--gres=gpu:a100:1`, up to 30 min) start quickly for short checks.
- **Toolchain.** `module load scicomp-python-env/2025.2` provides CUDA 12.8 (`nvcc`),
  GCC 14.3, CMake 4.1, Ninja, Python 3.12, NumPy, PyTorch (`+cu128`) and pytest in one
  module. `nanobind` is not preinstalled; `pip install --target <tmp>/_pydeps nanobind`
  on the login node and `PYTHONPATH=<tmp>/_pydeps` lets CMake configure
  `-DTETVOX_BUILD_PYTHON=ON -DTETVOX_BUILD_BENCHMARKS=ON` natively on the compute node.
- **Python benchmarks without an install (verified 2026-12-21, V100 and A100).** Build only
  the module (`cmake --build <build> --target _core`, with `-DTETVOX_BUILD_BENCHMARKS=OFF`),
  copy `<build>/_core*.so` into `src/tetvox/` of the synced tree and set
  `PYTHONPATH=<tmp>/_pydeps:<tmp>/src`. `benchmarks/samseg_data_term/build.sh` needs
  `CUDACXX=$(which nvcc)` there. The Phase 5A candidates ran this way on the adult template
  ([results](samseg-data-term-benchmark.md#v100-and-a100)). Each GPU took one job of about ten
  minutes including both builds.
- **Compile without a GPU (verified 2026-12-23).** One CPU-only job (8 CPUs, 16 GB) can build for both
  architectures at once, so that the GPU jobs only run. Per architecture (70 and 80) it copied the
  tree, configured with `-DCMAKE_CUDA_ARCHITECTURES=<arch>`, `-DCMAKE_CUDA_COMPILER="$(which nvcc)"`,
  `-DTETVOX_BUILD_PYTHON=ON` and `-DTETVOX_BUILD_BENCHMARKS=ON`, built the targets `_core` and
  `accumulate` and copied the module into `src/tetvox/`. That took 80 seconds. The timing jobs
  then held their GPU for four and three minutes, the test jobs for two.
- `compute-sanitizer` is missing from `scicomp-python-env/2025.2`.
- Re-run `cmake -S . -B <build>` after syncing a changed list of targets. On
  2026-12-21 the workstation's preserved mtime on `benchmarks/CMakeLists.txt` was
  older than the existing A100 `build.ninja`. Ninja alone missed the new target.
