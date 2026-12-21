# Phase 3D CUDA interpolation measurements

Verified 2026-12-21 on `differentiable-interpolation` after `9b0c875`.
[Build and reproduction](build.md#phase-3d-checks) · [CPU pilots](snapping-and-interpolation-error.md#phase-2d-integration-and-cpu-optimisation-pilot) · [Contract](../decisions/0017-cuda-interpolation.md)

## Complete steps on the adult template

[The pilot](../../benchmarks/interpolation_steps.py) fits a uniform target of 1/44 at
6,998,400 owned samples of a 181 × 217 × 181 grid. It uses detached float32 CUDA tensors,
channels last, on the RTX PRO 1000 Blackwell laptop GPU. As in Phase 2D the gradient is
the masked residual and the loss sums its squared components in double. Each fit starts
from the template, takes one warm-up update, then ten timed GD updates at 1e−5.

- **Fixed geometry** reuses one raster and computes only the value gradient. The loss
  at the start of the warm-up and the last timed step was 2,949,095.558 and 2,036,462.479.
- **Moving geometry** keeps values fixed, zeros boundary gradients and evaluates ops
  9–11. Every trial includes setup, the skip check and a separate exhaustive
  `count_claims` and maximum before rasterisation. This extra diagnostic measures the
  price of checking the [one-claim precondition](../decisions/0014-cuda-ownership.md)
  when callers cannot guarantee it. No trial failed, including the final updated mesh.
  The corresponding losses were 2,949,095.558 and 2,949,025.836.

Median / p95 in ms from the standalone `adult` run. Host time includes Python, launch
and any waits in that call. Event intervals are on the current stream and can include
idle time between launches. Host and device overlap. In particular, reading the skip
counts waits for setup to finish. Whole-step wall time is measured directly through
the final stream wait and includes timing instrumentation. Initial uploads, caller
allocation and the single fixed raster are outside the loop. There is no per-op wait
for timing. The cost scalar is read after the wait.

| Step | Fixed host | Fixed events | Moving host | Moving events |
|---|---:|---:|---:|---:|
| Setup | — | — | 0.238 / 0.266 | 0.753 / 1.872 |
| Count skipped | — | — | 0.503 / 1.632 | 0.041 / 0.051 |
| Claims and max | — | — | 10.837 / 22.277 | 10.859 / 22.300 |
| Rasterise | — | — | 0.167 / 0.179 | 4.692 / 7.303 |
| Field | 0.058 / 0.062 | 5.111 / 6.057 | 0.039 / 0.042 | 5.068 / 7.088 |
| Mask, cost and field gradient | 0.230 / 0.301 | 49.578 / 83.362 | 0.246 / 0.269 | 49.661 / 78.583 |
| Value gradient | 0.178 / 0.213 | 41.170 / 70.139 | — | — |
| Barycentric gradient | — | — | 0.041 / 0.051 | 4.986 / 9.944 |
| Simplex moments | — | — | 0.068 / 0.071 | 5.252 / 14.115 |
| Position gradient | — | — | 0.069 / 0.073 | 0.441 / 1.380 |
| GD update | 0.028 / 0.032 | 0.052 / 0.055 | 0.055 / 0.061 | 0.019 / 0.033 |
| Final wait | 95.646 / 155.498 | — | 70.282 / 113.538 | — |
| **Whole step** | **96.185 / 156.154** | **96.050 / 156.021** | **84.843 / 127.363** | **84.707 / 127.207** |

The other run gave wall times 97.716 / 158.601 and 81.086 / 141.787 ms respectively.
Clocks were uncontrolled and each p95 comes from only ten steps. The largest event
interval in each fit is the caller's eager squared error. The explicit float64 copy
used for squaring occupies 2.33 GiB. Reducing this cost and measuring realistic
likelihoods are separate from tuning the individual interpolation kernels.

All tetvox array outputs are reused. Fixed / moving Torch allocations were
2,615.68 / 2,703.17 MiB before the first step and peaked at 5,008.97 / 5,096.74 MiB.
Process peak RSS through the end of each fit in the standalone run was
1,030.20 / 1,060.17 MiB. Torch counters exclude the CUDA runtime pool. On this mesh
the float32 scatter temporaries require 18.33 MiB for op 8, 31.04 MiB for op 10
and 1.25 MiB for op 11. The pool releases are stream ordered. Adding those individual
sizes to the Torch peak would double count nonconcurrent allocations.

### Numerical error across the chain

The `audit` run holds the original mesh and values fixed for 20 complete evaluations
per branch. Moving evaluations still rebuild and validate the raster. CPU and CUDA
owners and stored weights agreed exactly. Each backend computes its own field, masked
residual, cost and subsequent gradients. The CUDA loss exceeded CPU by 0.0021042
on 2,949,095.56. The maximum elementwise spread of each final gradient was zero.
The numbers below are before applying boundary conditions.

| Output | Max absolute error vs CPU | Relative L2 | Issued atomic adds |
|---|---:|---:|---:|
| Value gradient | 4.883e−4 | 4.719e−9 | 1,231,718,400 |
| Barycentric gradient | 1.788e−7 | 8.271e−8 | — |
| Simplex moments | 1.907e−6 | 5.399e−8 | 72,639,924 |
| Position gradient | 1.907e−6 | 4.579e−8 | 3,945,831 |

With identical inputs in [the isolated benchmark](../../benchmarks/interpolation.cu),
all three float32 scatters matched CPU exactly in this run. Their outputs in a complete
step inherit the upstream errors. The isolated benchmark uses another upstream field
and therefore has different update counts.

The `sample` run draws 8,192 atlas samples without replacement (seed 20261215),
uses the caller's random mask intersected with ownership and draws observations
uniformly in [0.25, 1.25). The [NumPy reference](../../tests/interpolation_reference.py)
reconstructs the first weight in the stored dtype, then uses double throughout. The
GPU cost uses the field dtype except for the squared-error sum above. The table gives
the larger absolute cost difference and relative L2 over both layouts.

| Dtype | Cost | Absolute cost difference | Value gradient | Position gradient |
|---|---|---:|---:|---:|
| float32 | Squared error | 4.948e−6 | 2.573e−8 | 7.689e−8 |
| float32 | SAMSEG | 8.556e−5 | 3.227e−8 | 1.267e−7 |
| float64 | Squared error | 0 | 9.279e−17 | 1.315e−16 |
| float64 | SAMSEG | 0 | 1.043e−16 | 2.056e−16 |

This sample avoids nearly zero evidence. For the [unfloored cost](../../examples/python/_cuda_costs.py),
a likelihood of one and evidence equal to the smallest normal give a field gradient
of −8.51e37 in float32 and −4.49e307 in float64. In the midpoint regression the vertex
difference is twice the evidence. Op 9 recovers −2 and the two position gradients
are exactly 0.5 even though the value gradients grow as −0.5 / evidence.
Zero, negative or nonfinite active evidence rejects the evaluation before backward.
Inactive observations have zero gradient. See the [real snapshot](samseg-data-term-benchmark.md#cuda-forward-precision)
for the 70 zero mixtures in native float32. These measurements do not establish an
evidence floor for CUDA op 12.

## Disk registration

The same [pilot](../../benchmarks/interpolation_steps.py) runs the Phase 2D 64² disk
with float64 positions, fixed vertex probabilities and boundary, seed 0, rate 0.1
and 100 steps. It halves invalid trials with the Adam direction held fixed. It checks
claims before launching the raster and tracks owner changes and unchanged snapped
coordinates independently. The final column includes setup retries, diagnostics
and waits in the host loop.

| Cost | Update | Spring | Data at 0 / 25 / 100 | Final total | Rejections | Stationary | Owner changes | Total increases | Mean ms |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| Squared | GD | 0 | 247.215 / 59.261 / 58.292 | 58.292 | 2942 | 67 | 1877 | 0 | 6.832 |
| Squared | Adam | 0 | 247.215 / 111.759 / 77.251 | 77.251 | 2348 | 54 | 3800 | 0 | 2.489 |
| SAMSEG | GD | 0 | 1073.226 / 725.931 / 725.931 | 725.931 | 3644 | 80 | 1748 | 0 | 5.171 |
| SAMSEG | Adam | 0 | 1073.226 / 838.375 / 838.340 | 838.340 | 3018 | 70 | 2245 | 0 | 4.226 |
| Squared | GD | 0.5 | 247.215 / 143.088 / 112.686 | 168.528 | 0 | 0 | 2373 | 0 | 1.273 |
| Squared | Adam | 0.5 | 247.215 / 140.589 / 110.793 | 168.486 | 0 | 0 | 2771 | 4 | 1.373 |
| SAMSEG | GD | 0.5 | 1073.226 / 774.591 / 733.823 | 852.003 | 0 | 0 | 3374 | 0 | 1.382 |
| SAMSEG | Adam | 0.5 | 1073.226 / 844.339 / 730.106 | 851.953 | 0 | 0 | 3557 | 0 | 1.489 |

The losses at 0, 25 and 100 agreed with a fresh CPU run to six decimal places.
The table reproduces the rejection and stationary counts in the published
Phase 2D run. The spring eliminated stalls here. Valid steps can still increase
the objective, as the squared-error Adam run shows.

**Backtracking sensitivity.** Unregularised squared-error GD also gave 2,944
rejections on one CPU thread. Capture the positions at each successful setup in
the two pilots and compare `rint(positions * 2**14)`. In repeats with 1, 4 and 14
CPU threads, the initial mesh and all 100 accepted meshes agreed on every snapped
coordinate. Continuous coordinates differed by at most 1.43e−14. Step 49 required
44 or 46 halvings. Even two 14-thread CPU runs differed here. An exact rejection
count would make a fragile regression check.

## Float64 regression limits

The [geometry tests](../../tests/test_interpolation_geometry_cuda.py) and
[value tests](../../tests/test_interpolation_vjp_cuda.py) retain their original
elementwise intervals, finiteness, exact-zero, spread and derived aggregate checks.
The [new limits](../decisions/0017-cuda-interpolation.md#phase-3d-decisions-2026-12-21)
apply to every launch on specific fixtures. For calibration, record the maximum
`Guards.rel_l2` returned by `aggregate_guards` over three runs of the 20 launches
with one CPU thread, both layouts for op 8. Use the existing 3D grid with C = 44,
the 8,192-sample atlas and the shared-vertex fan-in fixture. Measurements used the
Blackwell laptop, V100-SXM2-16GB and A100-SXM4-80GB.

| Fixture | Op | Blackwell | V100 | A100 | Added limit | Derived limit |
|---|---:|---:|---:|---:|---:|---:|
| Grid | 8 | 2.034e−16 | 2.139e−16 | 2.145e−16 | 1e−15 | 5.273e−14 |
| Grid | 10 | 6.948e−17 | 6.901e−17 | 5.080e−17 | 1e−15 | 2.427e−15 |
| Grid | 11 | 1.418e−16 | 1.516e−16 | 1.721e−16 | 1e−15 | 4.246e−14 |
| Atlas | 8 | 1.067e−16 | 1.476e−16 | 1.566e−16 | 1e−15 | 5.538e−14 |
| Atlas | 10 | 5.177e−19 | 5.712e−19 | 5.755e−19 | 1e−17 | 4.490e−16 |
| Atlas | 11 | 2.566e−17 | 6.586e−17 | 8.681e−17 | 1e−15 | 3.101e−14 |
| Fan-in | 11 | 5.775e−15 | 4.055e−15 | 4.912e−15 | 1e−13 | 1.151e−10 |

The 8,192-segment fixture's op 10 was exact in these runs. Near-total cancellation
on one segment still uses absolute intervals and spread. Its signal cannot support
a relative check. No fixture exceeded the original op 11 elementwise interval with
DFMA. These calibration measurements are empirical and specific to the named tests.

## Pool and layout controls

[The public benchmark](../../benchmarks/interpolation.cu) ran first with the default
release threshold of zero and then in another process with `--retain-pool`
(`UINT64_MAX`). Both synchronise the stop event after every variant, use the same
seeded ordering, warm up for at least five rounds and one second, and record
60 rounds. The peak used from the pool was 32,543,328 bytes in both processes
on all three GPUs. At exit the pool still reserved 0 and 33,554,432 bytes
respectively. The library never sets a pool attribute.

Float32 CUDA event median / p95 in ms, 44 channels last. Each cell gives
**default → retained**. The first three rows use the jittered 64³ Kuhn raster.

| Input and op | Blackwell | V100 | A100 |
|---|---|---|---|
| Grid 8 | 1.599 / 1.900 → 1.582 / 1.888 | 0.540 / 0.656 → 0.361 / 0.363 | 0.522 / 1.600 → 0.403 / 0.404 |
| Grid 10 | 0.252 / 0.255 → 0.161 / 0.163 | 0.283 / 2.079 → 0.087 / 0.099 | 0.186 / 1.453 → 0.069 / 0.071 |
| Grid 11 | 0.124 / 0.127 → 0.035 / 0.036 | 0.220 / 1.937 → 0.027 / 0.028 | 0.137 / 1.346 → 0.022 / 0.023 |
| Atlas 8 | 43.737 / 52.888 → 43.273 / 53.383 | 22.197 / 22.292 → 21.940 / 21.958 | 18.580 / 19.802 → 18.297 / 18.333 |
| Atlas 10 | 5.125 / 6.300 → 5.053 / 6.277 | 2.853 / 2.916 → 2.624 / 2.632 | 3.174 / 3.229 → 2.984 / 2.994 |
| Atlas 11 | 0.475 / 0.612 → 0.404 / 0.524 | 0.330 / 0.377 → 0.143 / 0.158 | 0.223 / 0.233 → 0.113 / 0.115 |

Retaining allocations largely removed the small-grid p95 spikes on the cluster.
This implicates allocation churn across waits. The comparison cannot separate driver
release and subsequent allocation costs. The laptop atlas op 8 tail persisted.
A full evaluation with one final wait has different reuse opportunities.

Float64 adult medians / p95 in ms, **channels last → first**, default pool.
Both layouts process the same number of channels. As in Phase 3C the benchmark
interprets the same random upstream buffer with two strides.

| Op | Blackwell | V100 | A100 |
|---|---|---|---|
| 7 | 18.478 / 23.240 → 17.688 / 21.888 | 28.788 / 28.910 → 8.311 / 8.334 | 3.751 / 3.757 → 3.004 / 3.010 |
| 9 | 28.197 / 33.035 → 27.961 / 34.921 | 30.323 / 30.627 → 4.189 / 4.193 | 4.914 / 4.922 → 2.359 / 2.363 |

## R6 candidate comparisons

[The controls](../../benchmarks/interpolation_controls.cu) time each alternative
against the shipped mapping on the same buffers using the same 60-round protocol.
All variants include zeroing, double scratch and narrowing where applicable.
Each output is separately compared to CPU. These are isolated event timings.
The wide op 9 uses 1,024 samples in one Kuhn cube, 8,192 channels last and the
same lane body as the public op. Changing the tree changes the result. For example
on the laptop, float64 relative L2 increased from 6.94e−16 to 3.03e−15 for 32 lanes.

In op 10 the control uses random dense barycentric gradients. The six-tetrahedron
stress case covers 256³ voxels. The shuffled cases permute IDs, weights and gradients
together. Disassembly of `ScatterMoments<double, 3>` showed repeated loads of
the three gradient components across corners on all three GPUs. The local variant
loads each once and forms all 12 products before issuing the atomics. The grouped
variant additionally combines same-owner lanes in double when at least eight
participate. The op 11 comparison tests all 12 entries for zero before the usual
per-corner checks. Sparse retains every 64th simplex of the atlas moments.

Median CUDA event times in ms. Entries for op 9 give public / 16 / 32 lanes,
op 10 gives public / local / local with grouping, and op 11 gives public /
whole-simplex test. All runs used the default pool.

| Case | Bits | Blackwell | V100 | A100 |
|---|---:|---:|---:|---:|
| 9 wide | 32 | 0.319 / 0.112 / 0.092 | 0.361 / 0.115 / 0.068 | 0.487 / 0.155 / 0.081 |
| 9 wide | 64 | 1.674 / 0.627 / 0.579 | 1.331 / 0.147 / 0.103 | 1.729 / 0.214 / 0.117 |
| 10 coarse | 32 | 85.402 / 86.083 / 14.455 | 130.540 / 129.944 / 6.482 | 141.593 / 139.442 / 6.965 |
| 10 coarse | 64 | 83.790 / 84.840 / 14.247 | 130.306 / 129.495 / 6.304 | 141.867 / 139.524 / 6.992 |
| 10 coarse shuffled | 32 | 56.295 / 56.276 / 43.856 | 109.577 / 109.536 / 82.039 | 106.635 / 106.641 / 82.934 |
| 10 coarse shuffled | 64 | 56.200 / 56.187 / 43.792 | 109.382 / 109.307 / 81.872 | 106.609 / 106.624 / 82.914 |
| 10 atlas | 32 | 5.720 / 6.327 / 5.115 | 3.061 / 3.097 / 1.984 | 3.465 / 3.489 / 1.965 |
| 10 atlas | 64 | 5.960 / 6.557 / 5.361 | 2.958 / 2.975 / 1.747 | 3.400 / 3.420 / 1.895 |
| 10 atlas shuffled | 32 | 5.719 / 5.805 / 5.762 | 16.807 / 4.841 / 4.176 | 2.068 / 2.095 / 2.094 |
| 10 atlas shuffled | 64 | 5.991 / 6.063 / 6.096 | 16.632 / 4.382 / 3.974 | 2.075 / 2.100 / 2.098 |
| 11 sparse | 32 | 0.299 / 0.255 | 0.297 / 0.237 | 0.177 / 0.146 |
| 11 sparse | 64 | 0.282 / 0.237 | 0.192 / 0.131 | 0.054 / 0.035 |
| 11 dense | 32 | 0.503 / 0.505 | 0.334 / 0.330 | 0.223 / 0.222 |
| 11 dense | 64 | 0.450 / 0.456 | 0.199 / 0.193 | 0.109 / 0.111 |

- **D6.** A wider tree helped on the small, very wide input on every GPU. The
  settings change the sum order. Keep the approved tree and sample-count rule
  pending a representative workload and an owner decision.
- **D7.** Grouping gave a 5.9× speedup on the ordered float32 coarse mesh locally
  and about 20× on both cluster GPUs. Shuffling that mesh reduced the advantage
  to about 1.3×. On the ordered atlas the grouped variant improved the median on
  all three GPUs. For the shuffled atlas, only V100 benefited substantially, with
  most of the improvement already present in the local variant. This comparison
  changes both load scheduling and product lifetimes, so it cannot isolate the
  effect of the redundant loads alone. All measured float32 geometry outputs
  matched CPU exactly. Float64 coarse cases had relative L2 below 8e−14.
- **Op 11.** The extra zero check saved less than 0.07 ms on the sparse cases.
  Dense results moved little in either direction. On A100 the float32 sparse p95
  remained 1.225 ms even with the whole-simplex test.

## Handoff to Phases 5/6

Use the complete moving evaluation as the generic reference. Include the same
geometry validity guarantees and report claim diagnostics separately. Compare the
specialised SAMSEG cost on stored samples with a fused CUDA traversal, with the
same mask, likelihoods, explicit evidence policy and final wait. Check whether
grouped op 10 still helps with real masked gradients before considering it for
dispatch. The op 9 tree, scatter kernels and library pool policy remain unchanged.
