# 0015 — Differentiable interpolation on CPU

Status: accepted for Phase 2 (2026-12-15). The zero-gradient shortcut is provisional.
This extends [ADR 0009](0009-op-inventory-and-rasterize-api.md) and
[ADR 0010](0010-dimension-generic-rasteriser.md). It covers the generic CPU path.
[ADR 0017](0017-cuda-interpolation.md) records the subsequent CUDA precision and
validation decisions and the host overlap checks on both backends.

## Interface

Keep the five operations independently callable. A caller can reuse a raster, evaluate
several objectives on the same field, omit either derivative or supply a reduced
barycentric gradient directly. Costs, masks, constraints and parametrisations belong
to the caller. See the [derivation](../knowledge/samseg-math.md#differentiable-interpolation).

Here `ids` denotes the argument `simplex_id`, G its shape, N the vertex count, S the
simplex count and C the channel count. All five top-level Python functions take
keyword-only `out=None` and `stream=None`. CPU calls ignore the stream.

| Python call | Output |
|---|---|
| `interpolate(ids, bary, simplices, values, *, channel_axis=-1)` | field |
| `interpolate_vjp_values(ids, bary, simplices, grad_field, *, num_vertices, channel_axis=-1)` | (N, C) |
| `interpolate_vjp_bary(ids, simplices, values, grad_field, *, channel_axis=-1)` | (*G, D) |
| `simplex_moments(setup, ids, bary, grad_bary)` | (S, D+1, D) |
| `vertex_grad(setup, simplices, moments, *, num_vertices)` | (N, D) |

- Infer D from connectivity or setup. G has rank 1 through D, so slices and gathered
  samples retain their mesh dimension. Barycentrics and their gradients are (*G, D).
- `channel_axis=-1` means (*G, C) and `0` means (C, *G) for fields and their gradients.
  These are the only choices. Vertex values and their gradients stay (N, C). Keep the
  channel dimension for C = 0 and C = 1. All arrays are C-contiguous.
- Require `num_vertices` even with `out=`. Empty connectivity and trailing unused vertices
  make inference from indices unreliable.
- C++ uses a flat sample count and 64-bit indexing. Retain setup in op 10. A future
  dense-grid overload can take an explicit grid shape with a full-raster contract.
  Neither the number of samples nor their rank establishes their original grid positions.
- Follow the no-copy, output reuse and detached tensor contracts of ADRs 0008–0012.
  Only CPU arrays are supported for these operations during Phase 2.
  Compatible mixed CPU inputs are allowed. Op 7 allocates like `values`. Ops 8 and 9
  allocate like `grad_field`, their common real input, for NumPy and torch. Ops 10 and
  11 follow the same upstream-cotangent rule, allocating like `grad_bary` and `moments`
  respectively, after rejecting `requires_grad` and CUDA arrays across all inputs
  (including every field of `setup`). Explicit `out=` selects the destination,
  including for other DLPack arrays.

In C++ op 7 is `tetvox::cpu::interpolate(simplex_id, bary, connectivity, values,
num_samples, num_channels, layout, field)`. Use `ConnectivityView<D>{simplices,
num_vertices, num_simplices}` without a dummy positions array and `ChannelLayout::last`
or `ChannelLayout::first`. The shared procedures `reconstruct_barycentrics` and
`interpolate_channel` operate on a sample and one channel, independently of storage layout.

**Phase 2B decisions (2026-12-16).** Keep the C++ array arguments in Python order, as in
op 7. Both calls in `tetvox::cpu` take the vertex count from `ConnectivityView<D>`.

```cpp
interpolate_vjp_values(simplex_id, bary, connectivity, grad_field,
                       num_samples, num_channels, layout, grad_values);
interpolate_vjp_bary(simplex_id, connectivity, values, grad_field,
                     num_samples, num_channels, layout, grad_bary);
```

**Phase 2C decisions (2026-12-16).** Keep the C++ arguments in Python order. Op 10
takes `num_simplices` and `status` through `SimplexSetupView<T, D>`. Op 11 takes
`SimplexSetupView<T, D>` and `ConnectivityView<D>`, requiring their simplex counts to
agree.

```cpp
simplex_moments(setup, simplex_id, bary, grad_bary, num_samples, moments);
vertex_grad(setup, connectivity, moments, grad_positions);
```

Expose two `TETVOX_HD` procedures in `tetvox/interpolation.hpp` so all corners
share the inverse. `tetvox::simplex_inverse` takes the full normals record and
forms `A_inv[m][d] = double(normals[m+1][d]) * double(bary_scale)` once per
`ok` simplex. `tetvox::corner_position_grad` evaluates the position-gradient
contribution `-m @ A_inv` in double for one corner moment row.

## Arithmetic and validity

Use the supplied ownership and weights throughout. The derivative holds ownership fixed
and treats snapping as the identity at the snapped geometry, including the selected
owner's slope on a face. Op 10 sums geometry-free moments. Only op 11 applies the
inverse transpose using normals and scale from the same setup.

- Use the call's dtype (float32 or float64) for all public real arrays, including moments.
  Sum the stored weights in increasing local index order in that dtype, then subtract
  the sum from one. Preserve small negative results without clamping or renormalisation.
- On CPU widen operands to double before products, differences, normal scaling and sums.
  Round to the public dtype at each operation's output. This supplies an accuracy baseline
  for later comparisons. The NumPy forward helper with float32 inputs performs float32
  arithmetic, so its last bits can differ.
- Ignore unowned samples before gathers. For backward, provisionally skip a sample when
  its entire upstream vector (`grad_field[i]` in ops 8–9, `grad_bary[i]` in op 10) is
  exactly zero, even if a skipped operand is nonfinite; in op 11 skip a corner row when
  all `D` components of `moments[s, j]` are zero. Otherwise use ordinary floating-point
  arithmetic. Revisit the masking semantics and cost of this shortcut in
  [R5](../research/briefs/R5-interpolation-efficiency.md).
- Validate counts, size products, layouts, every supplied connectivity index (across all
  `S` rows, including skipped simplices) and owner ranges before writes or any
  empty/zero-gradient shortcut, including for empty outputs. Op 10 unconditionally
  rejects owners naming skipped simplices in its pre-pass, even when `grad_bary[i]` is
  zero. Op 11 checks `connectivity.num_simplices == setup.num_simplices` and skips
  non-`ok` records before reading their geometry or moments. The caller supplies matching
  state from one forward pass and disjoint output storage. No box or barycentric range
  check is made on sampled arrays.
- Overwrite every output, including zeros for unowned samples, unused vertices and
  empty or skipped simplex rows. Reusing an output never accumulates into prior contents.

## CPU baseline

Use OpenMP over samples for ops 7–10 and simplices for op 11, with serial execution
when OpenMP is unavailable. For scatters use relaxed atomic additions to zeroed double
storage, directly in double outputs or in one output-sized double buffer for float32.
When a reduction has zero inputs (`num_samples == 0` in ops 8 and 10, or
`num_simplices == 0` in op 11), validate the `double` buffer byte size against
`PTRDIFF_MAX`, connectivity, owners and counts as usual, then write zeros directly to
the output without allocating that buffer.
Parallel sums can vary in their last bits. Measure errors, storage and timings before
choosing future optimisations. No speedup is assumed.

For CPU VJP comparisons, scale the tolerance by each reduction's length and sum of
absolute contributions ($\gamma_{k+1}$ for ops 8–10, $\gamma_{D k_v + 2}$ for op 11 with
$k_v$ `ok` incident corners at vertex $v$), then account for the final cast to the public
dtype. Keep exact checks for the zero-vector rule, poisoned skipped records and
deliberately constructed rounding cases.
See the [bounds and measurements](../knowledge/snapping-and-interpolation-error.md#native-cpu-interpolation-gradients-phase-2b).
