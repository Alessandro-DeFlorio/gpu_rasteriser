# 0014 — CUDA ownership precondition

Status: **proposed for owner review** (2026-12-15).

[ADR 0012](0012-cuda-backend-contract.md) extends the unspecified result for multiple claims
in [ADR 0008](0008-rasteriser-sub-decisions.md) to CUDA. CPU stores use relaxed atomics.
K3 uses ordinary stores, so concurrent writes to the same output race.

## Proposed clarification

CUDA `locate` and `rasterize` require **at most one claim per voxel centre** after snapping and
skipping. Holes are allowed. Multiple claims are unsupported, with no guarantee of a winner,
consistent IDs and weights, or CPU/GPU parity. The caller can check `count_claims` directly
on the setup before requesting owners. Keep the CPU semantics of ADR 0008 unchanged.
