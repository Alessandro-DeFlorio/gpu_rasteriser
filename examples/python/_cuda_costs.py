"""Detached counterparts of the two pilot costs for CUDA integration checks and timings."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def squared_error(
    field: Tensor, target: Tensor | float, mask: Tensor, axis: int, grad: Tensor
) -> Tensor:
    """Return the scalar and overwrite grad (field layout) using the active mask (*grid)."""
    import torch

    torch.sub(field, target, out=grad)
    grad.masked_fill_(~mask.unsqueeze(axis), 0)
    # Phase 2D sums squares in double even for the float32 atlas. Reuse the widened
    # copy for its squares so that only one extra volume is live.
    wide = grad.to(torch.float64, copy=True)
    return 0.5 * wide.square_().sum()


def samseg(
    field: Tensor, likelihoods: Tensor, mask: Tensor, axis: int, grad: Tensor
) -> Tensor | None:
    """Write grad only for positive finite active evidence, with no additive floor.

    field, likelihoods and grad have channel dimension axis. The validity check
    waits for the device. A rejected cost has no gradient, as in _costs.py.
    """
    import torch

    evidence = (field * likelihoods).sum(dim=axis)
    evidence.masked_fill_(~mask, 1)
    if not torch.all(torch.isfinite(evidence) & (evidence > 0)):
        return None
    torch.div(likelihoods, evidence.unsqueeze(axis), out=grad)
    grad.neg_().masked_fill_(~mask.unsqueeze(axis), 0)
    return -evidence.log().sum()
