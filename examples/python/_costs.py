"""Two field costs for the NumPy reference. Neither needs the mesh or raster.

The caller supplies a float64 field (*grid, C) and a boolean mask (*grid) of active, owned
samples. Each cost sums over that mask and returns a gradient shaped like the field, zero
elsewhere. A rejected evaluation returns (+inf, None).
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

Field = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]


class FieldCost(Protocol):
    """Any object with this method can supply the upstream gradient to the pilot."""

    def value_and_grad(self, field: Field, mask: Mask) -> tuple[float, Field | None]:
        """Return the summed cost and its derivative with respect to the field."""
        ...


@dataclass(frozen=True)
class SamsegDataTerm:
    """Negative log-likelihood with fixed class likelihoods (*grid, C), equations.pdf §2."""

    likelihoods: Field

    def value_and_grad(self, field: Field, mask: Mask) -> tuple[float, Field | None]:
        """Evaluate -log(l . field) and its field derivative only at active samples."""
        likelihoods = self.likelihoods[mask]
        mixture = (likelihoods * field[mask]).sum(axis=-1)
        if not np.all(np.isfinite(mixture) & (mixture > 0)):
            return np.inf, None
        grad = np.zeros_like(field)
        grad[mask] = -likelihoods / mixture[:, None]
        return -float(np.log(mixture).sum()), grad


@dataclass(frozen=True)
class SquaredError:
    """Half the sum of squared differences from a target field (*grid, C)."""

    target: Field

    def value_and_grad(self, field: Field, mask: Mask) -> tuple[float, Field]:
        """Evaluate the half-squared error and its field derivative at active samples."""
        residual = field[mask] - self.target[mask]
        grad = np.zeros_like(field)
        grad[mask] = residual
        return 0.5 * float(np.sum(residual**2)), grad
