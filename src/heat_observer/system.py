"""Semi-discrete one-dimensional heat equation and sensor diagnostics.

The observer convention used throughout the project is

``e = x_hat - x`` and ``e_dot = (A - L @ C) @ e``.

All arrays are explicitly materialized as NumPy ``float64`` values.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


Matrix = NDArray[np.float64]


@dataclass(frozen=True)
class HeatEquationSystem:
    """Second-order finite-difference model with Dirichlet boundaries.

    ``sensor_indices`` are zero-based indices into the interior state.  The two
    boundary values are fixed at zero and are not state variables.
    """

    A: Matrix
    C: Matrix
    grid: Matrix
    sensor_indices: tuple[int, ...]
    diffusivity: float
    length: float
    dx: float

    @property
    def n_states(self) -> int:
        return int(self.A.shape[0])

    @property
    def n_outputs(self) -> int:
        return int(self.C.shape[0])


@dataclass(frozen=True)
class ObservabilityDiagnostics:
    """PBH/modal observability report plus a power-matrix cross-check."""

    n_states: int
    n_outputs: int
    rank: int
    is_observable: bool
    method: str
    tolerance: float
    power_matrix_rank: int
    min_modal_visibility: float | None
    max_modal_visibility: float | None
    least_observed_eigenvalue: float | None
    unobservable_eigenvalues: tuple[float, ...]
    eigenvalues: tuple[float, ...]
    modal_visibilities: tuple[float, ...]


def build_heat_system(
    n_interior: int,
    sensor_indices: Sequence[int],
    *,
    diffusivity: float = 1.0,
    length: float = 1.0,
) -> HeatEquationSystem:
    """Discretize ``u_t = diffusivity * u_xx`` on ``(0, length)``.

    Homogeneous Dirichlet conditions are imposed at both endpoints.  The
    resulting tridiagonal generator uses the centered second derivative and
    therefore has second-order spatial accuracy.
    """

    if isinstance(n_interior, bool) or not isinstance(n_interior, int):
        raise TypeError("n_interior must be an integer")
    if n_interior < 1:
        raise ValueError("n_interior must be at least one")
    diffusivity = float(diffusivity)
    length = float(length)
    if not math.isfinite(diffusivity) or diffusivity <= 0.0:
        raise ValueError("diffusivity must be finite and positive")
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("length must be finite and positive")

    sensors = _validate_sensor_indices(n_interior, sensor_indices)
    dx = length / float(n_interior + 1)
    coefficient = diffusivity / dx**2
    A = np.diag(np.full(n_interior, -2.0 * coefficient, dtype=np.float64))
    if n_interior > 1:
        off_diagonal = np.full(n_interior - 1, coefficient, dtype=np.float64)
        A += np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
    grid = np.linspace(dx, length - dx, n_interior, dtype=np.float64)
    return HeatEquationSystem(
        A=np.asarray(A, dtype=np.float64),
        C=point_sensor_matrix(n_interior, sensors),
        grid=grid,
        sensor_indices=sensors,
        diffusivity=diffusivity,
        length=length,
        dx=dx,
    )


def point_sensor_matrix(
    n_states: int, sensor_indices: Sequence[int]
) -> Matrix:
    """Return rows of the identity corresponding to measured state nodes."""

    if isinstance(n_states, bool) or not isinstance(n_states, int):
        raise TypeError("n_states must be an integer")
    if n_states < 1:
        raise ValueError("n_states must be at least one")
    sensors = _validate_sensor_indices(n_states, sensor_indices)
    C = np.zeros((len(sensors), n_states), dtype=np.float64)
    C[np.arange(len(sensors)), np.asarray(sensors, dtype=np.int64)] = 1.0
    return C


def shifted_target(A: ArrayLike, decay_shift: float) -> Matrix:
    """Return the target generator ``A_lambda = A - decay_shift * I``."""

    matrix = _as_float_matrix(A, name="A", square=True)
    decay_shift = float(decay_shift)
    if not math.isfinite(decay_shift) or decay_shift <= 0.0:
        raise ValueError("decay_shift must be finite and positive")
    return np.asarray(
        matrix - decay_shift * np.eye(matrix.shape[0], dtype=np.float64),
        dtype=np.float64,
    )


def error_generator(A: ArrayLike, C: ArrayLike, L: ArrayLike) -> Matrix:
    """Return ``A - L @ C`` for the convention ``e = x_hat - x``.

    The observer is ``x_hat_dot = A x_hat + L (y - C x_hat)``.  Subtracting
    the plant equation gives exactly ``e_dot = (A - L C) e``.
    """

    a = _as_float_matrix(A, name="A", square=True)
    c = _as_float_matrix(C, name="C")
    gain = _as_float_matrix(L, name="L")
    n = a.shape[0]
    if c.shape[1] != n:
        raise ValueError(f"C must have {n} columns, got shape {c.shape}")
    if gain.shape != (n, c.shape[0]):
        raise ValueError(
            f"L must have shape {(n, c.shape[0])}, got {gain.shape}"
        )
    return np.asarray(a - gain @ c, dtype=np.float64)


def observability_diagnostics(
    A: ArrayLike,
    C: ArrayLike,
    *,
    tolerance: float | None = None,
) -> ObservabilityDiagnostics:
    """Diagnose finite-dimensional observability robustly.

    For symmetric ``A`` the PBH test is applied to each eigenspace.  This is
    materially more reliable for a heat operator than taking the numerical
    rank of ``[C; CA; ...]``, whose powers are severely ill-conditioned.  The
    latter is nevertheless reported after scaling ``A`` to unit 2-norm.
    """

    a = _as_float_matrix(A, name="A", square=True)
    c = _as_float_matrix(C, name="C")
    n = int(a.shape[0])
    m = int(c.shape[0])
    if c.shape[1] != n:
        raise ValueError(f"C must have {n} columns, got shape {c.shape}")

    c_scale = max(1.0, float(np.linalg.norm(c, ord=2)))
    if tolerance is None:
        tolerance = 256.0 * np.finfo(np.float64).eps * max(n, m) * c_scale
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    a_scale = max(1.0, float(np.linalg.norm(a, ord=2)))
    scaled_a = a / a_scale
    blocks = [c]
    current = c.copy()
    for _ in range(1, n):
        current = current @ scaled_a
        blocks.append(current)
    power_matrix = np.vstack(blocks)
    power_rank = int(np.linalg.matrix_rank(power_matrix, tol=tolerance))

    symmetry_tolerance = (
        256.0
        * np.finfo(np.float64).eps
        * n
        * max(1.0, float(np.linalg.norm(a, ord=2)))
    )
    if not np.allclose(a, a.T, rtol=0.0, atol=symmetry_tolerance):
        return ObservabilityDiagnostics(
            n_states=n,
            n_outputs=m,
            rank=power_rank,
            is_observable=power_rank == n,
            method="normalized observability matrix",
            tolerance=tolerance,
            power_matrix_rank=power_rank,
            min_modal_visibility=None,
            max_modal_visibility=None,
            least_observed_eigenvalue=None,
            unobservable_eigenvalues=(),
            eigenvalues=(),
            modal_visibilities=(),
        )

    eigenvalues, eigenvectors = np.linalg.eigh(a)
    eigen_scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    eigen_tolerance = (
        512.0 * np.finfo(np.float64).eps * n * eigen_scale
    )
    groups: list[tuple[int, int]] = []
    start = 0
    while start < n:
        stop = start + 1
        while (
            stop < n
            and abs(float(eigenvalues[stop] - eigenvalues[start]))
            <= eigen_tolerance
        ):
            stop += 1
        groups.append((start, stop))
        start = stop

    rank = 0
    unobservable: list[float] = []
    for start, stop in groups:
        observed_eigenspace = c @ eigenvectors[:, start:stop]
        group_rank = int(
            np.linalg.matrix_rank(observed_eigenspace, tol=tolerance)
        )
        rank += group_rank
        if group_rank < stop - start:
            unobservable.extend(float(value) for value in eigenvalues[start:stop])

    modal_matrix = c @ eigenvectors
    visibilities = np.linalg.norm(modal_matrix, axis=0)
    least_index = int(np.argmin(visibilities))
    return ObservabilityDiagnostics(
        n_states=n,
        n_outputs=m,
        rank=rank,
        is_observable=rank == n,
        method="symmetric PBH/modal test",
        tolerance=tolerance,
        power_matrix_rank=power_rank,
        min_modal_visibility=float(np.min(visibilities)),
        max_modal_visibility=float(np.max(visibilities)),
        least_observed_eigenvalue=float(eigenvalues[least_index]),
        unobservable_eigenvalues=tuple(unobservable),
        eigenvalues=tuple(float(value) for value in eigenvalues),
        modal_visibilities=tuple(float(value) for value in visibilities),
    )


def _validate_sensor_indices(
    n_states: int, sensor_indices: Sequence[int]
) -> tuple[int, ...]:
    try:
        sensors = tuple(sensor_indices)
    except TypeError as exc:
        raise TypeError("sensor_indices must be a sequence of integers") from exc
    if not sensors:
        raise ValueError("at least one point sensor is required")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in sensors):
        raise TypeError("sensor indices must be integers")
    if any(index < 0 or index >= n_states for index in sensors):
        raise ValueError("sensor index is outside the interior state")
    if len(set(sensors)) != len(sensors):
        raise ValueError("sensor indices must be unique")
    return sensors


def _as_float_matrix(
    value: ArrayLike, *, name: str, square: bool = False
) -> Matrix:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or min(array.shape, default=0) < 1:
        raise ValueError(f"{name} must be a non-empty matrix, got shape {array.shape}")
    if square and array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be square, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains a non-finite value")
    return np.asarray(array, dtype=np.float64)
