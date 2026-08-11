"""Initial-condition construction and exact linear error propagation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class InitialError:
    name: str
    kind: str
    seed: int | None
    values: FloatArray
    modal_index: int | None
    modal_eigenvalue: float | None
    modal_visibility: float | None


@dataclass(frozen=True)
class TrajectoryResult:
    times: FloatArray
    states: FloatArray
    physical_norms: FloatArray
    initial_norm: float
    final_norm: float
    maximum_norm: float
    maximum_amplification: float
    integrated_error: float
    late_log_decay_slope: float
    finite: bool


def _physical_normalize(vector: FloatArray, dx: float) -> FloatArray:
    norm = math.sqrt(float(dx)) * float(linalg.norm(vector))
    if not math.isfinite(norm) or norm <= np.finfo(np.float64).tiny:
        raise ValueError("cannot normalize a zero or non-finite initial error")
    return np.asarray(vector / norm, dtype=np.float64)


def build_initial_errors(
    A: ArrayLike,
    C: ArrayLike,
    dx: float,
    random_seeds: Iterable[int],
) -> list[InitialError]:
    """Return slow-mode, weakest-observed-mode, and seeded random errors.

    Every vector has unit discrete physical norm ``sqrt(dx) * ||e||_2``.
    """

    system = np.asarray(A, dtype=np.float64)
    observation = np.asarray(C, dtype=np.float64)
    if system.ndim != 2 or system.shape[0] != system.shape[1]:
        raise ValueError("A must be square")
    n = system.shape[0]
    if observation.ndim != 2 or observation.shape[1] != n:
        raise ValueError("C must have n columns")
    dx_value = float(dx)
    if not math.isfinite(dx_value) or dx_value <= 0.0:
        raise ValueError("dx must be finite and positive")

    eigenvalues, eigenvectors = linalg.eigh(system)
    visibilities = np.asarray(
        [linalg.norm(observation @ eigenvectors[:, index]) for index in range(n)],
        dtype=np.float64,
    )
    slow_index = int(np.argmax(eigenvalues))
    weak_index = int(np.argmin(visibilities))
    errors = [
        InitialError(
            name="slow_mode",
            kind="slow_mode",
            seed=None,
            values=_physical_normalize(eigenvectors[:, slow_index], dx_value),
            modal_index=slow_index,
            modal_eigenvalue=float(eigenvalues[slow_index]),
            modal_visibility=float(visibilities[slow_index]),
        ),
        InitialError(
            name="weakest_observed_mode",
            kind="weakest_observed_mode",
            seed=None,
            values=_physical_normalize(eigenvectors[:, weak_index], dx_value),
            modal_index=weak_index,
            modal_eigenvalue=float(eigenvalues[weak_index]),
            modal_visibility=float(visibilities[weak_index]),
        ),
    ]
    for raw_seed in random_seeds:
        seed = int(raw_seed)
        rng = np.random.default_rng(seed)
        values = _physical_normalize(rng.standard_normal(n, dtype=np.float64), dx_value)
        errors.append(
            InitialError(
                name=f"random_{seed}",
                kind="random",
                seed=seed,
                values=values,
                modal_index=None,
                modal_eigenvalue=None,
                modal_visibility=None,
            )
        )
    return errors


def simulate_error(
    generator: ArrayLike,
    initial_error: ArrayLike,
    times: ArrayLike,
    dx: float,
) -> TrajectoryResult:
    """Propagate a constant linear generator with SciPy's matrix exponential."""

    matrix = np.asarray(generator, dtype=np.float64)
    initial = np.asarray(initial_error, dtype=np.float64).reshape(-1)
    time_values = np.asarray(times, dtype=np.float64).reshape(-1)
    n = matrix.shape[0]
    if matrix.shape != (n, n) or initial.shape != (n,):
        raise ValueError("generator and initial_error dimensions do not match")
    if time_values.size < 2 or not np.all(np.isfinite(time_values)):
        raise ValueError("times must contain at least two finite values")
    if not np.all(np.diff(time_values) > 0.0) or time_values[0] != 0.0:
        raise ValueError("times must be strictly increasing and start at zero")
    dx_value = float(dx)
    if not math.isfinite(dx_value) or dx_value <= 0.0:
        raise ValueError("dx must be finite and positive")

    eigenvalues, eigenvectors = linalg.eig(matrix)
    modal_initial = linalg.solve(eigenvectors, initial)
    exponentials = np.exp(time_values[:, None] * eigenvalues[None, :])
    complex_states = (eigenvectors @ (exponentials * modal_initial).T).T
    imaginary_scale = float(np.max(np.abs(complex_states.imag), initial=0.0))
    real_scale = max(float(np.max(np.abs(complex_states.real), initial=0.0)), 1.0)
    if imaginary_scale > 1.0e-10 * real_scale:
        raise RuntimeError("eigendecomposition propagation produced a non-negligible imaginary part")
    states = np.asarray(complex_states.real, dtype=np.float64)
    norms = math.sqrt(dx_value) * linalg.norm(states, axis=1)
    finite = bool(np.all(np.isfinite(states)) and np.all(np.isfinite(norms)))
    initial_norm = float(norms[0])
    final_norm = float(norms[-1])
    maximum_norm = float(np.max(norms))
    integrated_error = float(np.trapz(norms, time_values))
    resolution_floor = max(initial_norm * 1.0e-12, np.finfo(np.float64).tiny)
    resolved_indices = np.flatnonzero(norms > resolution_floor)
    if resolved_indices.size >= 3:
        fit_indices = resolved_indices[resolved_indices.size // 2 :]
        if fit_indices.size < 3:
            fit_indices = resolved_indices
        slope = float(
            np.polyfit(time_values[fit_indices], np.log(norms[fit_indices]), deg=1)[0]
        )
    else:
        slope = math.nan
    return TrajectoryResult(
        times=time_values,
        states=states,
        physical_norms=np.asarray(norms, dtype=np.float64),
        initial_norm=initial_norm,
        final_norm=final_norm,
        maximum_norm=maximum_norm,
        maximum_amplification=maximum_norm / max(initial_norm, np.finfo(np.float64).tiny),
        integrated_error=integrated_error,
        late_log_decay_slope=slope,
        finite=finite,
    )
