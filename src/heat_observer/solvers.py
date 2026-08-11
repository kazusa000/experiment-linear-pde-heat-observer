"""Deterministic constrained-Sylvester observer solvers.

The primal equations are

``(A - L @ C) @ P = P @ target`` and ``C @ P = C``.

They are bilinear in ``P`` and ``L``.  Set ``S = P.T`` and
``K_dual = -L.T``.  Transposition gives

``S @ (A.T + C.T @ K_dual) = target.T @ S``
``S @ C.T = C.T``.

The second equation removes the only bilinear product, leaving

``target.T @ S - S @ A.T = C.T @ K_dual``.

Thus a controller-form constrained Sylvester solver can be applied to
``(A.T, C.T, target.T)``.  A full block solve and two elimination routes are
provided so that the deterministic oracle can be cross-checked independently.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg
from scipy.optimize import linear_sum_assignment

from .system import (
    Matrix,
    ObservabilityDiagnostics,
    _as_float_matrix,
    error_generator as make_error_generator,
    observability_diagnostics,
    shifted_target,
)


FloatArray = NDArray[np.float64]
SolverMethod = Literal[
    "block_linear", "sylvester_elimination", "heat_spectral_elimination"
]


@dataclass(frozen=True)
class LinearDiagnostics:
    """Rank and backward-error information for one linear solve."""

    rows: int
    columns: int
    rank: int
    minimum_singular_value: float
    condition_number: float
    absolute_residual: float
    relative_backward_error: float


@dataclass(frozen=True)
class ConstrainedSolution:
    """Generic solution of ``target T - T A = B K, T B = B``."""

    method: str
    T: FloatArray
    K: FloatArray
    diagnostics: LinearDiagnostics


@dataclass(frozen=True)
class DeterministicObserverDiagnostics:
    """Independent primal, transform, conditioning, and spectrum checks."""

    success: bool
    message: str
    method: str
    observability: ObservabilityDiagnostics
    linear: LinearDiagnostics
    n_equations: int
    n_unknowns: int
    block_rank: int
    block_condition_proxy: float
    least_squares_residual: float
    linear_residual_fro: float
    primal_residual_fro: float
    relative_primal_residual: float
    constraint_residual_fro: float
    relative_constraint_residual: float
    transform_residual_fro: float | None
    relative_transform_residual: float | None
    inverse_residual_fro: float | None
    p_min_singular_value: float
    p_max_singular_value: float
    p_condition_2: float
    p_condition_infinity: float
    gain_fro_norm: float
    target_spectral_abscissa: float
    error_spectral_abscissa: float
    spectrum_matching_error: float
    equation_scale: float
    residual_tolerance: float


@dataclass(frozen=True)
class DeterministicObserverSolution:
    """Observer oracle in dual, primal, and transformed coordinates."""

    method: str
    target: Matrix
    S: Matrix
    K_dual: Matrix
    P: Matrix
    L: Matrix
    T_error: Matrix | None
    error_generator: Matrix
    diagnostics: DeterministicObserverDiagnostics

    @property
    def K_d(self) -> Matrix:
        """Compatibility alias for ``K_dual``."""

        return self.K_dual

    @property
    def T_e(self) -> Matrix | None:
        """Compatibility alias for ``T_error``."""

        return self.T_error

    @property
    def error_matrix(self) -> Matrix:
        """Compatibility alias for ``error_generator``."""

        return self.error_generator


def solve_block_linear(
    A: ArrayLike,
    B: ArrayLike,
    target: ArrayLike,
    *,
    rcond: float | None = None,
) -> ConstrainedSolution:
    """Solve the complete vectorized linear system for ``T`` and ``K``.

    Column-major vectorization gives a square block system with ``n**2+n*m``
    equations and unknowns.  SVD least squares deliberately returns a
    diagnostic candidate even when the system is singular or inconsistent.
    """

    a, b, target_array = _as_constrained_problem(A, B, target)
    n, m = b.shape
    identity_n = np.eye(n, dtype=np.float64)
    dynamic_t = np.kron(identity_n, target_array) - np.kron(a.T, identity_n)
    dynamic_k = -np.kron(identity_n, b)
    constraint_t = np.kron(b.T, identity_n)
    constraint_k = np.zeros((n * m, m * n), dtype=np.float64)
    coefficient_matrix = np.block(
        [[dynamic_t, dynamic_k], [constraint_t, constraint_k]]
    )
    rhs = np.concatenate(
        [np.zeros(n * n, dtype=np.float64), b.reshape(-1, order="F")]
    )
    coefficients, _, _, _ = linalg.lstsq(
        coefficient_matrix,
        rhs,
        cond=rcond,
        lapack_driver="gelsd",
    )
    split = n * n
    transform = coefficients[:split].reshape((n, n), order="F")
    gain = coefficients[split:].reshape((m, n), order="F")
    return ConstrainedSolution(
        method="block_linear",
        T=np.asarray(transform, dtype=np.float64),
        K=np.asarray(gain, dtype=np.float64),
        diagnostics=_linear_diagnostics(coefficient_matrix, rhs, coefficients),
    )


def solve_sylvester_elimination(
    A: ArrayLike,
    B: ArrayLike,
    target: ArrayLike,
    *,
    rcond: float | None = None,
) -> ConstrainedSolution:
    """Eliminate ``T`` using SciPy's Schur-based Sylvester solver.

    A Sylvester response is computed for every standard-basis coefficient of
    ``K``.  The normalization ``T B = B`` then gives a much smaller ``nm`` by
    ``nm`` least-squares problem.
    """

    a, b, target_array = _as_constrained_problem(A, B, target)
    n, m = b.shape
    basis_matrices: list[FloatArray] = []
    responses: list[FloatArray] = []
    constraint_columns: list[FloatArray] = []
    for column in range(n):
        for row in range(m):
            basis = np.zeros((m, n), dtype=np.float64)
            basis[row, column] = 1.0
            response = linalg.solve_sylvester(
                target_array, -a, b @ basis
            )
            response = np.asarray(response, dtype=np.float64)
            basis_matrices.append(basis)
            responses.append(response)
            constraint_columns.append((response @ b).reshape(-1, order="F"))

    coefficient_matrix = np.column_stack(constraint_columns)
    rhs = b.reshape(-1, order="F")
    coefficients, _, _, _ = linalg.lstsq(
        coefficient_matrix, rhs, cond=rcond, lapack_driver="gelsd"
    )
    transform = np.zeros((n, n), dtype=np.float64)
    gain = np.zeros((m, n), dtype=np.float64)
    for coefficient, basis, response in zip(
        coefficients, basis_matrices, responses
    ):
        transform += float(coefficient) * response
        gain += float(coefficient) * basis
    return ConstrainedSolution(
        method="sylvester_elimination",
        T=transform,
        K=gain,
        diagnostics=_linear_diagnostics(coefficient_matrix, rhs, coefficients),
    )


def solve_heat_spectral_elimination(
    A: ArrayLike,
    B: ArrayLike,
    target: ArrayLike,
    *,
    rcond: float | None = None,
) -> ConstrainedSolution:
    """Heat-specialized elimination in the shared symmetric eigenbasis.

    For ``target = A - lambda I`` the two matrices have the same orthonormal
    eigenvectors.  In that basis each Sylvester response is obtained by scalar
    division.  This route is algebraically independent of both the full block
    system and SciPy's Schur-based ``solve_sylvester`` implementation.
    """

    a, b, target_array = _as_constrained_problem(A, B, target)
    n, m = b.shape
    scale = max(
        1.0,
        float(linalg.norm(a, ord=2)),
        float(linalg.norm(target_array, ord=2)),
    )
    tolerance = 512.0 * np.finfo(np.float64).eps * n * scale
    if not np.allclose(a, a.T, rtol=0.0, atol=tolerance):
        raise ValueError("heat spectral elimination requires symmetric A")
    if not np.allclose(target_array, target_array.T, rtol=0.0, atol=tolerance):
        raise ValueError("heat spectral elimination requires symmetric target")

    eigenvalues, eigenvectors = linalg.eigh(a)
    target_modal = eigenvectors.T @ target_array @ eigenvectors
    target_diagonal = np.diag(target_modal)
    off_diagonal = target_modal - np.diag(target_diagonal)
    if float(linalg.norm(off_diagonal, ord="fro")) > tolerance:
        raise ValueError("A and target do not share the heat eigenbasis")
    denominators = target_diagonal[:, None] - eigenvalues[None, :]
    separation = float(np.min(np.abs(denominators)))
    if separation <= tolerance:
        raise ValueError(
            "Sylvester operator is singular: target and A spectra overlap"
        )

    basis_matrices: list[FloatArray] = []
    responses: list[FloatArray] = []
    constraint_columns: list[FloatArray] = []
    for column in range(n):
        for row in range(m):
            basis = np.zeros((m, n), dtype=np.float64)
            basis[row, column] = 1.0
            rhs_modal = eigenvectors.T @ (b @ basis) @ eigenvectors
            response_modal = rhs_modal / denominators
            response = np.asarray(
                eigenvectors @ response_modal @ eigenvectors.T,
                dtype=np.float64,
            )
            basis_matrices.append(basis)
            responses.append(response)
            constraint_columns.append((response @ b).reshape(-1, order="F"))

    coefficient_matrix = np.column_stack(constraint_columns)
    rhs = b.reshape(-1, order="F")
    coefficients, _, _, _ = linalg.lstsq(
        coefficient_matrix, rhs, cond=rcond, lapack_driver="gelsd"
    )
    transform = np.zeros((n, n), dtype=np.float64)
    gain = np.zeros((m, n), dtype=np.float64)
    for coefficient, basis, response in zip(
        coefficients, basis_matrices, responses
    ):
        transform += float(coefficient) * response
        gain += float(coefficient) * basis
    return ConstrainedSolution(
        method="heat_spectral_elimination",
        T=transform,
        K=gain,
        diagnostics=_linear_diagnostics(coefficient_matrix, rhs, coefficients),
    )


def solve_deterministic_observer(
    A: ArrayLike,
    C: ArrayLike,
    decay_shift: float,
    *,
    method: SolverMethod = "sylvester_elimination",
    rcond: float | None = None,
    residual_tolerance: float = 1.0e-9,
) -> DeterministicObserverSolution:
    """Design and verify an observer with target ``A - decay_shift I``."""

    a = _as_float_matrix(A, name="A", square=True)
    c = _as_float_matrix(C, name="C")
    n = int(a.shape[0])
    if c.shape[1] != n:
        raise ValueError(f"C must have {n} columns, got shape {c.shape}")
    residual_tolerance = float(residual_tolerance)
    if not math.isfinite(residual_tolerance) or residual_tolerance <= 0.0:
        raise ValueError("residual_tolerance must be finite and positive")
    if rcond is not None and (not math.isfinite(float(rcond)) or float(rcond) <= 0.0):
        raise ValueError("rcond must be finite and positive")

    target = shifted_target(a, decay_shift)
    solvers = {
        "block_linear": solve_block_linear,
        "sylvester_elimination": solve_sylvester_elimination,
        "heat_spectral_elimination": solve_heat_spectral_elimination,
    }
    try:
        solver = solvers[method]
    except KeyError as exc:
        raise ValueError(f"unknown deterministic method {method!r}") from exc
    dual = solver(a.T, c.T, target.T, rcond=rcond)
    return _observer_from_dual(
        a,
        c,
        target,
        dual,
        residual_tolerance=residual_tolerance,
    )


def solve_constrained_dual_sylvester(
    A: ArrayLike,
    C: ArrayLike,
    decay_shift: float,
    *,
    method: SolverMethod = "sylvester_elimination",
    rcond: float | None = None,
    residual_tolerance: float = 1.0e-9,
) -> DeterministicObserverSolution:
    """Explicit alias for :func:`solve_deterministic_observer`."""

    return solve_deterministic_observer(
        A,
        C,
        decay_shift,
        method=method,
        rcond=rcond,
        residual_tolerance=residual_tolerance,
    )


def solve_observer_block_linear(
    A: ArrayLike, C: ArrayLike, decay_shift: float, **kwargs: object
) -> DeterministicObserverSolution:
    """Observer convenience wrapper for the full block method."""

    return solve_deterministic_observer(
        A, C, decay_shift, method="block_linear", **kwargs
    )


def solve_observer_sylvester_elimination(
    A: ArrayLike, C: ArrayLike, decay_shift: float, **kwargs: object
) -> DeterministicObserverSolution:
    """Observer convenience wrapper for Schur-based elimination."""

    return solve_deterministic_observer(
        A, C, decay_shift, method="sylvester_elimination", **kwargs
    )


def solve_observer_heat_spectral_elimination(
    A: ArrayLike, C: ArrayLike, decay_shift: float, **kwargs: object
) -> DeterministicObserverSolution:
    """Observer convenience wrapper for heat spectral elimination."""

    return solve_deterministic_observer(
        A, C, decay_shift, method="heat_spectral_elimination", **kwargs
    )


def _as_constrained_problem(
    A: ArrayLike, B: ArrayLike, target: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    a = _as_float_matrix(A, name="A", square=True)
    b = _as_float_matrix(B, name="B")
    target_array = _as_float_matrix(target, name="target", square=True)
    n = a.shape[0]
    if target_array.shape != (n, n):
        raise ValueError(f"target must have shape {(n, n)}, got {target_array.shape}")
    if b.shape[0] != n:
        raise ValueError(f"B must have {n} rows, got shape {b.shape}")
    return a, b, target_array


def _linear_diagnostics(
    matrix: FloatArray, rhs: FloatArray, solution: FloatArray
) -> LinearDiagnostics:
    singular_values = linalg.svdvals(matrix)
    rank = int(np.linalg.matrix_rank(matrix))
    residual = matrix @ solution - rhs
    absolute_residual = float(linalg.norm(residual))
    denominator = float(
        linalg.norm(matrix) * linalg.norm(solution) + linalg.norm(rhs)
    )
    backward_error = absolute_residual / max(
        denominator, np.finfo(np.float64).tiny
    )
    minimum_singular = float(singular_values[-1]) if singular_values.size else 0.0
    condition = (
        float(singular_values[0] / singular_values[-1])
        if singular_values.size and singular_values[-1] > 0.0
        else float("inf")
    )
    return LinearDiagnostics(
        rows=int(matrix.shape[0]),
        columns=int(matrix.shape[1]),
        rank=rank,
        minimum_singular_value=minimum_singular,
        condition_number=condition,
        absolute_residual=absolute_residual,
        relative_backward_error=backward_error,
    )


def _observer_from_dual(
    A: FloatArray,
    C: FloatArray,
    target: FloatArray,
    dual: ConstrainedSolution,
    *,
    residual_tolerance: float,
) -> DeterministicObserverSolution:
    n = A.shape[0]
    S = np.asarray(dual.T, dtype=np.float64)
    K_dual = np.asarray(dual.K, dtype=np.float64)
    P = np.asarray(S.T, dtype=np.float64)
    L = np.asarray(-K_dual.T, dtype=np.float64)
    generator = make_error_generator(A, C, L)
    singular_values = linalg.svdvals(P)
    sigma_min = float(singular_values[-1])
    sigma_max = float(singular_values[0])
    invertibility_tolerance = (
        512.0 * np.finfo(np.float64).eps * n * max(1.0, sigma_max)
    )
    T_error: FloatArray | None
    if sigma_min <= invertibility_tolerance:
        T_error = None
    else:
        T_error = linalg.solve(P, np.eye(n, dtype=np.float64))

    linear_residual = target.T @ S - S @ A.T - C.T @ K_dual
    primal_residual = generator @ P - P @ target
    constraint_residual = C @ P - C
    equation_scale = max(
        1.0,
        float(linalg.norm(A, ord=2)),
        float(linalg.norm(target, ord=2)),
    )
    primal_scale = (
        float(linalg.norm(generator, ord=2) * linalg.norm(P, ord="fro"))
        + float(linalg.norm(P, ord="fro") * linalg.norm(target, ord=2))
    )
    constraint_scale = float(linalg.norm(C, ord="fro"))
    primal_fro = float(linalg.norm(primal_residual, ord="fro"))
    constraint_fro = float(linalg.norm(constraint_residual, ord="fro"))
    relative_primal = primal_fro / max(primal_scale, np.finfo(np.float64).tiny)
    relative_constraint = constraint_fro / max(
        constraint_scale, np.finfo(np.float64).tiny
    )

    transform_fro: float | None = None
    relative_transform: float | None = None
    inverse_fro: float | None = None
    condition_infinity = float("inf")
    if T_error is not None:
        transform_residual = T_error @ generator - target @ T_error
        transform_fro = float(linalg.norm(transform_residual, ord="fro"))
        transform_scale = (
            float(linalg.norm(T_error, ord="fro") * linalg.norm(generator, ord=2))
            + float(linalg.norm(target, ord=2) * linalg.norm(T_error, ord="fro"))
        )
        relative_transform = transform_fro / max(
            transform_scale, np.finfo(np.float64).tiny
        )
        inverse_fro = float(
            linalg.norm(T_error @ P - np.eye(n, dtype=np.float64), ord="fro")
        )
        condition_infinity = float(
            linalg.norm(P, ord=np.inf) * linalg.norm(T_error, ord=np.inf)
        )

    observability = observability_diagnostics(A, C)
    target_spectrum = linalg.eigvals(target)
    error_spectrum = linalg.eigvals(generator)
    costs = np.abs(error_spectrum[:, None] - target_spectrum[None, :])
    rows, columns = linear_sum_assignment(costs)
    spectrum_error = float(np.max(costs[rows, columns], initial=0.0))
    full_rank = dual.diagnostics.rank == dual.diagnostics.columns
    residuals_pass = (
        relative_primal <= residual_tolerance
        and relative_constraint <= residual_tolerance
        and relative_transform is not None
        and relative_transform <= residual_tolerance
        and inverse_fro is not None
        and inverse_fro <= residual_tolerance
    )
    success = (
        observability.is_observable
        and full_rank
        and T_error is not None
        and residuals_pass
    )
    failures: list[str] = []
    if not observability.is_observable:
        failures.append("(A, C) is not observable")
    if not full_rank:
        failures.append("linear coefficient system is rank deficient")
    if T_error is None:
        failures.append("P is numerically singular")
    if not residuals_pass:
        failures.append("verification residual exceeds tolerance")

    diagnostics = DeterministicObserverDiagnostics(
        success=success,
        message=(
            "deterministic observer verified" if success else "; ".join(failures)
        ),
        method=dual.method,
        observability=observability,
        linear=dual.diagnostics,
        n_equations=dual.diagnostics.rows,
        n_unknowns=dual.diagnostics.columns,
        block_rank=dual.diagnostics.rank,
        block_condition_proxy=dual.diagnostics.condition_number,
        least_squares_residual=dual.diagnostics.absolute_residual,
        linear_residual_fro=float(linalg.norm(linear_residual, ord="fro")),
        primal_residual_fro=primal_fro,
        relative_primal_residual=relative_primal,
        constraint_residual_fro=constraint_fro,
        relative_constraint_residual=relative_constraint,
        transform_residual_fro=transform_fro,
        relative_transform_residual=relative_transform,
        inverse_residual_fro=inverse_fro,
        p_min_singular_value=sigma_min,
        p_max_singular_value=sigma_max,
        p_condition_2=(float("inf") if sigma_min == 0.0 else sigma_max / sigma_min),
        p_condition_infinity=condition_infinity,
        gain_fro_norm=float(linalg.norm(L, ord="fro")),
        target_spectral_abscissa=float(np.max(target_spectrum.real)),
        error_spectral_abscissa=float(np.max(error_spectrum.real)),
        spectrum_matching_error=spectrum_error,
        equation_scale=equation_scale,
        residual_tolerance=residual_tolerance,
    )
    return DeterministicObserverSolution(
        method=dual.method,
        target=target,
        S=S,
        K_dual=K_dual,
        P=P,
        L=L,
        T_error=T_error,
        error_generator=generator,
        diagnostics=diagnostics,
    )
