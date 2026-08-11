"""Residual, spectrum, invertibility, and oracle-comparison metrics."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg
from scipy.optimize import linear_sum_assignment

FloatArray = NDArray[np.float64]
EvaluationMode = Literal["deterministic", "training"]


def _invalid_metrics(reason: str) -> dict[str, Any]:
    scalar_names = [
        "normalized_dual_dynamics_residual",
        "normalized_primal_dynamics_residual",
        "normalized_constraint_residual",
        "normalized_transform_residual",
        "inverse_residual_frobenius",
        "p_minimum_singular_value",
        "p_maximum_singular_value",
        "p_condition_number",
        "p_determinant",
        "t_error_minimum_singular_value",
        "t_error_maximum_singular_value",
        "t_error_condition_number",
        "observer_gain_frobenius",
        "system_spectral_abscissa",
        "target_spectral_abscissa",
        "error_spectral_abscissa",
        "achieved_decay_shift",
        "achieved_decay_shift_fraction",
        "spectrum_matching_error",
        "oracle_p_relative_error",
        "oracle_l_relative_error",
    ]
    return {
        "success": False,
        "failure_reasons": reason,
        "finite": False,
        **{name: math.nan for name in scalar_names},
        "target_spectrum": [],
        "error_spectrum": [],
    }


def relative_error(actual: ArrayLike, expected: ArrayLike) -> float:
    actual_array = np.asarray(actual, dtype=np.float64)
    expected_array = np.asarray(expected, dtype=np.float64)
    denominator = max(
        float(linalg.norm(expected_array, ord="fro")), np.finfo(np.float64).tiny
    )
    return float(linalg.norm(actual_array - expected_array, ord="fro") / denominator)


def spectrum_matching_error(actual: ArrayLike, expected: ArrayLike) -> float:
    actual_values = np.asarray(actual, dtype=np.complex128).reshape(-1)
    expected_values = np.asarray(expected, dtype=np.complex128).reshape(-1)
    if actual_values.size != expected_values.size:
        raise ValueError("spectra must contain the same number of eigenvalues")
    costs = np.abs(actual_values[:, None] - expected_values[None, :])
    rows, columns = linear_sum_assignment(costs)
    return float(np.max(costs[rows, columns], initial=0.0))


def encoded_spectrum(matrix: ArrayLike) -> list[dict[str, float]]:
    values = linalg.eigvals(np.asarray(matrix, dtype=np.float64))
    ordered = sorted(values, key=lambda value: (float(value.real), float(value.imag)))
    return [{"real": float(value.real), "imag": float(value.imag)} for value in ordered]


def evaluate_observer(
    A: ArrayLike,
    C: ArrayLike,
    target: ArrayLike,
    P: ArrayLike,
    L: ArrayLike,
    T_error: ArrayLike,
    decay_shift: float,
    thresholds: dict[str, float],
    *,
    mode: EvaluationMode,
    oracle: tuple[ArrayLike, ArrayLike] | None = None,
) -> dict[str, Any]:
    """Evaluate one observer without assuming how it was obtained."""

    system = np.asarray(A, dtype=np.float64)
    observation = np.asarray(C, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    transform_p = np.asarray(P, dtype=np.float64)
    gain = np.asarray(L, dtype=np.float64)
    transform_error = np.asarray(T_error, dtype=np.float64)
    n = system.shape[0]
    if system.shape != (n, n) or target_array.shape != (n, n):
        raise ValueError("A and target must be equally sized square matrices")
    if observation.ndim != 2 or observation.shape[1] != n:
        raise ValueError("C must have n columns")
    if transform_p.shape != (n, n) or transform_error.shape != (n, n):
        raise ValueError("P and T_error must have shape (n, n)")
    if gain.shape != (n, observation.shape[0]):
        raise ValueError("L must have shape (n, m)")
    if not all(
        np.all(np.isfinite(value))
        for value in (
            system,
            observation,
            target_array,
            transform_p,
            gain,
            transform_error,
        )
    ):
        return _invalid_metrics("non_finite")

    S = transform_p.T
    K_dual = -gain.T
    generator = system - gain @ observation
    dual_residual = S @ system.T + observation.T @ K_dual - target_array.T @ S
    primal_residual = generator @ transform_p - transform_p @ target_array
    constraint_residual = observation @ transform_p - observation
    transform_residual = transform_error @ generator - target_array @ transform_error
    inverse_residual = transform_error @ transform_p - np.eye(n, dtype=np.float64)
    tiny = np.finfo(np.float64).tiny

    dual_scale = (
        linalg.norm(S, ord="fro") * linalg.norm(system, ord=2)
        + linalg.norm(observation, ord=2) * linalg.norm(K_dual, ord="fro")
        + linalg.norm(target_array, ord=2) * linalg.norm(S, ord="fro")
    )
    primal_scale = (
        linalg.norm(generator, ord=2) * linalg.norm(transform_p, ord="fro")
        + linalg.norm(transform_p, ord="fro") * linalg.norm(target_array, ord=2)
    )
    transform_scale = (
        linalg.norm(transform_error, ord="fro") * linalg.norm(generator, ord=2)
        + linalg.norm(target_array, ord=2) * linalg.norm(transform_error, ord="fro")
    )
    normalized_dual = float(linalg.norm(dual_residual, ord="fro") / max(float(dual_scale), tiny))
    normalized_primal = float(
        linalg.norm(primal_residual, ord="fro") / max(float(primal_scale), tiny)
    )
    normalized_constraint = float(
        linalg.norm(constraint_residual, ord="fro")
        / max(float(linalg.norm(observation, ord="fro")), tiny)
    )
    normalized_transform = float(
        linalg.norm(transform_residual, ord="fro") / max(float(transform_scale), tiny)
    )
    inverse_residual_fro = float(linalg.norm(inverse_residual, ord="fro"))

    p_singular = linalg.svdvals(transform_p)
    t_singular = linalg.svdvals(transform_error)
    p_sigma_min = float(p_singular[-1])
    t_sigma_min = float(t_singular[-1])
    p_condition = float(p_singular[0] / p_singular[-1]) if p_sigma_min > 0.0 else math.inf
    t_condition = float(t_singular[0] / t_singular[-1]) if t_sigma_min > 0.0 else math.inf
    target_spectrum = linalg.eigvals(target_array)
    error_spectrum = linalg.eigvals(generator)
    spectrum_error = spectrum_matching_error(error_spectrum, target_spectrum)
    alpha_a = float(np.max(linalg.eigvals(system).real))
    alpha_target = float(np.max(target_spectrum.real))
    alpha_error = float(np.max(error_spectrum.real))
    achieved_shift = alpha_a - alpha_error
    shift_fraction = achieved_shift / float(decay_shift)

    oracle_p_error = math.nan
    oracle_l_error = math.nan
    if oracle is not None:
        oracle_p_error = relative_error(transform_p, oracle[0])
        oracle_l_error = relative_error(gain, oracle[1])

    scalar_values = [
        normalized_dual,
        normalized_primal,
        normalized_constraint,
        normalized_transform,
        inverse_residual_fro,
        p_sigma_min,
        t_sigma_min,
        p_condition,
        t_condition,
        spectrum_error,
        alpha_a,
        alpha_target,
        alpha_error,
        achieved_shift,
        shift_fraction,
        float(linalg.norm(gain, ord="fro")),
    ]
    finite = bool(
        all(math.isfinite(value) for value in scalar_values)
        and np.all(np.isfinite(transform_p))
        and np.all(np.isfinite(gain))
        and np.all(np.isfinite(transform_error))
    )
    if mode == "deterministic":
        dynamics_limit = float(thresholds["normalized_dynamics_residual"])
        constraint_limit = float(thresholds["normalized_constraint_residual"])
        transform_limit = float(thresholds["normalized_transform_residual"])
        spectrum_limit = float(thresholds["spectrum_matching_error"])
        oracle_limit = None
    elif mode == "training":
        dynamics_limit = float(thresholds["training_normalized_dynamics_residual"])
        constraint_limit = float(thresholds["training_normalized_constraint_residual"])
        transform_limit = float(thresholds["training_normalized_transform_residual"])
        spectrum_limit = float(thresholds["training_spectrum_matching_error"])
        oracle_limit = float(thresholds["training_relative_oracle_error"])
    else:
        raise ValueError(f"unknown evaluation mode {mode!r}")

    failures: list[str] = []
    if not finite:
        failures.append("non_finite")
    if max(normalized_dual, normalized_primal) >= dynamics_limit:
        failures.append("dynamics_residual")
    if normalized_constraint >= constraint_limit:
        failures.append("constraint_residual")
    if normalized_transform >= transform_limit:
        failures.append("transform_residual")
    if spectrum_error >= spectrum_limit:
        failures.append("spectrum_mismatch")
    if alpha_error >= float(thresholds["maximum_spectral_abscissa"]):
        failures.append("unstable_error_generator")
    if shift_fraction < float(thresholds["required_decay_shift_fraction"]):
        failures.append("insufficient_decay_shift")
    if p_sigma_min <= float(thresholds["minimum_singular_value"]):
        failures.append("near_singular_transform")
    if p_condition >= float(thresholds["maximum_condition_number"]):
        failures.append("ill_conditioned_transform")
    if oracle_limit is not None and oracle is not None:
        if max(oracle_p_error, oracle_l_error) >= oracle_limit:
            failures.append("oracle_mismatch")

    return {
        "success": not failures,
        "failure_reasons": ";".join(failures),
        "finite": finite,
        "normalized_dual_dynamics_residual": normalized_dual,
        "normalized_primal_dynamics_residual": normalized_primal,
        "normalized_constraint_residual": normalized_constraint,
        "normalized_transform_residual": normalized_transform,
        "inverse_residual_frobenius": inverse_residual_fro,
        "p_minimum_singular_value": p_sigma_min,
        "p_maximum_singular_value": float(p_singular[0]),
        "p_condition_number": p_condition,
        "p_determinant": float(linalg.det(transform_p)),
        "t_error_minimum_singular_value": t_sigma_min,
        "t_error_maximum_singular_value": float(t_singular[0]),
        "t_error_condition_number": t_condition,
        "observer_gain_frobenius": float(linalg.norm(gain, ord="fro")),
        "system_spectral_abscissa": alpha_a,
        "target_spectral_abscissa": alpha_target,
        "error_spectral_abscissa": alpha_error,
        "achieved_decay_shift": achieved_shift,
        "achieved_decay_shift_fraction": shift_fraction,
        "spectrum_matching_error": spectrum_error,
        "oracle_p_relative_error": oracle_p_error,
        "oracle_l_relative_error": oracle_l_error,
        "target_spectrum": encoded_spectrum(target_array),
        "error_spectrum": encoded_spectrum(generator),
    }
