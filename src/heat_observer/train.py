"""Joint optimization of the dual transform and output-injection gain."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TrainingResult:
    """One projected conjugate-gradient run from a seeded random initial point."""

    seed: int
    S: FloatArray
    K_dual: FloatArray
    P: FloatArray
    L: FloatArray
    T_error: FloatArray
    error_generator: FloatArray
    history: list[dict[str, float]]
    steps: int
    stop_reason: str
    duration_seconds: float
    final_loss: float
    final_dynamics_loss: float
    final_constraint_loss: float


def _problem_arrays(
    A: ArrayLike, C: ArrayLike, target: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    system = np.asarray(A, dtype=np.float64)
    observation = np.asarray(C, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    if system.ndim != 2 or system.shape[0] != system.shape[1]:
        raise ValueError("A must be square")
    n = system.shape[0]
    if observation.ndim != 2 or observation.shape[1] != n or observation.shape[0] < 1:
        raise ValueError("C must have shape (m, n) with m >= 1")
    if target_array.shape != (n, n):
        raise ValueError("target must have the same square shape as A")
    if not all(np.all(np.isfinite(value)) for value in (system, observation, target_array)):
        raise ValueError("problem matrices must be finite")
    return system, observation, target_array


def dual_loss_and_gradient(
    S: ArrayLike,
    K_dual: ArrayLike,
    A: ArrayLike,
    C: ArrayLike,
    target: ArrayLike,
    constraint_weight: float,
) -> tuple[float, FloatArray, FloatArray, float, float]:
    """Return the exact gradient of the linear constrained-dual objective.

    The optimized equations are

    ``S A.T + C.T K_dual = target.T S`` and ``S C.T = C.T``.

    No deterministic/oracle solution is used by this function.
    """

    system, observation, target_array = _problem_arrays(A, C, target)
    transform = np.asarray(S, dtype=np.float64)
    feedback = np.asarray(K_dual, dtype=np.float64)
    n = system.shape[0]
    m = observation.shape[0]
    if transform.shape != (n, n):
        raise ValueError("S must have shape (n, n)")
    if feedback.shape != (m, n):
        raise ValueError("K_dual must have shape (m, n)")
    weight = float(constraint_weight)
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError("constraint_weight must be finite and positive")

    dynamics = transform @ system.T + observation.T @ feedback - target_array.T @ transform
    constraint = transform @ observation.T - observation.T
    dynamics_loss = float(np.sum(dynamics * dynamics))
    constraint_loss = float(weight * np.sum(constraint * constraint))
    gradient_s = 2.0 * (
        dynamics @ system - target_array @ dynamics + weight * constraint @ observation
    )
    gradient_k = 2.0 * observation @ dynamics
    return (
        dynamics_loss + constraint_loss,
        np.asarray(gradient_s, dtype=np.float64),
        np.asarray(gradient_k, dtype=np.float64),
        dynamics_loss,
        constraint_loss,
    )


def normalized_dual_residuals(
    S: ArrayLike,
    K_dual: ArrayLike,
    A: ArrayLike,
    C: ArrayLike,
    target: ArrayLike,
) -> tuple[float, float]:
    system, observation, target_array = _problem_arrays(A, C, target)
    transform = np.asarray(S, dtype=np.float64)
    feedback = np.asarray(K_dual, dtype=np.float64)
    dynamics = transform @ system.T + observation.T @ feedback - target_array.T @ transform
    constraint = transform @ observation.T - observation.T
    dynamic_scale = (
        np.linalg.norm(transform, ord="fro") * np.linalg.norm(system, ord=2)
        + np.linalg.norm(observation, ord=2) * np.linalg.norm(feedback, ord="fro")
        + np.linalg.norm(target_array, ord=2) * np.linalg.norm(transform, ord="fro")
    )
    constraint_scale = np.linalg.norm(observation, ord="fro")
    tiny = np.finfo(np.float64).tiny
    return (
        float(np.linalg.norm(dynamics, ord="fro") / max(float(dynamic_scale), tiny)),
        float(np.linalg.norm(constraint, ord="fro") / max(float(constraint_scale), tiny)),
    )


def project_dual_constraint(S: ArrayLike, C: ArrayLike) -> FloatArray:
    """Orthogonally project ``S`` onto ``S C.T = C.T``.

    The projection uses only the known observation operator.  It is not an
    oracle warm start and does not encode the desired gain or transform.
    """

    transform = np.asarray(S, dtype=np.float64)
    observation = np.asarray(C, dtype=np.float64)
    if transform.ndim != 2 or transform.shape[0] != transform.shape[1]:
        raise ValueError("S must be square")
    if observation.ndim != 2 or observation.shape[1] != transform.shape[0]:
        raise ValueError("C must have as many columns as S")
    direction = observation.T
    gram = direction.T @ direction
    if np.linalg.matrix_rank(gram) != gram.shape[0]:
        raise ValueError("C must have linearly independent rows for exact projection")
    correction = (direction - transform @ direction) @ np.linalg.solve(
        gram, direction.T
    )
    return np.asarray(transform + correction, dtype=np.float64)


def _dual_tangent_projector(C: FloatArray) -> FloatArray:
    """Project row directions onto ``Delta S C.T = 0``."""

    direction = C.T
    gram = direction.T @ direction
    if np.linalg.matrix_rank(gram) != gram.shape[0]:
        raise ValueError("C must have linearly independent rows for exact projection")
    projector = np.eye(C.shape[1], dtype=np.float64) - direction @ np.linalg.solve(
        gram, direction.T
    )
    return np.asarray(0.5 * (projector + projector.T), dtype=np.float64)


def _projected_dual_gradient(
    S: FloatArray,
    G: FloatArray,
    A: FloatArray,
    C: FloatArray,
    target: FloatArray,
    tangent_projector: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    dynamics = S @ A.T + C.T @ G - target.T @ S
    gradient_s = 2.0 * (dynamics @ A - target @ dynamics) @ tangent_projector
    gradient_g = 2.0 * C @ dynamics
    return (
        np.asarray(gradient_s, dtype=np.float64),
        np.asarray(gradient_g, dtype=np.float64),
    )


def _projected_dual_hessian_action(
    direction_s: FloatArray,
    direction_g: FloatArray,
    A: FloatArray,
    C: FloatArray,
    target: FloatArray,
    tangent_projector: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    dynamics = direction_s @ A.T + C.T @ direction_g - target.T @ direction_s
    action_s = 2.0 * (dynamics @ A - target @ dynamics) @ tangent_projector
    action_g = 2.0 * C @ dynamics
    return (
        np.asarray(action_s, dtype=np.float64),
        np.asarray(action_g, dtype=np.float64),
    )


def train_joint(
    A: ArrayLike,
    C: ArrayLike,
    target: ArrayLike,
    seed: int,
    config: dict[str, Any],
) -> TrainingResult:
    """Minimize the dual residual by CG on the exact constraint subspace.

    The iterates remain in ``S C.T = C.T`` and the search directions obey
    ``Delta S C.T = 0``.  The deterministic observer solution is not used by
    initialization, the objective, the iterations, or stopping.
    """

    system, observation, target_array = _problem_arrays(A, C, target)
    n = system.shape[0]
    m = observation.shape[0]
    rng = np.random.default_rng(int(seed))
    initialization_scale = float(config["initialization_scale"])
    S = rng.uniform(-initialization_scale, initialization_scale, size=(n, n)).astype(
        np.float64
    )
    if str(config.get("optimizer")) != "conjugate_gradient":
        raise ValueError("train_joint supports only conjugate_gradient")
    if str(config.get("constraint_handling")) != "projected_exact":
        raise ValueError("conjugate gradient requires projected_exact constraints")
    S = project_dual_constraint(S, observation)
    tangent_projector = _dual_tangent_projector(observation)

    # Optimize G = K_dual / ||A||_2. This uses only the problem scale and keeps
    # the heat operator's fast modes from dominating the quadratic form.
    system_scale = max(float(np.linalg.norm(system, ord=2)), np.finfo(np.float64).tiny)
    scaled_system = system / system_scale
    scaled_target = target_array / system_scale
    G = rng.uniform(-initialization_scale, initialization_scale, size=(m, n)).astype(
        np.float64
    )
    maximum_steps = int(config["maximum_iterations"])
    history_interval = int(config["history_interval"])
    residual_check_interval = int(config["residual_check_interval"])
    early_threshold = float(config["early_stop_normalized_residual"])
    curvature_tolerance = float(config["curvature_tolerance"])
    history: list[dict[str, float]] = []
    stop_reason = "maximum_iterations"
    started = time.monotonic()
    final_loss = math.inf
    final_dynamics_loss = math.inf
    final_constraint_loss = math.inf
    completed_steps = 0
    gradient_s, gradient_g = _projected_dual_gradient(
        S, G, scaled_system, observation, scaled_target, tangent_projector
    )
    residual_s = -gradient_s
    residual_g = -gradient_g
    direction_s = residual_s.copy()
    direction_g = residual_g.copy()
    residual_inner = float(
        np.sum(residual_s * residual_s) + np.sum(residual_g * residual_g)
    )
    last_step_size = math.nan
    last_curvature = math.nan
    last_beta = math.nan

    if not math.isfinite(residual_inner):
        stop_reason = "non_finite"
    else:
        for step in range(1, maximum_steps + 1):
            hessian_s, hessian_g = _projected_dual_hessian_action(
                direction_s,
                direction_g,
                scaled_system,
                observation,
                scaled_target,
                tangent_projector,
            )
            curvature = float(
                np.sum(direction_s * hessian_s)
                + np.sum(direction_g * hessian_g)
            )
            if not math.isfinite(curvature):
                stop_reason = "non_finite"
                break
            if curvature <= curvature_tolerance:
                stop_reason = "curvature_breakdown"
                break

            step_size = residual_inner / curvature
            S += step_size * direction_s
            G += step_size * direction_g
            residual_s -= step_size * hessian_s
            residual_g -= step_size * hessian_g
            new_residual_inner = float(
                np.sum(residual_s * residual_s) + np.sum(residual_g * residual_g)
            )
            if not math.isfinite(new_residual_inner):
                stop_reason = "non_finite"
                break
            beta = new_residual_inner / max(
                residual_inner, np.finfo(np.float64).tiny
            )
            completed_steps = step
            last_step_size = float(step_size)
            last_curvature = curvature
            last_beta = float(beta)

            should_record = (
                step == 1 or step % history_interval == 0 or step == maximum_steps
            )
            should_check = should_record or step % residual_check_interval == 0
            converged = False
            if should_check:
                (
                    final_loss,
                    _,
                    _,
                    final_dynamics_loss,
                    final_constraint_loss,
                ) = dual_loss_and_gradient(
                    S, G, scaled_system, observation, scaled_target, 1.0
                )
                dynamics_residual, constraint_residual = normalized_dual_residuals(
                    S, system_scale * G, system, observation, target_array
                )
                converged = (
                    max(dynamics_residual, constraint_residual) < early_threshold
                )
                if should_record or converged:
                    history.append(
                        {
                            "step": float(step),
                            "loss": float(final_loss),
                            "dynamics_loss": float(final_dynamics_loss),
                            "constraint_loss": float(final_constraint_loss),
                            "normalized_dynamics_residual": dynamics_residual,
                            "normalized_constraint_residual": constraint_residual,
                            "gradient_norm": float(math.sqrt(new_residual_inner)),
                            "step_size": last_step_size,
                            "curvature": last_curvature,
                            "conjugacy_beta": last_beta,
                        }
                    )
            if converged:
                stop_reason = "residual_converged"
                residual_inner = new_residual_inner
                break

            direction_s = residual_s + beta * direction_s
            direction_g = residual_g + beta * direction_g
            residual_inner = new_residual_inner

    # Recompute after the final update so stored losses match the returned parameters.
    (
        final_loss,
        _,
        _,
        final_dynamics_loss,
        final_constraint_loss,
    ) = dual_loss_and_gradient(
        S, G, scaled_system, observation, scaled_target, 1.0
    )
    K_dual = system_scale * G
    final_dynamics_residual, final_constraint_residual = normalized_dual_residuals(
        S, K_dual, system, observation, target_array
    )
    if not history or int(history[-1]["step"]) != completed_steps:
        history.append(
            {
                "step": float(completed_steps),
                "loss": float(final_loss),
                "dynamics_loss": float(final_dynamics_loss),
                "constraint_loss": float(final_constraint_loss),
                "normalized_dynamics_residual": final_dynamics_residual,
                "normalized_constraint_residual": final_constraint_residual,
                "gradient_norm": float(math.sqrt(max(residual_inner, 0.0))),
                "step_size": last_step_size,
                "curvature": last_curvature,
                "conjugacy_beta": last_beta,
            }
        )
    P = S.T.copy()
    L = -K_dual.T.copy()
    try:
        T_error = np.linalg.inv(P)
    except np.linalg.LinAlgError:
        T_error = np.full_like(P, np.nan)
    error = system - L @ observation
    return TrainingResult(
        seed=int(seed),
        S=S.copy(),
        K_dual=K_dual.copy(),
        P=P,
        L=L,
        T_error=np.asarray(T_error, dtype=np.float64),
        error_generator=np.asarray(error, dtype=np.float64),
        history=history,
        steps=completed_steps,
        stop_reason=stop_reason,
        duration_seconds=time.monotonic() - started,
        final_loss=float(final_loss),
        final_dynamics_loss=float(final_dynamics_loss),
        final_constraint_loss=float(final_constraint_loss),
    )
