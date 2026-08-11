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
    """One deterministic full-batch Adam run from a seeded random initial point."""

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


def train_joint(
    A: ArrayLike,
    C: ArrayLike,
    target: ArrayLike,
    seed: int,
    config: dict[str, Any],
) -> TrainingResult:
    """Optimize every entry of ``S`` and ``K_dual`` with full-batch Adam."""

    system, observation, target_array = _problem_arrays(A, C, target)
    n = system.shape[0]
    m = observation.shape[0]
    rng = np.random.default_rng(int(seed))
    initialization_scale = float(config["initialization_scale"])
    S = rng.uniform(-initialization_scale, initialization_scale, size=(n, n)).astype(
        np.float64
    )
    constraint_handling = str(config.get("constraint_handling", "penalty"))
    if constraint_handling not in {"penalty", "projected_exact"}:
        raise ValueError("constraint_handling must be 'penalty' or 'projected_exact'")
    constraint_direction = observation.T
    constraint_gram_inverse: FloatArray | None = None
    if constraint_handling == "projected_exact":
        constraint_gram = constraint_direction.T @ constraint_direction
        if np.linalg.matrix_rank(constraint_gram) != constraint_gram.shape[0]:
            raise ValueError("C must have linearly independent rows for exact projection")
        constraint_gram_inverse = np.linalg.inv(constraint_gram)
        S += (constraint_direction - S @ constraint_direction) @ (
            constraint_gram_inverse @ constraint_direction.T
        )
    # Optimize G = K_dual / ||A||_2. This uses only the problem scale, not the
    # oracle, and prevents the heat operator's fast modes from dominating Adam.
    system_scale = max(float(np.linalg.norm(system, ord=2)), np.finfo(np.float64).tiny)
    scaled_system = system / system_scale
    scaled_target = target_array / system_scale
    G = rng.uniform(-initialization_scale, initialization_scale, size=(m, n)).astype(
        np.float64
    )
    moment_s = np.zeros_like(S)
    variance_s = np.zeros_like(S)
    moment_k = np.zeros_like(G)
    variance_k = np.zeros_like(G)
    beta1 = float(config["beta1"])
    beta2 = float(config["beta2"])
    epsilon = float(config["epsilon"])
    base_learning_rate = float(config["learning_rate"])
    factor = float(config["learning_rate_factor"])
    milestones = {int(value) for value in config["learning_rate_milestones"]}
    maximum_steps = int(config["maximum_steps"])
    history_interval = int(config["history_interval"])
    constraint_weight = float(config["constraint_weight"])
    early_threshold = float(config["early_stop_normalized_residual"])
    learning_rate = base_learning_rate
    history: list[dict[str, float]] = []
    stop_reason = "maximum_steps"
    started = time.monotonic()
    final_loss = math.inf
    final_dynamics_loss = math.inf
    final_constraint_loss = math.inf
    completed_steps = 0

    for step in range(1, maximum_steps + 1):
        if step in milestones:
            learning_rate *= factor
        (
            final_loss,
            gradient_s,
            gradient_k,
            final_dynamics_loss,
            final_constraint_loss,
        ) = dual_loss_and_gradient(
            S,
            G,
            scaled_system,
            observation,
            scaled_target,
            constraint_weight,
        )
        if not (
            math.isfinite(final_loss)
            and np.all(np.isfinite(gradient_s))
            and np.all(np.isfinite(gradient_k))
        ):
            stop_reason = "non_finite"
            break

        moment_s = beta1 * moment_s + (1.0 - beta1) * gradient_s
        variance_s = beta2 * variance_s + (1.0 - beta2) * (gradient_s * gradient_s)
        moment_k = beta1 * moment_k + (1.0 - beta1) * gradient_k
        variance_k = beta2 * variance_k + (1.0 - beta2) * (gradient_k * gradient_k)
        correction1 = 1.0 - beta1**step
        correction2 = 1.0 - beta2**step
        S -= learning_rate * (moment_s / correction1) / (
            np.sqrt(variance_s / correction2) + epsilon
        )
        G -= learning_rate * (moment_k / correction1) / (
            np.sqrt(variance_k / correction2) + epsilon
        )
        if constraint_handling == "projected_exact":
            assert constraint_gram_inverse is not None
            S += (constraint_direction - S @ constraint_direction) @ (
                constraint_gram_inverse @ constraint_direction.T
            )
        completed_steps = step

        should_record = step == 1 or step % history_interval == 0 or step == maximum_steps
        should_check = should_record or step % 100 == 0
        if should_check:
            (
                final_loss,
                _,
                _,
                final_dynamics_loss,
                final_constraint_loss,
            ) = dual_loss_and_gradient(
                S, G, scaled_system, observation, scaled_target, constraint_weight
            )
            dynamics_residual, constraint_residual = normalized_dual_residuals(
                S, system_scale * G, system, observation, target_array
            )
            if should_record:
                history.append(
                    {
                        "step": float(step),
                        "loss": float(final_loss),
                        "dynamics_loss": float(final_dynamics_loss),
                        "constraint_loss": float(final_constraint_loss),
                        "normalized_dynamics_residual": dynamics_residual,
                        "normalized_constraint_residual": constraint_residual,
                        "learning_rate": learning_rate,
                    }
                )
            if max(dynamics_residual, constraint_residual) < early_threshold:
                stop_reason = "residual_converged"
                if not should_record:
                    history.append(
                        {
                            "step": float(step),
                            "loss": float(final_loss),
                            "dynamics_loss": float(final_dynamics_loss),
                            "constraint_loss": float(final_constraint_loss),
                            "normalized_dynamics_residual": dynamics_residual,
                            "normalized_constraint_residual": constraint_residual,
                            "learning_rate": learning_rate,
                        }
                    )
                break

    # Recompute after the final update so stored losses match the returned parameters.
    (
        final_loss,
        _,
        _,
        final_dynamics_loss,
        final_constraint_loss,
    ) = dual_loss_and_gradient(
        S, G, scaled_system, observation, scaled_target, constraint_weight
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
                "learning_rate": learning_rate,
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
