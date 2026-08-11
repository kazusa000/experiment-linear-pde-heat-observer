"""One-dimensional heat equation and deterministic observer design."""

from .metrics import encoded_spectrum, evaluate_observer, relative_error
from .simulate import (
    InitialError,
    TrajectoryResult,
    build_initial_errors,
    simulate_error,
)

from .solvers import (
    ConstrainedSolution,
    DeterministicObserverDiagnostics,
    DeterministicObserverSolution,
    LinearDiagnostics,
    solve_block_linear,
    solve_constrained_dual_sylvester,
    solve_deterministic_observer,
    solve_heat_spectral_elimination,
    solve_observer_block_linear,
    solve_observer_heat_spectral_elimination,
    solve_observer_sylvester_elimination,
    solve_sylvester_elimination,
)
from .system import (
    HeatEquationSystem,
    Matrix,
    ObservabilityDiagnostics,
    build_heat_system,
    error_generator,
    observability_diagnostics,
    point_sensor_matrix,
    shifted_target,
)
from .train import TrainingResult, project_dual_constraint, train_joint

__all__ = [
    "ConstrainedSolution",
    "DeterministicObserverDiagnostics",
    "DeterministicObserverSolution",
    "HeatEquationSystem",
    "InitialError",
    "LinearDiagnostics",
    "Matrix",
    "ObservabilityDiagnostics",
    "TrainingResult",
    "TrajectoryResult",
    "build_initial_errors",
    "build_heat_system",
    "encoded_spectrum",
    "error_generator",
    "evaluate_observer",
    "observability_diagnostics",
    "point_sensor_matrix",
    "project_dual_constraint",
    "relative_error",
    "simulate_error",
    "shifted_target",
    "solve_block_linear",
    "solve_constrained_dual_sylvester",
    "solve_deterministic_observer",
    "solve_heat_spectral_elimination",
    "solve_observer_block_linear",
    "solve_observer_heat_spectral_elimination",
    "solve_observer_sylvester_elimination",
    "solve_sylvester_elimination",
    "train_joint",
]
