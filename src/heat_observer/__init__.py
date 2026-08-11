"""One-dimensional heat equation and deterministic observer design."""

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

__all__ = [
    "ConstrainedSolution",
    "DeterministicObserverDiagnostics",
    "DeterministicObserverSolution",
    "HeatEquationSystem",
    "LinearDiagnostics",
    "Matrix",
    "ObservabilityDiagnostics",
    "build_heat_system",
    "error_generator",
    "observability_diagnostics",
    "point_sensor_matrix",
    "shifted_target",
    "solve_block_linear",
    "solve_constrained_dual_sylvester",
    "solve_deterministic_observer",
    "solve_heat_spectral_elimination",
    "solve_observer_block_linear",
    "solve_observer_heat_spectral_elimination",
    "solve_observer_sylvester_elimination",
    "solve_sylvester_elimination",
]
