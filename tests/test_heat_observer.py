from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import linalg

from src.heat_observer.metrics import evaluate_observer, relative_error
from src.heat_observer.compare import compare_runs
from src.heat_observer.io import WORKSPACE, safe_new_output
from src.heat_observer.run import _validate_config
from src.heat_observer.simulate import build_initial_errors, simulate_error
from src.heat_observer.solvers import solve_deterministic_observer
from src.heat_observer.system import (
    build_heat_system,
    error_generator,
    observability_diagnostics,
)
from src.heat_observer.train import (
    dual_loss_and_gradient,
    project_dual_constraint,
    train_joint,
)


class HeatSystemTests(unittest.TestCase):
    def test_centered_difference_and_analytic_spectrum(self) -> None:
        system = build_heat_system(5, [0], diffusivity=0.2, length=2.0)
        coefficient = 0.2 / system.dx**2
        self.assertEqual(system.A.dtype, np.float64)
        self.assertAlmostEqual(system.A[0, 0], -2.0 * coefficient)
        self.assertAlmostEqual(system.A[0, 1], coefficient)
        expected = sorted(
            -4.0
            * coefficient
            * np.sin(np.arange(1, 6) * np.pi / (2.0 * 6.0)) ** 2
        )
        np.testing.assert_allclose(np.linalg.eigvalsh(system.A), expected, rtol=1e-13)

    def test_sensor_15_is_observable_and_center_is_not(self) -> None:
        safe = build_heat_system(31, [14], diffusivity=0.01)
        center = build_heat_system(31, [15], diffusivity=0.01)
        self.assertEqual(observability_diagnostics(safe.A, safe.C).rank, 31)
        self.assertEqual(observability_diagnostics(center.A, center.C).rank, 16)


class DeterministicObserverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.system = build_heat_system(9, [2], diffusivity=0.01)
        self.rho = -float(np.max(np.linalg.eigvalsh(self.system.A)))

    def test_two_solvers_agree_and_primal_sign_is_correct(self) -> None:
        elimination = solve_deterministic_observer(
            self.system.A,
            self.system.C,
            self.rho,
            method="sylvester_elimination",
            residual_tolerance=1e-10,
        )
        block = solve_deterministic_observer(
            self.system.A,
            self.system.C,
            self.rho,
            method="block_linear",
            residual_tolerance=1e-10,
        )
        self.assertTrue(elimination.diagnostics.success)
        self.assertTrue(block.diagnostics.success)
        self.assertLess(relative_error(block.P, elimination.P), 1e-10)
        self.assertLess(relative_error(block.L, elimination.L), 1e-10)
        generator = error_generator(self.system.A, self.system.C, elimination.L)
        np.testing.assert_allclose(
            generator,
            self.system.A - elimination.L @ self.system.C,
            rtol=0.0,
            atol=0.0,
        )
        self.assertLess(
            np.linalg.norm(generator @ elimination.P - elimination.P @ elimination.target),
            1e-10,
        )

    def test_metrics_accept_verified_solution(self) -> None:
        solution = solve_deterministic_observer(
            self.system.A, self.system.C, 0.5 * self.rho
        )
        thresholds = {
            "normalized_dynamics_residual": 1e-10,
            "normalized_constraint_residual": 1e-10,
            "normalized_transform_residual": 1e-10,
            "spectrum_matching_error": 1e-9,
            "maximum_spectral_abscissa": 0.0,
            "minimum_singular_value": 1e-8,
            "maximum_condition_number": 1000.0,
            "required_decay_shift_fraction": 0.99,
            "training_normalized_dynamics_residual": 1e-6,
            "training_normalized_constraint_residual": 1e-6,
            "training_normalized_transform_residual": 1e-6,
            "training_spectrum_matching_error": 1e-4,
            "training_relative_oracle_error": 1e-3,
        }
        metrics = evaluate_observer(
            self.system.A,
            self.system.C,
            solution.target,
            solution.P,
            solution.L,
            solution.T_error,
            0.5 * self.rho,
            thresholds,
            mode="deterministic",
        )
        self.assertTrue(metrics["success"], metrics["failure_reasons"])

    def test_metrics_report_non_finite_candidate_without_crashing(self) -> None:
        solution = solve_deterministic_observer(
            self.system.A, self.system.C, 0.5 * self.rho
        )
        thresholds = {
            "normalized_dynamics_residual": 1e-10,
            "normalized_constraint_residual": 1e-10,
            "normalized_transform_residual": 1e-10,
            "spectrum_matching_error": 1e-9,
            "maximum_spectral_abscissa": 0.0,
            "minimum_singular_value": 1e-8,
            "maximum_condition_number": 1000.0,
            "required_decay_shift_fraction": 0.99,
            "training_normalized_dynamics_residual": 1e-6,
            "training_normalized_constraint_residual": 1e-6,
            "training_normalized_transform_residual": 1e-6,
            "training_spectrum_matching_error": 1e-4,
            "training_relative_oracle_error": 1e-3,
        }
        invalid = np.full_like(solution.T_error, np.nan)
        metrics = evaluate_observer(
            self.system.A,
            self.system.C,
            solution.target,
            solution.P,
            solution.L,
            invalid,
            0.5 * self.rho,
            thresholds,
            mode="training",
            oracle=(solution.P, solution.L),
        )
        self.assertFalse(metrics["success"])
        self.assertEqual(metrics["failure_reasons"], "non_finite")


class TrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.system = build_heat_system(3, [0], diffusivity=0.01)
        self.target = self.system.A - 0.1 * np.eye(3)

    def test_gradient_matches_centered_finite_difference(self) -> None:
        rng = np.random.default_rng(10)
        S = rng.normal(size=(3, 3))
        K = rng.normal(size=(1, 3))
        loss, gradient_s, gradient_k, _, _ = dual_loss_and_gradient(
            S, K, self.system.A, self.system.C, self.target, 1.3
        )
        self.assertTrue(np.isfinite(loss))
        step = 1e-6
        for index in np.ndindex(S.shape):
            plus, minus = S.copy(), S.copy()
            plus[index] += step
            minus[index] -= step
            plus_loss = dual_loss_and_gradient(
                plus, K, self.system.A, self.system.C, self.target, 1.3
            )[0]
            minus_loss = dual_loss_and_gradient(
                minus, K, self.system.A, self.system.C, self.target, 1.3
            )[0]
            self.assertAlmostEqual(
                gradient_s[index], (plus_loss - minus_loss) / (2.0 * step), places=5
            )
        for index in np.ndindex(K.shape):
            plus, minus = K.copy(), K.copy()
            plus[index] += step
            minus[index] -= step
            plus_loss = dual_loss_and_gradient(
                S, plus, self.system.A, self.system.C, self.target, 1.3
            )[0]
            minus_loss = dual_loss_and_gradient(
                S, minus, self.system.A, self.system.C, self.target, 1.3
            )[0]
            self.assertAlmostEqual(
                gradient_k[index], (plus_loss - minus_loss) / (2.0 * step), places=5
            )

    def test_exact_constraint_projection(self) -> None:
        rng = np.random.default_rng(4)
        projected = project_dual_constraint(rng.normal(size=(3, 3)), self.system.C)
        np.testing.assert_allclose(
            projected @ self.system.C.T,
            self.system.C.T,
            rtol=0.0,
            atol=1e-15,
        )

    def test_same_seed_is_exactly_deterministic(self) -> None:
        config = {
            "optimizer": "conjugate_gradient",
            "constraint_handling": "projected_exact",
            "initialization_scale": 0.2,
            "maximum_iterations": 5,
            "history_interval": 1,
            "residual_check_interval": 1,
            "early_stop_normalized_residual": 1e-20,
            "curvature_tolerance": 1e-30,
        }
        first = train_joint(self.system.A, self.system.C, self.target, 7, config)
        second = train_joint(self.system.A, self.system.C, self.target, 7, config)
        self.assertTrue(np.array_equal(first.S, second.S))
        self.assertTrue(np.array_equal(first.K_dual, second.K_dual))
        self.assertEqual(first.history, second.history)
        self.assertEqual(first.steps, 5)
        self.assertEqual(first.history[-1]["loss"], first.final_loss)
        self.assertEqual(
            first.history[-1]["dynamics_loss"], first.final_dynamics_loss
        )
        self.assertEqual(
            first.history[-1]["constraint_loss"], first.final_constraint_loss
        )

    def test_conjugate_gradient_recovers_deterministic_solution(self) -> None:
        config = {
            "optimizer": "conjugate_gradient",
            "constraint_handling": "projected_exact",
            "initialization_scale": 0.2,
            "maximum_iterations": 500,
            "history_interval": 10,
            "residual_check_interval": 2,
            "early_stop_normalized_residual": 1e-12,
            "curvature_tolerance": 1e-30,
        }
        result = train_joint(self.system.A, self.system.C, self.target, 7, config)
        oracle = solve_deterministic_observer(
            self.system.A, self.system.C, 0.1
        )
        self.assertEqual(result.stop_reason, "residual_converged")
        self.assertLess(relative_error(result.P, oracle.P), 1e-8)
        self.assertLess(relative_error(result.L, oracle.L), 1e-8)


class SimulationTests(unittest.TestCase):
    def test_expm_trajectory_and_physical_normalization(self) -> None:
        system = build_heat_system(5, [0], diffusivity=0.01)
        initial = build_initial_errors(system.A, system.C, system.dx, [2])[0]
        times = np.array([0.0, 0.001, 0.01, 0.2, 1.0])
        result = simulate_error(system.A, initial.values, times, system.dx)
        self.assertAlmostEqual(result.initial_norm, 1.0, places=14)
        np.testing.assert_allclose(
            result.states[-1], linalg.expm(system.A) @ initial.values, rtol=1e-13, atol=1e-13
        )
        self.assertTrue(result.finite)


class RunnerSafetyTests(unittest.TestCase):
    def test_output_must_be_direct_timestamped_child(self) -> None:
        with self.assertRaises(ValueError):
            safe_new_output(WORKSPACE / "out" / "not-timestamped")
        with self.assertRaises(ValueError):
            safe_new_output(
                WORKSPACE / "out" / "2099-01-01-00-00-parent" / "nested"
            )
        expected = (WORKSPACE / "out" / "2099-01-01-00-00-unit-safe-output").resolve()
        self.assertEqual(safe_new_output(expected), expected)

    def test_config_validation_prevents_late_history_crash_and_path_escape(self) -> None:
        config = json.loads(
            (WORKSPACE / "design" / "heat_observer_config.json").read_text(
                encoding="utf-8"
            )
        )
        _validate_config(config)
        invalid_interval = copy.deepcopy(config)
        invalid_interval["training"]["history_interval"] = 0
        with self.assertRaises(ValueError):
            _validate_config(invalid_interval)
        unsafe_file = copy.deepcopy(config)
        unsafe_file["reproducibility"]["deterministic_files"] = ["../secret"]
        with self.assertRaises(ValueError):
            _validate_config(unsafe_file)

    def test_compare_rejects_same_run(self) -> None:
        same = Path("/same-run")
        with mock.patch(
            "src.heat_observer.compare._run_directory", return_value=same
        ):
            with self.assertRaises(ValueError):
                compare_runs(same, same)


if __name__ == "__main__":
    unittest.main()
