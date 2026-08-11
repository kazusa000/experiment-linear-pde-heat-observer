"""Run the reproducible one-dimensional heat-observer benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import math
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg

from .io import (
    WORKSPACE,
    environment_text,
    git_metadata,
    json_ready,
    safe_new_output,
    sha256,
    write_csv,
    write_json,
)
from .metrics import evaluate_observer, relative_error
from .simulate import build_initial_errors, simulate_error
from .solvers import DeterministicObserverSolution, solve_deterministic_observer
from .system import build_heat_system, observability_diagnostics
from .train import train_joint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def configure_logger(output: Path) -> logging.Logger:
    logger = logging.getLogger("heat_observer")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(output / "logs" / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def _scalar_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metrics.items()
        if not isinstance(value, (dict, list, tuple, np.ndarray))
    }


def _lambda_slug(value: float) -> str:
    return f"{value:.12g}".replace("-", "m").replace(".", "p")


def _validate_config(config: dict[str, Any]) -> None:
    experiment = config["experiment"]
    if experiment.get("dtype") != "float64" or experiment.get("device") != "cpu":
        raise ValueError("runner supports only CPU float64")
    if experiment.get("boundary_condition") != "homogeneous_dirichlet":
        raise ValueError("runner supports only homogeneous Dirichlet boundaries")
    if int(experiment["interior_points"]) < 2:
        raise ValueError("interior_points must be at least two")
    for name in ("domain_length", "diffusivity", "target_decay_horizons", "trajectory_fast_decay_horizons"):
        value = float(experiment[name])
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("trajectory_early_points", "trajectory_late_points"):
        if int(experiment[name]) < 2:
            raise ValueError(f"{name} must be at least two")
    sensors = [int(value) for value in experiment["sensor_indices_one_based"]]
    if not sensors or min(sensors) < 1 or max(sensors) > int(experiment["interior_points"]):
        raise ValueError("one-based sensor indices are out of range")
    if len(set(sensors)) != len(sensors):
        raise ValueError("sensor indices must be unique")
    ratios = [float(value) for value in experiment["decay_rate_ratios"]]
    if not ratios or any(not math.isfinite(value) or value <= 0.0 for value in ratios):
        raise ValueError("decay_rate_ratios must be finite and positive")
    if len(set(ratios)) != len(ratios):
        raise ValueError("decay_rate_ratios must be unique")
    trajectory_seeds = [int(value) for value in experiment["trajectory_seeds"]]
    if not trajectory_seeds or len(set(trajectory_seeds)) != len(trajectory_seeds):
        raise ValueError("trajectory_seeds must be non-empty and unique")
    smoke_ratio_count = int(experiment["smoke_decay_rate_count"])
    smoke_trajectory_count = int(experiment["smoke_trajectory_seed_count"])
    if not 1 <= smoke_ratio_count <= len(ratios):
        raise ValueError("smoke_decay_rate_count is out of range")
    if not 1 <= smoke_trajectory_count <= len(trajectory_seeds):
        raise ValueError("smoke_trajectory_seed_count is out of range")
    allowed = {"sylvester_elimination", "block_linear", "heat_spectral_elimination"}
    methods = list(experiment["methods"])
    if not methods or any(method not in allowed for method in methods):
        raise ValueError(f"methods must be drawn from {sorted(allowed)}")
    if len(set(methods)) != len(methods):
        raise ValueError("methods must be unique")
    if experiment["primary_method"] not in methods:
        raise ValueError("primary_method must be present in methods")

    training = config["training"]
    if training.get("optimizer") != "adam":
        raise ValueError("runner supports only Adam training")
    if training.get("constraint_handling") not in {"penalty", "projected_exact"}:
        raise ValueError("unknown constraint_handling")
    training_seeds = [int(value) for value in training["seeds"]]
    if not training_seeds or len(set(training_seeds)) != len(training_seeds):
        raise ValueError("training seeds must be non-empty and unique")
    if not 1 <= int(training["smoke_seed_count"]) <= len(training_seeds):
        raise ValueError("training smoke_seed_count is out of range")
    maximum_steps = int(training["maximum_steps"])
    history_interval = int(training["history_interval"])
    if maximum_steps < 1 or history_interval < 1:
        raise ValueError("maximum_steps and history_interval must be positive")
    for name in (
        "initialization_scale",
        "learning_rate",
        "learning_rate_factor",
        "epsilon",
        "constraint_weight",
        "early_stop_normalized_residual",
    ):
        value = float(training[name])
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"training {name} must be finite and positive")
    for name in ("beta1", "beta2"):
        value = float(training[name])
        if not 0.0 <= value < 1.0:
            raise ValueError(f"training {name} must lie in [0, 1)")
    milestones = [int(value) for value in training["learning_rate_milestones"]]
    if milestones != sorted(set(milestones)) or any(
        value <= 0 or value >= maximum_steps for value in milestones
    ):
        raise ValueError("learning-rate milestones must be unique, increasing, and inside the run")

    thresholds = config["thresholds"]
    for name, raw_value in thresholds.items():
        value = float(raw_value)
        if not math.isfinite(value):
            raise ValueError(f"threshold {name} must be finite")
        if name != "maximum_spectral_abscissa" and value <= 0.0:
            raise ValueError(f"threshold {name} must be positive")

    reproducibility = config["reproducibility"]
    if reproducibility.get("comparison") != "sha256_exact":
        raise ValueError("only sha256_exact reproducibility comparison is supported")
    files = list(reproducibility["deterministic_files"])
    if not files:
        raise ValueError("deterministic_files must not be empty")
    for raw_path in files:
        relative = Path(str(raw_path))
        if relative.is_absolute() or ".." in relative.parts or relative == Path("."):
            raise ValueError(f"unsafe deterministic file path: {raw_path!r}")


def _source_manifest(config_path: Path) -> list[dict[str, str]]:
    paths = [
        config_path,
        WORKSPACE / "design" / "heat_observer_experiment.md",
        *sorted((WORKSPACE / "src" / "heat_observer").glob("*.py")),
    ]
    return [{"path": str(path.resolve()), "sha256": sha256(path)} for path in paths]


def _write_summary_svg(path: Path, ratio_rows: list[dict[str, float]]) -> None:
    width, height = 820, 380
    left, right, top, bottom = 75, 30, 45, 65
    plot_width = width - left - right
    plot_height = height - top - bottom
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="410" y="25" text-anchor="middle" font-family="sans-serif" font-size="16">Heat-observer integrated-error ratio</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#222"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#222"/>',
    ]
    maximum = max(1.0, max((row["median_integrated_error_ratio"] for row in ratio_rows), default=1.0))
    for tick in range(6):
        value = maximum * tick / 5.0
        y = top + plot_height * (1.0 - tick / 5.0)
        pieces.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#ddd"/>')
        pieces.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.2f}</text>')
    count = max(len(ratio_rows), 1)
    bar_width = plot_width / count * 0.5
    for index, row in enumerate(ratio_rows):
        center = left + plot_width * (index + 0.5) / count
        value = row["median_integrated_error_ratio"]
        bar_height = plot_height * value / maximum
        y = height - bottom - bar_height
        color = "#2f855a" if value < 1.0 else "#c53030"
        pieces.append(f'<rect x="{center-bar_width/2:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="{color}"/>')
        pieces.append(f'<text x="{center:.1f}" y="{max(top+12,y-6):.1f}" text-anchor="middle" font-family="sans-serif" font-size="11">{value:.3f}</text>')
        pieces.append(f'<text x="{center:.1f}" y="{height-bottom+22}" text-anchor="middle" font-family="sans-serif" font-size="11">λ/ρ={row["decay_rate_ratio"]:g}</text>')
    pieces.append(f'<text x="18" y="{top+plot_height/2:.1f}" transform="rotate(-90 18 {top+plot_height/2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="12">observer / uncorrected</text>')
    pieces.append("</svg>\n")
    path.write_text("\n".join(pieces), encoding="utf-8")


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    _validate_config(config)
    output = safe_new_output(args.output)
    commit, initial_status = git_metadata()
    if not args.smoke and initial_status:
        raise RuntimeError(f"formal runs require a clean worktree: {initial_status!r}")

    output.mkdir(parents=True)
    for name in ("logs", "figures", "runs"):
        (output / name).mkdir()
    logger = configure_logger(output)
    started_wall = datetime.now().astimezone()
    started = time.monotonic()
    command = shlex.join([sys.executable, "-m", "src.heat_observer.run", *sys.argv[1:]])
    write_json(output / "config.json", config)
    (output / "command.txt").write_text(command + "\n", encoding="utf-8")
    (output / "environment.txt").write_text(environment_text(), encoding="utf-8")
    initial_source_manifest = _source_manifest(config_path)
    write_json(output / "source_manifest.json", initial_source_manifest)

    experiment = config["experiment"]
    thresholds = config["thresholds"]
    training_config = config["training"]
    n = int(experiment["interior_points"])
    sensors_zero_based = [int(value) - 1 for value in experiment["sensor_indices_one_based"]]
    system = build_heat_system(
        n,
        sensors_zero_based,
        diffusivity=float(experiment["diffusivity"]),
        length=float(experiment["domain_length"]),
    )
    observability = observability_diagnostics(system.A, system.C)
    if not observability.is_observable:
        raise RuntimeError(f"configured pair is not observable: {json_ready(observability)}")
    system_spectrum = linalg.eigvalsh(system.A)
    rho = -float(np.max(system_spectrum))
    ratios = [float(value) for value in experiment["decay_rate_ratios"]]
    trajectory_seeds = [int(value) for value in experiment["trajectory_seeds"]]
    training_seeds = [int(value) for value in training_config["seeds"]]
    if args.smoke:
        ratios = ratios[: int(experiment["smoke_decay_rate_count"])]
        trajectory_seeds = trajectory_seeds[: int(experiment["smoke_trajectory_seed_count"])]
        training_seeds = training_seeds[: int(training_config["smoke_seed_count"])]

    case_rows: list[dict[str, Any]] = []
    trajectory_rows: list[dict[str, Any]] = []
    series_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    solutions_payload: dict[str, Any] = {}
    primary_solutions: dict[float, DeterministicObserverSolution] = {}
    cross_passed = True

    for ratio in ratios:
        decay_shift = ratio * rho
        slug = _lambda_slug(decay_shift)
        logger.info("deterministic ratio=%g lambda=%.12g", ratio, decay_shift)
        solved: dict[str, DeterministicObserverSolution] = {}
        method_metrics: dict[str, dict[str, Any]] = {}
        for method in experiment["methods"]:
            method_started = time.monotonic()
            solution = solve_deterministic_observer(
                system.A,
                system.C,
                decay_shift,
                method=method,
                residual_tolerance=float(thresholds["normalized_dynamics_residual"]),
            )
            runtime_rows.append(
                {
                    "stage": "deterministic",
                    "decay_rate_ratio": ratio,
                    "decay_shift": decay_shift,
                    "method": method,
                    "seed": "",
                    "duration_seconds": time.monotonic() - method_started,
                }
            )
            if solution.T_error is None:
                raise RuntimeError(f"{method} returned a singular transform")
            metrics = evaluate_observer(
                system.A,
                system.C,
                solution.target,
                solution.P,
                solution.L,
                solution.T_error,
                decay_shift,
                thresholds,
                mode="deterministic",
            )
            solved[method] = solution
            method_metrics[method] = metrics

        primary_method = str(experiment["primary_method"])
        primary = solved[primary_method]
        primary_solutions[ratio] = primary
        ratio_payload: dict[str, Any] = {}
        for method in experiment["methods"]:
            solution = solved[method]
            metrics = method_metrics[method]
            cross_p = relative_error(solution.P, primary.P)
            cross_l = relative_error(solution.L, primary.L)
            cross_ok = max(cross_p, cross_l) < float(thresholds["cross_solver_relative_error"])
            cross_passed = cross_passed and cross_ok
            case_rows.append(
                {
                    "decay_rate_ratio": ratio,
                    "decay_shift": decay_shift,
                    "method": method,
                    "solver_success": solution.diagnostics.success,
                    "cross_to_primary_p_relative_error": cross_p,
                    "cross_to_primary_l_relative_error": cross_l,
                    "cross_to_primary_success": cross_ok,
                    **_scalar_metrics(metrics),
                    "linear_system_rank": solution.diagnostics.linear.rank,
                    "linear_system_columns": solution.diagnostics.linear.columns,
                    "linear_system_condition_number": solution.diagnostics.linear.condition_number,
                    "linear_system_backward_error": solution.diagnostics.linear.relative_backward_error,
                }
            )
            ratio_payload[method] = {
                "P": solution.P,
                "L": solution.L,
                "T_error": solution.T_error,
                "S": solution.S,
                "K_dual": solution.K_dual,
                "metrics": metrics,
                "diagnostics": solution.diagnostics,
            }
        solutions_payload[f"ratio_{ratio:g}"] = ratio_payload

        initial_errors = build_initial_errors(system.A, system.C, system.dx, trajectory_seeds)
        target_alpha = float(np.max(linalg.eigvals(primary.target).real))
        horizon = float(experiment["target_decay_horizons"]) / abs(target_alpha)
        fastest_rate = max(
            abs(float(np.min(system_spectrum))),
            abs(float(np.min(linalg.eigvalsh(primary.target)))),
        )
        early_end = min(
            horizon,
            float(experiment["trajectory_fast_decay_horizons"]) / fastest_rate,
        )
        early_times = np.linspace(
            0.0,
            early_end,
            int(experiment["trajectory_early_points"]),
            dtype=np.float64,
        )
        if early_end < horizon:
            late_times = np.linspace(
                early_end,
                horizon,
                int(experiment["trajectory_late_points"]),
                dtype=np.float64,
            )[1:]
            times = np.concatenate([early_times, late_times])
        else:
            times = early_times
        for initial in initial_errors:
            baseline = simulate_error(system.A, initial.values, times, system.dx)
            observer = simulate_error(primary.error_generator, initial.values, times, system.dx)
            trajectory_rows.append(
                {
                    "decay_rate_ratio": ratio,
                    "decay_shift": decay_shift,
                    "initial_name": initial.name,
                    "initial_kind": initial.kind,
                    "seed": "" if initial.seed is None else initial.seed,
                    "modal_index": "" if initial.modal_index is None else initial.modal_index,
                    "modal_eigenvalue": "" if initial.modal_eigenvalue is None else initial.modal_eigenvalue,
                    "modal_visibility": "" if initial.modal_visibility is None else initial.modal_visibility,
                    "horizon": horizon,
                    "baseline_final_norm": baseline.final_norm,
                    "observer_final_norm": observer.final_norm,
                    "final_norm_ratio": observer.final_norm / max(baseline.final_norm, np.finfo(np.float64).tiny),
                    "baseline_maximum_amplification": baseline.maximum_amplification,
                    "observer_maximum_amplification": observer.maximum_amplification,
                    "baseline_integrated_error": baseline.integrated_error,
                    "observer_integrated_error": observer.integrated_error,
                    "integrated_error_ratio": observer.integrated_error / max(baseline.integrated_error, np.finfo(np.float64).tiny),
                    "baseline_late_log_decay_slope": baseline.late_log_decay_slope,
                    "observer_late_log_decay_slope": observer.late_log_decay_slope,
                    "finite": baseline.finite and observer.finite,
                }
            )
            for index, time_value in enumerate(times):
                series_rows.append(
                    {
                        "decay_rate_ratio": ratio,
                        "decay_shift": decay_shift,
                        "initial_name": initial.name,
                        "time_index": index,
                        "time": float(time_value),
                        "baseline_norm": float(baseline.physical_norms[index]),
                        "observer_norm": float(observer.physical_norms[index]),
                    }
                )

        if bool(training_config.get("enabled", False)):
            for seed in training_seeds:
                logger.info("training ratio=%g seed=%d", ratio, seed)
                result = train_joint(
                    system.A, system.C, primary.target, seed, training_config
                )
                metrics = evaluate_observer(
                    system.A,
                    system.C,
                    primary.target,
                    result.P,
                    result.L,
                    result.T_error,
                    decay_shift,
                    thresholds,
                    mode="training",
                    oracle=(primary.P, primary.L),
                )
                run_directory = output / "runs" / f"lambda_{slug}" / f"seed_{seed}"
                run_directory.mkdir(parents=True)
                write_csv(run_directory / "history.csv", result.history)
                write_json(
                    run_directory / "result.json",
                    {
                        "decay_rate_ratio": ratio,
                        "decay_shift": decay_shift,
                        "seed": seed,
                        "steps": result.steps,
                        "stop_reason": result.stop_reason,
                        "S": result.S,
                        "K_dual": result.K_dual,
                        "P": result.P,
                        "L": result.L,
                        "T_error": result.T_error,
                        "metrics": metrics,
                    },
                )
                training_rows.append(
                    {
                        "decay_rate_ratio": ratio,
                        "decay_shift": decay_shift,
                        "seed": seed,
                        "steps": result.steps,
                        "stop_reason": result.stop_reason,
                        "final_scaled_loss": result.final_loss,
                        "final_scaled_dynamics_loss": result.final_dynamics_loss,
                        "final_constraint_loss": result.final_constraint_loss,
                        **_scalar_metrics(metrics),
                    }
                )
                runtime_rows.append(
                    {
                        "stage": "training",
                        "decay_rate_ratio": ratio,
                        "decay_shift": decay_shift,
                        "method": "adam",
                        "seed": seed,
                        "duration_seconds": result.duration_seconds,
                    }
                )

    deterministic_passed = bool(
        case_rows
        and all(bool(row["solver_success"]) and bool(row["success"]) for row in case_rows)
        and cross_passed
    )
    training_passed = bool(training_rows and all(bool(row["success"]) for row in training_rows))
    ratio_summaries: list[dict[str, Any]] = []
    for ratio in ratios:
        selected = [row for row in trajectory_rows if float(row["decay_rate_ratio"]) == ratio]
        core_selected = [
            row for row in selected if str(row["initial_kind"]) in {"slow_mode", "random"}
        ]
        weak_selected = [
            row for row in selected if str(row["initial_kind"]) == "weakest_observed_mode"
        ]
        slow_selected = [row for row in selected if str(row["initial_kind"]) == "slow_mode"]
        median_integrated = float(
            np.median([float(row["integrated_error_ratio"]) for row in core_selected])
        )
        median_final = float(
            np.median([float(row["final_norm_ratio"]) for row in core_selected])
        )
        slow_slope = float(slow_selected[0]["observer_late_log_decay_slope"])
        required_slope = -rho - float(thresholds["required_decay_shift_fraction"]) * ratio * rho
        core_success = bool(
            core_selected
            and all(bool(row["finite"]) for row in selected)
            and median_integrated
            < float(thresholds["maximum_core_median_integrated_error_ratio"])
            and median_final < float(thresholds["maximum_core_median_final_norm_ratio"])
            and math.isfinite(slow_slope)
            and slow_slope <= required_slope
        )
        ratio_summaries.append(
            {
                "decay_rate_ratio": ratio,
                "decay_shift": ratio * rho,
                "core_trajectory_success": core_success,
                "core_trajectory_cases": len(core_selected),
                "median_integrated_error_ratio": median_integrated,
                "median_final_norm_ratio": median_final,
                "slow_mode_observer_decay_slope": slow_slope,
                "required_slow_mode_decay_slope": required_slope,
                "weakest_observed_integrated_error_ratio": (
                    float(weak_selected[0]["integrated_error_ratio"])
                    if weak_selected
                    else math.nan
                ),
                "maximum_observer_amplification": max(float(row["observer_maximum_amplification"]) for row in selected),
            }
        )
    trajectory_passed = bool(
        trajectory_rows
        and all(bool(row["finite"]) for row in trajectory_rows)
        and all(bool(row["core_trajectory_success"]) for row in ratio_summaries)
    )
    final_commit, final_status = git_metadata()
    final_source_manifest = _source_manifest(config_path)
    source_unchanged = commit == final_commit and initial_source_manifest == final_source_manifest
    execution_state_valid = bool(
        source_unchanged and (args.smoke or not final_status)
    )
    core_benchmark_passed = bool(
        deterministic_passed and trajectory_passed and execution_state_valid
    )
    training_enabled = bool(training_config.get("enabled", False))
    overall_passed = bool(
        core_benchmark_passed and (not training_enabled or training_passed)
    )
    criteria_status = (
        "met"
        if overall_passed
        else "partially_met"
        if core_benchmark_passed
        else "not_met"
    )
    summary = {
        "execution_status": "completed" if execution_state_valid else "invalidated_source_changed",
        "criteria_status": criteria_status,
        "overall_passed": overall_passed,
        "core_benchmark_passed": core_benchmark_passed,
        "deterministic_passed": deterministic_passed,
        "trajectory_passed": trajectory_passed,
        "training_required_for_overall": training_enabled,
        "training_passed": training_passed,
        "source_unchanged_during_run": source_unchanged,
        "smoke": bool(args.smoke),
        "n_states": n,
        "sensor_indices_one_based": list(experiment["sensor_indices_one_based"]),
        "natural_decay_rate": rho,
        "observability": observability,
        "deterministic_cases": len(case_rows),
        "deterministic_successes": sum(bool(row["success"]) for row in case_rows),
        "trajectory_cases": len(trajectory_rows),
        "training_runs": len(training_rows),
        "training_successes": sum(bool(row["success"]) for row in training_rows),
        "ratio_summaries": ratio_summaries,
    }
    write_csv(output / "cases.csv", case_rows)
    write_csv(output / "trajectories.csv", trajectory_rows)
    write_csv(output / "trajectory_series.csv", series_rows)
    if training_rows:
        write_csv(output / "training.csv", training_rows)
    else:
        (output / "training.csv").write_text("\n", encoding="utf-8")
    write_csv(output / "runtime.csv", runtime_rows)
    write_json(output / "solutions.json", solutions_payload)
    write_json(output / "summary.json", summary)
    _write_summary_svg(output / "figures" / "integrated_error_ratio.svg", ratio_summaries)
    finished_wall = datetime.now().astimezone()
    write_json(
        output / "metadata.json",
        {
            "started_at": started_wall.isoformat(),
            "finished_at": finished_wall.isoformat(),
            "duration_seconds": time.monotonic() - started,
            "git_commit": commit,
            "final_git_commit": final_commit,
            "initial_git_status": initial_status,
            "final_git_status": final_status,
            "source_unchanged_during_run": source_unchanged,
            "output": str(output),
            "command": command,
        },
    )
    logger.info(
        "completed overall_passed=%s deterministic=%s trajectories=%s training=%s",
        summary["overall_passed"],
        deterministic_passed,
        trajectory_passed,
        training_passed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
