"""Reproduce the baseline milestone with paired held-out comparisons."""

import argparse
from dataclasses import asdict
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np


def load_components() -> None:
    """Support component repositories and their extracted GitHub archives."""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    for name in ("simulator", "data", "neural_network"):
        archive = root / f"{name}-main" / "__init__.py"
        if (root / name / "__init__.py").is_file() or not archive.is_file():
            continue
        spec = spec_from_file_location(name, archive)
        module = module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)


def timed_predictions(estimator, counts: np.ndarray) -> tuple[np.ndarray, float]:
    predictions = estimator.predict(counts)
    start = perf_counter()
    for _ in range(3):
        estimator.predict(counts)
    return predictions, (perf_counter() - start) * 1000 / (3 * len(counts))


def summarize(errors: np.ndarray, low_case: np.ndarray, ms: float) -> dict:
    return {
        "mae": float(errors.mean()),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "ms_per_outbreak": ms,
        "low_case_mae": float(errors[low_case].mean()) if low_case.any() else None,
        "other_mae": float(errors[~low_case].mean()) if (~low_case).any() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[3346, 3347, 3348])
    parser.add_argument("--output-dir", type=Path, default=Path("baseline/milestone_results"))
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct nonnegative integers")

    load_components()
    from baseline import SIRFitter
    from data import generate_dataset
    from neural_network import BetaEstimator
    from simulator import SIRConfig

    config = SIRConfig()
    beta_bounds = (0.08, 0.45)
    grid_size = 3701
    reduced_reporting = 0.5
    low_case_threshold = 20
    training = {"epochs": 300, "batch_size": 64, "learning_rate": 0.001, "patience": 30}
    fitter = SIRFitter(config, beta_bounds, grid_size)
    result = {
        "settings": {
            "simulation": asdict(config),
            "beta_bounds": beta_bounds,
            "grid_size": grid_size,
            "reduced_reporting": reduced_reporting,
            "low_case_threshold": low_case_threshold,
            "outbreaks": 5000,
            "split_fractions": [0.70, 0.15, 0.15],
            "hidden_size": 32,
            "training": training,
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "runs": [],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        dataset = generate_dataset(5000, seed, config, beta_bounds)
        train = dataset.split == "train"
        validation = dataset.split == "validation"
        test = dataset.split == "test"
        model = BetaEstimator(input_size=config.days, hidden_size=32, seed=seed)
        model.fit(
            dataset.counts[train], dataset.beta[train],
            dataset.counts[validation], dataset.beta[validation], **training,
        )

        reports = dataset.counts[test]
        beta = dataset.beta[test]
        thinning_rng = np.random.default_rng(np.random.SeedSequence([seed, 50]))
        thinned = thinning_rng.binomial(reports, reduced_reporting / config.reporting_probability)
        run = {
            "seed": seed,
            "split_sizes": [int(mask.sum()) for mask in (train, validation, test)],
            "best_epoch": model.best_epoch,
            "conditions": {},
        }
        predictions = {"outbreak_id": dataset.outbreak_id[test], "true_beta": beta}
        for condition, counts in (("standard", reports), ("reduced_reporting", thinned)):
            low_case = counts.sum(axis=1) <= low_case_threshold
            metrics = {"n": len(beta), "low_case_n": int(low_case.sum())}
            for method, estimator in (("baseline", fitter), ("network", model)):
                estimated, ms = timed_predictions(estimator, counts)
                metrics[method] = summarize(np.abs(beta - estimated), low_case, ms)
                predictions[f"{condition}_{method}_beta"] = estimated
            predictions[f"{condition}_counts"] = counts
            base_mae = metrics["baseline"]["mae"]
            metrics["network_mae_improvement_percent"] = (
                100 * (base_mae - metrics["network"]["mae"]) / base_mae if base_mae else None
            )
            run["conditions"][condition] = metrics

        np.savez_compressed(args.output_dir / f"predictions_{seed}.npz", **predictions)
        result["runs"].append(run)
        print(f"Finished seed {seed}", flush=True)

    result["summary"] = {}
    for condition in ("standard", "reduced_reporting"):
        runs = [run["conditions"][condition] for run in result["runs"]]
        baseline_mae = float(np.mean([run["baseline"]["mae"] for run in runs]))
        network_mae = float(np.mean([run["network"]["mae"] for run in runs]))
        result["summary"][condition] = {
            "baseline_mae": baseline_mae,
            "network_mae": network_mae,
            "network_mae_improvement_percent": (
                100 * (baseline_mae - network_mae) / baseline_mae if baseline_mae else None
            ),
        }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()