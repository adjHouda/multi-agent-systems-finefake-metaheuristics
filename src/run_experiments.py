"""
FineFake experiments: one algorithm per execution.

Features:
- BTOA, SSO, or Hybrid selected through --algorithm.
- Independent seeds.
- Atomic CSV checkpoints after every completed run.
- Automatic ZIP backup after every completed run.
- Clickable download links in Kaggle.
- Experiment configuration validation.
- Resume from completed runs or a downloaded checkpoint ZIP.
- Evaluation-budget verification.
- Optional metadata file.
"""

import argparse
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from fitness import MLPFitness, decode_solution
from optimizers import BTOA, SSO, HybridBTOA_SSO


FEATURE_FILE = (
    "/kaggle/input/datasets/adjenegnourelhouda/"
    "feature-extraction-result-v1/features/features.npz"
)

METADATA_FILE = (
    "/kaggle/input/datasets/adjenegnourelhouda/"
    "feature-extraction-result-v1/features/metadata.csv"
)

POPULATION_SIZE = 16
BASE_SEED = 42
BOUNDS = [(0, 1)] * 6


def save_csv_atomic(dataframe, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    temporary_file = filepath.with_suffix(
        filepath.suffix + ".tmp"
    )

    dataframe.to_csv(temporary_file, index=False)
    temporary_file.replace(filepath)


def save_json_atomic(data, filepath):
    filepath = Path(filepath)
    temporary_file = filepath.with_suffix(".json.tmp")

    with open(temporary_file, "w") as f:
        json.dump(data, f, indent=4, sort_keys=True)

    temporary_file.replace(filepath)


def load_csv(filepath):
    filepath = Path(filepath)

    if filepath.exists():
        return pd.read_csv(filepath)

    return pd.DataFrame()


def create_checkpoint_zip(
    results_file,
    convergence_file,
    config_file,
    backup_dir,
    algorithm,
):
    backup_dir = Path(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)

    zip_file = backup_dir / f"{algorithm}_checkpoint_latest.zip"
    temporary_zip = backup_dir / f"{algorithm}_checkpoint_latest.tmp"

    with zipfile.ZipFile(
        temporary_zip,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:

        archive.write(results_file, arcname="results.csv")
        archive.write(
            convergence_file,
            arcname="convergence.csv",
        )
        archive.write(
            config_file,
            arcname="experiment_config.json",
        )

    temporary_zip.replace(zip_file)

    return zip_file


def restore_checkpoint_zip(zip_path, output_dir):
    zip_path = Path(zip_path)
    output_dir = Path(output_dir)

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Checkpoint ZIP not found: {zip_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    allowed_files = {
        "results.csv",
        "convergence.csv",
        "experiment_config.json",
    }

    with zipfile.ZipFile(zip_path, "r") as archive:
        available_files = set(archive.namelist())

        missing = allowed_files - available_files

        if missing:
            raise ValueError(
                f"Checkpoint ZIP is missing: {missing}"
            )

        for filename in allowed_files:
            with archive.open(filename) as source:
                destination = output_dir / filename

                with open(destination, "wb") as target:
                    target.write(source.read())

    print(f"Checkpoint restored from: {zip_path}")


def show_download_links(zip_file, results_file, convergence_file):
    print("\n" + "=" * 65)
    print("DOWNLOAD YOUR CHECKPOINT")
    print("=" * 65)

    print(f"ZIP: {zip_file}")
    print(f"Results: {results_file}")
    print(f"Convergence: {convergence_file}")

    try:
        from IPython.display import FileLink, display

        print("\nClick to download the complete checkpoint:")
        display(FileLink(str(zip_file)))

        print("\nIndividual CSV downloads:")
        display(FileLink(str(results_file)))
        display(FileLink(str(convergence_file)))

    except ImportError:
        print("Download the files using the Kaggle Files panel.")


def run_one(
    algorithm,
    seed,
    budget,
    feature_file,
    split_file,
    metadata_file,
    population_size,
):
    print("\n" + "=" * 65)
    print(f"Algorithm: {algorithm}")
    print(f"Seed: {seed}")
    print(f"Evaluation budget: {budget}")
    print("=" * 65)

    fitness = MLPFitness(
        feature_file=str(feature_file),
        split_file=str(split_file),
        metadata_file=(
            str(metadata_file)
            if metadata_file is not None
            else None
        ),
        random_state=42,
    )

    max_iterations = math.ceil(
        budget / population_size
    )

    start_time = time.time()

    common_arguments = {
        "objective": fitness,
        "bounds": BOUNDS,
        "population_size": population_size,
        "max_iterations": max_iterations,
        "seed": seed,
        "max_evaluations": budget,
    }

    if algorithm == "BTOA":
        optimizer = BTOA(**common_arguments)

    elif algorithm == "SSO":
        optimizer = SSO(**common_arguments)

    elif algorithm == "Hybrid":
        optimizer = HybridBTOA_SSO(
            **common_arguments,
            btoa_fraction=0.5,
        )

    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    result = optimizer.optimize()
    elapsed_time = time.time() - start_time

    actual_evaluations = int(result["evaluations"])

    if actual_evaluations != budget:
        raise RuntimeError(
            f"Expected {budget} evaluations, "
            f"received {actual_evaluations}."
        )

    experiment = {
        "algorithm": algorithm,
        "seed": seed,
        "best_fitness": float(result["best_fitness"]),
        "best_macro_f1": float(1 - result["best_fitness"]),
        "evaluations": actual_evaluations,
        "budget": budget,
        "elapsed_seconds": elapsed_time,
        "best_position": json.dumps(
            result["best_position"].tolist()
        ),
        "best_parameters": json.dumps(
            decode_solution(result["best_position"])
        ),
    }

    if algorithm == "Hybrid":
        btoa_evaluations = int(result["btoa_evaluations"])
        sso_evaluations = int(result["sso_evaluations"])

        if btoa_evaluations + sso_evaluations != budget:
            raise RuntimeError(
                "Hybrid stage evaluations do not sum to budget."
            )

        experiment["btoa_evaluations"] = btoa_evaluations
        experiment["sso_evaluations"] = sso_evaluations

    convergence = pd.DataFrame({
        "algorithm": algorithm,
        "seed": seed,
        "evaluation": result["history_evaluations"],
        "best_fitness": result["history"],
    })

    print("\nExperiment completed.")
    print(f"Validation Macro-F1: {experiment['best_macro_f1']:.6f}")
    print(f"Evaluations: {actual_evaluations}")
    print(f"Elapsed time: {elapsed_time / 60:.2f} minutes")

    fitness.print_performance_statistics()

    return experiment, convergence


def main():
    parser = argparse.ArgumentParser(
        description="FineFake single-algorithm experiments"
    )

    parser.add_argument(
        "--algorithm",
        required=True,
        choices=["BTOA", "SSO", "Hybrid"],
    )

    parser.add_argument(
        "--feature-file",
        default=FEATURE_FILE,
    )

    parser.add_argument(
        "--split-file",
        required=True,
    )

    parser.add_argument(
        "--metadata-file",
        default=METADATA_FILE,
    )

    parser.add_argument(
        "--output-dir",
        default=None,
    )

    parser.add_argument(
        "--population-size",
        type=int,
        default=POPULATION_SIZE,
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--budget",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--base-seed",
        type=int,
        default=BASE_SEED,
    )

    parser.add_argument(
        "--resume-zip",
        default=None,
        help="Path to a previously downloaded checkpoint ZIP.",
    )

    args = parser.parse_args()

    algorithm = args.algorithm

    feature_file = Path(args.feature_file)
    split_file = Path(args.split_file)

    metadata_file = (
        Path(args.metadata_file)
        if args.metadata_file
        else None
    )

    if metadata_file is not None and not metadata_file.exists():
        print(
            "Metadata file not found. "
            "Continuing without optional metadata verification."
        )
        metadata_file = None

    if not feature_file.exists():
        raise FileNotFoundError(
            f"Feature file not found: {feature_file}"
        )

    if not split_file.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_file}"
        )

    if args.population_size < 3:
        raise ValueError("Population size must be at least 3.")

    if args.runs < 1:
        raise ValueError("Number of runs must be positive.")

    if algorithm in ("BTOA", "SSO"):
        minimum_budget = args.population_size + 1
    else:
        minimum_budget = 2 * args.population_size + 2

    budget = (
        args.budget
        if args.budget is not None
        else minimum_budget
    )

    if budget < minimum_budget:
        raise ValueError(
            f"{algorithm} requires at least {minimum_budget} "
            f"evaluations with population size "
            f"{args.population_size}."
        )

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(
            f"/kaggle/working/results/{algorithm}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    results_file = output_dir / "results.csv"
    convergence_file = output_dir / "convergence.csv"
    config_file = output_dir / "experiment_config.json"

    backup_dir = Path("/kaggle/working/checkpoint_backups")

    # Restore a previously downloaded checkpoint if requested.
    if args.resume_zip:
        restore_checkpoint_zip(
            args.resume_zip,
            output_dir,
        )

    # Record all settings that determine experiment compatibility.
    experiment_config = {
        "algorithm": algorithm,
        "runs": args.runs,
        "base_seed": args.base_seed,
        "population_size": args.population_size,
        "budget": budget,
        "feature_file": str(feature_file),
        "split_file": str(split_file),
        "metadata_file": (
            str(metadata_file)
            if metadata_file is not None
            else None
        ),
        "bounds": BOUNDS,
    }

    if config_file.exists():
        with open(config_file, "r") as f:
            previous_config = json.load(f)

        if previous_config != experiment_config:
            raise ValueError(
                "Existing checkpoint configuration does not match "
                "this experiment. Use a separate output directory "
                "or restore the correct checkpoint."
            )

    elif results_file.exists() or convergence_file.exists():
        raise ValueError(
            "Existing CSV checkpoints have no configuration file. "
            "Do not mix them with a new experiment."
        )

    else:
        save_json_atomic(experiment_config, config_file)

    results_df = load_csv(results_file)
    convergence_df = load_csv(convergence_file)

    if not results_df.empty:
        if "algorithm" not in results_df.columns:
            raise ValueError(
                "Existing results file has no algorithm column."
            )

        if not (results_df["algorithm"] == algorithm).all():
            raise ValueError(
                "Output directory contains results for another algorithm."
            )

        completed = set(
            results_df["seed"].astype(int).tolist()
        )
    else:
        completed = set()

    seeds = [
        args.base_seed + i
        for i in range(args.runs)
    ]

    print("\n" + "=" * 65)
    print("FINEFAKE EXPERIMENT CONFIGURATION")
    print("=" * 65)
    print(f"Algorithm: {algorithm}")
    print(f"Runs: {args.runs}")
    print(f"Seeds: {seeds[0]} to {seeds[-1]}")
    print(f"Population size: {args.population_size}")
    print(f"Budget per run: {budget}")
    print(f"Planned evaluations: {args.runs * budget:,}")
    print(f"Already completed: {len(completed)}")
    print(f"Feature file: {feature_file}")
    print(f"Split file: {split_file}")
    print(f"Metadata file: {metadata_file}")
    print(f"Output directory: {output_dir}")
    print(f"Backup directory: {backup_dir}")
    print("=" * 65)

    for seed in seeds:

        if seed in completed:
            print(
                f"\nSkipping {algorithm}, seed {seed}: "
                "already completed."
            )
            continue

        experiment, convergence = run_one(
            algorithm=algorithm,
            seed=seed,
            budget=budget,
            feature_file=feature_file,
            split_file=split_file,
            metadata_file=metadata_file,
            population_size=args.population_size,
        )

        results_df = pd.concat(
            [results_df, pd.DataFrame([experiment])],
            ignore_index=True,
        )

        convergence_df = pd.concat(
            [convergence_df, convergence],
            ignore_index=True,
        )

        # Save both CSV files after every completed run.
        save_csv_atomic(results_df, results_file)
        save_csv_atomic(convergence_df, convergence_file)

        completed.add(seed)

        # Create an updated ZIP checkpoint after every completed run.
        zip_file = create_checkpoint_zip(
            results_file=results_file,
            convergence_file=convergence_file,
            config_file=config_file,
            backup_dir=backup_dir,
            algorithm=algorithm,
        )

        print("\nCHECKPOINT SAVED")
        print(f"Completed runs: {len(completed)}/{args.runs}")
        print(f"Results: {results_file}")
        print(f"Convergence: {convergence_file}")
        print(f"ZIP BACKUP: {zip_file}")

        # Show clickable download links immediately.
        show_download_links(
            zip_file,
            results_file,
            convergence_file,
        )

    print("\n" + "=" * 65)
    print("EXPERIMENT SESSION FINISHED")
    print("=" * 65)
    print(f"Algorithm: {algorithm}")
    print(f"Completed runs: {len(completed)}/{args.runs}")
    print(f"Results file: {results_file}")
    print(f"Convergence file: {convergence_file}")

    if zip_file if 'zip_file' in locals() else False:
        print(f"Final checkpoint ZIP: {zip_file}")


if __name__ == "__main__":
    main()