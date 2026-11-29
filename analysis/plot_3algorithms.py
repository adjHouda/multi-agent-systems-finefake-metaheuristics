import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

RAW_DIR = PROJECT_ROOT / "results" / "benchmarks" / "raw"
SUMMARY_DIR = PROJECT_ROOT / "results" / "benchmarks" / "summaries"

BOXPLOT_DIR = PROJECT_ROOT / "results" / "figures" / "boxplots"
MEAN_STD_DIR = PROJECT_ROOT / "results" / "figures" / "mean_std"
CONVERGENCE_DIR = PROJECT_ROOT / "results" / "figures" / "convergence"

RAW_FILE = RAW_DIR / "benchmark_raw_results_3algorithms.csv"
CONVERGENCE_FILE = SUMMARY_DIR / "benchmark_convergence_3algorithms.csv"

# Create output directories if they do not exist
for directory in [BOXPLOT_DIR, MEAN_STD_DIR, CONVERGENCE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


ALGORITHMS = ["BTOA", "SSO", "Hybrid"]


# ---------------------------------------------------------
# Load raw results
# ---------------------------------------------------------

results = defaultdict(list)

with open(RAW_FILE, "r", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        key = (
            row["benchmark"],
            int(row["dimension"]),
            row["algorithm"],
        )

        results[key].append(float(row["best_fitness"]))


benchmarks = sorted({key[0] for key in results})
dimensions = sorted({key[1] for key in results})


# ---------------------------------------------------------
# 1. Boxplots
# ---------------------------------------------------------

for benchmark in benchmarks:
    for dimension in dimensions:

        data = [
            results[(benchmark, dimension, algorithm)]
            for algorithm in ALGORITHMS
        ]

        plt.figure(figsize=(8, 5))

        plt.boxplot(
            data,
            tick_labels=ALGORITHMS,
            showmeans=True,
        )

        plt.title(
            f"{benchmark} - Dimension {dimension}"
        )
        plt.ylabel("Final fitness (lower is better)")
        plt.xlabel("Algorithm")
        plt.grid(axis="y", alpha=0.3)

        plt.tight_layout()

        filename = (
            f"boxplot_{benchmark.lower()}_D{dimension}.png"
        )

        plt.savefig(BOXPLOT_DIR / filename, dpi=300)
        plt.close()


# ---------------------------------------------------------
# 2. Mean and standard deviation
# ---------------------------------------------------------

for benchmark in benchmarks:
    for dimension in dimensions:

        means = []
        stds = []

        for algorithm in ALGORITHMS:
            values = np.asarray(
                results[(benchmark, dimension, algorithm)]
            )

            means.append(np.mean(values))
            stds.append(np.std(values, ddof=1))

        x = np.arange(len(ALGORITHMS))

        plt.figure(figsize=(8, 5))

        plt.bar(x, means, yerr=stds, capsize=5)

        plt.xticks(x, ALGORITHMS)
        plt.ylabel("Final fitness")
        plt.title(
            f"Mean fitness and standard deviation: "
            f"{benchmark} D={dimension}"
        )
        plt.grid(axis="y", alpha=0.3)

        plt.tight_layout()

        filename = (
            f"mean_std_{benchmark.lower()}_D{dimension}.png"
        )

        plt.savefig(MEAN_STD_DIR / filename, dpi=300)
        plt.close()


# ---------------------------------------------------------
# 3. Convergence curves
# ---------------------------------------------------------

convergence = defaultdict(lambda: defaultdict(list))

with open(CONVERGENCE_FILE, "r", newline="") as file:
    reader = csv.DictReader(file)

    print("Convergence CSV columns:", reader.fieldnames)

    for row in reader:
        benchmark = row["benchmark"]
        dimension = int(row["dimension"])
        algorithm = row["algorithm"]

        evaluations = int(float(row["evaluations"]))
        fitness = float(row["best_fitness"])

        key = (benchmark, dimension, algorithm)

        convergence[key][evaluations].append(fitness)


for benchmark in benchmarks:
    for dimension in dimensions:

        plt.figure(figsize=(9, 5))

        for algorithm in ALGORITHMS:

            key = (benchmark, dimension, algorithm)

            checkpoints = convergence[key]

            if not checkpoints:
                continue

            x_values = sorted(checkpoints.keys())

            y_values = [
                np.mean(checkpoints[x])
                for x in x_values
            ]

            plt.plot(
                x_values,
                y_values,
                label=algorithm,
            )

        plt.xlabel("Objective function evaluations")
        plt.ylabel("Best fitness (mean across runs)")
        plt.title(
            f"Convergence comparison: {benchmark} D={dimension}"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        filename = (
            f"convergence_{benchmark.lower()}_D{dimension}.png"
        )

        plt.savefig(CONVERGENCE_DIR / filename, dpi=300)
        plt.close()


print("\nVisualization generation completed.")
print("Generated boxplots, mean/std plots and convergence plots.")

print("\nOutput directories:")
print(f"Boxplots:     {BOXPLOT_DIR}")
print(f"Mean/std:     {MEAN_STD_DIR}")
print(f"Convergence:  {CONVERGENCE_DIR}")