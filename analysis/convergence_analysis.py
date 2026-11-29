import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "benchmark_convergence.csv"

OUTPUT_DIR = Path("convergence_plots")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_CSV = "convergence_summary.csv"

POPULATION_SIZE = 30
MAX_EVALUATIONS = 3030
EVALUATION_STEP = 30

EXPECTED_RUNS = 30
ALGORITHMS = ["BTOA", "SSO"]

EVALUATION_GRID = list(
    range(
        POPULATION_SIZE,
        MAX_EVALUATIONS + 1,
        EVALUATION_STEP
    )
)


# ============================================================
# LOAD AND VALIDATE RAW DATA
# ============================================================

def load_data():

    runs = defaultdict(list)

    with open(INPUT_FILE, "r", newline="") as file:

        reader = csv.DictReader(file)

        required_columns = {
            "benchmark",
            "dimension",
            "algorithm",
            "seed",
            "evaluations",
            "best_fitness"
        }

        if not required_columns.issubset(reader.fieldnames):
            raise ValueError("Missing required CSV columns.")

        for row in reader:

            benchmark = row["benchmark"]
            dimension = int(row["dimension"])
            algorithm = row["algorithm"]
            seed = int(row["seed"])
            evaluations = int(row["evaluations"])
            fitness = float(row["best_fitness"])

            if algorithm not in ALGORITHMS:
                raise ValueError(
                    f"Unexpected algorithm: {algorithm}"
                )

            if not math.isfinite(fitness):
                raise ValueError("Non-finite fitness detected.")

            if fitness < 0:
                raise ValueError(
                    "Negative fitness detected. "
                    "Logarithmic plots require nonnegative values."
                )

            runs[
                (benchmark, dimension, algorithm, seed)
            ].append((evaluations, fitness))

    if not runs:
        raise ValueError("No convergence data found.")

    # Sort and validate every run.
    for key, points in runs.items():

        points.sort(key=lambda item: item[0])

        evaluations = [p[0] for p in points]
        fitness_values = [p[1] for p in points]

        if len(evaluations) != len(set(evaluations)):
            raise ValueError(f"Duplicate evaluation counts in {key}")

        if evaluations[0] > POPULATION_SIZE:
            raise ValueError(f"Missing initial population result in {key}")

        if evaluations[-1] != MAX_EVALUATIONS:
            raise ValueError(
                f"Run {key} did not reach {MAX_EVALUATIONS} evaluations."
            )

        # Best-so-far fitness must never increase.
        for previous, current in zip(
            fitness_values,
            fitness_values[1:]
        ):

            if current > previous + 1e-12:
                raise ValueError(
                    f"Best-so-far fitness increased in run {key}."
                )

    return runs


# ============================================================
# INTERPOLATE ON A COMMON EVALUATION GRID
# ============================================================

def align_run(points):

    """
    Use the last recorded best-so-far value at or before
    each common evaluation count.

    This is a step-function interpretation of convergence,
    not linear interpolation.
    """

    aligned = []

    point_index = 0
    current_fitness = None

    for evaluation in EVALUATION_GRID:

        while (
            point_index < len(points)
            and points[point_index][0] <= evaluation
        ):

            current_fitness = points[point_index][1]
            point_index += 1

        if current_fitness is None:
            raise ValueError("Cannot align a run.")

        aligned.append(current_fitness)

    return aligned


# ============================================================
# PERCENTILE
# ============================================================

def percentile(values, percentage):

    values = sorted(values)

    position = (len(values) - 1) * percentage

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    weight = position - lower

    return (
        values[lower] * (1 - weight)
        + values[upper] * weight
    )


# ============================================================
# AGGREGATE 30 RUNS
# ============================================================

def aggregate_results(runs):

    grouped = defaultdict(dict)

    for (benchmark, dimension, algorithm, seed), points in runs.items():

        grouped[
            (benchmark, dimension, algorithm)
        ][seed] = align_run(points)

    aggregated = {}

    for key, seed_results in grouped.items():

        if len(seed_results) != EXPECTED_RUNS:
            raise ValueError(
                f"{key}: expected {EXPECTED_RUNS} runs, "
                f"found {len(seed_results)}."
            )

        aggregated[key] = []

        for index, evaluation in enumerate(EVALUATION_GRID):

            values = [
                result[index]
                for result in seed_results.values()
            ]

            aggregated[key].append({

                "evaluations": evaluation,

                "mean": statistics.mean(values),

                "median": statistics.median(values),

                "std": statistics.stdev(values),

                "q1": percentile(values, 0.25),

                "q3": percentile(values, 0.75),

                "minimum": min(values),

                "maximum": max(values),

            })

    return aggregated


# ============================================================
# SAVE AGGREGATED DATA
# ============================================================

def save_summary(aggregated):

    fieldnames = [
        "benchmark",
        "dimension",
        "algorithm",
        "evaluations",
        "mean",
        "median",
        "std",
        "q1",
        "q3",
        "minimum",
        "maximum"
    ]

    with open(OUTPUT_CSV, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for (benchmark, dimension, algorithm), rows in aggregated.items():

            for row in rows:

                writer.writerow({

                    "benchmark": benchmark,
                    "dimension": dimension,
                    "algorithm": algorithm,
                    **row

                })


# ============================================================
# GENERATE CONVERGENCE PLOTS
# ============================================================

def create_plots(aggregated):

    conditions = sorted({
        (benchmark, dimension)
        for benchmark, dimension, algorithm in aggregated
    })

    for benchmark, dimension in conditions:

        btoa = aggregated[
            (benchmark, dimension, "BTOA")
        ]

        sso = aggregated[
            (benchmark, dimension, "SSO")
        ]

        x = EVALUATION_GRID

        plt.figure(figsize=(10, 6))

        for algorithm, rows in [
            ("BTOA", btoa),
            ("SSO", sso)
        ]:

            means = [row["mean"] for row in rows]
            q1 = [row["q1"] for row in rows]
            q3 = [row["q3"] for row in rows]

            plt.plot(
                x,
                means,
                label=f"{algorithm} mean",
                linewidth=2
            )

            plt.fill_between(
                x,
                q1,
                q3,
                alpha=0.18,
                label=f"{algorithm} IQR"
            )

        plt.xlabel("Function evaluations")
        plt.ylabel("Best-so-far fitness")

        plt.title(
            f"{benchmark} - Dimension {dimension}"
        )

        plt.yscale("log")

        plt.grid(True, which="both", alpha=0.3)
        plt.legend()

        plt.tight_layout()

        filename = (
            OUTPUT_DIR /
            f"{benchmark.lower()}_D{dimension}.png"
        )

        plt.savefig(
            filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {filename}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CONVERGENCE ANALYSIS: BTOA vs SSO")
    print("=" * 70)

    runs = load_data()

    print(f"\nRaw runs loaded: {len(runs)}")
    print(f"Common evaluation points: {len(EVALUATION_GRID)}")
    print(f"Evaluation budget: {MAX_EVALUATIONS}")

    aggregated = aggregate_results(runs)

    print("\nAggregation completed.")

    save_summary(aggregated)

    print(f"Saved: {OUTPUT_CSV}")

    create_plots(aggregated)

    print("\nConvergence analysis completed successfully.")


if __name__ == "__main__":
    main()