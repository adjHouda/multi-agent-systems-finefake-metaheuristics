import csv
import itertools
import math
from collections import defaultdict

import numpy as np
from scipy.stats import kruskal, mannwhitneyu


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

INPUT_FILE = "benchmark_raw_results_3algorithms.csv"

ALGORITHMS = ["BTOA", "SSO", "Hybrid"]

OUTPUT_SUMMARY = "statistical_descriptive_3algorithms.csv"
OUTPUT_OMNIBUS = "statistical_omnibus_3algorithms.csv"
OUTPUT_PAIRWISE = "statistical_pairwise_3algorithms.csv"


# ---------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------

def holm_correction(p_values):
    """
    Holm-Bonferroni correction.
    Returns adjusted p-values in their original order.
    """
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)

    order = np.argsort(p_values)
    adjusted = np.empty(n, dtype=float)

    running_max = 0.0

    for rank, index in enumerate(order):
        value = (n - rank) * p_values[index]
        running_max = max(running_max, value)
        adjusted[index] = min(running_max, 1.0)

    return adjusted


def cliff_delta(x, y):
    """
    Cliff's delta:
        positive -> values in x tend to be larger than y
        negative -> values in x tend to be smaller than y
        zero     -> no dominance
    """
    x = np.asarray(x)
    y = np.asarray(y)

    greater = 0
    smaller = 0

    for a in x:
        greater += np.sum(a > y)
        smaller += np.sum(a < y)

    return (greater - smaller) / (len(x) * len(y))


def effect_magnitude(delta):
    """
    Conventional qualitative interpretation of Cliff's delta.
    """
    magnitude = abs(delta)

    if magnitude < 0.147:
        return "Negligible"
    elif magnitude < 0.33:
        return "Small"
    elif magnitude < 0.474:
        return "Medium"
    else:
        return "Large"


def describe(values):
    values = np.asarray(values, dtype=float)

    q1 = np.percentile(values, 25)
    median = np.median(values)
    q3 = np.percentile(values, 75)

    return {
        "n": len(values),
        "mean": np.mean(values),
        "std": np.std(values, ddof=1),
        "median": median,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "best": np.min(values),
        "worst": np.max(values),
    }


# ---------------------------------------------------------
# Load raw benchmark results
# ---------------------------------------------------------

groups = defaultdict(list)

with open(INPUT_FILE, "r", newline="") as file:
    reader = csv.DictReader(file)

    if not reader.fieldnames:
        raise ValueError("The input CSV is empty or has no header.")

    required_columns = {"benchmark", "dimension", "algorithm"}

    missing = required_columns - set(reader.fieldnames)

    if missing:
        raise ValueError(
            f"Missing required CSV columns: {sorted(missing)}"
        )

    fitness_column = None

    for candidate in ["best_fitness", "fitness", "final_fitness"]:
        if candidate in reader.fieldnames:
            fitness_column = candidate
            break

    if fitness_column is None:
        raise ValueError(
            "Could not find a fitness column. "
            f"Available columns: {reader.fieldnames}"
        )

    for row in reader:
        benchmark = row["benchmark"]
        dimension = int(row["dimension"])
        algorithm = row["algorithm"]

        if algorithm not in ALGORITHMS:
            raise ValueError(
                f"Unexpected algorithm name: {algorithm}"
            )

        fitness = float(row[fitness_column])

        if not math.isfinite(fitness):
            raise ValueError(
                f"Non-finite fitness found: {row}"
            )

        groups[(benchmark, dimension, algorithm)].append(fitness)


# ---------------------------------------------------------
# Validate experimental data
# ---------------------------------------------------------

benchmarks = sorted({
    benchmark
    for benchmark, dimension, algorithm in groups
})

dimensions = sorted({
    dimension
    for benchmark, dimension, algorithm in groups
})

expected_conditions = len(benchmarks) * len(dimensions)

if expected_conditions != 8:
    raise ValueError(
        f"Expected 8 benchmark/dimension conditions, "
        f"found {expected_conditions}."
    )

for benchmark in benchmarks:
    for dimension in dimensions:
        for algorithm in ALGORITHMS:
            key = (benchmark, dimension, algorithm)

            if key not in groups:
                raise ValueError(f"Missing experiment group: {key}")

            if len(groups[key]) != 30:
                raise ValueError(
                    f"{key} has {len(groups[key])} runs instead of 30."
                )

print("DATA VALIDATION PASSED")
print(f"Benchmarks: {benchmarks}")
print(f"Dimensions: {dimensions}")
print("30 runs per algorithm in every condition.")
print("Total individual runs:", sum(map(len, groups.values())))


# ---------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------

descriptive_rows = []

for benchmark in benchmarks:
    for dimension in dimensions:
        for algorithm in ALGORITHMS:
            values = groups[(benchmark, dimension, algorithm)]
            stats = describe(values)

            descriptive_rows.append({
                "benchmark": benchmark,
                "dimension": dimension,
                "algorithm": algorithm,
                **stats,
            })


with open(OUTPUT_SUMMARY, "w", newline="") as file:
    fieldnames = descriptive_rows[0].keys()
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(descriptive_rows)


# ---------------------------------------------------------
# Omnibus Kruskal-Wallis tests
# ---------------------------------------------------------

omnibus_rows = []
omnibus_p_values = []

for benchmark in benchmarks:
    for dimension in dimensions:
        samples = [
            groups[(benchmark, dimension, algorithm)]
            for algorithm in ALGORITHMS
        ]

        statistic, p_value = kruskal(*samples)

        omnibus_p_values.append(p_value)

        omnibus_rows.append({
            "benchmark": benchmark,
            "dimension": dimension,
            "kruskal_statistic": statistic,
            "p_value": p_value,
        })


# Correct the eight omnibus tests together.
omnibus_adjusted = holm_correction(omnibus_p_values)

for row, adjusted_p in zip(omnibus_rows, omnibus_adjusted):
    row["holm_adjusted_p"] = adjusted_p
    row["significant_0.05"] = adjusted_p < 0.05


with open(OUTPUT_OMNIBUS, "w", newline="") as file:
    fieldnames = omnibus_rows[0].keys()
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(omnibus_rows)


# ---------------------------------------------------------
# Pairwise Mann-Whitney U tests
# ---------------------------------------------------------

pairwise_rows = []
pairwise_p_values = []

for benchmark in benchmarks:
    for dimension in dimensions:
        for algorithm_a, algorithm_b in itertools.combinations(
            ALGORITHMS, 2
        ):
            values_a = groups[(benchmark, dimension, algorithm_a)]
            values_b = groups[(benchmark, dimension, algorithm_b)]

            statistic, p_value = mannwhitneyu(
                values_a,
                values_b,
                alternative="two-sided",
                method="asymptotic",
            )

            delta = cliff_delta(values_a, values_b)

            median_a = np.median(values_a)
            median_b = np.median(values_b)

            if median_a < median_b:
                lower_median = algorithm_a
            elif median_b < median_a:
                lower_median = algorithm_b
            else:
                lower_median = "Tie"

            pairwise_p_values.append(p_value)

            pairwise_rows.append({
                "benchmark": benchmark,
                "dimension": dimension,
                "algorithm_a": algorithm_a,
                "algorithm_b": algorithm_b,
                "median_a": median_a,
                "median_b": median_b,
                "mann_whitney_U": statistic,
                "p_value": p_value,
                "cliffs_delta_a_minus_b": delta,
                "effect_magnitude": effect_magnitude(delta),
                "lower_median_algorithm": lower_median,
            })


# Correct all 24 pairwise comparisons together.
pairwise_adjusted = holm_correction(pairwise_p_values)

for row, adjusted_p in zip(pairwise_rows, pairwise_adjusted):
    row["holm_adjusted_p"] = adjusted_p
    row["significant_0.05"] = adjusted_p < 0.05


with open(OUTPUT_PAIRWISE, "w", newline="") as file:
    fieldnames = pairwise_rows[0].keys()
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(pairwise_rows)


# ---------------------------------------------------------
# Display results
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("DESCRIPTIVE RESULTS")
print("=" * 75)

for row in descriptive_rows:
    print(
        f"{row['benchmark']:12s} D={row['dimension']:2d} "
        f"{row['algorithm']:7s} "
        f"Mean={row['mean']:.6e} "
        f"Median={row['median']:.6e} "
        f"IQR={row['iqr']:.6e}"
    )


print("\n" + "=" * 75)
print("KRUSKAL-WALLIS OMNIBUS TESTS")
print("=" * 75)

for row in omnibus_rows:
    status = (
        "SIGNIFICANT"
        if row["significant_0.05"]
        else "NOT SIGNIFICANT"
    )

    print(
        f"{row['benchmark']:12s} D={row['dimension']:2d} "
        f"H={row['kruskal_statistic']:.4f} "
        f"p={row['p_value']:.6g} "
        f"Holm p={row['holm_adjusted_p']:.6g} "
        f"{status}"
    )


print("\n" + "=" * 75)
print("PAIRWISE MANN-WHITNEY TESTS")
print("=" * 75)

for row in pairwise_rows:
    status = (
        "SIGNIFICANT"
        if row["significant_0.05"]
        else "NOT SIGNIFICANT"
    )

    print(
        f"{row['benchmark']:12s} D={row['dimension']:2d} "
        f"{row['algorithm_a']} vs {row['algorithm_b']} | "
        f"U={row['mann_whitney_U']:.2f} | "
        f"p={row['p_value']:.6g} | "
        f"Holm p={row['holm_adjusted_p']:.6g} | "
        f"delta={row['cliffs_delta_a_minus_b']:.3f} | "
        f"{row['effect_magnitude']} | {status}"
    )


print("\n" + "=" * 75)
print("STATISTICAL ANALYSIS COMPLETED")
print("=" * 75)

print("Files generated:")
print("1.", OUTPUT_SUMMARY)
print("2.", OUTPUT_OMNIBUS)
print("3.", OUTPUT_PAIRWISE)
