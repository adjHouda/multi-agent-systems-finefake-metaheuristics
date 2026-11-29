"""
stats_analysis.py

Statistical analysis of BTOA and SSO benchmark experiments.

Methods:
    1. Mann-Whitney U test (two-sided)
    2. Holm-Bonferroni correction
    3. Cliff's delta effect size

Input:
    benchmark_raw_results.csv

Output:
    statistical_analysis.csv

Dependencies:
    Python standard library only.
"""

import csv
import math
import statistics
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "benchmark_raw_results.csv"
OUTPUT_FILE = "statistical_analysis.csv"

EXPECTED_RUNS = 30

ALGORITHMS = ("BTOA", "SSO")

BENCHMARKS = (
    "Sphere",
    "Rastrigin",
    "Rosenbrock",
    "Ackley",
)

DIMENSIONS = (10, 30)


# ============================================================
# LOAD RAW RESULTS
# ============================================================

def load_results(filename):

    results = defaultdict(lambda: defaultdict(list))

    with open(filename, "r", newline="") as file:

        reader = csv.DictReader(file)

        required_columns = {
            "benchmark",
            "dimension",
            "algorithm",
            "seed",
            "best_fitness",
            "evaluations",
            "max_evaluations",
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "The CSV is missing required columns."
            )

        for row in reader:

            benchmark = row["benchmark"]
            dimension = int(row["dimension"])
            algorithm = row["algorithm"]

            fitness = float(row["best_fitness"])
            evaluations = int(row["evaluations"])
            max_evaluations = int(row["max_evaluations"])

            if not math.isfinite(fitness):
                raise ValueError(
                    f"Non-finite fitness detected: {row}"
                )

            if evaluations != max_evaluations:
                raise ValueError(
                    f"Unequal evaluation budget detected: {row}"
                )

            if algorithm not in ALGORITHMS:
                raise ValueError(
                    f"Unknown algorithm: {algorithm}"
                )

            key = (benchmark, dimension)

            results[key][algorithm].append(fitness)

    return results


# ============================================================
# MANN-WHITNEY U TEST
# ============================================================

def mann_whitney_u(sample1, sample2):

    """
    Two-sided Mann-Whitney U test.

    Uses average ranks for ties and a normal approximation
    with tie correction and continuity correction.

    Returns:
        U statistic
        two-sided p-value
    """

    n1 = len(sample1)
    n2 = len(sample2)

    combined = [
        (value, 0) for value in sample1
    ] + [
        (value, 1) for value in sample2
    ]

    combined.sort(key=lambda item: item[0])

    rank_sum_1 = 0.0
    tie_sum = 0.0

    i = 0
    total = len(combined)

    while i < total:

        j = i + 1

        while (
            j < total
            and combined[j][0] == combined[i][0]
        ):
            j += 1

        tie_size = j - i

        # Average rank for tied observations.
        average_rank = ((i + 1) + j) / 2.0

        for k in range(i, j):

            if combined[k][1] == 0:
                rank_sum_1 += average_rank

        if tie_size > 1:
            tie_sum += tie_size**3 - tie_size

        i = j

    u1 = rank_sum_1 - n1 * (n1 + 1) / 2.0

    u2 = n1 * n2 - u1

    u_statistic = min(u1, u2)

    mean_u = n1 * n2 / 2.0

    total_n = n1 + n2

    tie_correction = (
        tie_sum / (total_n * (total_n - 1))
    )

    variance_u = (
        n1 * n2 / 12.0
        * (total_n + 1 - tie_correction)
    )

    if variance_u <= 0:
        return u_statistic, 1.0

    # Continuity correction.
    distance = max(
        0.0,
        abs(u1 - mean_u) - 0.5
    )

    z = distance / math.sqrt(variance_u)

    # Two-sided normal approximation.
    p_value = math.erfc(
        z / math.sqrt(2.0)
    )

    return u_statistic, min(1.0, p_value)


# ============================================================
# CLIFF'S DELTA
# ============================================================

def cliffs_delta(btoa, sso):

    """
    Positive delta means BTOA tends to obtain lower
    (better) fitness than SSO.

    Negative delta means SSO tends to obtain lower
    (better) fitness than BTOA.
    """

    better = 0
    worse = 0

    for b in btoa:

        for s in sso:

            if b < s:
                better += 1

            elif b > s:
                worse += 1

    total = len(btoa) * len(sso)

    return (better - worse) / total


def effect_interpretation(delta):

    magnitude = abs(delta)

    if magnitude < 0.147:
        return "Negligible"

    elif magnitude < 0.33:
        return "Small"

    elif magnitude < 0.474:
        return "Medium"

    else:
        return "Large"


# ============================================================
# HOLM-BONFERRONI CORRECTION
# ============================================================

def holm_correction(p_values):

    """
    Holm step-down correction.

    Returns adjusted p-values in their original order.
    """

    m = len(p_values)

    indexed = sorted(
        enumerate(p_values),
        key=lambda item: item[1]
    )

    adjusted = [0.0] * m

    previous = 0.0

    for rank, (original_index, p_value) in enumerate(indexed):

        multiplier = m - rank

        corrected = multiplier * p_value

        corrected = min(1.0, corrected)

        corrected = max(previous, corrected)

        adjusted[original_index] = corrected

        previous = corrected

    return adjusted


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

def describe(values):

    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
        "median": statistics.median(values),
        "best": min(values),
        "worst": max(values),
    }


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    print("=" * 75)
    print("STATISTICAL ANALYSIS: BTOA vs SSO")
    print("=" * 75)

    results = load_results(INPUT_FILE)

    comparisons = []

    # --------------------------------------------------------
    # Validate all experimental conditions.
    # --------------------------------------------------------

    for benchmark in BENCHMARKS:

        for dimension in DIMENSIONS:

            key = (benchmark, dimension)

            if key not in results:
                raise ValueError(
                    f"Missing benchmark condition: {key}"
                )

            for algorithm in ALGORITHMS:

                sample = results[key][algorithm]

                if len(sample) != EXPECTED_RUNS:
                    raise ValueError(
                        f"{benchmark}, D={dimension}, "
                        f"{algorithm}: expected "
                        f"{EXPECTED_RUNS} runs, "
                        f"found {len(sample)}."
                    )

    print("\nValidation passed:")
    print("  Benchmark functions: 4")
    print("  Dimensions:          2")
    print("  Algorithms:          2")
    print("  Runs per condition:  30")
    print("  Total runs:          480")

    # --------------------------------------------------------
    # Perform eight statistical comparisons.
    # --------------------------------------------------------

    for benchmark in BENCHMARKS:

        for dimension in DIMENSIONS:

            key = (benchmark, dimension)

            btoa = results[key]["BTOA"]
            sso = results[key]["SSO"]

            btoa_stats = describe(btoa)
            sso_stats = describe(sso)

            u_statistic, p_value = mann_whitney_u(
                btoa,
                sso
            )

            delta = cliffs_delta(
                btoa,
                sso
            )

            if delta > 0:
                winner = "BTOA"

            elif delta < 0:
                winner = "SSO"

            else:
                winner = "Equal"

            comparisons.append({

                "benchmark": benchmark,
                "dimension": dimension,

                "btoa_mean": btoa_stats["mean"],
                "btoa_std": btoa_stats["std"],
                "btoa_median": btoa_stats["median"],
                "btoa_best": btoa_stats["best"],
                "btoa_worst": btoa_stats["worst"],

                "sso_mean": sso_stats["mean"],
                "sso_std": sso_stats["std"],
                "sso_median": sso_stats["median"],
                "sso_best": sso_stats["best"],
                "sso_worst": sso_stats["worst"],

                "mann_whitney_U": u_statistic,
                "p_value": p_value,

                "cliffs_delta": delta,
                "effect_size": effect_interpretation(delta),

                "winner_by_delta": winner,
            })

    # --------------------------------------------------------
    # Apply Holm correction.
    # --------------------------------------------------------

    p_values = [
        item["p_value"]
        for item in comparisons
    ]

    adjusted_p_values = holm_correction(p_values)

    for item, adjusted_p in zip(
        comparisons,
        adjusted_p_values
    ):

        item["holm_adjusted_p"] = adjusted_p

        item["significant_0_05"] = (
            adjusted_p < 0.05
        )

    # --------------------------------------------------------
    # Display results.
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("STATISTICAL RESULTS")
    print("=" * 75)

    for item in comparisons:

        print(
            f"\n{item['benchmark']} | "
            f"Dimension: {item['dimension']}"
        )

        print(
            f"  BTOA mean:             "
            f"{item['btoa_mean']:.8e}"
        )

        print(
            f"  SSO mean:              "
            f"{item['sso_mean']:.8e}"
        )

        print(
            f"  Mann-Whitney U:        "
            f"{item['mann_whitney_U']:.4f}"
        )

        print(
            f"  Raw p-value:           "
            f"{item['p_value']:.8e}"
        )

        print(
            f"  Holm-adjusted p-value: "
            f"{item['holm_adjusted_p']:.8e}"
        )

        print(
            f"  Cliff's delta:         "
            f"{item['cliffs_delta']:.4f}"
        )

        print(
            f"  Effect size:           "
            f"{item['effect_size']}"
        )

        print(
            f"  Direction:             "
            f"{item['winner_by_delta']}"
        )

        print(
            f"  Significant (0.05):    "
            f"{item['significant_0_05']}"
        )

    # --------------------------------------------------------
    # Save CSV.
    # --------------------------------------------------------

    fieldnames = list(comparisons[0].keys())

    with open(
        OUTPUT_FILE,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(comparisons)

    # --------------------------------------------------------
    # Final summary.
    # --------------------------------------------------------

    significant = sum(
        item["significant_0_05"]
        for item in comparisons
    )

    print("\n" + "=" * 75)
    print("FINAL SUMMARY")
    print("=" * 75)

    print(f"Comparisons performed: {len(comparisons)}")

    print(
        f"Statistically significant after Holm correction: "
        f"{significant}/{len(comparisons)}"
    )

    print(f"\nResults saved to: {OUTPUT_FILE}")

    print("\nStatistical analysis completed successfully.")


if __name__ == "__main__":
    main()