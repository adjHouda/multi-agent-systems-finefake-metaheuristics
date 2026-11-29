import csv
import math
import matplotlib.pyplot as plt

from collections import defaultdict
from pathlib import Path


INPUT_FILE = "benchmark_raw_results.csv"
OUTPUT_DIR = Path("distribution_plots")

OUTPUT_DIR.mkdir(exist_ok=True)


def load_results():
    results = defaultdict(lambda: defaultdict(list))

    with open(INPUT_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            benchmark = row["benchmark"]
            dimension = int(row["dimension"])
            algorithm = row["algorithm"]
            fitness = float(row["best_fitness"])

            if not math.isfinite(fitness):
                raise ValueError("Non-finite fitness detected.")

            results[(benchmark, dimension)][algorithm].append(fitness)

    return results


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


def calculate_statistics(values):
    q1 = percentile(values, 0.25)
    median = percentile(values, 0.50)
    q3 = percentile(values, 0.75)

    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    outliers = [
        value for value in values
        if value < lower_fence or value > upper_fence
    ]

    return {
        "Q1": q1,
        "Median": median,
        "Q3": q3,
        "IQR": iqr,
        "Lower fence": lower_fence,
        "Upper fence": upper_fence,
        "Outliers": len(outliers),
        "Minimum": min(values),
        "Maximum": max(values),
    }


def create_boxplots(results):
    for (benchmark, dimension), algorithms in results.items():

        btoa = algorithms["BTOA"]
        sso = algorithms["SSO"]

        plt.figure(figsize=(8, 6))

        plt.boxplot(
            [btoa, sso],
            tick_labels=["BTOA", "SSO"],
            showmeans=True
        )

        plt.title(
            f"{benchmark} - Dimension {dimension}"
        )

        plt.ylabel("Best fitness (lower is better)")
        plt.grid(axis="y", alpha=0.3)

        filename = (
            OUTPUT_DIR /
            f"{benchmark.lower()}_D{dimension}.png"
        )

        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved: {filename}")


def save_statistics(results):
    output_file = "distribution_statistics.csv"

    with open(output_file, "w", newline="") as file:

        fieldnames = [
            "benchmark",
            "dimension",
            "algorithm",
            "Q1",
            "Median",
            "Q3",
            "IQR",
            "Lower fence",
            "Upper fence",
            "Outliers",
            "Minimum",
            "Maximum",
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for (benchmark, dimension), algorithms in results.items():

            for algorithm, values in algorithms.items():

                stats = calculate_statistics(values)

                writer.writerow({
                    "benchmark": benchmark,
                    "dimension": dimension,
                    "algorithm": algorithm,
                    **stats
                })


def main():
    results = load_results()

    print("=" * 65)
    print("DISTRIBUTION ANALYSIS: BTOA vs SSO")
    print("=" * 65)

    for (benchmark, dimension), algorithms in results.items():

        print(f"\n{benchmark} | Dimension {dimension}")

        for algorithm, values in algorithms.items():

            stats = calculate_statistics(values)

            print(f"\n  {algorithm}")

            for key, value in stats.items():

                if isinstance(value, float):
                    print(f"    {key:15}: {value:.8e}")
                else:
                    print(f"    {key:15}: {value}")

    save_statistics(results)
    create_boxplots(results)

    print("\nAnalysis completed.")
    print("Statistics: distribution_statistics.csv")
    print("Plots directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
    