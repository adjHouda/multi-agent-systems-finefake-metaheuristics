# FineFake Classification Using Metaheuristic Optimization

A research project comparing three metaheuristic optimization algorithms for tuning a Multilayer Perceptron (MLP) classifier on the FineFake dataset.

The algorithms investigated are:

- **BTOA** — Basketball Team Optimization Algorithm (2025).
- **SSO** — Stadium Spectators Optimizer (2024).
- **Hybrid BTOA–SSO** — A hybrid approach combining both algorithms.

This repository contains the algorithm implementations, experiment runner, statistical analysis scripts, experimental results, figures, methodology documentation, and final report.

## 1. Research Objective

The objective is to investigate how metaheuristic optimization algorithms can optimize MLP hyperparameters for fake-news classification.

The optimization problem minimizes:

\[
f(\theta) = 1 - MacroF1_{validation}(\theta)
\]

where theta represents the hyperparameter configuration.

A lower fitness value corresponds to a higher validation Macro-F1 score.

## 2. Dataset

The experiments use the FineFake dataset.

The processed dataset contains 15,493 samples:

| Class | Number of samples |
|---|---:|
| Fake | 8,170 |
| Real | 7,323 |
| Total | 15,493 |

### Feature representation

The original feature representation contains 898 dimensions:

| Feature type | Dimensions |
|---|---:|
| Text embeddings (all-MiniLM-L6-v2) | 384 |
| Image embeddings (CLIP ViT-B/32) | 512 |
| CLIP similarity | 1 |
| Image availability indicator | 1 |
| Total | 898 |

Four constant features were removed, resulting in 894 features.

### Dataset splitting

A group-aware split was used to avoid overlap between related samples.

| Partition | Samples |
|---|---:|
| Training | 11,063 |
| Validation | 2,215 |
| Test | 2,215 |
| Total | 15,493 |

The scaler was fitted using training data only.

Validation Macro-F1 was used as the optimization objective. The test set was kept separate from the optimization process.

The dataset and extracted features are not included in this repository.

## 3. Optimized Model

The classifier is an MLP implemented using `sklearn.neural_network.MLPClassifier`.

The model uses:
- Adam optimizer
- Maximum of 120 training iterations
- Six optimized hyperparameters

| Hyperparameter | Search space |
|---|---|
| Number of neurons | 32–256 |
| Number of hidden layers | 1–3 |
| L2 regularization (alpha) | 10^-6 to 10^-1 |
| Learning rate | 10^-4 to 10^-2 |
| Batch size | 16–128 |
| Activation | ReLU, tanh, logistic |

## 4. Optimization Algorithms

### BTOA — Basketball Team Optimization Algorithm

BTOA is a population-based metaheuristic inspired by basketball team dynamics.

It is used to search for promising MLP hyperparameter configurations.

### SSO — Stadium Spectators Optimizer

SSO is a population-based metaheuristic inspired by stadium spectator behavior.

It explores the hyperparameter search space to identify configurations with lower fitness.

### Hybrid BTOA–SSO

The hybrid approach combines BTOA and SSO search phases.

The implementation and algorithm descriptions are available in:

- `src/optimizers.py`
- `docs/algorithms.md`

## 5. Experimental Configuration

The final experiment consists of 30 independent runs per algorithm.

The same seed range, from 42 to 71, was used for all three algorithms.

| Algorithm | Runs | Population size | Evaluations per run |
|---|---:|---:|---:|
| BTOA | 30 | 16 | 17 |
| SSO | 30 | 16 | 17 |
| Hybrid BTOA–SSO | 30 | 16 | 34 |
| Total | 90 | — | — |

**Important budget limitation:**

The Hybrid algorithm received 34 evaluations per run, while BTOA and SSO each received 17.

Therefore, the Hybrid algorithm had twice the evaluation budget of the standalone algorithms. Its performance improvement cannot be attributed to hybridization alone.

## 6. Experimental Results

The following table presents the validation Macro-F1 and runtime results across 30 runs.

| Metric | BTOA | SSO | Hybrid |
|---|---:|---:|---:|
| Mean Macro-F1 | 0.741796 | 0.741534 | **0.742937** |
| Standard deviation | 0.003792 | 0.003546 | **0.002803** |
| Minimum Macro-F1 | 0.732766 | 0.732766 | **0.736894** |
| Maximum Macro-F1 | **0.747986** | 0.747371 | 0.747371 |
| Median runtime (seconds) | 810.92 | **788.58** | 1705.80 |

### Main observations

- Hybrid achieved the highest mean and median validation Macro-F1.
- Hybrid also obtained the lowest standard deviation.
- BTOA achieved the highest individual Macro-F1.
- SSO had the shortest median runtime.
- Hybrid required more computational time because it used twice the evaluation budget.

## 7. Statistical Analysis

A Friedman test was performed to compare the three algorithms.

| Test | Statistic | p-value |
|---|---:|---:|
| Friedman | 18.653061 | 0.00008903 |

The result indicates a statistically significant overall difference among the algorithms.

Paired Wilcoxon tests with Holm correction produced:

| Comparison | Mean difference | Adjusted p-value | Significant? |
|---|---:|---:|---|
| BTOA vs SSO | +0.000262 | 0.108809 | No |
| BTOA vs Hybrid | -0.001141 | 0.052367 | No |
| SSO vs Hybrid | -0.001403 | 0.002945 | Yes |

Hybrid was significantly better than SSO after correction.

However, the difference between Hybrid and BTOA was not statistically significant at the 0.05 level after Holm correction.

## 8. Figures

The `figures/` directory contains:

- `macro_f1_boxplot.png` — Macro-F1 distribution across runs.
- `runtime_boxplot.png` — Runtime comparison.
- `convergence_comparison.png` — Convergence comparison.

## 9. Repository Structure

```text
multi-agent-systems-finefake-metaheuristics/
│.
├── analysis
│   ├── analyze_3algorithms.py
│   ├── convergence_analysis.py
│   ├── distribution_analysis.py
│   ├── plot_3algorithms.py
│   └── stats_analysis.py
├── docs
│   ├── algorithms.md
│   └── methodology.md
├── figures
│   ├── convergence_comparison.png
│   ├── macro_f1_boxplot.png
│   └── runtime_boxplot.png
├── report
│   ├── presentation v 5.html
│   └── SMA_FineFake_Final_Project_Report.pdf
├── results
│   ├── results (1) sso .zip
│   ├── results btoa.zip
│   ├── results hybrid batch 1.zip
│   ├── results hybrid batch 2.zip
│   └── results hybrid batch 3.zip
└── src
    ├── data_pipeline.py
    ├── extract_features.py
    ├── fitness.py
    ├── group_split.npz
    ├── optimizers.py
    └── run_experiments.py

