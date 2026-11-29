# Algorithms

## 1. Overview

Three optimizers were evaluated for the MLP hyperparameter-search task:

1.  Basketball Team Optimization Algorithm (BTOA)
2.  Stadium Spectators Optimizer (SSO)
3.  A sequential Hybrid BTOA--SSO method

The optimizer implementations used for the final experiments are in
`src/optimizers.py`. This document summarizes the role of each method in
the experimental pipeline. For exact update equations and
implementation-specific details, consult the source code and the
original research papers cited in the project references.

## 2. Candidate representation and objective

A candidate solution encodes six MLP hyperparameters:

-   Number of neurons
-   Number of hidden layers
-   Regularization parameter (`alpha`)
-   Learning rate
-   Batch size
-   Activation function

Each candidate is evaluated by training an MLP on the training set and
measuring validation Macro-F1. The optimizer minimizes:

\[ f(x) = 1 - `\text{Macro-F1}`{=tex}\_{validation}(x) \]

The best candidate is therefore the one with the smallest fitness value.

## 3. BTOA

BTOA refers to the Basketball Team Optimization Algorithm. In this
project, BTOA maintains a population of candidate hyperparameter
configurations and applies its update strategy to propose new
candidates.

For the final experiment:

-   The population size was 16.
-   The initial population required 16 objective evaluations.
-   The per-run evaluation budget was 17.
-   Consequently, the standalone BTOA run had room for one additional
    candidate evaluation after initialization.

The implementation uses a seeded random number generator so that runs
can be reproduced for a given seed. The exact candidate-generation and
acceptance operations are defined in `src/optimizers.py`.

## 4. SSO

SSO refers to the Stadium Spectators Optimizer. It is implemented as a
population-based search method with its own candidate-update strategy.

For the final standalone experiment:

-   The initial population size was 16.
-   The initial population required 16 objective evaluations.
-   The per-run evaluation budget was 17.
-   Therefore, the standalone SSO run had room for one additional
    candidate evaluation after initialization.

The SSO implementation and its update rules are defined in
`src/optimizers.py`.

## 5. Hybrid BTOA--SSO

The Hybrid combines the two methods sequentially:

1.  BTOA performs the first optimization phase.
2.  The population and fitness values produced by BTOA are transferred
    to SSO.
3.  SSO continues the search from the transferred population.
4.  The best-so-far solution is retained through elitist replacement.

The final Hybrid budget was 34 objective evaluations per run. According
to the implementation inspected for this project, this budget consists
of:

-   16 evaluations for the shared initial population;
-   1 additional BTOA-phase candidate evaluation;
-   17 additional SSO-phase candidate evaluations.

The SSO phase starts from the BTOA population; it does not evaluate a
new independent initial population of 16 candidates.

## 6. Evaluation-budget fairness

The final budget configuration was:

  Algorithm     Evaluations per run
  ----------- ---------------------
  BTOA                           17
  SSO                            17
  Hybrid                         34

The Hybrid therefore received twice as many objective evaluations as
either standalone method. This is a limitation when comparing
optimization quality: a higher score may reflect the larger search
budget as well as the effect of combining the algorithms. The results
should be described as performance under the implemented budgets, not as
a controlled equal-budget demonstration that hybridization is
intrinsically superior.

## 7. Final experimental findings

Across 30 runs per algorithm:

  Metric                                  BTOA          SSO         Hybrid
  ----------------------------- -------------- ------------ --------------
  Mean validation Macro-F1            0.741796     0.741534   **0.742937**
  Standard deviation                  0.003792     0.003546   **0.002803**
  Median validation Macro-F1          0.742519     0.742519   **0.743226**
  Maximum validation Macro-F1     **0.747986**     0.747371       0.747371
  Mean runtime (seconds)               1040.07   **996.32**        2044.92

Hybrid achieved the highest mean and median validation Macro-F1 and the
lowest standard deviation. BTOA achieved the highest individual
validation score. SSO had the lowest mean runtime. Hybrid's longer
runtime is consistent with its doubled evaluation budget.

## 8. Statistical comparison

The Friedman test gave a statistic of 18.653061 and p = 0.00008903.
Pairwise Wilcoxon tests with Holm correction gave:

  Comparison         Holm-adjusted p-value Interpretation
  ---------------- ----------------------- -------------------------
  BTOA vs SSO                     0.108809 Not significant
  BTOA vs Hybrid                  0.052367 Not significant at 0.05
  SSO vs Hybrid                   0.002945 Significant

The results support a statistically significant difference between
Hybrid and SSO. The adjusted comparison between Hybrid and BTOA is just
above the 0.05 threshold and is not statistically significant.

## 9. Convergence checkpoints

The convergence files contain sparse checkpoints. BTOA and SSO have
checkpoints at evaluations 16 and 17. Hybrid has checkpoints at 16, 17,
33, and 34.

Mean best fitness:

    Evaluation       BTOA        SSO     Hybrid
  ------------ ---------- ---------- ----------
            16   0.258466   0.258466   0.258466
            17   0.258204   0.258466   0.258416
            33        ---        ---   0.257259
            34        ---        ---   0.257063

Lower fitness is better. These are recorded checkpoints, not a complete
trace of every objective evaluation.

## 10. Interpretation

The Hybrid achieved the strongest average validation result in the final
experiment, but it had twice the evaluation budget. Its advantage over
SSO was statistically significant after Holm correction; its advantage
over BTOA was not. BTOA also achieved the highest maximum validation
Macro-F1. These findings should be presented together rather than using
a single metric to claim an overall winner.

## 11. References to complete

Add the full bibliographic details for the original BTOA and SSO papers
to the project bibliography. Verify author names, exact titles,
publication venues, years, page numbers, and DOI or stable links against
the papers themselves. Do not infer missing bibliographic information.
