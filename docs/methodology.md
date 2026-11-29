# Methodology

## 1. Study overview

This project evaluates three population-based metaheuristic optimizers
for selecting hyperparameters of a Multilayer Perceptron (MLP)
classifier on the FineFake fake-news classification task:

-   Basketball Team Optimization Algorithm (BTOA)
-   Stadium Spectators Optimizer (SSO)
-   Sequential Hybrid BTOA--SSO

The final comparison contains 30 runs per algorithm (90 runs total),
using seeds 42--71.

## 2. Dataset and feature representation

The experiments use 15,493 FineFake samples. Each sample is represented
by a concatenation of text and image-related features:

  Feature group                        Extraction/model                      Dimensions
  ------------------------------------ ----------------------------------- ------------
  Text embeddings                      Sentence-BERT, `all-MiniLM-L6-v2`            384
  Image embeddings                     CLIP, ViT-B/32                               512
  Text--image similarity               CLIP similarity                                1
  Image availability                   `has_image` indicator                          1
  **Original total**                                                            **898**
  **After constant-feature removal**                                            **894**

Image embeddings occupy more dimensions than text embeddings (512 versus
384). This does not establish that image information contributed more to
predictive performance. The completed experiment used the combined
representation; it did not include controlled text-only, image-only, or
modality-ablation experiments.

The dataset and extracted feature arrays are not distributed in this
repository. Users must obtain them from an authorized source and comply
with the dataset's terms.

## 3. Data splitting and leakage prevention

A group-aware split was constructed using connected components based on
exact text and image hashes. Samples belonging to the same connected
group were kept within one split to reduce the risk of duplicate or
related content crossing split boundaries.

  ------------------------------------------------------------------------
  Split                                      Samples Role
  --------------------- ---------------------------- ---------------------
  Training                                    11,063 Fit the MLP

  Validation                                   2,215 Evaluate candidate
                                                     configurations during
                                                     optimization

  Test                                         2,215 Reserved for
                                                     independent final
                                                     evaluation

  **Total**                               **15,493** 
  ------------------------------------------------------------------------

No group overlap was reported between the splits. Feature scaling was
fitted on the training data only. Four constant features were removed,
leaving 894 input features for the optimization pipeline.

## 4. MLP classifier and search space

The downstream classifier is `sklearn.neural_network.MLPClassifier`,
using the Adam solver and a maximum of 120 iterations.

The optimizer searches over six hyperparameters:

  Hyperparameter                Search range / choices
  ----------------------------- ------------------------
  Hidden-layer neuron count     32--256
  Number of hidden layers       1--3
  L2 regularization (`alpha`)   10⁻⁶--10⁻¹
  Learning rate                 10⁻⁴--10⁻²
  Batch size                    16--128
  Activation                    ReLU, tanh, logistic

The ranges above describe the experiment configuration. The
implementation should be consulted for exact parameter decoding, integer
rounding, and any transformations applied to normalized candidate
vectors.

Some MLP fits emitted convergence warnings because the configured
maximum iteration count was reached. These warnings do not necessarily
invalidate a fit, but they indicate that the optimizer may not have
reached its convergence criterion for every candidate.

## 5. Fitness function

Each candidate represents one MLP hyperparameter configuration. The
candidate is evaluated by fitting the classifier on the training set and
calculating Macro-F1 on the validation set.

The minimization objective is:

\[ `\text{Fitness}`{=tex} = 1 - `\text{Validation Macro-F1}`{=tex} \]

A lower fitness value therefore corresponds to a higher validation
Macro-F1. The validation set is used during optimization; the test set
must not be used to select candidates or update the metaheuristic
population.

## 6. Experimental protocol

The final experiment used 30 runs per algorithm, with seeds 42 through
71.

  Algorithm              Runs   Objective evaluations per run
  ------------------ -------- -------------------------------
  BTOA                     30                              17
  SSO                      30                              17
  Hybrid BTOA--SSO         30                              34
  **Total**            **90**                             ---

The standalone algorithms used 17 evaluations per run. The Hybrid used
34 evaluations per run. As a result, the Hybrid's performance comparison
is not under an equal evaluation budget; this must be considered when
interpreting the results.

## 7. Training, validation, and test roles

-   **Training set:** used to fit the MLP for a candidate configuration.
-   **Validation set:** used to calculate Macro-F1 and fitness for
    optimizer search and candidate comparison.
-   **Test set:** reserved for independent assessment and not used to
    guide the search.

The final 30-run comparison reports validation performance. The pilot
test metrics are separate single-run results and should not be presented
as final 30-run test performance.

## 8. Statistical analysis

The 30 runs use matched seed values across algorithms. A Friedman test
was used as an omnibus non-parametric test across the three algorithms.
Pairwise two-sided Wilcoxon signed-rank tests were then performed, with
Holm correction for multiple comparisons.

The reported Friedman result was:

-   Statistic: 18.653061
-   p-value: 0.00008903

The Holm-adjusted pairwise results were:

  Comparison         Holm-adjusted p-value Significant at 0.05?
  ---------------- ----------------------- ----------------------
  BTOA vs SSO                     0.108809 No
  BTOA vs Hybrid                  0.052367 No
  SSO vs Hybrid                   0.002945 Yes

The omnibus Friedman result indicates that at least one algorithm
differs, while the pairwise tests identify which comparisons remain
significant after correction.

## 9. Reproducibility notes

-   The experiment used seeds 42--71.
-   The final implementation scripts are located in `src/`.
-   Per-run and convergence CSV files are located in `results/`.
-   Figures are located in `figures/`.
-   Dataset files, extracted features, checkpoints, and credentials are
    intentionally excluded from the repository.
-   Exact reproduction requires the same authorized dataset version,
    feature extraction, split definition, software dependencies, and
    experiment configuration.

## 10. Methodological limitations

1.  The Hybrid used twice the evaluation budget of either standalone
    optimizer.
2.  The final 30-run comparison is based on validation Macro-F1, not
    30-run held-out test performance.
3.  Convergence CSVs contain sparse checkpoints rather than a record for
    every evaluation.
4.  Some MLP fits reached the maximum iteration limit and emitted
    convergence warnings.
5.  The predictive contribution of text and image modalities was not
    separately measured.
6.  A feature-count difference was noted in the pilot workflow (the
    pilot may have used 898 features, while the final optimization
    pipeline used 894). Pilot-to-final comparisons should therefore be
    treated cautiously unless preprocessing equivalence is confirmed.
