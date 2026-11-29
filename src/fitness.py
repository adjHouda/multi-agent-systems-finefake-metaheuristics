"""
fitness.py

Purpose:
    Evaluate MLP configurations for fake-news detection
    using FineFake multimodal features.

Optimization:
    BTOA and SSO minimize the fitness value.

Fitness:
    1 - Macro-F1

Candidate solution:
    A vector containing six values between 0 and 1.

Data splitting:
    Uses a previously generated group-aware split.
    Identical texts and identical image contents cannot
    appear in different data partitions.

Performance improvements:
    - Convert scaled features to float32.
    - Store arrays in contiguous memory.
    - Control BLAS thread count.
    - Avoid repeated preprocessing.

Important:
    The MLP architecture, search space, max_iter,
    fitness function, and data split remain unchanged.
"""

import hashlib
import os
import time
from pathlib import Path

import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

from threadpoolctl import threadpool_limits


# =========================================================
# PERFORMANCE CONFIGURATION
# =========================================================

# Number of CPU threads used by numerical libraries.
#
# Can be overridden before execution:
# MLP_BLAS_THREADS=2
#
# We will benchmark different values before choosing
# the final setting.

BLAS_THREADS = int(
    os.environ.get("MLP_BLAS_THREADS", "1")
)


# =========================================================
# DECODE THE SIX OPTIMIZATION PARAMETERS
# =========================================================

def decode_solution(solution):

    solution = np.asarray(solution, dtype=float)

    if solution.shape != (6,):
        raise ValueError(
            "A solution must contain exactly 6 values."
        )

    solution = np.clip(solution, 0.0, 1.0)

    # Parameter 1: number of neurons.
    neurons = int(round(32 + solution[0] * 224))

    # Parameter 2: number of hidden layers (1, 2 or 3).
    layers = int(round(1 + solution[1] * 2))

    # Parameter 3: L2 regularization.
    alpha = 10 ** (-6 + solution[2] * 5)

    # Parameter 4: learning rate.
    learning_rate = 10 ** (-4 + solution[3] * 2)

    # Parameter 5: batch size.
    batch_size = int(round(16 + solution[4] * 112))

    # Parameter 6: activation function.
    activations = ["relu", "tanh", "logistic"]

    activation_index = min(
        int(solution[5] * len(activations)),
        len(activations) - 1
    )

    activation = activations[activation_index]

    return {
        "neurons": neurons,
        "layers": layers,
        "alpha": alpha,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "activation": activation
    }


# =========================================================
# BUILD THE MLP CLASSIFIER
# =========================================================

def build_classifier(parameters, random_state=42):

    hidden_layers = tuple(
        [parameters["neurons"]] * parameters["layers"]
    )

    return MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation=parameters["activation"],
        solver="adam",
        alpha=parameters["alpha"],
        learning_rate_init=parameters["learning_rate"],
        batch_size=parameters["batch_size"],
        max_iter=120,
        random_state=random_state
    )


# =========================================================
# CONVERT ARRAYS TO EFFICIENT FLOAT32 MEMORY LAYOUT
# =========================================================

def prepare_float32(array):

    return np.ascontiguousarray(
        array,
        dtype=np.float32
    )


# =========================================================
# FITNESS CLASS
# =========================================================

class MLPFitness:

    def __init__(
        self,
        feature_file,
        split_file="prepared/group_split.npz",
        metadata_file=None,
        random_state=42
    ):

        self.random_state = random_state

        # -------------------------------------------------
        # Configure CPU numerical-library threading.
        # -------------------------------------------------

        if BLAS_THREADS < 1:
            raise ValueError(
                "MLP_BLAS_THREADS must be at least 1."
            )

        self.thread_controller = threadpool_limits(
            limits=BLAS_THREADS
        )

        print("=" * 60)
        print("INITIALIZING MULTIMODAL MLP FITNESS")
        print("=" * 60)

        print(
            f"\nBLAS threads: {BLAS_THREADS}"
        )

        # -------------------------------------------------
        # Load extracted features.
        # -------------------------------------------------

        print("\nLoading extracted features...")

        data = np.load(feature_file)

        text_features = data["text_features"].astype(
            np.float32
        )

        image_features = data["image_features"].astype(
            np.float32
        )

        clip_similarity = data["clip_similarity"].reshape(
            -1, 1
        ).astype(np.float32)

        has_image = data["has_image"].reshape(
            -1, 1
        ).astype(np.float32)

        self.labels = data["labels"].astype(np.int64)

        # Combine text and image modalities.
        self.features = np.concatenate(
            [
                text_features,
                image_features,
                clip_similarity,
                has_image
            ],
            axis=1
        )

        # -------------------------------------------------
        # Validate extracted features.
        # -------------------------------------------------

        if len(self.features) != len(self.labels):
            raise ValueError(
                "Feature and label counts do not match."
            )

        if not set(np.unique(self.labels)).issubset({0, 1}):
            raise ValueError(
                "Labels must be 0 (real) or 1 (fake)."
            )

        if len(np.unique(self.labels)) != 2:
            raise ValueError(
                "Both real and fake classes are required."
            )

        if not np.isfinite(self.features).all():
            raise ValueError(
                "Features contain NaN or infinite values."
            )

        self.n_samples = len(self.labels)

        print("Total samples:", self.n_samples)
        print("Total input features:", self.features.shape[1])

        # -------------------------------------------------
        # Load the previously generated group-aware split.
        # -------------------------------------------------

        print("\nLoading group-aware data split...")

        split_data = np.load(split_file)

        required_keys = {
            "train_idx",
            "val_idx",
            "test_idx",
            "group_ids",
            "metadata_sha256"
        }

        missing_keys = required_keys.difference(
            split_data.files
        )

        if missing_keys:
            raise ValueError(
                f"Missing keys in split file: {missing_keys}"
            )

        train_idx = split_data["train_idx"].astype(np.int64)
        val_idx = split_data["val_idx"].astype(np.int64)
        test_idx = split_data["test_idx"].astype(np.int64)

        group_ids = split_data["group_ids"]

        # -------------------------------------------------
        # Validate split dimensions.
        # -------------------------------------------------

        if len(group_ids) != self.n_samples:
            raise ValueError(
                "Group ID count does not match feature count."
            )

        for name, indices in [
            ("Training", train_idx),
            ("Validation", val_idx),
            ("Testing", test_idx)
        ]:

            if len(indices) == 0:
                raise ValueError(
                    f"{name} partition is empty."
                )

            if np.any(indices < 0) or np.any(
                indices >= self.n_samples
            ):
                raise ValueError(
                    f"{name} indices contain invalid positions."
                )

            if len(np.unique(indices)) != len(indices):
                raise ValueError(
                    f"{name} partition contains duplicate indices."
                )

        # -------------------------------------------------
        # Check that every sample is assigned exactly once.
        # -------------------------------------------------

        all_indices = np.concatenate(
            [train_idx, val_idx, test_idx]
        )

        if len(all_indices) != self.n_samples:
            raise ValueError(
                "Split does not contain exactly all samples."
            )

        if len(np.unique(all_indices)) != self.n_samples:
            raise ValueError(
                "Split contains overlapping or repeated indices."
            )

        # -------------------------------------------------
        # Check group overlap.
        # -------------------------------------------------

        train_groups = set(group_ids[train_idx])
        val_groups = set(group_ids[val_idx])
        test_groups = set(group_ids[test_idx])

        if train_groups & val_groups:
            raise ValueError(
                "Group leakage between training and validation."
            )

        if train_groups & test_groups:
            raise ValueError(
                "Group leakage between training and testing."
            )

        if val_groups & test_groups:
            raise ValueError(
                "Group leakage between validation and testing."
            )

        # -------------------------------------------------
        # Optional metadata integrity verification.
        # -------------------------------------------------

        if metadata_file is not None:

            print("Verifying metadata integrity...")

            metadata_path = Path(metadata_file)

            if not metadata_path.is_file():
                raise FileNotFoundError(
                    f"Metadata file not found: {metadata_path}"
                )

            digest = hashlib.sha256(
                metadata_path.read_bytes()
            ).hexdigest()

            expected_digest = str(
                split_data["metadata_sha256"].item()
            )

            if digest != expected_digest:
                raise ValueError(
                    "Metadata file does not match the file "
                    "used to generate the group split."
                )

            print("Metadata integrity verified.")

        # -------------------------------------------------
        # Extract partitions.
        # -------------------------------------------------

        self.x_train = self.features[train_idx]
        self.y_train = self.labels[train_idx]

        self.x_val = self.features[val_idx]
        self.y_val = self.labels[val_idx]

        self.x_test = self.features[test_idx]
        self.y_test = self.labels[test_idx]

        print("\nGroup-aware data split:")
        print(
            f"Training:   {len(self.y_train)} samples"
        )
        print(
            f"Validation: {len(self.y_val)} samples"
        )
        print(
            f"Testing:    {len(self.y_test)} samples"
        )

        print("\nTraining labels:")
        print(np.bincount(self.y_train, minlength=2))

        print("\nValidation labels:")
        print(np.bincount(self.y_val, minlength=2))

        print("\nTesting labels:")
        print(np.bincount(self.y_test, minlength=2))

        print("\nGroup overlap:")
        print("Training / validation: 0")
        print("Training / testing: 0")
        print("Validation / testing: 0")

        # -------------------------------------------------
        # Fit preprocessing on training data only.
        # -------------------------------------------------

        print("\nFitting feature scaler...")

        self.scaler = StandardScaler()

        x_train_scaled = self.scaler.fit_transform(
            self.x_train
        )

        x_val_scaled = self.scaler.transform(
            self.x_val
        )

        # Remove constant features.
        self.active_features = (
            self.scaler.var_ > 1e-12
        )

        x_train_scaled = x_train_scaled[
            :, self.active_features
        ]

        x_val_scaled = x_val_scaled[
            :, self.active_features
        ]

        # -------------------------------------------------
        # PERFORMANCE IMPROVEMENT:
        # Convert scaled arrays to contiguous float32.
        # -------------------------------------------------

        self.x_train_scaled = prepare_float32(
            x_train_scaled
        )

        self.x_val_scaled = prepare_float32(
            x_val_scaled
        )

        print(
            "Features retained after removing constant columns:",
            self.x_train_scaled.shape[1]
        )

        print(
            "Training feature dtype:",
            self.x_train_scaled.dtype
        )

        print(
            "Validation feature dtype:",
            self.x_val_scaled.dtype
        )

        self.best_validation_f1 = -1.0
        self.best_solution = None

        # Evaluation timing statistics.
        self.evaluation_count = 0
        self.total_evaluation_time = 0.0

        print("\nFitness initialization completed.")
        print("=" * 60)

    # =====================================================
    # EVALUATE ONE CANDIDATE SOLUTION
    # =====================================================

    def evaluate(self, solution):

        start_time = time.perf_counter()

        parameters = decode_solution(solution)

        model = build_classifier(
            parameters,
            random_state=self.random_state
        )

        model.fit(
            self.x_train_scaled,
            self.y_train
        )

        predictions = model.predict(
            self.x_val_scaled
        )

        validation_f1 = f1_score(
            self.y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        # The optimizers minimize this value.
        fitness_value = 1.0 - validation_f1

        if validation_f1 > self.best_validation_f1:

            self.best_validation_f1 = validation_f1

            self.best_solution = np.asarray(
                solution,
                dtype=float
            ).copy()

        elapsed = time.perf_counter() - start_time

        self.evaluation_count += 1
        self.total_evaluation_time += elapsed

        return float(fitness_value)

    # =====================================================
    # PRINT PERFORMANCE STATISTICS
    # =====================================================

    def print_performance_statistics(self):

        if self.evaluation_count == 0:
            print("No fitness evaluations performed.")
            return

        average_time = (
            self.total_evaluation_time /
            self.evaluation_count
        )

        print("\nFitness performance statistics:")
        print(
            "Evaluations:",
            self.evaluation_count
        )

        print(
            "Total evaluation time:",
            f"{self.total_evaluation_time:.2f} seconds"
        )

        print(
            "Average time per evaluation:",
            f"{average_time:.2f} seconds"
        )

    # =====================================================
    # FINAL EVALUATION ON THE UNTOUCHED TEST SET
    # =====================================================

    def evaluate_test(self, solution):

        if solution is None:
            raise ValueError(
                "No candidate solution was provided."
            )

        parameters = decode_solution(solution)

        # Combine training and validation data.
        x_train_val = np.concatenate(
            [self.x_train, self.x_val],
            axis=0
        )

        y_train_val = np.concatenate(
            [self.y_train, self.y_val],
            axis=0
        )

        # Fit a new scaler using training + validation.
        final_scaler = StandardScaler()

        x_train_val_scaled = final_scaler.fit_transform(
            x_train_val
        )

        x_test_scaled = final_scaler.transform(
            self.x_test
        )

        # Remove constant features.
        active_features = (
            final_scaler.var_ > 1e-12
        )

        x_train_val_scaled = x_train_val_scaled[
            :, active_features
        ]

        x_test_scaled = x_test_scaled[
            :, active_features
        ]

        # Use the same float32 representation.
        x_train_val_scaled = prepare_float32(
            x_train_val_scaled
        )

        x_test_scaled = prepare_float32(
            x_test_scaled
        )

        # Train the final classifier.
        model = build_classifier(
            parameters,
            random_state=self.random_state
        )

        model.fit(
            x_train_val_scaled,
            y_train_val
        )

        predictions = model.predict(
            x_test_scaled
        )

        # Calculate evaluation metrics.
        results = {
            "accuracy": accuracy_score(
                self.y_test,
                predictions
            ),

            "precision_macro": precision_score(
                self.y_test,
                predictions,
                average="macro",
                zero_division=0
            ),

            "recall_macro": recall_score(
                self.y_test,
                predictions,
                average="macro",
                zero_division=0
            ),

            "macro_f1": f1_score(
                self.y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        }

        print("\nFinal test results:")

        for metric, value in results.items():
            print(f"{metric}: {value:.4f}")

        print("\nClassification report:")

        print(
            classification_report(
                self.y_test,
                predictions,
                target_names=["Real", "Fake"],
                zero_division=0
            )
        )

        print("Confusion matrix:")

        print(
            confusion_matrix(
                self.y_test,
                predictions
            )
        )

        print("\nSelected parameters:")
        print(parameters)

        return results

    # =====================================================
    # ALLOW THE OBJECT TO BE CALLED LIKE A FUNCTION
    # =====================================================

    def __call__(self, solution):

        return self.evaluate(solution)