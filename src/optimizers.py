"""
optimizers.py

Metaheuristic optimization algorithms for the SMA TP2 project.

Algorithms:
    1. Basketball Team Optimization Algorithm (BTOA)
    2. Stadium Spectators Optimizer (SSO)
    3. Hybrid BTOA-SSO

Objective:
    Minimize the supplied fitness function.

All algorithms support an optional maximum objective-function
evaluation budget through max_evaluations.
"""

import numpy as np


class _EvaluationBudgetExhausted(Exception):
    """Internal exception used to stop when the evaluation budget is exhausted."""


# =====================================================
# BASKETBALL TEAM OPTIMIZATION ALGORITHM (BTOA)
# =====================================================

class BTOA:

    def __init__(
        self,
        objective,
        bounds,
        population_size=16,
        max_iterations=30,
        kappa=5,
        lam=1,
        seed=None,
        max_evaluations=None
    ):
        self.objective = objective

        self.bounds = np.asarray(bounds, dtype=float)
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]

        self.population_size = population_size
        self.max_iterations = max_iterations
        self.max_evaluations = max_evaluations

        self.kappa = kappa
        self.lam = lam

        self.dimension = len(bounds)
        self.rng = np.random.default_rng(seed)

        if self.population_size < 3:
            raise ValueError("BTOA requires at least 3 individuals.")

        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")

        if self.dimension < 1:
            raise ValueError("At least one dimension is required.")

        if np.any(self.lower >= self.upper):
            raise ValueError(
                "Every lower bound must be below its upper bound."
            )

        if (
            self.max_evaluations is not None
            and self.max_evaluations < self.population_size
        ):
            raise ValueError(
                "max_evaluations must be at least population_size."
            )

        self.history = []
        self.history_evaluations = []
        self.evaluations = 0

    # -------------------------------------------------
    # Evaluation budget
    # -------------------------------------------------

    def can_evaluate(self):
        return (
            self.max_evaluations is None
            or self.evaluations < self.max_evaluations
        )

    def evaluate(self, position):
        if not self.can_evaluate():
            raise _EvaluationBudgetExhausted

        self.evaluations += 1
        return float(self.objective(position))

    # -------------------------------------------------
    # Population initialization
    # -------------------------------------------------

    def initialize(self):
        return self.rng.uniform(
            self.lower,
            self.upper,
            size=(self.population_size, self.dimension)
        )

    # -------------------------------------------------
    # Boundary control (Equation 16)
    # -------------------------------------------------

    def boundary_control(self, position, old_position):

        position = position.copy()

        for d in range(self.dimension):

            if position[d] > self.upper[d]:

                q = self.rng.random()

                position[d] = (
                    q * self.upper[d]
                    + (1 - q) * old_position[d]
                )

            elif position[d] < self.lower[d]:

                p = self.rng.random()

                position[d] = (
                    p * self.lower[d]
                    + (1 - p) * old_position[d]
                )

        return np.clip(position, self.lower, self.upper)

    # -------------------------------------------------
    # Variable Attributes (Equation 2)
    # -------------------------------------------------

    def create_variable_mask(self, rank):

        alpha = int(np.ceil(
            self.dimension / 2
            + ((rank - 1) / (self.population_size - 1))
            * self.dimension / 2
        ))

        alpha = min(max(alpha, 1), self.dimension)

        mask = np.zeros(self.dimension)

        selected = self.rng.choice(
            self.dimension,
            size=alpha,
            replace=False
        )

        mask[selected] = 1

        return mask

    # -------------------------------------------------
    # High-intensity training (Equation 1)
    # -------------------------------------------------

    def high_intensity_training(
        self,
        position,
        best,
        player_j,
        player_g,
        rank,
        iteration,
        strongnum
    ):

        t = iteration
        T = self.max_iterations

        gamma = 0.1 + 0.8 * np.sqrt(1 - t / T)
        beta = rank / strongnum

        mask = self.create_variable_mask(rank)

        new_position = best + (
            gamma * (player_j - position)
            + beta * (player_g - position)
        ) * mask

        return new_position

    # -------------------------------------------------
    # Fast Break (Equations 5 and 6)
    # -------------------------------------------------

    def fast_break(
        self,
        position,
        best,
        player_j,
        player_g,
        mask,
        iteration
    ):

        t = iteration
        T = self.max_iterations

        f = 2 - (t / T) ** 2

        random1 = self.rng.random(self.dimension)
        random2 = self.rng.random(self.dimension)

        new_position = position + (
            random1 * f * (best - position)
            + random2 * (1 - t / T) * (player_j - player_g)
        ) * mask

        return new_position

    # -------------------------------------------------
    # Diagonal projection
    # -------------------------------------------------

    def diagonal_projection(self, position, dimension):

        ratio = (
            (position[dimension] - self.lower[dimension])
            / (
                self.upper[dimension]
                - self.lower[dimension]
            )
        )

        return self.lower + ratio * (
            self.upper - self.lower
        )

    # -------------------------------------------------
    # Dynamic Positioning (Equations 7–15)
    # -------------------------------------------------

    def dynamic_positioning(self, population, position, best):

        random_player_index = self.rng.integers(
            0,
            self.population_size
        )

        random_dimension = self.rng.integers(
            0,
            self.dimension
        )

        random_player = population[random_player_index]

        L_random = self.diagonal_projection(
            random_player,
            random_dimension
        )

        Q1 = L_random + self.rng.random(
            self.dimension
        ) * (best - L_random)

        delta = self.rng.integers(
            0,
            2,
            size=self.dimension
        )

        C1 = Q1 + self.rng.normal(
            0,
            1,
            size=self.dimension
        ) * (Q1 - delta * position)

        best_dimension = self.rng.integers(
            0,
            self.dimension
        )

        L_best = self.diagonal_projection(
            best,
            best_dimension
        )

        random_position = self.rng.uniform(
            self.lower,
            self.upper
        )

        C2 = np.empty(self.dimension)

        for d in range(self.dimension):

            r = self.rng.random()

            if random_position[d] < L_best[d]:

                C2[d] = (
                    L_best[d]
                    + r * (
                        self.upper[d] - L_best[d]
                    )
                )

            else:

                C2[d] = (
                    self.lower[d]
                    + r * (
                        L_best[d] - self.lower[d]
                    )
                )

        C1 = self.boundary_control(C1, position)
        C2 = self.boundary_control(C2, position)

        fitness_C1 = self.evaluate(C1)

        if not self.can_evaluate():
            return C1, fitness_C1

        fitness_C2 = self.evaluate(C2)

        if fitness_C1 < fitness_C2:
            return C1, fitness_C1

        return C2, fitness_C2

    # -------------------------------------------------
    # Adaptivity factor (Equation 17)
    # -------------------------------------------------

    def adaptivity_factor(self, rank):

        random_value = max(
            self.rng.random(),
            1e-12
        )

        eta = self.kappa * np.exp(
            -self.lam
            * (rank / self.population_size)
            * np.log(1 / random_value)
        )

        return eta

    # -------------------------------------------------
    # Main optimization process
    # -------------------------------------------------

    def optimize(self):

        self.history = []
        self.history_evaluations = []
        self.evaluations = 0

        population = self.initialize()

        fitness = np.array([
            self.evaluate(individual)
            for individual in population
        ])

        best_index = np.argmin(fitness)

        best_position = population[best_index].copy()
        best_fitness = fitness[best_index]

        self.history.append(float(best_fitness))
        self.history_evaluations.append(self.evaluations)

        strongnum = max(
            1,
            int(np.ceil(0.125 * self.population_size))
        )

        budget_exhausted = False

        for iteration in range(1, self.max_iterations + 1):

            sorted_indices = np.argsort(fitness)

            for rank_index, individual_index in enumerate(
                sorted_indices
            ):

                if not self.can_evaluate():
                    budget_exhausted = True
                    break

                rank = rank_index + 1

                position = population[individual_index].copy()

                other_indices = [
                    idx
                    for idx in range(self.population_size)
                    if idx != individual_index
                ]

                selected = self.rng.choice(
                    other_indices,
                    size=2,
                    replace=False
                )

                player_j = population[selected[0]]
                player_g = population[selected[1]]

                if rank <= strongnum:

                    candidate = self.high_intensity_training(
                        position,
                        best_position,
                        player_j,
                        player_g,
                        rank,
                        iteration,
                        strongnum
                    )

                    candidate = self.boundary_control(
                        candidate,
                        position
                    )

                    candidate_fitness = self.evaluate(candidate)

                else:

                    eta = self.adaptivity_factor(rank)

                    if eta > 1:

                        mask = self.create_variable_mask(rank)

                        candidate = self.fast_break(
                            position,
                            best_position,
                            player_j,
                            player_g,
                            mask,
                            iteration
                        )

                        candidate = self.boundary_control(
                            candidate,
                            position
                        )

                        candidate_fitness = self.evaluate(candidate)

                    else:

                        candidate, candidate_fitness = (
                            self.dynamic_positioning(
                                population,
                                position,
                                best_position
                            )
                        )

                if candidate_fitness < fitness[individual_index]:

                    population[individual_index] = candidate
                    fitness[individual_index] = candidate_fitness

                    if candidate_fitness < best_fitness:

                        best_fitness = candidate_fitness
                        best_position = candidate.copy()

            self.history.append(float(best_fitness))
            self.history_evaluations.append(self.evaluations)

            print(
                f"BTOA | Iteration {iteration:03d}/"
                f"{self.max_iterations} | "
                f"Evaluations: {self.evaluations}/"
                f"{self.max_evaluations if self.max_evaluations is not None else 'unlimited'} | "
                f"Best fitness: {best_fitness:.6f}"
            )

            if budget_exhausted or not self.can_evaluate():
                break

        return {
            "best_position": best_position,
            "best_fitness": float(best_fitness),
            "history": np.array(self.history),
            "history_evaluations": np.array(
                self.history_evaluations
            ),
            "evaluations": self.evaluations,
            "population": population.copy(),
            "fitness": fitness.copy()
        }


# =====================================================
# STADIUM SPECTATORS OPTIMIZER (SSO)
# =====================================================

class SSO:

    def __init__(
        self,
        objective,
        bounds,
        population_size=16,
        max_iterations=30,
        seed=None,
        max_evaluations=None
    ):

        self.objective = objective

        self.bounds = np.asarray(bounds, dtype=float)
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]

        self.population_size = population_size
        self.max_iterations = max_iterations
        self.max_evaluations = max_evaluations

        self.dimension = len(bounds)
        self.rng = np.random.default_rng(seed)

        if self.population_size < 2:
            raise ValueError("SSO requires at least 2 individuals.")

        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")

        if self.dimension < 1:
            raise ValueError("At least one dimension is required.")

        if np.any(self.lower >= self.upper):
            raise ValueError(
                "Every lower bound must be below its upper bound."
            )

        if (
            self.max_evaluations is not None
            and self.max_evaluations < self.population_size
        ):
            raise ValueError(
                "max_evaluations must be at least population_size."
            )

        self.evaluations = 0
        self.history = []
        self.history_evaluations = []

    # -------------------------------------------------
    # Evaluation budget
    # -------------------------------------------------

    def can_evaluate(self):
        return (
            self.max_evaluations is None
            or self.evaluations < self.max_evaluations
        )

    def evaluate(self, position):

        if not self.can_evaluate():
            raise _EvaluationBudgetExhausted

        self.evaluations += 1
        return float(self.objective(position))

    # -------------------------------------------------
    # Population initialization
    # -------------------------------------------------

    def initialize(self):

        return self.rng.uniform(
            self.lower,
            self.upper,
            size=(self.population_size, self.dimension)
        )

    # -------------------------------------------------
    # Boundary control
    # -------------------------------------------------

    def boundary_control(self, position):

        position = position.copy()

        violates_bounds = np.any(
            (position < self.lower) |
            (position > self.upper)
        )

        if violates_bounds:

            position = self.rng.uniform(
                self.lower,
                self.upper,
                size=self.dimension
            )

        return position

    # -------------------------------------------------
    # Random direction vector (Equation 3)
    # -------------------------------------------------

    def random_direction(self, best_position, XR1, XR2):

        HR = self.rng.random()

        if HR <= 0.5:

            RND = best_position + (XR1 - XR2)

        else:

            R = self.rng.uniform(
                0,
                1,
                self.dimension
            )

            RND = best_position + R

        return RND

    # -------------------------------------------------
    # Position update (Equation 5)
    # -------------------------------------------------

    def update_position(
        self,
        current_position,
        best_position,
        XR1,
        XR2,
        RND,
        LI
    ):

        r1 = self.rng.uniform(0, 1, self.dimension)
        r2 = self.rng.uniform(0, 1, self.dimension)
        r3 = self.rng.uniform(0, 1, self.dimension)
        r4 = self.rng.uniform(0, 1, self.dimension)
        r5 = self.rng.uniform(0, 1, self.dimension)

        mu1 = self.rng.normal()
        mu2 = self.rng.normal()
        rn1 = self.rng.normal()

        term1 = (
            mu1
            * r2
            * (best_position - r3 * XR1)
        )

        term2 = (
            r4
            * r5
            * mu2
            * (rn1 * RND - XR2)
        )

        new_position = (
            current_position
            + r1 * LI * (term1 + term2)
        )

        return new_position

    # -------------------------------------------------
    # Population replacement
    # -------------------------------------------------

    def replace_worst_solutions(
        self,
        population,
        fitness,
        new_population,
        new_fitness
    ):

        if len(new_population) == 0:
            return population, fitness

        combined_population = np.vstack((
            population,
            new_population
        ))

        combined_fitness = np.concatenate((
            fitness,
            new_fitness
        ))

        best_indices = np.argsort(
            combined_fitness
        )[:self.population_size]

        updated_population = combined_population[
            best_indices
        ].copy()

        updated_fitness = combined_fitness[
            best_indices
        ].copy()

        return updated_population, updated_fitness

    # -------------------------------------------------
    # Main optimization process
    # -------------------------------------------------

    def optimize(
        self,
        initial_population=None,
        initial_fitness=None
    ):

        self.history = []
        self.history_evaluations = []
        self.evaluations = 0

        if initial_population is None:

            if initial_fitness is not None:
                raise ValueError(
                    "initial_fitness cannot be supplied without "
                    "initial_population."
                )

            population = self.initialize()

            fitness = np.array([
                self.evaluate(individual)
                for individual in population
            ])

        else:

            if initial_fitness is None:
                raise ValueError(
                    "initial_fitness must be supplied when "
                    "initial_population is provided."
                )

            population = np.asarray(
                initial_population,
                dtype=float
            ).copy()

            fitness = np.asarray(
                initial_fitness,
                dtype=float
            ).copy()

            if population.shape != (
                self.population_size,
                self.dimension
            ):
                raise ValueError(
                    "initial_population has an incorrect shape."
                )

            if fitness.shape != (self.population_size,):
                raise ValueError(
                    "initial_fitness has an incorrect shape."
                )

            if not np.all(np.isfinite(population)):
                raise ValueError(
                    "initial_population contains non-finite values."
                )

            if not np.all(np.isfinite(fitness)):
                raise ValueError(
                    "initial_fitness contains non-finite values."
                )

            if np.any(population < self.lower) or np.any(
                population > self.upper
            ):
                raise ValueError(
                    "initial_population contains out-of-bounds values."
                )

        best_index = np.argmin(fitness)

        best_position = population[best_index].copy()
        best_fitness = float(fitness[best_index])

        self.history.append(best_fitness)
        self.history_evaluations.append(self.evaluations)

        for iteration in range(1, self.max_iterations + 1):

            LI = 1 - iteration / self.max_iterations

            old_population = population.copy()

            new_population = []
            new_fitness = []

            budget_exhausted = False

            for i in range(self.population_size):

                if not self.can_evaluate():
                    budget_exhausted = True
                    break

                indices = self.rng.choice(
                    self.population_size,
                    size=2,
                    replace=False
                )

                XR1 = old_population[indices[0]]
                XR2 = old_population[indices[1]]

                RND = self.random_direction(
                    best_position,
                    XR1,
                    XR2
                )

                candidate = self.update_position(
                    current_position=old_population[i],
                    best_position=best_position,
                    XR1=XR1,
                    XR2=XR2,
                    RND=RND,
                    LI=LI
                )

                candidate = self.boundary_control(candidate)

                candidate_fitness = self.evaluate(candidate)

                new_population.append(candidate)
                new_fitness.append(candidate_fitness)

            if new_population:

                new_population = np.asarray(new_population)
                new_fitness = np.asarray(new_fitness)

                population, fitness = self.replace_worst_solutions(
                    population,
                    fitness,
                    new_population,
                    new_fitness
                )

            current_best_index = np.argmin(fitness)

            if fitness[current_best_index] < best_fitness:

                best_fitness = float(fitness[current_best_index])

                best_position = population[
                    current_best_index
                ].copy()

            self.history.append(float(best_fitness))
            self.history_evaluations.append(self.evaluations)

            print(
                f"SSO | Iteration {iteration:03d}/"
                f"{self.max_iterations} | "
                f"Evaluations: {self.evaluations}/"
                f"{self.max_evaluations if self.max_evaluations is not None else 'unlimited'} | "
                f"Best fitness: {best_fitness:.6f}"
            )

            if budget_exhausted or not self.can_evaluate():
                break

        return {
            "best_position": best_position,
            "best_fitness": float(best_fitness),
            "history": np.array(self.history),
            "history_evaluations": np.array(
                self.history_evaluations
            ),
            "evaluations": self.evaluations,
            "population": population.copy(),
            "fitness": fitness.copy()
        }


# =====================================================
# HYBRID BTOA-SSO
# =====================================================

class HybridBTOA_SSO:

    def __init__(
        self,
        objective,
        bounds,
        population_size=16,
        max_iterations=30,
        seed=None,
        max_evaluations=3030,
        btoa_fraction=0.5
    ):

        self.objective = objective

        self.bounds = np.asarray(bounds, dtype=float)

        if self.bounds.ndim != 2 or self.bounds.shape[1] != 2:
            raise ValueError(
                "bounds must have shape (dimension, 2)."
            )

        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]

        self.population_size = population_size
        self.max_iterations = max_iterations
        self.seed = seed
        self.max_evaluations = max_evaluations
        self.btoa_fraction = btoa_fraction

        self.dimension = len(self.bounds)

        if self.population_size < 3:
            raise ValueError(
                "Hybrid BTOA-SSO requires at least 3 individuals."
            )

        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")

        if self.dimension < 1:
            raise ValueError("At least one dimension is required.")

        if not np.all(np.isfinite(self.bounds)):
            raise ValueError("Bounds must contain finite values.")

        if np.any(self.lower >= self.upper):
            raise ValueError(
                "Every lower bound must be below its upper bound."
            )

        if self.max_evaluations < 2 * self.population_size:
            raise ValueError(
                "max_evaluations must be at least "
                "2 * population_size so both phases can run."
            )

        if not 0 < self.btoa_fraction < 1:
            raise ValueError(
                "btoa_fraction must be strictly between 0 and 1."
            )

        self.btoa_budget = int(
            self.max_evaluations * self.btoa_fraction
        )

        self.sso_budget = (
            self.max_evaluations - self.btoa_budget
        )

        if self.btoa_budget < self.population_size:
            raise ValueError(
                "BTOA budget must be at least population_size."
            )

        if self.sso_budget < self.population_size:
            raise ValueError(
                "SSO budget must be at least population_size."
            )

        self.evaluations = 0
        self.history = []
        self.history_evaluations = []

    # -------------------------------------------------
    # Main hybrid optimization process
    # -------------------------------------------------

    def optimize(self):

        print("\n" + "=" * 60)
        print("HYBRID BTOA-SSO")
        print("=" * 60)

        print(f"Total evaluation budget: {self.max_evaluations}")
        print(f"BTOA budget: {self.btoa_budget}")
        print(f"SSO budget: {self.sso_budget}")

        # -------------------------------------------------
        # PHASE 1: BTOA EXPLORATION
        # -------------------------------------------------

        print("\nPHASE 1: BTOA EXPLORATION")
        print("-" * 60)

        btoa = BTOA(
            objective=self.objective,
            bounds=self.bounds,
            population_size=self.population_size,
            max_iterations=self.max_iterations,
            seed=self.seed,
            max_evaluations=self.btoa_budget
        )

        btoa_result = btoa.optimize()

        transferred_population = btoa_result["population"].copy()
        transferred_fitness = btoa_result["fitness"].copy()

        print("\nBTOA phase completed.")
        print(f"BTOA evaluations: {btoa_result['evaluations']}")
        print(
            f"BTOA best fitness: "
            f"{btoa_result['best_fitness']:.10f}"
        )

        # -------------------------------------------------
        # PHASE 2: SSO REFINEMENT
        # -------------------------------------------------

        print("\nPHASE 2: SSO REFINEMENT")
        print("-" * 60)

        sso_seed = (
            self.seed + 1
            if self.seed is not None
            else None
        )

        sso = SSO(
            objective=self.objective,
            bounds=self.bounds,
            population_size=self.population_size,
            max_iterations=self.max_iterations,
            seed=sso_seed,
            max_evaluations=self.sso_budget
        )

        sso_result = sso.optimize(
            initial_population=transferred_population,
            initial_fitness=transferred_fitness
        )

        print("\nSSO phase completed.")
        print(f"SSO new evaluations: {sso_result['evaluations']}")
        print(
            f"SSO best fitness: "
            f"{sso_result['best_fitness']:.10f}"
        )

        # -------------------------------------------------
        # COMBINE HISTORIES
        # -------------------------------------------------

        combined_history = list(btoa_result["history"])

        combined_evaluations = list(
            btoa_result["history_evaluations"]
        )

        sso_history = sso_result["history"]
        sso_evaluations = sso_result["history_evaluations"]

        combined_history.extend(sso_history[1:])

        # Use actual BTOA evaluations, not its allocated budget.
        combined_evaluations.extend(
            btoa_result["evaluations"] + sso_evaluations[1:]
        )

        self.history = np.asarray(
            combined_history,
            dtype=float
        )

        self.history_evaluations = np.asarray(
            combined_evaluations,
            dtype=int
        )

        # -------------------------------------------------
        # FINAL RESULT
        # -------------------------------------------------

        total_evaluations = (
            btoa_result["evaluations"]
            + sso_result["evaluations"]
        )

        self.evaluations = total_evaluations

        best_position = sso_result["best_position"].copy()
        best_fitness = float(sso_result["best_fitness"])

        print("\n" + "=" * 60)
        print("HYBRID OPTIMIZATION COMPLETED")
        print("=" * 60)

        print(f"BTOA evaluations: {btoa_result['evaluations']}")
        print(f"SSO evaluations: {sso_result['evaluations']}")
        print(f"Total evaluations: {total_evaluations}")
        print(f"Final best fitness: {best_fitness:.10f}")

        return {
            "best_position": best_position,
            "best_fitness": best_fitness,
            "history": self.history.copy(),
            "history_evaluations": self.history_evaluations.copy(),
            "evaluations": total_evaluations,
            "btoa_evaluations": btoa_result["evaluations"],
            "sso_evaluations": sso_result["evaluations"],
            "btoa_best_fitness": btoa_result["best_fitness"],
            "sso_best_fitness": sso_result["best_fitness"],
            "population": sso_result["population"].copy(),
            "fitness": sso_result["fitness"].copy()
        }