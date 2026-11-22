
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import gamma

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from preprocessing.data_preprocessing import preprocess_data


# =====================================================
# HYBRID GA + CSA PARAMETERS
# =====================================================

POPULATION_SIZE = 50
GENERATIONS = 100

CROSSOVER_PROBABILITY = 0.90
MUTATION_PROBABILITY = 0.05
RANDOM_WALK_PROBABILITY = 0.25

DELTA = 5
LAMBDA = 1.5

RANDOM_STATE = 42

# Implementation settings:
# The paper does not fully specify the fitness function.
# We use internal validation accuracy from a Random Forest.
FITNESS_TREES = 30
LEVY_ALPHA = 0.01


# =====================================================
# FEATURE SELECTION CLASS
# =====================================================

class HybridGACSA:

    def __init__(self, feature_names, X_train, y_train):

        self.feature_names = list(feature_names)

        self.X_train = X_train.reset_index(drop=True)
        self.y_train = y_train.reset_index(drop=True)

        self.n_features = len(self.feature_names)

        self.rng = np.random.default_rng(RANDOM_STATE)

        self.fitness_cache = {}

        self.best_solution = None
        self.best_fitness = -1.0

        self.no_improvement = 0

        self.convergence = []

        # Internal validation split.
        # The external test set is never used here.
        (
            self.X_fit,
            self.X_validation,
            self.y_fit,
            self.y_validation
        ) = train_test_split(
            self.X_train,
            self.y_train,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=self.y_train
        )

    # -------------------------------------------------
    # Convert continuous position into binary features
    # -------------------------------------------------

    def repair(self, position):

        position = np.clip(position, 0.0, 1.0)

        chromosome = (position >= 0.5).astype(int)

        # At least one feature must be selected
        if chromosome.sum() == 0:
            index = np.argmax(position)
            chromosome[index] = 1

        return chromosome.astype(int)

    # -------------------------------------------------
    # Fitness function
    # -------------------------------------------------

    def fitness(self, position):

        chromosome = self.repair(position)

        key = tuple(chromosome)

        if key in self.fitness_cache:
            return self.fitness_cache[key]

        selected_indices = np.where(chromosome == 1)[0]

        X_fit = self.X_fit.iloc[:, selected_indices]
        X_val = self.X_validation.iloc[:, selected_indices]

        model = RandomForestClassifier(
            n_estimators=FITNESS_TREES,
            random_state=RANDOM_STATE,
            n_jobs=1
        )

        model.fit(X_fit, self.y_fit)

        predictions = model.predict(X_val)

        accuracy = np.mean(
            predictions == self.y_validation
        )

        self.fitness_cache[key] = float(accuracy)

        return float(accuracy)

    # -------------------------------------------------
    # Lévy flight using Mantegna's method
    # -------------------------------------------------

    def levy_flight(self):

        beta = LAMBDA

        numerator = (
            gamma(1 + beta) *
            np.sin(np.pi * beta / 2)
        )

        denominator = (
            gamma((1 + beta) / 2) *
            beta *
            2 ** ((beta - 1) / 2)
        )

        sigma = (numerator / denominator) ** (1 / beta)

        u = self.rng.normal(
            0,
            sigma,
            self.n_features
        )

        v = self.rng.normal(
            0,
            1,
            self.n_features
        )

        step = u / (
            np.abs(v) ** (1 / beta) + 1e-10
        )

        return step

    # -------------------------------------------------
    # Tournament selection
    # -------------------------------------------------

    def tournament_selection(self, population, scores):

        candidates = self.rng.choice(
            len(population),
            size=3,
            replace=False
        )

        winner = candidates[
            np.argmax(scores[candidates])
        ]

        return population[winner].copy()

    # -------------------------------------------------
    # Genetic Algorithm crossover and mutation
    # -------------------------------------------------

    def genetic_operations(self, population, scores):

        new_population = []

        # Preserve best solution (elitism)
        best_index = np.argmax(scores)

        new_population.append(
            population[best_index].copy()
        )

        while len(new_population) < POPULATION_SIZE:

            parent1 = self.tournament_selection(
                population, scores
            )

            parent2 = self.tournament_selection(
                population, scores
            )

            child1 = parent1.copy()
            child2 = parent2.copy()

            # Single-point crossover
            if (
                self.rng.random() <
                CROSSOVER_PROBABILITY
            ):

                if self.n_features > 1:

                    point = self.rng.integers(
                        1, self.n_features
                    )

                    child1 = np.concatenate([
                        parent1[:point],
                        parent2[point:]
                    ])

                    child2 = np.concatenate([
                        parent2[:point],
                        parent1[point:]
                    ])

            # Mutation
            for child in [child1, child2]:

                mutation_mask = (
                    self.rng.random(self.n_features)
                    < MUTATION_PROBABILITY
                )

                child[mutation_mask] = (
                    1.0 - child[mutation_mask]
                )

                new_population.append(
                    child.astype(float)
                )

                if len(new_population) >= POPULATION_SIZE:
                    break

        return np.array(new_population)

    # -------------------------------------------------
    # Swap mutation for stagnation
    # -------------------------------------------------

    def swap_mutation(self, population):

        mutated = population.copy()

        for i in range(1, len(mutated)):

            selected = np.where(
                self.repair(mutated[i]) == 1
            )[0]

            unselected = np.where(
                self.repair(mutated[i]) == 0
            )[0]

            if len(selected) > 0 and len(unselected) > 0:

                remove_index = self.rng.choice(selected)
                add_index = self.rng.choice(unselected)

                chromosome = self.repair(mutated[i])

                chromosome[remove_index] = 0
                chromosome[add_index] = 1

                mutated[i] = chromosome.astype(float)

        return mutated

    # -------------------------------------------------
    # Main hybrid optimization
    # -------------------------------------------------

    def optimize(self):

        print("\n========== HYBRID GA + CSA ==========\n")

        print("Number of input features:", self.n_features)
        print("Population size:", POPULATION_SIZE)
        print("Generations:", GENERATIONS)

        # Random initial population
        population = self.rng.random(
            (POPULATION_SIZE, self.n_features)
        )

        for generation in range(GENERATIONS):

            # Evaluate current population
            scores = np.array([
                self.fitness(individual)
                for individual in population
            ])

            generation_best_index = np.argmax(scores)

            generation_best = population[
                generation_best_index
            ].copy()

            generation_best_fitness = scores[
                generation_best_index
            ]

            # Update global best
            if generation_best_fitness > self.best_fitness:

                self.best_fitness = generation_best_fitness

                self.best_solution = generation_best.copy()

                self.no_improvement = 0

            else:
                self.no_improvement += 1

            global_best_chromosome = self.repair(
                self.best_solution
            )

            # CSA: Lévy flight and random walk
            new_population = population.copy()

            for i in range(POPULATION_SIZE):

                current = population[i].copy()

                levy_step = self.levy_flight()

                candidate = (
                    current +
                    LEVY_ALPHA *
                    levy_step *
                    (current - self.best_solution)
                )

                # Random walk
                if (
                    self.rng.random() <
                    RANDOM_WALK_PROBABILITY
                ):

                    j, k = self.rng.choice(
                        POPULATION_SIZE,
                        size=2,
                        replace=False
                    )

                    random_value = self.rng.random()

                    candidate = (
                        candidate +
                        random_value *
                        (population[j] - population[k])
                    )

                candidate = np.clip(
                    candidate, 0.0, 1.0
                )

                candidate = self.repair(candidate)

                candidate_fitness = self.fitness(
                    candidate
                )

                current_fitness = self.fitness(
                    current
                )

                # Replace if candidate is better
                if candidate_fitness > current_fitness:

                    new_population[i] = (
                        candidate.astype(float)
                    )

            population = new_population

            # GA: selection, crossover and mutation
            scores = np.array([
                self.fitness(individual)
                for individual in population
            ])

            population = self.genetic_operations(
                population, scores
            )

            # Swap mutation after stagnation
            if self.no_improvement >= DELTA:

                population = self.swap_mutation(
                    population
                )

                self.no_improvement = 0

            # Update global best after new operations
            scores = np.array([
                self.fitness(individual)
                for individual in population
            ])

            current_best_index = np.argmax(scores)

            if scores[current_best_index] > self.best_fitness:

                self.best_fitness = scores[current_best_index]

                self.best_solution = (
                    population[current_best_index].copy()
                )

                self.no_improvement = 0

            self.convergence.append(
                self.best_fitness
            )

            print(
                f"Generation {generation + 1:03d}/{GENERATIONS} "
                f"| Best fitness: {self.best_fitness:.4f} "
                f"| Features: {global_best_chromosome.sum()}"
            )

        # Final selected features
        final_chromosome = self.repair(
            self.best_solution
        )

        selected_features = [
            self.feature_names[i]
            for i in range(self.n_features)
            if final_chromosome[i] == 1
        ]

        return selected_features


# =====================================================
# MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    # Run preprocessing
    (
        X_train,
        X_test,
        y_train,
        y_test,
        imputer,
        scaler
    ) = preprocess_data()

    # Initialize hybrid optimizer
    optimizer = HybridGACSA(
        feature_names=X_train.columns,
        X_train=X_train,
        y_train=y_train
    )

    # Run optimization
    selected_features = optimizer.optimize()

    print("\n========== FEATURE SELECTION RESULTS ==========")

    print("\nOriginal feature count:", X_train.shape[1])

    print("Selected feature count:", len(selected_features))

    print("\nSelected features:")

    for feature in selected_features:
        print("-", feature)

    print(
        "\nBest fitness:",
        round(optimizer.best_fitness, 4)
    )

    # Save selected feature names
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    with open(
        results_dir / "selected_features.json",
        "w"
    ) as file:

        json.dump(
            selected_features,
            file,
            indent=4
        )

    # Save convergence history
    convergence_df = pd.DataFrame({
        "generation": range(
            1, len(optimizer.convergence) + 1
        ),
        "best_fitness": optimizer.convergence
    })

    convergence_df.to_csv(
        results_dir / "ga_csa_convergence.csv",
        index=False
    )

    print("\nSaved selected features to:")
    print("results/selected_features.json")

    print("\nSaved convergence history to:")
    print("results/ga_csa_convergence.csv")

    print("\nHybrid GA + CSA completed successfully!")
