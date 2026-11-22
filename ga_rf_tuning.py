
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from preprocessing.data_preprocessing import preprocess_data


# ==========================================
# GA SETTINGS
# ==========================================

POPULATION_SIZE = 20
GENERATIONS = 20

CROSSOVER_PROBABILITY = 0.90
MUTATION_PROBABILITY = 0.10

RANDOM_STATE = 42


class GARandomForestTuner:

    def __init__(self, X_train, y_train):

        self.X_train = X_train.reset_index(drop=True)
        self.y_train = y_train.reset_index(drop=True)

        self.rng = np.random.default_rng(RANDOM_STATE)

        self.best_parameters = None
        self.best_fitness = -1

        self.fitness_cache = {}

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

    # --------------------------------------
    # Generate a random chromosome
    # --------------------------------------

    def create_individual(self):

        n_estimators = self.rng.integers(50, 251)
        max_depth = self.rng.integers(5, 51)

        return np.array([
            n_estimators,
            max_depth
        ])

    # --------------------------------------
    # Fitness function
    # --------------------------------------

    def fitness(self, individual):

        n_estimators = int(individual[0])
        max_depth = int(individual[1])

        key = (n_estimators, max_depth)

        if key in self.fitness_cache:
            return self.fitness_cache[key]

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        model.fit(self.X_fit, self.y_fit)

        predictions = model.predict(self.X_validation)

        score = accuracy_score(
            self.y_validation,
            predictions
        )

        self.fitness_cache[key] = score

        return score

    # --------------------------------------
    # Tournament selection
    # --------------------------------------

    def selection(self, population, scores):

        indices = self.rng.choice(
            len(population),
            size=3,
            replace=False
        )

        winner = indices[
            np.argmax(scores[indices])
        ]

        return population[winner].copy()

    # --------------------------------------
    # Crossover
    # --------------------------------------

    def crossover(self, parent1, parent2):

        child1 = parent1.copy()
        child2 = parent2.copy()

        if self.rng.random() < CROSSOVER_PROBABILITY:

            point = self.rng.integers(1, 2)

            child1[point] = parent2[point]
            child2[point] = parent1[point]

        return child1, child2

    # --------------------------------------
    # Mutation
    # --------------------------------------

    def mutation(self, individual):

        if self.rng.random() < MUTATION_PROBABILITY:

            individual[0] = self.rng.integers(50, 251)

        if self.rng.random() < MUTATION_PROBABILITY:

            individual[1] = self.rng.integers(5, 51)

        return individual

    # --------------------------------------
    # Main GA optimization
    # --------------------------------------

    def optimize(self):

        print("\n========== GA RANDOM FOREST OPTIMIZATION ==========\n")

        population = np.array([
            self.create_individual()
            for _ in range(POPULATION_SIZE)
        ])

        for generation in range(GENERATIONS):

            scores = np.array([
                self.fitness(individual)
                for individual in population
            ])

            best_index = np.argmax(scores)

            generation_best = population[
                best_index
            ].copy()

            generation_score = scores[best_index]

            if generation_score > self.best_fitness:

                self.best_fitness = generation_score

                self.best_parameters = generation_best.copy()

            print(
                f"Generation {generation + 1:02d}/{GENERATIONS} "
                f"| Accuracy: {self.best_fitness:.4f} "
                f"| Trees: {self.best_parameters[0]} "
                f"| Max depth: {self.best_parameters[1]}"
            )

            # Elitism
            new_population = [
                self.best_parameters.copy()
            ]

            while len(new_population) < POPULATION_SIZE:

                parent1 = self.selection(population, scores)
                parent2 = self.selection(population, scores)

                child1, child2 = self.crossover(
                    parent1, parent2
                )

                child1 = self.mutation(child1)
                child2 = self.mutation(child2)

                new_population.append(child1)

                if len(new_population) < POPULATION_SIZE:
                    new_population.append(child2)

            population = np.array(new_population)

        return self.best_parameters, self.best_fitness


# ==========================================
# MAIN EXECUTION
# ==========================================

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

    # Load selected features
    with open(
        "results/selected_features.json",
        "r"
    ) as file:

        selected_features = json.load(file)

    print("\nSelected features:", selected_features)

    X_train_selected = X_train[selected_features]

    # Initialize GA tuner
    tuner = GARandomForestTuner(
        X_train_selected,
        y_train
    )

    # Optimize Random Forest
    best_parameters, best_score = tuner.optimize()

    n_estimators = int(best_parameters[0])
    max_depth = int(best_parameters[1])

    print("\n========== BEST RANDOM FOREST PARAMETERS ==========")

    print("Number of estimators:", n_estimators)
    print("Maximum depth:", max_depth)
    print("Validation accuracy:", round(best_score, 4))

    # Save optimized parameters
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    parameters = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "validation_accuracy": float(best_score),
        "selected_features": selected_features
    }

    with open(
        results_dir / "best_rf_parameters.json",
        "w"
    ) as file:

        json.dump(parameters, file, indent=4)

    print("\nSaved optimized parameters:")
    print("results/best_rf_parameters.json")

    print("\nGA Random Forest optimization completed!")
