import numpy as np


class GeneticOptimizer:
    """Genetic Algorithm optimizer for recommendation weights."""
    
    def __init__(self, fuzzy_tensor, target_purchase, pop_size=20, generations=100, mutation_rate=0.2):
        self.fuzzy_tensor = fuzzy_tensor 
        self.target_purchase = target_purchase.values 
        self.pop_size = pop_size
        self.generations = generations
        self.base_mutation_rate = mutation_rate 
        
        self.num_classes, self.num_users, self.num_games = fuzzy_tensor.shape
        self.gene_length = self.num_games * self.num_classes

        # Focus only on relevant data points
        self.interest_mask = (self.target_purchase > 0) | (np.sum(fuzzy_tensor, axis=0) > 0.1)
        
        # Heavy weight on actual purchases (hits)
        self.error_weights = np.where(self.target_purchase > 0, 15.0, 1.0)

        # Champion Tracking
        self.best_ever_chrom = None
        self.max_fitness_ever = -np.inf
        
        # For tracking evolution history (useful for visualization)
        self.fitness_history = []
        self.training_log = []

    def calculate_fitness(self, chromosome, alpha=0.85, beta=0.15):
        """Calculate fitness score for a chromosome."""
        weights = chromosome.reshape(self.num_games, self.num_classes)
        predicted_score = np.einsum('cug,gc->ug', self.fuzzy_tensor, weights)
        
        # User-wise Normalization
        row_max = predicted_score.max(axis=1, keepdims=True)
        safe_pred = np.divide(predicted_score, row_max, out=np.zeros_like(predicted_score), where=row_max!=0)

        # Accuracy Component (Weighted MSE)
        diff = (safe_pred[self.interest_mask] - self.target_purchase[self.interest_mask])
        mse = np.mean((diff ** 2) * self.error_weights[self.interest_mask])
        accuracy = 1 / (1 + mse)

        # Novelty Component
        game_pop = np.sum(self.target_purchase, axis=0)
        novelty = np.mean(1 / (1 + game_pop)) 

        return (alpha * accuracy) + (beta * novelty)

    def calculate_fitness_components(self, chromosome, alpha=0.85, beta=0.15):
        """Return individual fitness components for detailed logging."""
        weights = chromosome.reshape(self.num_games, self.num_classes)
        predicted_score = np.einsum('cug,gc->ug', self.fuzzy_tensor, weights)

        row_max = predicted_score.max(axis=1, keepdims=True)
        safe_pred = np.divide(predicted_score, row_max, out=np.zeros_like(predicted_score), where=row_max!=0)

        diff = (safe_pred[self.interest_mask] - self.target_purchase[self.interest_mask])
        mse = np.mean((diff ** 2) * self.error_weights[self.interest_mask])
        accuracy = 1 / (1 + mse)

        game_pop = np.sum(self.target_purchase, axis=0)
        novelty = np.mean(1 / (1 + game_pop))

        combined = (alpha * accuracy) + (beta * novelty)
        return combined, accuracy, novelty, mse

    def evolve(self, callback=None):
        """
        Run genetic evolution.
        
        Args:
            callback: Optional function called each generation with (gen, fitness, mutation_rate)
        """
        population = np.random.rand(self.pop_size, self.gene_length)
        
        # Initialize Champion
        initial_scores = np.array([self.calculate_fitness(c) for c in population])
        self.best_ever_chrom = population[np.argmax(initial_scores)].copy()
        self.max_fitness_ever = np.max(initial_scores)
        self.fitness_history = [self.max_fitness_ever]
        self.training_log = []

        for gen in range(self.generations):
            fitness_scores = np.array([self.calculate_fitness(chrom) for chrom in population])
            current_best = np.max(fitness_scores)
            
            if current_best > self.max_fitness_ever:
                self.max_fitness_ever = current_best
                self.best_ever_chrom = population[np.argmax(fitness_scores)].copy()

            self.fitness_history.append(self.max_fitness_ever)

            # Cyclical Mutation
            cycle = np.cos(gen * (np.pi / 10))
            current_mutation = self.base_mutation_rate * (1.5 + cycle) 
            
            # Stagnation Jump
            stagnation_triggered = False
            if gen > 5 and (current_best - np.max(fitness_scores[-5:] if gen > 5 else [0]) < 1e-5):
                current_mutation += 0.4
                stagnation_triggered = True

            # Detailed per-generation logging
            _, best_acc, best_nov, best_mse = self.calculate_fitness_components(
                self.best_ever_chrom
            )
            self.training_log.append({
                'generation': gen,
                'global_best_fitness': self.max_fitness_ever,
                'gen_best_fitness': current_best,
                'gen_mean_fitness': float(np.mean(fitness_scores)),
                'gen_min_fitness': float(np.min(fitness_scores)),
                'gen_std_fitness': float(np.std(fitness_scores)),
                'mutation_rate': current_mutation,
                'best_accuracy': best_acc,
                'best_novelty': best_nov,
                'best_mse': best_mse,
                'stagnation_triggered': stagnation_triggered,
            })

            # Selection: Tournament
            next_generation = []
            next_generation.append(self.best_ever_chrom.flatten())

            while len(next_generation) < self.pop_size:
                def tournament():
                    idx = np.random.choice(self.pop_size, 3)
                    return population[idx[np.argmax(fitness_scores[idx])]]

                p1 = tournament()
                p2 = tournament()
                
                # Uniform Crossover
                mask = np.random.rand(self.gene_length) > 0.5
                child = np.where(mask, p1, p2)
                
                # Mutation
                if np.random.rand() < current_mutation:
                    child = np.clip(child + np.random.normal(0, 0.15, self.gene_length), 0, 1)
                
                next_generation.append(child)

            population = np.array(next_generation)
            
            # Call callback if provided (for Streamlit progress)
            if callback:
                callback(gen, self.max_fitness_ever, current_mutation)
            
            if gen % 10 == 0:
                print(f"Gen {gen} | Global Max: {self.max_fitness_ever:.5f} | Mut: {current_mutation:.3f}")

        return self.best_ever_chrom.reshape(self.num_games, self.num_classes)
