import numpy as np
import torch

class ECGLEO:
    """
    Entropy-Controlled Generalized Learning Equilibrium Optimizer (E-CGLEO)
    for Evolutionary Feature Selection.
    """
    def __init__(self, feature_dim, max_iters=50, pop_size=30, alpha=0.6, beta=0.3, gamma=0.1):
        self.feature_dim = feature_dim
        self.max_iters = max_iters
        self.pop_size = pop_size
        self.alpha = alpha  # Accuracy weight
        self.beta = beta    # Sparsity weight
        self.gamma = gamma  # Entropy weight
        
        # Initialize population (binary masks)
        self.population = np.random.randint(2, size=(pop_size, feature_dim))
        self.velocities = np.zeros((pop_size, feature_dim))
        self.chaotic_param = 0.5
        
        self.pbest = np.copy(self.population)
        self.pbest_fitness = np.zeros(pop_size)
        self.gbest = None
        self.gbest_fitness = -float('inf')

    def logistic_map(self):
        self.chaotic_param = 4 * self.chaotic_param * (1 - self.chaotic_param)
        return self.chaotic_param

    def fitness_function(self, mask, accuracy_evaluator, features):
        """
        Evaluate fitness: f(X) = alpha * accuracy + beta * (sparsity) - gamma * (entropy/log d)
        """
        # Minimum features constraint
        if np.sum(mask) == 0:
            return -1.0
            
        sparsity = 1.0 - (np.sum(mask) / self.feature_dim)
        accuracy = accuracy_evaluator(mask)
        
        # Entropy estimation (simplified eigenvalue-based entropy)
        # H(X) = -sum(lambda_i * log(lambda_i))
        try:
            # Using subset of features to compute correlation matrix
            masked_features = features[:, mask == 1]
            if masked_features.shape[1] > 1:
                corr_matrix = np.corrcoef(masked_features, rowvar=False)
                eigenvalues, _ = np.linalg.eigh(corr_matrix)
                eigenvalues = eigenvalues[eigenvalues > 0]
                norm_eigenvalues = eigenvalues / np.sum(eigenvalues)
                entropy = -np.sum(norm_eigenvalues * np.log(norm_eigenvalues + 1e-9))
            else:
                entropy = 0.0
        except:
            entropy = 0.0
            
        norm_entropy = entropy / np.log(self.feature_dim)
        
        fitness = self.alpha * accuracy + self.beta * sparsity - self.gamma * norm_entropy
        return fitness

    def optimize(self, accuracy_evaluator, features):
        print(f"Starting E-CGLEO optimization with {self.pop_size} particles for {self.max_iters} iterations.")
        
        for p in range(self.pop_size):
            fit = self.fitness_function(self.population[p], accuracy_evaluator, features)
            self.pbest_fitness[p] = fit
            if fit > self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest = np.copy(self.population[p])

        for t in range(self.max_iters):
            chi = self.logistic_map()
            c1 = 0.5 + chi
            c2 = 1.5 - chi
            
            for p in range(self.pop_size):
                r1 = np.random.rand()
                r2 = np.random.rand()
                
                # Update velocity
                cognitive = c1 * r1 * (self.pbest[p] - self.population[p])
                social = 1.5 * r2 * (self.gbest - self.population[p])
                self.velocities[p] = c2 * self.velocities[p] + cognitive + social
                
                # Clip velocity
                self.velocities[p] = np.clip(self.velocities[p], -4.0, 4.0)
                
                # Sigmoid transformation
                prob = 1.0 / (1.0 + np.exp(-self.velocities[p]))
                
                # Update position
                rand_r = np.random.rand(self.feature_dim)
                self.population[p] = (prob > rand_r).astype(int)
                
                # Evaluate new fitness
                fit = self.fitness_function(self.population[p], accuracy_evaluator, features)
                
                # Update personal best
                if fit > self.pbest_fitness[p]:
                    self.pbest_fitness[p] = fit
                    self.pbest[p] = np.copy(self.population[p])
                    
                # Update global best
                if fit > self.gbest_fitness:
                    self.gbest_fitness = fit
                    self.gbest = np.copy(self.population[p])
                    
            print(f"Iteration {t+1}/{self.max_iters} - Best Fitness: {self.gbest_fitness:.4f}")
            
        return self.gbest
