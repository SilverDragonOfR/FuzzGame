"""
Training script for FuzzGame recommendation engine.
Trains the genetic algorithm and saves weights for later inference.
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
from src import SteamDataLoader, FuzzyMembership, GeneticOptimizer


def get_transformed_data(download_path='./dataset/'):
    """Load and preprocess the Steam dataset."""
    loader = SteamDataLoader(download_path)
    file_path = loader.download_dataset()
    play_matrix, purchase_matrix, max_val = loader.process_behaviors(file_path)
    return play_matrix, purchase_matrix, max_val


def perform_fuzzification(play_matrix, max_lognormalized_playtime, num_classes=5):
    """Transform playtime data into fuzzy membership tensor."""
    fuzzifier = FuzzyMembership(max_lognormalized_playtime, num_classes=num_classes)
    fuzzy_tensor = fuzzifier.get_fuzzy_tensor(play_matrix)
    print(f"Fuzzification completed. Tensor Shape: {fuzzy_tensor.shape}")
    return fuzzy_tensor, fuzzifier


def train_weights(fuzzy_tensor, purchase_matrix, generations=100):
    """Train genetic algorithm to find optimal weights."""
    optimizer = GeneticOptimizer(fuzzy_tensor, purchase_matrix, generations=generations)
    best_weight_matrix = optimizer.evolve()
    print("Genetic Optimization completed.")
    return best_weight_matrix, optimizer.fitness_history, optimizer.training_log


def save_model(output_dir, weight_matrix, play_matrix, purchase_matrix, 
               fuzzy_tensor, max_val, num_classes, fitness_history, training_log=None):
    """Save trained model weights and metadata."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save weight matrix
    np.save(os.path.join(output_dir, 'weights.npy'), weight_matrix)
    
    # Save fuzzy tensor
    np.save(os.path.join(output_dir, 'fuzzy_tensor.npy'), fuzzy_tensor)
    
    # Save matrices as CSV for compatibility
    play_matrix.to_csv(os.path.join(output_dir, 'play_matrix.csv'))
    purchase_matrix.to_csv(os.path.join(output_dir, 'purchase_matrix.csv'))
    
    # Save fitness history
    np.save(os.path.join(output_dir, 'fitness_history.npy'), np.array(fitness_history))
    
    # Save detailed training log
    if training_log:
        pd.DataFrame(training_log).to_csv(
            os.path.join(output_dir, 'training_log.csv'), index=False
        )
    
    # Save metadata
    metadata = {
        'max_val': float(max_val),
        'num_classes': num_classes,
        'num_users': len(play_matrix),
        'num_games': len(play_matrix.columns),
        'weight_shape': list(weight_matrix.shape),
        'final_fitness': float(fitness_history[-1]) if fitness_history else None
    }
    
    with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Model saved to {output_dir}/")
    print(f"  - weights.npy: {weight_matrix.shape}")
    print(f"  - fuzzy_tensor.npy: {fuzzy_tensor.shape}")
    print(f"  - play_matrix.csv: {play_matrix.shape}")
    print(f"  - purchase_matrix.csv: {purchase_matrix.shape}")
    print(f"  - training_log.csv: {len(training_log or [])} generations")
    print(f"  - metadata.json")


def main():
    parser = argparse.ArgumentParser(description='Train FuzzGame recommendation model')
    parser.add_argument('--generations', type=int, default=100, 
                        help='Number of GA generations (default: 100)')
    parser.add_argument('--num-classes', type=int, default=5,
                        help='Number of fuzzy classes (default: 5)')
    parser.add_argument('--output-dir', type=str, default='./weights',
                        help='Directory to save model weights (default: ./weights)')
    parser.add_argument('--data-path', type=str, default='./dataset/',
                        help='Path to download/store dataset (default: ./dataset/)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("FuzzGame Training Pipeline")
    print("=" * 60)
    
    # 1. Load Data
    print("\n[1/4] Loading and preprocessing data...")
    play_matrix, purchase_matrix, max_val = get_transformed_data(args.data_path)
    print(f"  Users: {len(play_matrix)}, Games: {len(play_matrix.columns)}")
    
    # 2. Fuzzification
    print(f"\n[2/4] Fuzzifying with {args.num_classes} classes...")
    fuzzy_tensor, fuzzifier = perform_fuzzification(play_matrix, max_val, args.num_classes)
    
    # 3. Training
    print(f"\n[3/4] Training for {args.generations} generations...")
    best_weight_matrix, fitness_history, training_log = train_weights(
        fuzzy_tensor, purchase_matrix, generations=args.generations
    )
    
    # 4. Save Model
    print(f"\n[4/4] Saving model to {args.output_dir}...")
    save_model(
        args.output_dir, 
        best_weight_matrix, 
        play_matrix, 
        purchase_matrix,
        fuzzy_tensor,
        max_val, 
        args.num_classes,
        fitness_history,
        training_log
    )
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
