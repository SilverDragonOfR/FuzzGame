"""
Inference script for FuzzGame recommendation engine.
Loads pre-trained weights and generates recommendations.
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
from src import SteamInference


def load_model(model_dir):
    """Load trained model weights and data."""
    print(f"Loading model from {model_dir}/...")
    
    # Load weights
    weights = np.load(os.path.join(model_dir, 'weights.npy'))
    
    # Load fuzzy tensor
    fuzzy_tensor = np.load(os.path.join(model_dir, 'fuzzy_tensor.npy'))
    
    # Load matrices
    play_matrix = pd.read_csv(os.path.join(model_dir, 'play_matrix.csv'), index_col=0)
    purchase_matrix = pd.read_csv(os.path.join(model_dir, 'purchase_matrix.csv'), index_col=0)
    
    # Load metadata
    with open(os.path.join(model_dir, 'metadata.json'), 'r') as f:
        metadata = json.load(f)
    
    print(f"  Loaded weights: {weights.shape}")
    print(f"  Users: {metadata['num_users']}, Games: {metadata['num_games']}")
    
    return weights, fuzzy_tensor, play_matrix, purchase_matrix, metadata


def compute_recommendations(play_matrix, fuzzy_tensor, weight_matrix):
    """Compute recommendation scores using loaded weights."""
    # Reconstruct final scores: (Classes, Users, Games) * (Games, Classes) -> (Users, Games)
    final_scores = np.einsum('cug,gc->ug', fuzzy_tensor, weight_matrix)
    
    # Min-Max Normalization
    s_min, s_max = final_scores.min(), final_scores.max()
    if s_max - s_min > 0:
        final_scores = (final_scores - s_min) / (s_max - s_min)
    
    return pd.DataFrame(final_scores, index=play_matrix.index, columns=play_matrix.columns)


def main():
    parser = argparse.ArgumentParser(description='Run FuzzGame inference')
    parser.add_argument('--model-dir', type=str, default='./weights',
                        help='Directory containing model weights (default: ./weights)')
    parser.add_argument('--user-id', type=int, default=None,
                        help='User ID to get recommendations for (default: first user)')
    parser.add_argument('--top-n', type=int, default=10,
                        help='Number of recommendations (default: 10)')
    parser.add_argument('--list-users', action='store_true',
                        help='List all available user IDs')
    
    args = parser.parse_args()
    
    # Load model
    weights, fuzzy_tensor, play_matrix, purchase_matrix, metadata = load_model(args.model_dir)
    
    # Compute recommendations
    print("\nComputing recommendation scores...")
    recommendation_df = compute_recommendations(play_matrix, fuzzy_tensor, weights)
    
    # Create inference engine
    engine = SteamInference(recommendation_df, purchase_matrix)
    
    if args.list_users:
        user_ids = engine.get_all_user_ids()
        print(f"\nAvailable User IDs ({len(user_ids)} total):")
        print(user_ids[:20], "..." if len(user_ids) > 20 else "")
        return
    
    # Get user ID
    user_id = args.user_id if args.user_id else purchase_matrix.index[0]
    
    print(f"\n{'='*60}")
    print(f"Recommendations for User {user_id}")
    print(f"{'='*60}")
    
    # Show owned games
    owned_games = engine.get_user_owned_games(user_id)
    print(f"\nOwned Games ({len(owned_games)}):")
    for game in owned_games[:5]:
        print(f"  - {game}")
    if len(owned_games) > 5:
        print(f"  ... and {len(owned_games) - 5} more")
    
    # Get recommendations
    print(f"\nTop {args.top_n} Recommendations:")
    recommendations = engine.get_recommendations(user_id, top_n=args.top_n)
    print(recommendations.to_string(index=False))


if __name__ == "__main__":
    main()
