import numpy as np
import pandas as pd


class SteamInference:
    """Inference engine for generating game recommendations."""
    
    def __init__(self, recommendation_df, purchase_matrix):
        self.recs = recommendation_df
        self.purchases = purchase_matrix

    def get_recommendations(self, user_id, top_n=10):
        """Get top-N game recommendations for a user."""
        if user_id not in self.recs.index:
            return f"User {user_id} not found."

        scores = self.recs.loc[user_id].values
        owned_mask = self.purchases.loc[user_id].values

        # Set scores of owned games to -1 so they are never top-ranked
        masked_scores = np.where(owned_mask > 0, -1, scores)

        # Get indices of highest scores
        top_indices = np.argsort(masked_scores)[-top_n:][::-1]
        
        results = pd.DataFrame({
            'Game Title': self.recs.columns[top_indices],
            'Match Score': masked_scores[top_indices]
        })
        
        return results
    
    def get_user_owned_games(self, user_id):
        """Get list of games owned by a user."""
        if user_id not in self.purchases.index:
            return f"User {user_id} not found."
        
        owned = self.purchases.loc[user_id]
        return owned[owned > 0].index.tolist()
    
    def get_all_user_ids(self):
        """Get list of all user IDs."""
        return self.recs.index.tolist()
