import os
import kagglehub
import numpy as np
import pandas as pd

class SteamDataLoader:
    def __init__(self, download_path):
        self.download_path = download_path
        os.makedirs(self.download_path, exist_ok=True)
        os.environ['KAGGLEHUB_CACHE'] = os.path.abspath(self.download_path)

    def download_dataset(self):
        """Download dataset from Kaggle."""
        folder_path = kagglehub.dataset_download('tamber/steam-video-games')
        file_path = os.path.join(folder_path, 'steam-200k.csv')
        
        print(f"Dataset file located at: {file_path}")
        return file_path

    def process_behaviors(self, file_path):
        """Process dataset to create User-Item Matrix for Playtime & Purchase."""
        df = pd.read_csv(file_path, names=['user-id', 'game-title', 'behavior-name', 'value', 'zero'])

        # Keep games played by at least 10 users to ensure patterns are learnable
        game_counts = df[df['behavior-name'] == 'play'].groupby('game-title')['user-id'].nunique()
        popular_games = game_counts[game_counts >= 10].index
        df = df[df['game-title'].isin(popular_games)]

        # Keep users who own at least 5 games to provide enough 'target' data for GA
        user_counts = df[df['behavior-name'] == 'purchase'].groupby('user-id')['game-title'].nunique()
        active_users = user_counts[user_counts >= 5].index
        df = df[df['user-id'].isin(active_users)]

        df_play = df[df['behavior-name'] == 'play'].copy()
        df_purchase = df[df['behavior-name'] == 'purchase'].copy()
        df_play['norm_value'] = np.log1p(df_play['value'])  # Log-Normalization

        # Pivot & Fill NaNs
        play_pivot = df_play.pivot_table(index='user-id', columns='game-title', values='norm_value', aggfunc='max').fillna(0)
        purchase_pivot = df_purchase.pivot_table(index='user-id', columns='game-title', values='value', aggfunc='max').fillna(0)

        # Create master list of all users and games
        all_users = sorted(df['user-id'].unique())
        all_games = sorted(df['game-title'].unique())

        # Reindex both matrices for identical dimensions
        play_matrix = play_pivot.reindex(index=all_users, columns=all_games, fill_value=0)
        purchase_matrix = purchase_pivot.reindex(index=all_users, columns=all_games, fill_value=0)

        return play_matrix, purchase_matrix, df_play['norm_value'].max()
