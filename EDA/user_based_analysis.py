import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def load_data():
    """
    Load Trump and Biden feature CSV files.

    Returns:
        tuple: (trump_df, joe_df) - DataFrames with tweet features
    """
    print("=" * 80)
    print("LOADING DATA")
    print("=" * 80)

    trump_path = 'dataset/trump_features.csv'
    joe_path = 'dataset/joe_features.csv'

    # Check if files exist
    if not os.path.exists(trump_path):
        raise FileNotFoundError(f"Trump features file not found: {trump_path}")
    if not os.path.exists(joe_path):
        raise FileNotFoundError(f"Biden features file not found: {joe_path}")

    print(f"Loading Trump features from {trump_path}...")
    trump_df = pd.read_csv(trump_path)
    print(f"  Loaded {len(trump_df):,} tweets with {len(trump_df.columns)} columns")

    print(f"\nLoading Biden features from {joe_path}...")
    joe_df = pd.read_csv(joe_path)
    print(f"  Loaded {len(joe_df):,} tweets with {len(joe_df.columns)} columns")

    print(f"\n✓ Data loading completed\n")

    return trump_df, joe_df

def groupby_user_id(df, user_id_col='user_id'):
    """
    Group tweets by user ID and compute mean features per user.

    Args:
        df (pd.DataFrame): DataFrame with tweet features
        user_id_col (str): Column name for user IDs
    Returns:
        pd.DataFrame: DataFrame with mean features per user
    """
    print("=" * 80)
    print("GROUPING BY USER ID")
    print("=" * 80)

    initial_tweet_count = len(df)
    grouped_df = df.groupby(user_id_col).mean().reset_index()
    final_user_count = len(grouped_df)

    print(f"Grouped from {initial_tweet_count:,} tweets to {final_user_count:,} unique users")
    print(f"\n✓ Grouping completed\n")

    return grouped_df

if __name__ == "__main__":
    # Load data
    trump_df, joe_df = load_data()

    # Group by user ID
    trump_user_df = groupby_user_id(trump_df, user_id_col='user_id')
    joe_user_df = groupby_user_id(joe_df, user_id_col='user_id')
    trump_df.info()
    joe_df.info()