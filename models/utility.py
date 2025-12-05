#!/usr/bin/env python3
"""
Utility functions for data loading, splitting, and feature preparation.

This module provides reusable functions for the ML pipeline, ensuring proper
train/val/test splitting BEFORE TF-IDF fitting to prevent data leakage.

Key principle: Split data FIRST, then fit transformations on training data only.
"""

import os
import pandas as pd
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


def load_data(trump_path, joe_path):
    """
    Load Trump and Biden feature CSV files.

    Args:
        trump_path (str): Path to Trump features CSV
        joe_path (str): Path to Biden features CSV

    Returns:
        tuple: (trump_df, joe_df) - DataFrames with all original columns

    Raises:
        FileNotFoundError: If either CSV file doesn't exist
    """
    print("=" * 80)
    print("LOADING DATA")
    print("=" * 80)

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


def split_data(df, test_size=0.2, val_size=0.05, random_state=42):
    """
    Split DataFrame into train/validation/test sets with stratification.

    This function performs a stratified split to preserve class distribution.
    The validation set is carved out from the training data after the initial
    train/test split.

    Args:
        df (pd.DataFrame): Input DataFrame with features and labels
        test_size (float): Fraction of data for test set (default: 0.2 = 20%)
        val_size (float): Fraction of TRAINING data for validation (default: 0.05 = 5%)
        random_state (int): Random seed for reproducibility

    Returns:
        tuple: (train_df, val_df, test_df) - Three DataFrames

    Note:
        Stratification is done on 'engagement_bin_numeric' column.
        Final split: ~75% train, ~5% val, ~20% test
    """
    # First split: train+val vs test
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df['engagement_bin_numeric']
    )

    # Second split: train vs val
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size,
        random_state=random_state,
        stratify=train_val_df['engagement_bin_numeric']
    )

    return train_df, val_df, test_df


def temporal_split_per_user(df, train_frac=0.75, val_frac=0.05):
    """
    Split DataFrame temporally per user (chronological within each user).

    This ensures that for each user, their earlier tweets go to training
    and later tweets go to validation/test, preventing temporal leakage.

    Args:
        df (pd.DataFrame): DataFrame with user_id and created_at columns
        train_frac (float): Fraction for training (default: 0.75)
        val_frac (float): Fraction for validation (default: 0.05)

    Returns:
        tuple: (train_df, val_df, test_df)

    Note:
        Test fraction is automatically computed as 1 - train_frac - val_frac
    """
    print("=" * 80)
    print("TEMPORAL SPLIT PER USER")
    print("=" * 80)
    print(f"Train fraction: {train_frac} (first {train_frac*100:.0f}% of each user's tweets)")
    print(f"Val fraction: {val_frac} (next {val_frac*100:.0f}% of each user's tweets)")
    print(f"Test fraction: {1-train_frac-val_frac} (last {(1-train_frac-val_frac)*100:.0f}% of each user's tweets)\n")

    df = df.copy()

    # Convert to datetime and sort
    df['created_at'] = pd.to_datetime(df['created_at'])
    df = df.sort_values(['user_id', 'created_at']).reset_index(drop=True)

    # Compute position within each user's timeline
    g = df.groupby('user_id', sort=False)
    df['user_pos'] = g.cumcount()  # 0, 1, 2, ...
    df['user_n'] = g['user_id'].transform('count')  # total tweets per user
    df['user_frac'] = (df['user_pos'] + 1) / df['user_n']  # ranges (0, 1]

    # Define thresholds
    val_threshold = train_frac
    test_threshold = train_frac + val_frac

    # Split based on user_frac
    train_df = df[df['user_frac'] <= val_threshold].copy()
    val_df = df[(df['user_frac'] > val_threshold) & (df['user_frac'] <= test_threshold)].copy()
    test_df = df[df['user_frac'] > test_threshold].copy()

    # Drop temporary columns
    for temp_df in [train_df, val_df, test_df]:
        temp_df.drop(columns=['user_pos', 'user_n', 'user_frac'], inplace=True)

    # Reset indices
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(f"Train set: {len(train_df):,} tweets")
    print(f"Val set: {len(val_df):,} tweets")
    print(f"Test set: {len(test_df):,} tweets")
    print(f"Total: {len(df):,} tweets\n")
    print("✓ Temporal split completed\n")

    return train_df, val_df, test_df


def create_tfidf_vectorizer(train_tweets, max_features=5000):
    """
    Create and fit TF-IDF vectorizer on TRAINING tweets only.

    This is critical for preventing data leakage. The vectorizer learns
    vocabulary ONLY from the training data, ensuring that the model doesn't
    have any information about validation or test data during training.

    Args:
        train_tweets (pd.Series): Series of cleaned tweet text from TRAINING set
        max_features (int): Maximum number of features (vocabulary size)

    Returns:
        TfidfVectorizer: Fitted TF-IDF vectorizer

    Configuration:
        - max_features: 5000 (vocabulary size)
        - ngram_range: (1, 2) - unigrams and bigrams
        - stop_words: 'english' - remove common words
        - min_df: 20 - ignore terms appearing in < 20 documents
        - max_df: 0.1 - ignore terms appearing in > 10% of documents
        - sublinear_tf: True - apply log scaling to term frequency
    """
    print("=" * 80)
    print("TF-IDF VECTORIZER FITTING (Training Data Only)")
    print("=" * 80)

    print("Configuration:")
    print("  Max features: 5000")
    print("  N-gram range: (1, 2)")
    print("  Stop words: english")
    print("  Min df: 20")
    print("  Max df: 0.1")
    print("  Sublinear tf: True\n")

    # Initialize TF-IDF vectorizer
    tfidf_vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words='english',
        min_df=20,
        max_df=0.1,
        sublinear_tf=True
    )

    # Fit on TRAINING tweets only
    print(f"Fitting vectorizer on {len(train_tweets):,} training tweets...")
    tfidf_vectorizer.fit(train_tweets.astype(str))

    print(f"  Vocabulary size: {len(tfidf_vectorizer.vocabulary_)}")
    print(f"\n✓ TF-IDF vectorizer fitted on training data only\n")

    return tfidf_vectorizer


def apply_tfidf_transform(vectorizer, tweets, dataset_name=""):
    """
    Transform tweets using a fitted TF-IDF vectorizer.

    This function applies a pre-fitted vectorizer to transform tweets into
    TF-IDF feature vectors. It should be used for train, validation, and
    test sets after fitting the vectorizer on training data only.

    Args:
        vectorizer (TfidfVectorizer): Fitted TF-IDF vectorizer
        tweets (pd.Series): Series of cleaned tweet text
        dataset_name (str): Name for logging (e.g., "train", "val", "test")

    Returns:
        scipy.sparse.csr_matrix: Sparse TF-IDF matrix
    """
    if dataset_name:
        print(f"Transforming {dataset_name} tweets ({len(tweets):,} tweets)...")

    tfidf_matrix = vectorizer.transform(tweets.astype(str))

    if dataset_name:
        print(f"  {dataset_name.capitalize()} TF-IDF shape: {tfidf_matrix.shape}")
        sparsity = (1 - tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1])) * 100
        print(f"  Sparsity: {sparsity:.2f}%")

    return tfidf_matrix


def prepare_features(df, tfidf_matrix, numeric_cols):
    """
    Combine TF-IDF features with numeric features and extract labels.

    This function horizontally stacks (concatenates) the sparse TF-IDF matrix
    with numeric features from the DataFrame, creating the final feature matrix
    for model training/evaluation.

    Args:
        df (pd.DataFrame): DataFrame containing numeric features and labels
        tfidf_matrix (scipy.sparse matrix): Sparse TF-IDF feature matrix
        numeric_cols (list): List of column names for numeric features
                             e.g., ['user_followers_count', 'sentiment', 'word_count']

    Returns:
        tuple: (X, y)
            - X: Combined sparse feature matrix (TF-IDF + numeric)
            - y: Label array (engagement_bin_numeric)

    Note:
        The numeric features are converted to a dense numpy array, then
        combined with the sparse TF-IDF matrix using scipy.sparse.hstack.
        The result is cast to float32 for memory efficiency.
    """
    # Extract numeric features
    numeric_features = df[numeric_cols].values

    # Combine TF-IDF + numeric features
    X = hstack([tfidf_matrix, numeric_features]).astype(np.float32)

    # Extract labels
    y = df['engagement_bin_numeric'].values

    return X, y


def prepare_features_regression(df, tfidf_matrix, numeric_cols):
    """
    Combine TF-IDF features with numeric features and extract regression target.

    Similar to prepare_features() but extracts continuous engagement values
    instead of categorical bins for regression tasks.

    Args:
        df (pd.DataFrame): DataFrame containing numeric features and engagement
        tfidf_matrix (scipy.sparse matrix): Sparse TF-IDF feature matrix
        numeric_cols (list): List of column names for numeric features
                             e.g., ['user_followers_count', 'sentiment', 'word_count']

    Returns:
        tuple: (X, y)
            - X: Combined sparse feature matrix (TF-IDF + numeric)
            - y: Continuous engagement values array

    Note:
        This function is used for regression models that predict actual
        engagement values rather than binned categories.
    """
    # Extract numeric features
    numeric_features = df[numeric_cols].values

    # Combine TF-IDF + numeric features
    X = hstack([tfidf_matrix, numeric_features]).astype(np.float32)

    # Extract continuous engagement values
    y = df['engagement'].values

    return X, y


def print_split_summary(train_df, val_df, test_df, candidate_name=""):
    """
    Print summary statistics for train/val/test split.

    Args:
        train_df (pd.DataFrame): Training DataFrame
        val_df (pd.DataFrame): Validation DataFrame
        test_df (pd.DataFrame): Test DataFrame
        candidate_name (str): Name of candidate (for logging)
    """
    if candidate_name:
        print(f"\n{candidate_name} Split Summary:")
    else:
        print("\nSplit Summary:")

    total = len(train_df) + len(val_df) + len(test_df)
    print(f"  Train: {len(train_df):,} ({len(train_df)/total*100:.1f}%)")
    print(f"  Val:   {len(val_df):,} ({len(val_df)/total*100:.1f}%)")
    print(f"  Test:  {len(test_df):,} ({len(test_df)/total*100:.1f}%)")
    print(f"  Total: {total:,}")

    # Show class distributions
    print(f"\n  Train label distribution:")
    for label, count in zip(*np.unique(train_df['engagement_bin_numeric'], return_counts=True)):
        print(f"    Class {label}: {count:,} ({count/len(train_df)*100:.2f}%)")


def print_feature_summary(X, y, dataset_name=""):
    """
    Print summary statistics for feature matrix and labels.

    Args:
        X (scipy.sparse matrix): Feature matrix
        y (numpy.ndarray): Labels
        dataset_name (str): Name for logging (e.g., "Trump train", "Biden test")
    """
    if dataset_name:
        print(f"\n{dataset_name} Features:")
    else:
        print("\nFeatures:")

    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  Matrix type: {type(X)}")
    sparsity = (1 - X.nnz / (X.shape[0] * X.shape[1])) * 100
    print(f"  Sparsity: {sparsity:.2f}%")


def downsample_sparse(X, y, drop_label_values=[0, 1], drop_frac=0.8, random_state=42):
    """
    Downsample specific classes from sparse matrix.

    This function reduces the number of samples from specified classes to address
    class imbalance. It's particularly useful when majority classes (0, 1) dominate
    the dataset and you want to prevent the model from being biased towards them.

    Args:
        X (scipy.sparse matrix): Sparse feature matrix
        y (numpy.ndarray): Labels
        drop_label_values (list): List of label values to downsample (default: [0, 1])
        drop_frac (float): Fraction to drop (0.8 = keep 20%, default: 0.8)
        random_state (int): Random seed for reproducibility

    Returns:
        tuple: (X_downsampled, y_downsampled, keep_indices)
            - X_downsampled: Downsampled feature matrix (CSR format)
            - y_downsampled: Downsampled labels
            - keep_indices: Indices of kept samples

    Note:
        The function converts the input matrix to CSR format for efficient indexing.
        This is necessary because some sparse matrix formats (like COO) don't
        support indexing operations.
    """
    # Convert to CSR format for indexing support (COO matrices don't support indexing)
    if hasattr(X, 'tocsr'):
        X = X.tocsr()

    np.random.seed(random_state)

    keep_indices = []

    for label in np.unique(y):
        label_indices = np.where(y == label)[0]

        if label in drop_label_values:
            # Downsample this class
            keep_frac = 1 - drop_frac
            keep_n = int(len(label_indices) * keep_frac)
            keep_n = max(1, keep_n)  # Keep at least 1 sample

            kept_indices = np.random.choice(label_indices, size=keep_n, replace=False)
            keep_indices.extend(kept_indices)
        else:
            # Keep all samples from this class
            keep_indices.extend(label_indices)

    # Sort indices to maintain order
    keep_indices = sorted(keep_indices)

    return X[keep_indices], y[keep_indices], keep_indices


def apply_downsampling(X_trump_train, y_trump_train, X_joe_train, y_joe_train):
    """
    Apply downsampling to Trump and Biden training data.

    This function downsamples the majority classes (0 and 1) in both Trump and
    Biden training sets to address class imbalance. By default, it keeps only
    20% of class 0 and class 1 samples while keeping all samples from minority
    classes (2, 3, 4).

    Args:
        X_trump_train (scipy.sparse matrix): Trump training features
        y_trump_train (numpy.ndarray): Trump training labels
        X_joe_train (scipy.sparse matrix): Biden training features
        y_joe_train (numpy.ndarray): Biden training labels

    Returns:
        tuple: (X_trump_train_final, y_trump_train_final, X_joe_train_final, y_joe_train_final)
            - Downsampled training data for both candidates

    Note:
        This function is applied ONLY to training data. Validation and test
        sets should remain unchanged to provide unbiased evaluation.
    """
    print("=" * 80)
    print("DOWNSAMPLING TRAINING DATA (keeping 20% of class 0 and 1)")
    print("=" * 80)

    print("\nBEFORE DOWNSAMPLING:")
    print("\nTrump training set:")
    for label, count in zip(*np.unique(y_trump_train, return_counts=True)):
        print(f"  Class {label}: {count:,} ({count/len(y_trump_train)*100:.2f}%)")
    print(f"  Total: {len(y_trump_train):,}")

    print("\nBiden training set:")
    for label, count in zip(*np.unique(y_joe_train, return_counts=True)):
        print(f"  Class {label}: {count:,} ({count/len(y_joe_train)*100:.2f}%)")
    print(f"  Total: {len(y_joe_train):,}")

    # Downsample Trump training data
    print("\n" + "=" * 80)
    print("Downsampling Trump training data...")
    X_trump_train_final, y_trump_train_final, _ = downsample_sparse(
        X_trump_train, y_trump_train,
        drop_label_values=[0, 1],
        drop_frac=0.8,
        random_state=42
    )

    # Downsample Biden training data
    print("Downsampling Biden training data...")
    X_joe_train_final, y_joe_train_final, _ = downsample_sparse(
        X_joe_train, y_joe_train,
        drop_label_values=[0, 1],
        drop_frac=0.8,
        random_state=42
    )

    print("\nAFTER DOWNSAMPLING:")
    print("\nTrump training set:")
    for label, count in zip(*np.unique(y_trump_train_final, return_counts=True)):
        print(f"  Class {label}: {count:,} ({count/len(y_trump_train_final)*100:.2f}%)")
    print(f"  Total: {len(y_trump_train_final):,}")

    print("\nBiden training set:")
    for label, count in zip(*np.unique(y_joe_train_final, return_counts=True)):
        print(f"  Class {label}: {count:,} ({count/len(y_joe_train_final)*100:.2f}%)")
    print(f"  Total: {len(y_joe_train_final):,}")

    print("\n✓ Downsampling completed\n")

    return X_trump_train_final, y_trump_train_final, X_joe_train_final, y_joe_train_final


def apply_downsampling_regression(X_trump_train, y_trump_train, X_joe_train, y_joe_train,
                                  low_engagement_threshold=10, drop_frac=0.8, random_state=42):
    """
    Apply downsampling to Trump and Biden training data for regression task.

    This function downsamples low-engagement tweets (engagement <= threshold)
    in both Trump and Biden training sets to address imbalance. By default,
    it keeps only 20% of low-engagement tweets while keeping all high-engagement tweets.

    Args:
        X_trump_train (scipy.sparse matrix): Trump training features
        y_trump_train (numpy.ndarray): Trump training engagement values (continuous)
        X_joe_train (scipy.sparse matrix): Biden training features
        y_joe_train (numpy.ndarray): Biden training engagement values (continuous)
        low_engagement_threshold (int): Engagement value below/equal which to downsample (default: 10)
        drop_frac (float): Fraction to drop from low-engagement tweets (default: 0.8)
        random_state (int): Random seed for reproducibility

    Returns:
        tuple: (X_trump_train_final, y_trump_train_final, X_joe_train_final, y_joe_train_final)
            - Downsampled training data for both candidates

    Note:
        This function is applied ONLY to training data. Validation and test
        sets should remain unchanged to provide unbiased evaluation.
    """
    print("=" * 80)
    print(f"DOWNSAMPLING LOW-ENGAGEMENT TRAINING DATA (keeping 20% of engagement <= {low_engagement_threshold})")
    print("=" * 80)

    print("\nBEFORE DOWNSAMPLING:")
    print("\nTrump training set:")
    low_eng_trump = (y_trump_train <= low_engagement_threshold).sum()
    high_eng_trump = (y_trump_train > low_engagement_threshold).sum()
    print(f"  Low engagement (<= {low_engagement_threshold}): {low_eng_trump:,} ({low_eng_trump/len(y_trump_train)*100:.2f}%)")
    print(f"  High engagement (> {low_engagement_threshold}): {high_eng_trump:,} ({high_eng_trump/len(y_trump_train)*100:.2f}%)")
    print(f"  Total: {len(y_trump_train):,}")
    print(f"  Mean engagement: {y_trump_train.mean():.2f}")

    print("\nBiden training set:")
    low_eng_joe = (y_joe_train <= low_engagement_threshold).sum()
    high_eng_joe = (y_joe_train > low_engagement_threshold).sum()
    print(f"  Low engagement (<= {low_engagement_threshold}): {low_eng_joe:,} ({low_eng_joe/len(y_joe_train)*100:.2f}%)")
    print(f"  High engagement (> {low_engagement_threshold}): {high_eng_joe:,} ({high_eng_joe/len(y_joe_train)*100:.2f}%)")
    print(f"  Total: {len(y_joe_train):,}")
    print(f"  Mean engagement: {y_joe_train.mean():.2f}")

    # Downsample Trump training data
    print("\n" + "=" * 80)
    print("Downsampling Trump training data...")

    # Convert to CSR format for indexing support (COO matrices don't support indexing)
    if hasattr(X_trump_train, 'tocsr'):
        X_trump_train = X_trump_train.tocsr()

    # Identify low and high engagement indices
    trump_low_indices = np.where(y_trump_train <= low_engagement_threshold)[0]
    trump_high_indices = np.where(y_trump_train > low_engagement_threshold)[0]

    # Randomly sample from low-engagement tweets
    np.random.seed(random_state)
    keep_frac = 1 - drop_frac
    n_keep_low = int(len(trump_low_indices) * keep_frac)
    trump_low_keep = np.random.choice(trump_low_indices, size=n_keep_low, replace=False)

    # Combine kept low-engagement with all high-engagement
    trump_keep_indices = np.concatenate([trump_low_keep, trump_high_indices])
    trump_keep_indices = np.sort(trump_keep_indices)  # Sort for consistency

    X_trump_train_final = X_trump_train[trump_keep_indices]
    y_trump_train_final = y_trump_train[trump_keep_indices]

    # Downsample Biden training data
    print("Downsampling Biden training data...")

    # Convert to CSR format for indexing support
    if hasattr(X_joe_train, 'tocsr'):
        X_joe_train = X_joe_train.tocsr()

    joe_low_indices = np.where(y_joe_train <= low_engagement_threshold)[0]
    joe_high_indices = np.where(y_joe_train > low_engagement_threshold)[0]

    n_keep_low = int(len(joe_low_indices) * keep_frac)
    joe_low_keep = np.random.choice(joe_low_indices, size=n_keep_low, replace=False)

    joe_keep_indices = np.concatenate([joe_low_keep, joe_high_indices])
    joe_keep_indices = np.sort(joe_keep_indices)

    X_joe_train_final = X_joe_train[joe_keep_indices]
    y_joe_train_final = y_joe_train[joe_keep_indices]

    print("\nAFTER DOWNSAMPLING:")
    print("\nTrump training set:")
    low_eng_trump_final = (y_trump_train_final <= low_engagement_threshold).sum()
    high_eng_trump_final = (y_trump_train_final > low_engagement_threshold).sum()
    print(f"  Low engagement (<= {low_engagement_threshold}): {low_eng_trump_final:,} ({low_eng_trump_final/len(y_trump_train_final)*100:.2f}%)")
    print(f"  High engagement (> {low_engagement_threshold}): {high_eng_trump_final:,} ({high_eng_trump_final/len(y_trump_train_final)*100:.2f}%)")
    print(f"  Total: {len(y_trump_train_final):,}")
    print(f"  Mean engagement: {y_trump_train_final.mean():.2f}")

    print("\nBiden training set:")
    low_eng_joe_final = (y_joe_train_final <= low_engagement_threshold).sum()
    high_eng_joe_final = (y_joe_train_final > low_engagement_threshold).sum()
    print(f"  Low engagement (<= {low_engagement_threshold}): {low_eng_joe_final:,} ({low_eng_joe_final/len(y_joe_train_final)*100:.2f}%)")
    print(f"  High engagement (> {low_engagement_threshold}): {high_eng_joe_final:,} ({high_eng_joe_final/len(y_joe_train_final)*100:.2f}%)")
    print(f"  Total: {len(y_joe_train_final):,}")
    print(f"  Mean engagement: {y_joe_train_final.mean():.2f}")

    print("\n✓ Downsampling completed\n")

    return X_trump_train_final, y_trump_train_final, X_joe_train_final, y_joe_train_final


def add_user_level_features(df, num_min_tweets=5):
    """
    Add leakage-free, historical user-level features to each tweet row.
    Only keep users with >= 5 tweets.

    Args:
        df (pd.DataFrame): DataFrame with tweet features (see df.info you posted)

    Returns:
        pd.DataFrame: same rows (filtered to users with >=5 tweets) + user_* feature columns
    """
    print("=" * 80)
    print("GROUPING BY USER ID & ADDING USER-LEVEL FEATURES")
    print("=" * 80)

    df = df.copy()

    # ----------------------------------------------------------------------
    # 0. Filter to users with >= 5 tweets (based on tweet_id count per user)
    # ----------------------------------------------------------------------
    df['user_tweet_count'] = df.groupby('user_id')['tweet_id'].transform('count')
    df = df[df['user_tweet_count'] >= num_min_tweets].copy()
    df.drop(columns=['user_tweet_count'], inplace=True)

    # ----------------------------------------------------------------------
    # 1. Sort by user + time
    # ----------------------------------------------------------------------
    df['created_at'] = pd.to_datetime(df['created_at'])
    df = df.sort_values(['user_id', 'created_at']).reset_index(drop=True)

    g = df.groupby('user_id', sort=False)

    # ----------------------------------------------------------------------
    # 2. Historical (leakage-free) user stats
    #    All of these are computed using ONLY tweets BEFORE the current one.
    # ----------------------------------------------------------------------

    # (a) Number of *previous* tweets by this user
    df['user_n_prev_tweets'] = g.cumcount()  # 0,1,2,...

    # (b) Previous engagement (last tweet's engagement)
    df['user_prev_engagement'] = g['engagement'].shift(1) 

    # (c) Historical mean engagement (up to BEFORE current tweet)
    cum_sum_eng = g['engagement'].cumsum()
    cum_cnt_eng = g.cumcount() + 1  # 1..N

    df['user_prev_mean_engagement'] = (
        (cum_sum_eng - df['engagement']) / (cum_cnt_eng - 1)
    )
    df.loc[df['user_n_prev_tweets'] == 0, 'user_prev_mean_engagement'] = np.nan

    # (d) Historical max / min engagement
    df['user_prev_max_engagement'] = g['engagement'].cummax().shift(1)
    df['user_prev_min_engagement'] = g['engagement'].cummin().shift(1)

    # (e) Historical std of engagement
    df['user_prev_std_engagement'] = (
        g['engagement']
        .expanding()
        .std()
        .shift(1)
        .reset_index(level=0, drop=True)
    )

    # (f) Historical mean sentiment (if you want it)
    cum_sum_sent = g['sentiment'].cumsum()
    cum_cnt_sent = g.cumcount() + 1

    df['user_prev_mean_sentiment'] = (
        (cum_sum_sent - df['sentiment']) / (cum_cnt_sent - 1)
    )
    df.loc[df['user_n_prev_tweets'] == 0, 'user_prev_mean_sentiment'] = np.nan

    # (g) Historical mean word_count (proxy for tweet length)
    cum_sum_wc = g['word_count'].cumsum()
    cum_cnt_wc = g.cumcount() + 1

    df['user_prev_mean_word_count'] = (
        (cum_sum_wc - df['word_count']) / (cum_cnt_wc - 1)
    )
    df.loc[df['user_n_prev_tweets'] == 0, 'user_prev_mean_word_count'] = np.nan

    # (h) Time since last tweet (in hours)
    df['user_time_since_prev_tweet_hours'] = (
        g['created_at'].diff().dt.total_seconds() / 3600.0
    )

    # ----------------------------------------------------------------------
    # 3. Fill NaNs for historical features (first tweet per user)
    # ----------------------------------------------------------------------
    historical_cols = [
        'user_prev_engagement',
        'user_prev_mean_engagement',
        'user_prev_max_engagement',
        'user_prev_min_engagement',
        'user_prev_std_engagement',
        'user_prev_mean_sentiment',
        'user_prev_mean_word_count',
        'user_time_since_prev_tweet_hours',
    ]

    df[historical_cols] = df[historical_cols].fillna(0.0)

    return df