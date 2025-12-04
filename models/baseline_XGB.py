#!/usr/bin/env python3
"""
XGBoost Baseline Model Training Script
Converts XGB_baseline.ipynb into a production-ready Python script.

This script:
1. Loads Trump and Biden tweet features
2. Creates TF-IDF embeddings
3. Trains XGBoost classifiers for engagement prediction
4. Evaluates models and saves results
5. Saves trained models and vectorizer

Usage:
    conda activate py312
    python models/baseline_XGB.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.utils import compute_sample_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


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


def create_tfidf_features(trump_df, joe_df):
    """
    Create TF-IDF embeddings from cleaned tweet text.

    Args:
        trump_df: DataFrame with Trump tweets (must have 'cleaned_tweet' column)
        joe_df: DataFrame with Biden tweets (must have 'cleaned_tweet' column)

    Returns:
        tuple: (trump_tfidf, joe_tfidf, vectorizer)
    """
    print("=" * 80)
    print("TF-IDF EMBEDDING FOR CLEANED_TWEET")
    print("=" * 80)

    # Initialize TF-IDF vectorizer
    tfidf_vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english',
        min_df=20,
        max_df=0.1,
        sublinear_tf=True
    )

    print("Configuration:")
    print("  Max features: 5000")
    print("  N-gram range: (1, 2)")
    print("  Stop words: english")
    print("  Min df: 20")
    print("  Max df: 0.1")
    print("  Sublinear tf: True\n")

    # Fit on Trump tweets and transform
    print(f"Processing Trump tweets ({len(trump_df):,} tweets)...")
    trump_tfidf = tfidf_vectorizer.fit_transform(trump_df['cleaned_tweet'].astype(str))
    print(f"  Trump TF-IDF shape: {trump_tfidf.shape}")
    print(f"  Matrix type: {type(trump_tfidf)}")
    print(f"  Sparsity: {(1 - trump_tfidf.nnz / (trump_tfidf.shape[0] * trump_tfidf.shape[1])) * 100:.2f}%")
    print(f"  Memory (MB): {(trump_tfidf.data.nbytes + trump_tfidf.indices.nbytes + trump_tfidf.indptr.nbytes) / 1e6:.2f}")

    # Transform Biden tweets using same vocabulary
    print(f"\nProcessing Biden tweets ({len(joe_df):,} tweets)...")
    joe_tfidf = tfidf_vectorizer.transform(joe_df['cleaned_tweet'].astype(str))
    print(f"  Biden TF-IDF shape: {joe_tfidf.shape}")
    print(f"  Matrix type: {type(joe_tfidf)}")
    print(f"  Sparsity: {(1 - joe_tfidf.nnz / (joe_tfidf.shape[0] * joe_tfidf.shape[1])) * 100:.2f}%")
    print(f"  Memory (MB): {(joe_tfidf.data.nbytes + joe_tfidf.indices.nbytes + joe_tfidf.indptr.nbytes) / 1e6:.2f}")

    print(f"\n✓ TF-IDF embeddings created as sparse CSR matrices")
    print(f"  Vocabulary size: {len(tfidf_vectorizer.vocabulary_)}\n")

    return trump_tfidf, joe_tfidf, tfidf_vectorizer


def combine_features(tfidf_matrix, numeric_df, numeric_cols):
    """
    Combine TF-IDF features with numeric features.

    Args:
        tfidf_matrix: Sparse TF-IDF matrix
        numeric_df: DataFrame with numeric columns
        numeric_cols: List of column names to extract

    Returns:
        scipy.sparse matrix: Combined features
    """
    numeric_features = numeric_df[numeric_cols].values
    combined = hstack([tfidf_matrix, numeric_features]).astype(np.float32)
    return combined


def prepare_features(trump_df, joe_df, trump_tfidf, joe_tfidf):
    """
    Prepare final feature matrices by combining TF-IDF with numeric features.

    Args:
        trump_df: Trump DataFrame
        joe_df: Biden DataFrame
        trump_tfidf: Trump TF-IDF matrix
        joe_tfidf: Biden TF-IDF matrix

    Returns:
        tuple: (X_trump, y_trump, X_joe, y_joe)
    """
    print("=" * 80)
    print("FEATURE-LABEL SPLIT")
    print("=" * 80)

    # Define numeric features to keep
    numeric_cols = ['user_followers_count', 'sentiment', 'word_count']

    # Extract labels
    print("Extracting labels...")
    y_trump = trump_df['engagement_bin_numeric'].values
    y_joe = joe_df['engagement_bin_numeric'].values

    print(f"  Trump labels shape: {y_trump.shape}")
    print(f"  Biden labels shape: {y_joe.shape}")

    # Combine TF-IDF + numeric features
    print("\nCombining TF-IDF features with numeric features...")
    X_trump = combine_features(trump_tfidf, trump_df, numeric_cols)
    X_joe = combine_features(joe_tfidf, joe_df, numeric_cols)

    print(f"  Trump features (combined) shape: {X_trump.shape}")
    print(f"  Biden features (combined) shape: {X_joe.shape}")
    print(f"  Matrix type: {type(X_trump)}")
    print(f"  Sparsity: {(1 - X_trump.nnz / (X_trump.shape[0] * X_trump.shape[1])) * 100:.2f}%")

    print(f"\n✓ Feature-label split completed")

    # Display label distributions
    print(f"\nTrump label distribution:")
    for label, count in zip(*np.unique(y_trump, return_counts=True)):
        print(f"  Class {label}: {count:,} ({count/len(y_trump)*100:.2f}%)")

    print(f"\nBiden label distribution:")
    for label, count in zip(*np.unique(y_joe, return_counts=True)):
        print(f"  Class {label}: {count:,} ({count/len(y_joe)*100:.2f}%)")

    print()

    return X_trump, y_trump, X_joe, y_joe


def split_train_test(X, y, test_size=0.2, random_state=42, name=""):
    """
    Split data into train and test sets with stratification.

    Args:
        X: Feature matrix
        y: Labels
        test_size: Fraction for test set
        random_state: Random seed
        name: Dataset name for logging

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    print(f"Splitting {name} dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print(f"  Train: {X_train.shape[0]:,} samples")
    print(f"  Test:  {X_test.shape[0]:,} samples")

    return X_train, X_test, y_train, y_test


def split_train_val(X_train, y_train, val_size=0.05, random_state=42, name=""):
    """
    Split training data into train and validation sets.

    Args:
        X_train: Training features
        y_train: Training labels
        val_size: Fraction for validation set
        random_state: Random seed
        name: Dataset name for logging

    Returns:
        tuple: (X_train_new, X_val, y_train_new, y_val)
    """
    print(f"Splitting {name} training data into train and validation...")
    X_train_new, X_val, y_train_new, y_val = train_test_split(
        X_train, y_train,
        test_size=val_size,
        random_state=random_state,
        stratify=y_train
    )

    print(f"  Train: {X_train_new.shape[0]:,} samples")
    print(f"  Val:   {X_val.shape[0]:,} samples")

    return X_train_new, X_val, y_train_new, y_val


def downsample_sparse(X, y, drop_label_values=[0, 1], drop_frac=0.8, random_state=42):
    """
    Downsample specific classes from sparse matrix.

    Args:
        X: Sparse feature matrix
        y: Labels
        drop_label_values: List of label values to downsample
        drop_frac: Fraction to drop (0.8 = keep 20%)
        random_state: Random seed

    Returns:
        tuple: (X_downsampled, y_downsampled, keep_indices)
    """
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
    Apply downsampling to training data only.

    Args:
        X_trump_train: Trump training features
        y_trump_train: Trump training labels
        X_joe_train: Biden training features
        y_joe_train: Biden training labels

    Returns:
        tuple: (X_trump_train_final, y_trump_train_final, X_joe_train_final, y_joe_train_final)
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

    # Show distribution after downsampling
    print("\n" + "=" * 80)
    print("AFTER DOWNSAMPLING:")
    print("\nTrump training set:")
    for label, count in zip(*np.unique(y_trump_train_final, return_counts=True)):
        print(f"  Class {label}: {count:,} ({count/len(y_trump_train_final)*100:.2f}%)")
    print(f"  Total: {len(y_trump_train_final):,}")

    print("\nBiden training set:")
    for label, count in zip(*np.unique(y_joe_train_final, return_counts=True)):
        print(f"  Class {label}: {count:,} ({count/len(y_joe_train_final)*100:.2f}%)")
    print(f"  Total: {len(y_joe_train_final):,}")

    print(f"\n✓ Downsampling completed\n")

    return X_trump_train_final, y_trump_train_final, X_joe_train_final, y_joe_train_final


def compute_sample_weights(y_train, name=""):
    """
    Compute balanced sample weights for training.

    Args:
        y_train: Training labels
        name: Dataset name for logging

    Returns:
        numpy.ndarray: Sample weights
    """
    print(f"Computing sample weights for {name}...")
    weights = compute_sample_weight(class_weight="balanced", y=y_train)

    print(f"  Weights shape: {weights.shape}")
    print(f"  Weight range: [{weights.min():.4f}, {weights.max():.4f}]")
    print("  Average weight per class:")
    for label in np.unique(y_train):
        mask = y_train == label
        avg_weight = weights[mask].mean()
        count = mask.sum()
        print(f"    Class {label}: {avg_weight:.4f} (n={count:,})")

    return weights


def train_xgboost_model(X_train, y_train, X_val, y_val, sample_weight, candidate_name):
    """
    Train XGBoost classifier with early stopping.

    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        sample_weight: Sample weights for training
        candidate_name: Name of candidate (Trump/Biden)

    Returns:
        XGBClassifier: Trained model
    """
    print("=" * 80)
    print(f"TRAINING XGBOOST MODEL ({candidate_name.upper()} DATASET)")
    print("=" * 80)

    # Initialize XGBoost classifier
    print("\nInitializing XGBoost model...")
    model = XGBClassifier(
        objective='multi:softprob',
        num_class=5,
        eval_metric='mlogloss',
        tree_method='hist',
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=1.0,
        n_jobs=-1,
        random_state=42,
        early_stopping_rounds=20
    )

    print("Model configuration:")
    print("  Objective: multi:softprob (5 classes)")
    print("  Max estimators: 2000")
    print("  Learning rate: 0.05")
    print("  Max depth: 8")
    print("  Early stopping: 20 rounds")
    print("  Tree method: hist")

    print("\nTraining model with early stopping...")
    print("=" * 80)

    # Train model
    model.fit(
        X_train, y_train,
        sample_weight=sample_weight,
        eval_set=[(X_val, y_val)],
        verbose=50
    )

    print("=" * 80)
    print(f"\n✓ Training completed!")
    print(f"  Best iteration: {model.best_iteration}")
    print(f"  Best score: {model.best_score:.6f}")
    print(f"  Total trees: {model.n_estimators}\n")

    return model


def evaluate_model(model, X_test, y_test, candidate_name):
    """
    Evaluate model on test set.

    Args:
        model: Trained XGBoost model
        X_test: Test features
        y_test: Test labels
        candidate_name: Name of candidate

    Returns:
        dict: Evaluation metrics
    """
    print("=" * 80)
    print(f"MODEL EVALUATION ({candidate_name.upper()} DATASET)")
    print("=" * 80)

    # Make predictions
    print("\nMaking predictions on test set...")
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {accuracy:.4f}\n")

    # Classification report
    report = classification_report(y_test, y_pred, digits=4)
    print("Classification Report (Test Set):")
    print(report)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix (Test Set):")
    print(cm)
    print("\n  Rows: Actual class")
    print("  Columns: Predicted class")

    # Per-class accuracy
    print("\n" + "=" * 80)
    print("PER-CLASS ACCURACY")
    print("=" * 80)
    for i in range(len(cm)):
        class_total = cm[i].sum()
        class_correct = cm[i, i]
        class_acc = class_correct / class_total if class_total > 0 else 0
        print(f"  Class {i}: {class_acc:.4f} ({class_correct}/{class_total})")

    print("\n✓ Evaluation completed\n")

    return {
        'accuracy': accuracy,
        'y_pred': y_pred,
        'y_test': y_test,
        'confusion_matrix': cm,
        'classification_report': report
    }


def plot_confusion_matrix(cm, class_names, title="Confusion Matrix", save_path=None):
    """
    Plot confusion matrix with row-wise normalization.

    Args:
        cm: Confusion matrix array
        class_names: List of class names
        title: Plot title
        save_path: Path to save plot (if None, displays plot)
    """
    plt.figure(figsize=(6, 5))

    # Normalize each row independently for coloring
    cm_normalized = np.zeros_like(cm, dtype=float)
    for i in range(cm.shape[0]):
        row_sum = cm[i].sum()
        if row_sum > 0:
            cm_normalized[i] = cm[i] / row_sum

    # Display the normalized matrix for coloring
    plt.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues, vmin=0, vmax=1)
    plt.title(title)
    plt.colorbar(label='Proportion within row')
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha='right')
    plt.yticks(tick_marks, class_names)

    # Print actual counts inside the squares
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            thresh = 0.5
            plt.text(
                j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm_normalized[i, j] > thresh else "black"
            )

    plt.ylabel('Actual label')
    plt.xlabel('Predicted label')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved confusion matrix to: {save_path}")
        plt.close()
    else:
        plt.show()


def save_evaluation_results(metrics, candidate_name):
    """
    Save evaluation results to files.

    Args:
        metrics: Dictionary of evaluation metrics
        candidate_name: Name of candidate (trump/biden)
    """
    print(f"Saving evaluation results for {candidate_name}...")

    # Create results directory if it doesn't exist
    os.makedirs('result/models', exist_ok=True)

    # Save classification report
    report_path = f'result/models/{candidate_name}_classification_report.txt'
    with open(report_path, 'w') as f:
        f.write(f"Test Accuracy: {metrics['accuracy']:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(metrics['classification_report'])
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(metrics['confusion_matrix']))
    print(f"  Saved classification report to: {report_path}")

    # Save confusion matrix plot
    cm_path = f'result/models/{candidate_name}_confusion_matrix.png'
    class_names = [str(i) for i in range(metrics['confusion_matrix'].shape[0])]
    plot_confusion_matrix(
        metrics['confusion_matrix'],
        class_names,
        title=f"{candidate_name.capitalize()} - Test Set Confusion Matrix",
        save_path=cm_path
    )


def save_models(trump_model, biden_model, vectorizer):
    """
    Save trained models and vectorizer to disk.

    Args:
        trump_model: Trained Trump XGBoost model
        biden_model: Trained Biden XGBoost model
        vectorizer: TF-IDF vectorizer
    """
    print("=" * 80)
    print("SAVING TRAINED MODELS AND VECTORIZER")
    print("=" * 80)

    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)

    # Save Trump model
    trump_model_path = 'models/trump_xgb_model.joblib'
    print(f"Saving Trump XGBoost model to {trump_model_path}...")
    joblib.dump(trump_model, trump_model_path)
    file_size_mb = os.path.getsize(trump_model_path) / (1024 * 1024)
    print(f"  ✓ Saved successfully ({file_size_mb:.2f} MB)")

    # Save Biden model
    biden_model_path = 'models/biden_xgb_model.joblib'
    print(f"Saving Biden XGBoost model to {biden_model_path}...")
    joblib.dump(biden_model, biden_model_path)
    file_size_mb = os.path.getsize(biden_model_path) / (1024 * 1024)
    print(f"  ✓ Saved successfully ({file_size_mb:.2f} MB)")

    # Save TF-IDF vectorizer
    vectorizer_path = 'models/tfidf_vectorizer.joblib'
    print(f"Saving TF-IDF vectorizer to {vectorizer_path}...")
    joblib.dump(vectorizer, vectorizer_path)
    file_size_mb = os.path.getsize(vectorizer_path) / (1024 * 1024)
    print(f"  ✓ Saved successfully ({file_size_mb:.2f} MB)")

    print("\n" + "=" * 80)
    print("ALL MODELS SAVED SUCCESSFULLY")
    print("=" * 80)

    print("\nSaved files:")
    print(f"  1. {trump_model_path}")
    print(f"  2. {biden_model_path}")
    print(f"  3. {vectorizer_path}")

    print("\nTo load models later, use:")
    print("  import joblib")
    print("  trump_model = joblib.load('models/trump_xgb_model.joblib')")
    print("  biden_model = joblib.load('models/biden_xgb_model.joblib')")
    print("  tfidf_vectorizer = joblib.load('models/tfidf_vectorizer.joblib')")
    print()


def main():
    """
    Main execution pipeline for training XGBoost baseline models.
    """
    print("\n" + "=" * 80)
    print("XGBoost Baseline Model Training Pipeline")
    print("=" * 80 + "\n")

    # 1. Load data
    trump_df, joe_df = load_data()

    # 2. Create TF-IDF features (must be done before dropping cleaned_tweet column)
    trump_tfidf, joe_tfidf, tfidf_vectorizer = create_tfidf_features(trump_df, joe_df)

    # 3. Prepare features and labels
    X_trump, y_trump, X_joe, y_joe = prepare_features(trump_df, joe_df, trump_tfidf, joe_tfidf)

    # 4. Train-test split
    print("=" * 80)
    print("TRAIN-TEST SPLIT")
    print("=" * 80)
    print("\nConfiguration:")
    print("  Test size: 20%")
    print("  Random state: 42")
    print("  Stratified: Yes\n")

    X_trump_train, X_trump_test, y_trump_train, y_trump_test = split_train_test(
        X_trump, y_trump, test_size=0.2, random_state=42, name="Trump"
    )

    print()

    X_joe_train, X_joe_test, y_joe_train, y_joe_test = split_train_test(
        X_joe, y_joe, test_size=0.2, random_state=42, name="Biden"
    )

    print("\n✓ Train-test split completed\n")

    # 5. Train-validation split
    print("=" * 80)
    print("TRAIN-VALIDATION SPLIT")
    print("=" * 80)
    print("\nConfiguration:")
    print("  Validation size: 5%")
    print("  Random state: 42")
    print("  Stratified: Yes\n")

    X_trump_train_orig, X_trump_val, y_trump_train_orig, y_trump_val = split_train_val(
        X_trump_train, y_trump_train, val_size=0.05, random_state=42, name="Trump"
    )

    print()

    X_joe_train_orig, X_joe_val, y_joe_train_orig, y_joe_val = split_train_val(
        X_joe_train, y_joe_train, val_size=0.05, random_state=42, name="Biden"
    )

    print("\n✓ Train-validation split completed\n")

    # 6. Downsample training data
    X_trump_train_final, y_trump_train_final, X_joe_train_final, y_joe_train_final = apply_downsampling(
        X_trump_train_orig, y_trump_train_orig,
        X_joe_train_orig, y_joe_train_orig
    )

    # 7. Compute sample weights
    print("=" * 80)
    print("COMPUTING SAMPLE WEIGHTS FOR CLASS IMBALANCE")
    print("=" * 80)
    print()

    w_trump_train_final = compute_sample_weights(y_trump_train_final, name="Trump training data")
    print()
    w_joe_train_final = compute_sample_weights(y_joe_train_final, name="Biden training data")

    print("\n✓ Sample weights computed\n")

    # 8. Train Trump model
    trump_model = train_xgboost_model(
        X_trump_train_final, y_trump_train_final,
        X_trump_val, y_trump_val,
        w_trump_train_final,
        "Trump"
    )

    # 9. Train Biden model
    biden_model = train_xgboost_model(
        X_joe_train_final, y_joe_train_final,
        X_joe_val, y_joe_val,
        w_joe_train_final,
        "Biden"
    )

    # 10. Evaluate Trump model
    trump_metrics = evaluate_model(trump_model, X_trump_test, y_trump_test, "Trump")

    # 11. Evaluate Biden model
    biden_metrics = evaluate_model(biden_model, X_joe_test, y_joe_test, "Biden")

    # 12. Save evaluation results
    print("=" * 80)
    print("SAVING EVALUATION RESULTS")
    print("=" * 80)
    print()

    save_evaluation_results(trump_metrics, "trump")
    save_evaluation_results(biden_metrics, "biden")

    print("\n✓ Evaluation results saved\n")

    # 13. Save models
    save_models(trump_model, biden_model, tfidf_vectorizer)

    # Final summary
    print("=" * 80)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print("\nSummary:")
    print(f"  Trump test accuracy: {trump_metrics['accuracy']:.4f}")
    print(f"  Biden test accuracy: {biden_metrics['accuracy']:.4f}")
    print("\nOutput files:")
    print("  Models:")
    print("    - models/trump_xgb_model.joblib")
    print("    - models/biden_xgb_model.joblib")
    print("    - models/tfidf_vectorizer.joblib")
    print("  Evaluation results:")
    print("    - results/models/trump_classification_report.txt")
    print("    - results/models/trump_confusion_matrix.png")
    print("    - results/models/biden_classification_report.txt")
    print("    - results/models/biden_confusion_matrix.png")
    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()
