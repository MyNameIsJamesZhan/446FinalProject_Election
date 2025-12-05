#!/usr/bin/env python3
"""
XGBoost User-Level Features Model Training Script

This script extends the baseline XGBoost model by incorporating user-level features
that capture historical user behavior patterns (engagement, sentiment, activity).

Key differences from baseline:
1. Adds user-level features using add_user_level_features()
2. Uses temporal split per user (prevents temporal leakage)
3. Includes 8 additional user-level features (5011 total features)
4. Same downsampling and hyperparameters as baseline

This script:
1. Loads Trump and Biden tweet features
2. Adds user-level historical features
3. Splits data temporally per user (train/val/test)
4. Fits TF-IDF vectorizer on TRAINING data only
5. Trains XGBoost classifiers for engagement prediction
6. Evaluates models and saves results
7. Saves trained models and vectorizer

Usage:
    conda activate py312
    python models/userlevel_XGB.py
"""

import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.utils import compute_sample_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier

# Import utility functions
from utility import (
    load_data,
    add_user_level_features,
    temporal_split_per_user,
    create_tfidf_vectorizer,
    apply_tfidf_transform,
    prepare_features,
    print_feature_summary,
    apply_downsampling
)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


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
        n_estimators=2000,              # Increased (early stopping will prevent overfitting)
        learning_rate=0.02,              # Lower for better convergence
        max_depth=6,                     # Shallower trees for sparse features
        min_child_weight=3,              # Reduced to allow minority classes
        subsample=0.8,                   # Keep 80% row sampling
        colsample_bytree=0.6,            # More aggressive feature sampling (5011 features!)
        colsample_bylevel=0.7,           # Additional sampling per level
        gamma=0.1,                       # Minimum loss reduction (helps imbalanced classes)
        reg_lambda=2.0,                  # Stronger L2 regularization
        reg_alpha=0.5,                   # L1 for feature selection in sparse space
        n_jobs=-1,
        random_state=42,
        early_stopping_rounds=50,        # Increased patience
        importance_type='gain'           # Use 'gain' for feature importance
    )

    print("Model configuration:")
    print("  Objective: multi:softprob (5 classes)")
    print("  Max estimators: 2000 (with early stopping)")
    print("  Learning rate: 0.02")
    print("  Max depth: 6")
    print("  Min child weight: 3")
    print("  Subsample: 0.8")
    print("  Colsample bytree: 0.6")
    print("  Colsample bylevel: 0.7")
    print("  Gamma: 0.1")
    print("  L1 regularization (alpha): 0.5")
    print("  L2 regularization (lambda): 2.0")
    print("  Early stopping: 50 rounds")
    print("  Tree method: hist")
    print("  Importance type: gain")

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


def evaluate_model(model, X_test, y_test, candidate_name, vectorizer=None, numeric_cols=None):
    """
    Evaluate model on test set and extract feature importance.

    Args:
        model: Trained XGBoost model
        X_test: Test features
        y_test: Test labels
        candidate_name: Name of candidate
        vectorizer: TF-IDF vectorizer (optional, for feature name mapping)
        numeric_cols: List of numeric column names

    Returns:
        dict: Evaluation metrics including feature importance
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

    # Feature importance analysis
    print("\n" + "=" * 80)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)

    importance_scores = model.feature_importances_
    feature_indices = np.argsort(importance_scores)[::-1]  # Sort descending

    # Create feature names (TF-IDF features + numeric features)
    if vectorizer is not None and numeric_cols is not None:
        tfidf_features = vectorizer.get_feature_names_out()
        feature_names = list(tfidf_features) + numeric_cols
    else:
        feature_names = [f"feature_{i}" for i in range(len(importance_scores))]

    print("\nTop 30 Most Important Features:")
    top_features = []
    for rank, idx in enumerate(feature_indices[:30], 1):
        feature_name = feature_names[idx]
        importance = importance_scores[idx]
        print(f"  {rank:2d}. {feature_name:40s} : {importance:.6f}")
        top_features.append({
            'rank': rank,
            'feature': feature_name,
            'importance': importance
        })

    print("\n✓ Evaluation completed\n")

    return {
        'accuracy': accuracy,
        'y_pred': y_pred,
        'y_test': y_test,
        'confusion_matrix': cm,
        'classification_report': report,
        'feature_importance': importance_scores,
        'feature_names': feature_names,
        'top_features': top_features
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

    # Save classification report with feature importance
    report_path = f'result/models/userlevel_{candidate_name}_classification_report.txt'
    with open(report_path, 'w') as f:
        f.write(f"Test Accuracy: {metrics['accuracy']:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(metrics['classification_report'])
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(metrics['confusion_matrix']))

        # Add feature importance if available
        if 'top_features' in metrics:
            f.write("\n\n" + "=" * 80)
            f.write("\nTOP 30 MOST IMPORTANT FEATURES\n")
            f.write("=" * 80 + "\n\n")
            for feat in metrics['top_features']:
                f.write(f"{feat['rank']:2d}. {feat['feature']:40s} : {feat['importance']:.6f}\n")

    print(f"  Saved classification report to: {report_path}")

    # Save confusion matrix plot
    cm_path = f'result/models/userlevel_{candidate_name}_confusion_matrix.png'
    class_names = [str(i) for i in range(metrics['confusion_matrix'].shape[0])]
    plot_confusion_matrix(
        metrics['confusion_matrix'],
        class_names,
        title=f"{candidate_name.capitalize()} - Test Set Confusion Matrix (User-Level)",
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
    trump_model_path = 'models/userlevel_trump_model.joblib'
    print(f"Saving Trump XGBoost model to {trump_model_path}...")
    joblib.dump(trump_model, trump_model_path)
    file_size_mb = os.path.getsize(trump_model_path) / (1024 * 1024)
    print(f"  ✓ Saved successfully ({file_size_mb:.2f} MB)")

    # Save Biden model
    biden_model_path = 'models/userlevel_biden_model.joblib'
    print(f"Saving Biden XGBoost model to {biden_model_path}...")
    joblib.dump(biden_model, biden_model_path)
    file_size_mb = os.path.getsize(biden_model_path) / (1024 * 1024)
    print(f"  ✓ Saved successfully ({file_size_mb:.2f} MB)")

    # Save TF-IDF vectorizer
    vectorizer_path = 'models/userlevel_tfidf_vectorizer.joblib'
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
    print("  trump_model = joblib.load('models/userlevel_trump_model.joblib')")
    print("  biden_model = joblib.load('models/userlevel_biden_model.joblib')")
    print("  tfidf_vectorizer = joblib.load('models/userlevel_tfidf_vectorizer.joblib')")
    print()


def main():
    """
    Main execution pipeline for training XGBoost user-level models.

    PIPELINE ORDER (prevents data leakage):
    1. Load raw data
    2. Add user-level features
    3. Temporal split per user (train/val/test)
    4. Fit TF-IDF on training data ONLY
    5. Transform val/test with fitted vectorizer
    6. Downsample training data
    7. Train models
    """
    print("\n" + "=" * 80)
    print("XGBoost User-Level Features Model Training Pipeline")
    print("=" * 80 + "\n")

    # ========================================================================
    # STEP 1: Load raw data
    # ========================================================================
    trump_df, joe_df = load_data('dataset/trump_features.csv', 'dataset/joe_features.csv')

    # ========================================================================
    # STEP 2: Add user-level features
    # ========================================================================
    print("=" * 80)
    print("ADDING USER-LEVEL FEATURES")
    print("=" * 80)
    print("\nFiltering to users with >= 5 tweets and adding historical features...\n")

    trump_df = add_user_level_features(trump_df)
    joe_df = add_user_level_features(joe_df)

    print(f"After filtering:")
    print(f"  Trump tweets: {len(trump_df):,}")
    print(f"  Biden tweets: {len(joe_df):,}\n")

    # ========================================================================
    # STEP 3: Temporal split per user (train/val/test) - PREVENTS DATA LEAKAGE
    # ========================================================================
    print("=" * 80)
    print("TEMPORAL SPLIT PER USER (DONE BEFORE TF-IDF)")
    print("=" * 80)
    print("\nConfiguration:")
    print("  Train: 75% (first 75% of each user's tweets)")
    print("  Val: 5% (next 5% of each user's tweets)")
    print("  Test: 20% (last 20% of each user's tweets)")
    print("  Split type: Temporal per user\n")

    trump_train_df, trump_val_df, trump_test_df = temporal_split_per_user(trump_df)
    joe_train_df, joe_val_df, joe_test_df = temporal_split_per_user(joe_df)

    print("\n✓ Data split completed (no data leakage)\n")

    # ========================================================================
    # STEP 4: Fit TF-IDF on TRAINING data only
    # ========================================================================
    tfidf_vectorizer = create_tfidf_vectorizer(trump_train_df['cleaned_tweet'])

    # ========================================================================
    # STEP 5: Transform all datasets using the fitted vectorizer
    # ========================================================================
    print("=" * 80)
    print("APPLYING TF-IDF TRANSFORMATION")
    print("=" * 80)
    print()

    # Trump datasets
    trump_train_tfidf = apply_tfidf_transform(tfidf_vectorizer, trump_train_df['cleaned_tweet'], "Trump train")
    trump_val_tfidf = apply_tfidf_transform(tfidf_vectorizer, trump_val_df['cleaned_tweet'], "Trump val")
    trump_test_tfidf = apply_tfidf_transform(tfidf_vectorizer, trump_test_df['cleaned_tweet'], "Trump test")

    print()

    # Biden datasets
    joe_train_tfidf = apply_tfidf_transform(tfidf_vectorizer, joe_train_df['cleaned_tweet'], "Biden train")
    joe_val_tfidf = apply_tfidf_transform(tfidf_vectorizer, joe_val_df['cleaned_tweet'], "Biden val")
    joe_test_tfidf = apply_tfidf_transform(tfidf_vectorizer, joe_test_df['cleaned_tweet'], "Biden test")

    print("\n✓ TF-IDF transformation completed\n")

    # ========================================================================
    # STEP 6: Prepare features (combine TF-IDF + numeric + user features)
    # ========================================================================
    print("=" * 80)
    print("FEATURE PREPARATION (TF-IDF + NUMERIC + USER-LEVEL)")
    print("=" * 80)
    print()

    # Include original numeric columns + user-level features
    numeric_cols = [
        'user_followers_count', 'sentiment', 'word_count',
        'user_n_prev_tweets', 'user_prev_engagement',
        'user_prev_mean_engagement', 'user_prev_max_engagement',
        'user_prev_min_engagement', 'user_prev_std_engagement',
        'user_prev_mean_sentiment', 'user_prev_mean_word_count',
        'user_time_since_prev_tweet_hours'
    ]

    print(f"Numeric features ({len(numeric_cols)}):")
    for i, col in enumerate(numeric_cols, 1):
        print(f"  {i:2d}. {col}")
    print()

    # Trump features
    X_trump_train, y_trump_train = prepare_features(trump_train_df, trump_train_tfidf, numeric_cols)
    X_trump_val, y_trump_val = prepare_features(trump_val_df, trump_val_tfidf, numeric_cols)
    X_trump_test, y_trump_test = prepare_features(trump_test_df, trump_test_tfidf, numeric_cols)

    print_feature_summary(X_trump_train, y_trump_train, "Trump train")
    print_feature_summary(X_trump_val, y_trump_val, "Trump val")
    print_feature_summary(X_trump_test, y_trump_test, "Trump test")

    # Biden features
    X_joe_train, y_joe_train = prepare_features(joe_train_df, joe_train_tfidf, numeric_cols)
    X_joe_val, y_joe_val = prepare_features(joe_val_df, joe_val_tfidf, numeric_cols)
    X_joe_test, y_joe_test = prepare_features(joe_test_df, joe_test_tfidf, numeric_cols)

    print_feature_summary(X_joe_train, y_joe_train, "Biden train")
    print_feature_summary(X_joe_val, y_joe_val, "Biden val")
    print_feature_summary(X_joe_test, y_joe_test, "Biden test")

    print(f"\nTotal features: 5000 TF-IDF + {len(numeric_cols)} numeric = {5000 + len(numeric_cols)} features")
    print("\n✓ Feature preparation completed\n")

    # ========================================================================
    # STEP 7: Downsample training data only
    # ========================================================================
    X_trump_train_final, y_trump_train_final, X_joe_train_final, y_joe_train_final = apply_downsampling(
        X_trump_train, y_trump_train,
        X_joe_train, y_joe_train
    )

    # ========================================================================
    # STEP 8: Compute sample weights
    # ========================================================================
    print("=" * 80)
    print("COMPUTING SAMPLE WEIGHTS FOR CLASS IMBALANCE")
    print("=" * 80)
    print()

    w_trump_train_final = compute_sample_weights(y_trump_train_final, name="Trump training data")
    print()
    w_joe_train_final = compute_sample_weights(y_joe_train_final, name="Biden training data")

    print("\n✓ Sample weights computed\n")

    # ========================================================================
    # STEP 9: Train Trump model
    # ========================================================================
    trump_model = train_xgboost_model(
        X_trump_train_final, y_trump_train_final,
        X_trump_val, y_trump_val,
        w_trump_train_final,
        "Trump"
    )

    # ========================================================================
    # STEP 10: Train Biden model
    # ========================================================================
    biden_model = train_xgboost_model(
        X_joe_train_final, y_joe_train_final,
        X_joe_val, y_joe_val,
        w_joe_train_final,
        "Biden"
    )

    # ========================================================================
    # STEP 11: Evaluate models (with feature importance analysis)
    # ========================================================================
    trump_metrics = evaluate_model(
        trump_model, X_trump_test, y_trump_test, "Trump",
        tfidf_vectorizer, numeric_cols
    )
    biden_metrics = evaluate_model(
        biden_model, X_joe_test, y_joe_test, "Biden",
        tfidf_vectorizer, numeric_cols
    )

    # ========================================================================
    # STEP 12: Save evaluation results
    # ========================================================================
    print("=" * 80)
    print("SAVING EVALUATION RESULTS")
    print("=" * 80)
    print()

    save_evaluation_results(trump_metrics, "trump")
    save_evaluation_results(biden_metrics, "biden")

    print("\n✓ Evaluation results saved\n")

    # ========================================================================
    # STEP 13: Save models
    # ========================================================================
    save_models(trump_model, biden_model, tfidf_vectorizer)

    # ========================================================================
    # Final summary
    # ========================================================================
    print("=" * 80)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print("\nSummary:")
    print(f"  Trump test accuracy: {trump_metrics['accuracy']:.4f}")
    print(f"  Biden test accuracy: {biden_metrics['accuracy']:.4f}")
    print("\nOutput files:")
    print("  Models:")
    print("    - models/userlevel_trump_model.joblib")
    print("    - models/userlevel_biden_model.joblib")
    print("    - models/userlevel_tfidf_vectorizer.joblib")
    print("  Evaluation results:")
    print("    - result/models/userlevel_trump_classification_report.txt")
    print("    - result/models/userlevel_trump_confusion_matrix.png")
    print("    - result/models/userlevel_biden_classification_report.txt")
    print("    - result/models/userlevel_biden_confusion_matrix.png")


if __name__ == "__main__":
    main()
