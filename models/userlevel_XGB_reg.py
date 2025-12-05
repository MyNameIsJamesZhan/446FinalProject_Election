#!/usr/bin/env python3
"""
XGBoost User-Level Features Regression Model Training Script

This script extends the user-level XGBoost model to perform REGRESSION instead
of classification, predicting continuous engagement values (likes + retweet_count)
rather than binned categories.

Key differences from userlevel_XGB.py:
1. Predicts continuous engagement values (not bins)
2. Uses XGBRegressor instead of XGBClassifier
3. Regression metrics (RMSE, MAE, R²) instead of classification metrics
4. No sample weights (per user decision)
5. Regression-specific evaluation plots

This script:
1. Loads Trump and Biden tweet features
2. Adds user-level historical features
3. Splits data temporally per user (train/val/test)
4. Fits TF-IDF vectorizer on TRAINING data only
5. Trains XGBoost regressors for engagement prediction
6. Evaluates models with regression metrics
7. Saves trained models, plots, and evaluation results

Usage:
    conda activate py312
    python models/userlevel_XGB_reg.py
"""

import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

# Import utility functions
from utility import (
    load_data,
    add_user_level_features,
    temporal_split_per_user,
    create_tfidf_vectorizer,
    apply_tfidf_transform,
    prepare_features_regression,
    print_feature_summary,
    apply_downsampling_regression
)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def train_xgboost_regressor(X_train, y_train, X_val, y_val, candidate_name):
    """
    Train XGBoost regressor with early stopping.

    Args:
        X_train: Training features
        y_train: Training engagement values (continuous)
        X_val: Validation features
        y_val: Validation engagement values
        candidate_name: Name of candidate (Trump/Biden)

    Returns:
        XGBRegressor: Trained model
    """
    print("=" * 80)
    print(f"TRAINING XGBOOST REGRESSOR ({candidate_name.upper()} DATASET)")
    print("=" * 80)

    # Initialize XGBoost regressor
    print("\nInitializing XGBoost regressor...")

    model = XGBRegressor(
        objective='reg:squarederror',    # Regression objective
        eval_metric='rmse',               # Root mean squared error
        tree_method='hist',
        n_estimators=2000,
        learning_rate=0.02,
        max_depth=6,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.6,
        colsample_bylevel=0.7,
        gamma=0.1,
        reg_lambda=2.0,
        reg_alpha=0.5,
        n_jobs=-1,
        random_state=42,
        early_stopping_rounds=50
    )

    print("Model configuration:")
    print("  Objective: reg:squarederror (regression)")
    print("  Eval metric: rmse")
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

    print("\nTraining model with early stopping...")
    print("=" * 80)

    # Train model (no sample weights per user decision)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50
    )

    print("=" * 80)
    print(f"\n✓ Training completed!")
    print(f"  Best iteration: {model.best_iteration}")
    print(f"  Best score (RMSE): {model.best_score:.6f}")
    print(f"  Total trees: {model.n_estimators}\n")

    return model


def evaluate_regression_model(model, X_test, y_test, candidate_name, vectorizer=None, numeric_cols=None):
    """
    Evaluate regression model on test set and extract feature importance.

    Args:
        model: Trained XGBoost regressor
        X_test: Test features
        y_test: Test engagement values (continuous)
        candidate_name: Name of candidate
        vectorizer: TF-IDF vectorizer (optional, for feature name mapping)
        numeric_cols: List of numeric column names

    Returns:
        dict: Evaluation metrics including predictions and feature importance
    """
    print("=" * 80)
    print(f"REGRESSION MODEL EVALUATION ({candidate_name.upper()} DATASET)")
    print("=" * 80)

    # Make predictions
    print("\nMaking predictions on test set...")
    y_pred = model.predict(X_test)

    # Calculate regression metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\nRegression Metrics:")
    print(f"  RMSE (Root Mean Squared Error): {rmse:.4f}")
    print(f"  MAE (Mean Absolute Error): {mae:.4f}")
    print(f"  R² Score: {r2:.4f}")

    # Additional statistics
    print(f"\nPrediction Statistics:")
    print(f"  Actual engagement - Mean: {y_test.mean():.2f}, Std: {y_test.std():.2f}")
    print(f"  Predicted engagement - Mean: {y_pred.mean():.2f}, Std: {y_pred.std():.2f}")
    print(f"  Min prediction: {y_pred.min():.2f}, Max prediction: {y_pred.max():.2f}")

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
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'y_pred': y_pred,
        'y_test': y_test,
        'feature_importance': importance_scores,
        'feature_names': feature_names,
        'top_features': top_features
    }


def plot_predictions_scatter(y_test, y_pred, candidate_name, save_path):
    """
    Create scatter plot: Predicted vs Actual engagement.

    Perfect predictions would lie on the y=x diagonal line.
    Points above the line indicate over-prediction.
    Points below the line indicate under-prediction.

    Args:
        y_test: Actual engagement values
        y_pred: Predicted engagement values
        candidate_name: Name of candidate
        save_path: Path to save the plot
    """
    plt.figure(figsize=(8, 6))

    # Scatter plot with transparency for overlapping points
    plt.scatter(y_test, y_pred, alpha=0.3, s=10, color='blue', edgecolors='none')

    # Perfect prediction line (y=x)
    max_val = max(y_test.max(), y_pred.max())
    min_val = min(y_test.min(), y_pred.min())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')

    plt.xlabel('Actual Engagement', fontsize=12)
    plt.ylabel('Predicted Engagement', fontsize=12)
    plt.title(f'{candidate_name.capitalize()} - Predicted vs Actual Engagement', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved predictions scatter plot to: {save_path}")
    plt.close()


def plot_residuals(y_test, y_pred, candidate_name, save_path):
    """
    Create residual plot: (Predicted - Actual) vs Actual engagement.

    Residuals should be randomly scattered around zero if the model is unbiased.
    Patterns in residuals indicate systematic errors or model bias.

    Args:
        y_test: Actual engagement values
        y_pred: Predicted engagement values
        candidate_name: Name of candidate
        save_path: Path to save the plot
    """
    residuals = y_pred - y_test

    plt.figure(figsize=(8, 6))

    # Scatter plot of residuals
    plt.scatter(y_test, residuals, alpha=0.3, s=10, color='blue', edgecolors='none')

    # Zero line (no error)
    plt.axhline(y=0, color='r', linestyle='--', lw=2, label='Zero error')

    plt.xlabel('Actual Engagement', fontsize=12)
    plt.ylabel('Residuals (Predicted - Actual)', fontsize=12)
    plt.title(f'{candidate_name.capitalize()} - Residual Plot', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved residual plot to: {save_path}")
    plt.close()


def plot_error_distribution(y_test, y_pred, candidate_name, save_path):
    """
    Create histogram of prediction errors.

    The distribution should be centered around zero for unbiased predictions.
    Shows the frequency of over-predictions (positive errors) and
    under-predictions (negative errors).

    Args:
        y_test: Actual engagement values
        y_pred: Predicted engagement values
        candidate_name: Name of candidate
        save_path: Path to save the plot
    """
    errors = y_pred - y_test

    plt.figure(figsize=(8, 6))

    # Histogram of errors
    plt.hist(errors, bins=50, edgecolor='black', alpha=0.7, color='blue')

    # Zero error line
    plt.axvline(x=0, color='r', linestyle='--', lw=2, label='Zero error')

    plt.xlabel('Prediction Error (Predicted - Actual)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'{candidate_name.capitalize()} - Error Distribution', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved error distribution to: {save_path}")
    plt.close()


def save_evaluation_results(metrics, candidate_name):
    """
    Save regression evaluation results to files.

    Args:
        metrics: Dictionary of evaluation metrics
        candidate_name: Name of candidate (trump/biden)
    """
    print(f"Saving evaluation results for {candidate_name}...")

    # Create results directory if it doesn't exist
    os.makedirs('result/models', exist_ok=True)

    # Save evaluation report
    report_path = f'result/models/userlevel_reg_{candidate_name}_evaluation.txt'
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write(f"XGBoost Regression Model Evaluation - {candidate_name.capitalize()}\n")
        f.write("=" * 80 + "\n\n")

        f.write("Regression Metrics:\n")
        f.write(f"  RMSE (Root Mean Squared Error): {metrics['rmse']:.4f}\n")
        f.write(f"  MAE (Mean Absolute Error): {metrics['mae']:.4f}\n")
        f.write(f"  R² Score: {metrics['r2']:.4f}\n\n")

        f.write("Prediction Statistics:\n")
        f.write(f"  Actual engagement - Mean: {metrics['y_test'].mean():.2f}, Std: {metrics['y_test'].std():.2f}\n")
        f.write(f"  Predicted engagement - Mean: {metrics['y_pred'].mean():.2f}, Std: {metrics['y_pred'].std():.2f}\n")
        f.write(f"  Min prediction: {metrics['y_pred'].min():.2f}, Max prediction: {metrics['y_pred'].max():.2f}\n\n")

        # Add feature importance if available
        if 'top_features' in metrics:
            f.write("=" * 80 + "\n")
            f.write("TOP 30 MOST IMPORTANT FEATURES\n")
            f.write("=" * 80 + "\n\n")
            for feat in metrics['top_features']:
                f.write(f"{feat['rank']:2d}. {feat['feature']:40s} : {feat['importance']:.6f}\n")

    print(f"  Saved evaluation report to: {report_path}")

    # Save plots
    print(f"Saving plots for {candidate_name}...")

    # Predicted vs Actual scatter plot
    scatter_path = f'result/models/userlevel_reg_{candidate_name}_predictions.png'
    plot_predictions_scatter(metrics['y_test'], metrics['y_pred'], candidate_name, scatter_path)

    # Residual plot
    residual_path = f'result/models/userlevel_reg_{candidate_name}_residuals.png'
    plot_residuals(metrics['y_test'], metrics['y_pred'], candidate_name, residual_path)

    # Error distribution
    error_path = f'result/models/userlevel_reg_{candidate_name}_errors.png'
    plot_error_distribution(metrics['y_test'], metrics['y_pred'], candidate_name, error_path)


def save_models(trump_model, biden_model, vectorizer):
    """
    Save trained regression models and vectorizer to disk.

    Args:
        trump_model: Trained Trump XGBoost regressor
        biden_model: Trained Biden XGBoost regressor
        vectorizer: TF-IDF vectorizer
    """
    print("=" * 80)
    print("SAVING TRAINED MODELS AND VECTORIZER")
    print("=" * 80)

    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)

    # Save Trump model
    trump_model_path = 'models/userlevel_reg_trump_model.joblib'
    print(f"Saving Trump XGBoost regressor to {trump_model_path}...")
    joblib.dump(trump_model, trump_model_path)
    file_size_mb = os.path.getsize(trump_model_path) / (1024 * 1024)
    print(f"  ✓ Saved successfully ({file_size_mb:.2f} MB)")

    # Save Biden model
    biden_model_path = 'models/userlevel_reg_biden_model.joblib'
    print(f"Saving Biden XGBoost regressor to {biden_model_path}...")
    joblib.dump(biden_model, biden_model_path)
    file_size_mb = os.path.getsize(biden_model_path) / (1024 * 1024)
    print(f"  ✓ Saved successfully ({file_size_mb:.2f} MB)")

    # Save TF-IDF vectorizer
    vectorizer_path = 'models/userlevel_reg_tfidf_vectorizer.joblib'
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
    print("  trump_model = joblib.load('models/userlevel_reg_trump_model.joblib')")
    print("  biden_model = joblib.load('models/userlevel_reg_biden_model.joblib')")
    print("  tfidf_vectorizer = joblib.load('models/userlevel_reg_tfidf_vectorizer.joblib')")
    print()


def main():
    """
    Main execution pipeline for training XGBoost regression models.

    PIPELINE ORDER (prevents data leakage):
    1. Load raw data
    2. Add user-level features
    3. Temporal split per user (train/val/test)
    4. Fit TF-IDF on training data ONLY
    5. Transform val/test with fitted vectorizer
    6. Downsample training data (low-engagement tweets)
    7. Train regression models (no sample weights)
    8. Evaluate and save results
    """
    print("\n" + "=" * 80)
    print("XGBoost User-Level Features REGRESSION Model Training Pipeline")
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
    # STEP 6: Prepare features for REGRESSION (TF-IDF + numeric + user features)
    # ========================================================================
    print("=" * 80)
    print("FEATURE PREPARATION FOR REGRESSION (TF-IDF + NUMERIC + USER-LEVEL)")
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

    # Trump features (using regression version)
    X_trump_train, y_trump_train = prepare_features_regression(trump_train_df, trump_train_tfidf, numeric_cols)
    X_trump_val, y_trump_val = prepare_features_regression(trump_val_df, trump_val_tfidf, numeric_cols)
    X_trump_test, y_trump_test = prepare_features_regression(trump_test_df, trump_test_tfidf, numeric_cols)

    print_feature_summary(X_trump_train, y_trump_train, "Trump train")
    print_feature_summary(X_trump_val, y_trump_val, "Trump val")
    print_feature_summary(X_trump_test, y_trump_test, "Trump test")

    # Biden features
    X_joe_train, y_joe_train = prepare_features_regression(joe_train_df, joe_train_tfidf, numeric_cols)
    X_joe_val, y_joe_val = prepare_features_regression(joe_val_df, joe_val_tfidf, numeric_cols)
    X_joe_test, y_joe_test = prepare_features_regression(joe_test_df, joe_test_tfidf, numeric_cols)

    print_feature_summary(X_joe_train, y_joe_train, "Biden train")
    print_feature_summary(X_joe_val, y_joe_val, "Biden val")
    print_feature_summary(X_joe_test, y_joe_test, "Biden test")

    print(f"\nTotal features: 5000 TF-IDF + {len(numeric_cols)} numeric = {5000 + len(numeric_cols)} features")
    print(f"Target: Continuous engagement values (not bins)")
    print("\n✓ Feature preparation completed\n")

    # ========================================================================
    # STEP 7: Downsample low-engagement training data
    # ========================================================================
    X_trump_train_final, y_trump_train_final, X_joe_train_final, y_joe_train_final = apply_downsampling_regression(
        X_trump_train, y_trump_train,
        X_joe_train, y_joe_train
    )

    # ========================================================================
    # STEP 8: Train Trump regressor (no sample weights per user decision)
    # ========================================================================
    trump_model = train_xgboost_regressor(
        X_trump_train_final, y_trump_train_final,
        X_trump_val, y_trump_val,
        "Trump"
    )

    # ========================================================================
    # STEP 9: Train Biden regressor
    # ========================================================================
    biden_model = train_xgboost_regressor(
        X_joe_train_final, y_joe_train_final,
        X_joe_val, y_joe_val,
        "Biden"
    )

    # ========================================================================
    # STEP 10: Evaluate models with regression metrics
    # ========================================================================
    trump_metrics = evaluate_regression_model(
        trump_model, X_trump_test, y_trump_test, "Trump",
        tfidf_vectorizer, numeric_cols
    )
    biden_metrics = evaluate_regression_model(
        biden_model, X_joe_test, y_joe_test, "Biden",
        tfidf_vectorizer, numeric_cols
    )

    # ========================================================================
    # STEP 11: Save evaluation results and plots
    # ========================================================================
    print("=" * 80)
    print("SAVING EVALUATION RESULTS AND PLOTS")
    print("=" * 80)
    print()

    save_evaluation_results(trump_metrics, "trump")
    print()
    save_evaluation_results(biden_metrics, "biden")

    print("\n✓ Evaluation results saved\n")

    # ========================================================================
    # STEP 12: Save models
    # ========================================================================
    save_models(trump_model, biden_model, tfidf_vectorizer)

    # ========================================================================
    # Final summary
    # ========================================================================
    print("=" * 80)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print("\nSummary (Regression Metrics):")
    print(f"  Trump - RMSE: {trump_metrics['rmse']:.4f}, MAE: {trump_metrics['mae']:.4f}, R²: {trump_metrics['r2']:.4f}")
    print(f"  Biden - RMSE: {biden_metrics['rmse']:.4f}, MAE: {biden_metrics['mae']:.4f}, R²: {biden_metrics['r2']:.4f}")
    print("\nOutput files:")
    print("  Models:")
    print("    - models/userlevel_reg_trump_model.joblib")
    print("    - models/userlevel_reg_biden_model.joblib")
    print("    - models/userlevel_reg_tfidf_vectorizer.joblib")
    print("  Evaluation results:")
    print("    - result/models/userlevel_reg_trump_evaluation.txt")
    print("    - result/models/userlevel_reg_biden_evaluation.txt")
    print("  Plots:")
    print("    - result/models/userlevel_reg_trump_predictions.png")
    print("    - result/models/userlevel_reg_trump_residuals.png")
    print("    - result/models/userlevel_reg_trump_errors.png")
    print("    - result/models/userlevel_reg_biden_predictions.png")
    print("    - result/models/userlevel_reg_biden_residuals.png")
    print("    - result/models/userlevel_reg_biden_errors.png")


if __name__ == "__main__":
    main()
