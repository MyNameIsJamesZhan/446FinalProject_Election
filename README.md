# XGBoost Baseline Models

This directory contains the baseline XGBoost models for predicting tweet engagement levels for Trump and Biden tweets.

## Files

- `baseline_XGB.py` - Main training script that creates and trains XGBoost models
- `trump_xgb_model.joblib` - Trained Trump engagement prediction model (created after running script)
- `biden_xgb_model.joblib` - Trained Biden engagement prediction model (created after running script)
- `tfidf_vectorizer.joblib` - TF-IDF vectorizer for text feature extraction (created after running script)

## Requirements

- Python 3.12 (conda py312 environment)
- Required packages: pandas, numpy, scikit-learn, xgboost, scipy, matplotlib, seaborn, joblib

## Usage

### Training Models

To train the XGBoost baseline models:

```bash
# Activate conda environment
conda activate py312

# Run the training script from the project root directory
python models/baseline_XGB.py
```

The script will:
1. Load tweet features from `trump_features.csv` and `joe_features.csv`
2. Create TF-IDF embeddings (5000 features, unigrams + bigrams)
3. Split data into train/validation/test sets (80/5/15 split)
4. Downsample majority classes (keep 20% of class 0 and 1)
5. Train XGBoost models with early stopping
6. Evaluate on test sets
7. Save models and evaluation results

### Training Time

Expected training time: ~10-20 minutes depending on hardware

### Outputs

**Models** (saved to `models/`):
- `trump_xgb_model.joblib` (~50-100 MB)
- `biden_xgb_model.joblib` (~50-100 MB)
- `tfidf_vectorizer.joblib` (~5-10 MB)

**Evaluation Results** (saved to `results/models/`):
- `trump_classification_report.txt` - Precision, recall, F1 scores
- `trump_confusion_matrix.png` - Confusion matrix visualization
- `biden_classification_report.txt` - Precision, recall, F1 scores
- `biden_confusion_matrix.png` - Confusion matrix visualization

### Expected Performance

Based on the notebook results:
- Trump test accuracy: ~52%
- Biden test accuracy: ~50%

## Model Details

### Features

- **TF-IDF Features**: 5000 dimensions
  - Vocabulary from Trump tweets
  - Unigrams and bigrams
  - Min document frequency: 20
  - Max document frequency: 0.1
  - Sublinear TF scaling

- **Numeric Features**: 3 dimensions
  - `user_followers_count` - Number of followers
  - `sentiment` - Sentiment score [-1, 1]
  - `word_count` - Number of words in tweet

### Target Variable

`engagement_bin_numeric` - 5 engagement level classes:
- 0: 0 engagements
- 1: 1-10 engagements
- 2: 11-100 engagements
- 3: 101-1000 engagements
- 4: 1000+ engagements

### Model Hyperparameters

- Objective: `multi:softprob` (multi-class classification)
- Number of classes: 5
- Max estimators: 2000
- Learning rate: 0.05
- Max depth: 8
- Min child weight: 5
- Subsample: 0.8
- Column sample by tree: 0.8
- L2 regularization: 1.0
- Early stopping rounds: 20
- Tree method: `hist` (optimized for large datasets)

### Class Balancing

- Training data downsampled: 80% of classes 0 and 1 removed
- Sample weights: Balanced class weights applied during training

## Loading Pre-trained Models

```python
import joblib

# Load models
trump_model = joblib.load('models/trump_xgb_model.joblib')
biden_model = joblib.load('models/biden_xgb_model.joblib')
tfidf_vectorizer = joblib.load('models/tfidf_vectorizer.joblib')

# Make predictions
# 1. Transform text with TF-IDF
tfidf_features = tfidf_vectorizer.transform(tweets)

# 2. Combine with numeric features (user_followers_count, sentiment, word_count)
from scipy.sparse import hstack
combined_features = hstack([tfidf_features, numeric_features])

# 3. Predict
predictions = trump_model.predict(combined_features)
```

## Notes

- The script maintains the exact same pipeline as the `XGB_baseline.ipynb` notebook
- Validation and test sets maintain the original class distribution
- Only training data is downsampled and weighted
- Random seed (42) ensures reproducibility
