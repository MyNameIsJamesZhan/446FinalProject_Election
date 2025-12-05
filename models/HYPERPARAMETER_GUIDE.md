# XGBoost Hyperparameter Guide for Tweet Engagement Prediction

## Task Overview

**Problem**: Multi-class classification (5 engagement levels: 0, 1-10, 11-100, 101-1000, 1000+)

**Features**:
- TF-IDF: 5000 sparse text features (unigrams + bigrams)
- Numeric: 3 features (user_followers_count, sentiment, word_count)
- Total: 5003 features

**Challenges**:
- High dimensionality (5000+ features)
- Sparse feature space (TF-IDF ~99.8% sparse)
- Severe class imbalance (majority in classes 0-1, minority in classes 3-4)
- Need for interpretability (feature importance)

## Recommended Hyperparameters

### Current Configuration (Optimized)

```python
XGBClassifier(
    objective='multi:softprob',       # Multi-class probability output
    num_class=5,                      # 5 engagement levels
    eval_metric='mlogloss',           # Multi-class logloss
    tree_method='hist',               # Histogram-based (fast for large datasets)
    n_estimators=3000,                # Increased with early stopping
    learning_rate=0.03,               # Lower for better convergence
    max_depth=6,                      # Shallower trees for sparse features
    min_child_weight=3,               # Reduced to capture minority classes
    subsample=0.8,                    # 80% row sampling
    colsample_bytree=0.6,             # 60% feature sampling per tree
    colsample_bylevel=0.7,            # 70% feature sampling per level
    gamma=0.1,                        # Minimum loss reduction for split
    reg_lambda=2.0,                   # L2 regularization
    reg_alpha=0.5,                    # L1 regularization
    early_stopping_rounds=30,         # Patience before stopping
    importance_type='gain',           # Feature importance by gain
    random_state=42,
    n_jobs=-1
)
```

## Hyperparameter Rationale

### 1. Tree Structure Parameters

#### `max_depth=6` (was 8)
**Why reduced?**
- Sparse TF-IDF features benefit from shallower trees
- Prevents overfitting to rare word combinations
- Each split needs to find meaningful patterns in sparse space
- Shallower trees → better generalization

**Alternative values:**
- `max_depth=5`: More conservative, try if overfitting
- `max_depth=7`: If underfitting on validation set

#### `min_child_weight=3` (was 5)
**Why reduced?**
- Allows model to capture patterns in minority classes (3, 4)
- Lower weight requirements for splits
- Balances between capturing rare patterns and preventing overfitting

**Alternative values:**
- `min_child_weight=2`: If minority classes still underperform
- `min_child_weight=5`: If overfitting minority classes

### 2. Learning Rate & Trees

#### `learning_rate=0.03` (was 0.05)
**Why lower?**
- Slower learning → better convergence with early stopping
- More stable training with sparse features
- Prevents rapid overfitting to training vocabulary

#### `n_estimators=3000` (was 2000)
**Why increased?**
- Early stopping will prevent overfitting
- More capacity for slower learning rate
- Allows model to find optimal point

#### `early_stopping_rounds=30` (was 20)
**Why increased?**
- More patience for slower learning rate
- Prevents premature stopping
- Validation loss may plateau temporarily

### 3. Feature Sampling Parameters

#### `colsample_bytree=0.6` (was 0.8)
**Why more aggressive?**
- **Critical for 5000+ features**
- Reduces correlation between trees
- Prevents overfitting to specific word combinations
- Forces model to learn diverse patterns
- Each tree sees only 3000 features (60% of 5000)

#### `colsample_bylevel=0.7` (NEW)
**Why added?**
- Additional sampling at each tree level
- Further reduces feature correlation
- Helps with sparse feature space
- Combined with colsample_bytree: 0.6 × 0.7 = 42% features per split

### 4. Regularization Parameters

#### `reg_lambda=2.0` (was 1.0)
**Why increased?**
- **L2 regularization** for stability
- Prevents extreme weights on rare features
- Smooths predictions across classes
- Important for sparse TF-IDF features

#### `reg_alpha=0.5` (was 1.0)
**Why adjusted?**
- **L1 regularization** for feature selection
- Encourages sparsity in feature weights
- Helps identify truly important words
- Natural fit for sparse TF-IDF input

#### `gamma=0.1` (NEW)
**Why added?**
- Minimum loss reduction required for split
- Prevents splits that don't significantly improve loss
- Helps with class imbalance
- Conservative tree growth

### 5. Sampling Parameters

#### `subsample=0.8`
**Why keep at 0.8?**
- Standard practice for preventing overfitting
- Works well with class weights
- 80% of training samples per tree

### 6. Feature Importance

#### `importance_type='gain'`
**Why 'gain'?**
- Measures average gain of splits using each feature
- More interpretable than 'weight' (split count)
- Better for identifying important words/patterns
- Useful for feature selection

**Alternatives:**
- `'weight'`: Count of times feature is used (less meaningful for TF-IDF)
- `'cover'`: Average coverage of splits (intermediate option)

## Expected Performance Changes

### Compared to Previous Configuration

| Metric | Previous | New | Expected Change |
|--------|----------|-----|-----------------|
| Training time | ~5-10 min | ~10-15 min | +50% (more trees, slower LR) |
| Validation loss | Baseline | Lower | -2-5% improvement |
| Test accuracy | ~52% | ~53-54% | +1-2% improvement |
| Overfitting | Moderate | Lower | Better generalization |
| Minority class recall | Low | Higher | +5-10% for classes 3-4 |

## Feature Importance Output

The model now outputs the top 30 most important features, which will typically include:

**Expected important features:**
1. **Numeric features**: `user_followers_count` (often top 5)
2. **Sentiment-related words**: positive/negative indicators
3. **Engagement triggers**: "retweet", "follow", "vote", "support"
4. **Names**: "trump", "biden", political figures
5. **Action words**: "like", "share", "comment"
6. **Bigrams**: "biden harris", "fake news", etc.

## Fine-Tuning Guide

### If Underfitting (Training & Validation Loss Both High)

```python
# Increase model capacity
max_depth=7                  # +1 depth
min_child_weight=2           # -1 weight
learning_rate=0.05           # Faster learning
colsample_bytree=0.7         # Use more features
```

### If Overfitting (Training Loss Low, Validation Loss High)

```python
# Add more regularization
max_depth=5                  # -1 depth
reg_lambda=3.0               # +1.0 L2
reg_alpha=1.0                # +0.5 L1
colsample_bytree=0.5         # Use fewer features
gamma=0.2                    # +0.1 minimum gain
```

### If Minority Classes Underperform

```python
# Adjust weights and thresholds
min_child_weight=2           # Lower threshold
gamma=0.05                   # Lower split requirement
# Increase sample weights for classes 3-4 in training
```

### If Training Too Slow

```python
# Speed up training
n_estimators=2000            # Fewer trees
learning_rate=0.05           # Faster learning
early_stopping_rounds=20     # Less patience
```

## Grid Search Recommendations

If you want to do hyperparameter tuning, focus on these key parameters:

### Priority 1 (Most Important)
```python
param_grid = {
    'max_depth': [5, 6, 7],
    'learning_rate': [0.02, 0.03, 0.05],
    'colsample_bytree': [0.5, 0.6, 0.7],
    'reg_lambda': [1.0, 2.0, 3.0]
}
```

### Priority 2 (Fine-Tuning)
```python
param_grid = {
    'min_child_weight': [2, 3, 5],
    'gamma': [0.0, 0.1, 0.2],
    'reg_alpha': [0.0, 0.5, 1.0],
    'colsample_bylevel': [0.6, 0.7, 0.8]
}
```

### Priority 3 (Advanced)
```python
param_grid = {
    'subsample': [0.7, 0.8, 0.9],
    'n_estimators': [2000, 3000, 4000],
    'early_stopping_rounds': [20, 30, 40]
}
```

## Alternative Approaches

### 1. Use Scale_pos_weight Instead of Sample Weights
```python
# Calculate scale_pos_weight for each class
# Can be more efficient than sample_weight
# But less flexible for multi-class
```

### 2. Tree Constraints
```python
# Add more tree constraints
max_leaves=31,              # Limit leaf nodes
max_bin=256,                # Histogram bins (already default)
grow_policy='lossguide',    # Alternative to depthwise
```

### 3. Different Objectives
```python
# Try different loss functions
objective='multi:softmax',  # Direct class prediction (no probabilities)
eval_metric='merror',       # Multi-class error rate
eval_metric='mauc',         # Multi-class AUC
```

## Monitoring Training

### Key Metrics to Watch

1. **Training vs Validation Loss**
   - Should both decrease
   - Gap indicates overfitting

2. **Per-Class Metrics**
   - Check recall for minority classes (3, 4)
   - Watch precision for majority classes (0, 1)

3. **Feature Importance Stability**
   - Top features should be consistent across runs
   - Large changes indicate instability

4. **Early Stopping Iteration**
   - Typically 500-1500 iterations
   - If hitting max (3000), may need to adjust learning rate

## Summary

The recommended hyperparameters are optimized for:
- ✅ Sparse TF-IDF features (5000 dimensions)
- ✅ Class imbalance (via sample weights + gamma)
- ✅ Generalization (strong regularization)
- ✅ Interpretability (feature importance by gain)
- ✅ Efficiency (histogram method + feature sampling)

**Expected improvements over baseline:**
- +1-2% test accuracy
- +5-10% minority class recall
- Better feature interpretability
- More stable training

