# Refactoring Notes: baseline_XGB.py

## Date: 2025-12-04

## Summary of Changes

This refactoring addresses **data leakage** in the original ML pipeline and improves code modularity.

## Critical Issue Fixed: Data Leakage

### Problem
The original `baseline_XGB.py` fitted the TF-IDF vectorizer on the ENTIRE dataset before splitting into train/val/test sets. This caused data leakage because:

1. TF-IDF vocabulary was learned from ALL data (including test set)
2. The model had indirect knowledge of test set vocabulary during training
3. Test accuracy was artificially inflated

### Solution
**New correct pipeline order:**
1. Load raw data
2. **Split into train/val/test FIRST** ← Critical change
3. Fit TF-IDF on TRAINING data only
4. Transform val/test using the fitted vectorizer
5. Train models
6. Evaluate on test set

## Files Created/Modified

### New File: `models/utility.py`
Reusable utility functions extracted from `baseline_XGB.py`:

- `load_data(trump_path, joe_path)` - Load CSV files
- `split_data(df, test_size, val_size, random_state)` - Stratified train/val/test split
- `create_tfidf_vectorizer(train_tweets, max_features)` - Fit TF-IDF on training data only
- `apply_tfidf_transform(vectorizer, tweets, dataset_name)` - Transform tweets with fitted vectorizer
- `prepare_features(df, tfidf_matrix, numeric_cols)` - Combine TF-IDF + numeric features
- `print_split_summary(...)` - Display split statistics
- `print_feature_summary(...)` - Display feature matrix info

### Modified File: `models/baseline_XGB.py`
**Changes:**
1. Import utility functions instead of defining them locally
2. Removed functions now in `utility.py`:
   - `load_data()`
   - `create_tfidf_features()`
   - `prepare_features()`
   - `split_train_test()`
   - `split_train_val()`
   - `combine_features()`

3. **Rewrote `main()` function** with correct pipeline order:
   ```python
   # OLD (incorrect - data leakage):
   load_data() → fit TF-IDF on ALL data → split train/test → train

   # NEW (correct - no data leakage):
   load_data() → split train/val/test → fit TF-IDF on train only → transform val/test → train
   ```

4. Kept model training, evaluation, and saving functions in `baseline_XGB.py`:
   - `downsample_sparse()`
   - `apply_downsampling()`
   - `compute_sample_weights()`
   - `train_xgboost_model()`
   - `evaluate_model()`
   - `plot_confusion_matrix()`
   - `save_evaluation_results()`
   - `save_models()`

## Expected Impact

### Performance
- **Test accuracy may decrease by 1-2%**
- This is EXPECTED and CORRECT
- The decrease reflects true generalization without data leakage
- The notebook's higher accuracy was artificially inflated

### Benefits
1. ✅ **No data leakage** - TF-IDF vocabulary from training data only
2. ✅ **True generalization** - Test metrics reflect real-world performance
3. ✅ **Modular code** - Reusable functions in `utility.py`
4. ✅ **Correct ML pipeline** - Industry best practices followed
5. ✅ **Better maintainability** - Clear separation of concerns

## How to Use

### Training Models
```bash
conda activate py312
cd /Users/jameszhan/Projects/MATH446/US_Election_2020
python models/baseline_XGB.py
```

### Using Utility Functions in Other Scripts
```python
from models.utility import (
    load_data,
    split_data,
    create_tfidf_vectorizer,
    apply_tfidf_transform,
    prepare_features
)

# Load data
trump_df, joe_df = load_data('dataset/trump_features.csv', 'dataset/joe_features.csv')

# Split FIRST (no data leakage)
train_df, val_df, test_df = split_data(trump_df)

# Fit TF-IDF on training only
vectorizer = create_tfidf_vectorizer(train_df['cleaned_tweet'])

# Transform all sets
train_tfidf = apply_tfidf_transform(vectorizer, train_df['cleaned_tweet'])
val_tfidf = apply_tfidf_transform(vectorizer, val_df['cleaned_tweet'])
test_tfidf = apply_tfidf_transform(vectorizer, test_df['cleaned_tweet'])

# Prepare features
X_train, y_train = prepare_features(train_df, train_tfidf, ['user_followers_count', 'sentiment', 'word_count'])
```

## Output Files

**Models** (saved to `models/`):
- `trump_xgb_model.joblib`
- `biden_xgb_model.joblib`
- `tfidf_vectorizer.joblib`

**Evaluation Results** (saved to `result/models/`):
- `trump_classification_report.txt`
- `trump_confusion_matrix.png`
- `biden_classification_report.txt`
- `biden_confusion_matrix.png`

## Testing

Both scripts compile without errors:
```bash
cd models
python -m py_compile baseline_XGB.py utility.py
# ✓ Both scripts compile successfully
```

## Notes for Future Development

1. The `utility.py` module can be used for other ML experiments
2. Consider adding more utility functions for common operations
3. The same pattern (split FIRST, then fit transformations) should be used for all future models
4. Any preprocessing that "learns" from data (StandardScaler, PCA, etc.) must follow this pattern

## References

- Original notebook: `XGB_baseline.ipynb`
- Plan document: `~/.claude/plans/structured-swimming-ullman.md`
- Issue: Data leakage from fitting TF-IDF on full dataset before splitting
