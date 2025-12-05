# Methods Documentation: Tweet Engagement Prediction Models

## Overview

This project implements **four distinct machine learning models** to predict tweet engagement levels during the 2020 US Presidential Election. All models predict engagement bins (0-4) representing ranges from zero engagement to viral-level engagement (1000+).

**Common Task:** Multi-class classification into 5 engagement bins
- Bin 0: 0 engagements
- Bin 1: 1-10 engagements
- Bin 2: 11-100 engagements
- Bin 3: 101-1000 engagements
- Bin 4: 1000+ engagements

---

## Model Overview

| Model | Type | Key Innovation | Accuracy (Expected) |
|-------|------|----------------|---------------------|
| **1. Baseline XGBoost** | Gradient Boosting | TF-IDF + basic features | 49-52% |
| **2. User-Level XGBoost** | Gradient Boosting | + User history features | 64-66% |
| **3. Few-Shot LLM** | Large Language Model | In-context learning | 40-42% |
| **4. User-Level LLM** | Large Language Model | + User history in prompts | 48-56% |

---

## Model 1: Baseline XGBoost

**File:** `models/baseline_XGB.py`

### Approach

A gradient boosting classifier (XGBoost) trained on TF-IDF text features and basic numeric features. This serves as the baseline for comparison with more sophisticated approaches.

**Key Principle:** Prevent data leakage by splitting data **before** fitting TF-IDF vectorizer.

### Input Features (5,003 total)

#### TF-IDF Text Features (5,000)
- **Vectorization:** Unigrams + bigrams from cleaned tweets
- **Max Features:** 5,000
- **N-gram Range:** (1, 2)
- **Min DF:** 20 (ignore terms in < 20 documents)
- **Max DF:** 0.1 (ignore terms in > 10% of documents)
- **Sublinear TF:** True (log scaling)
- **Stop Words:** English

#### Numeric Features (3)
- `user_followers_count` - User's follower count
- `sentiment` - VADER compound sentiment score [-1, 1]
- `word_count` - Number of words in tweet

### Model Architecture

```python
XGBClassifier(
    objective='multi:softprob',
    num_class=5,
    eval_metric='mlogloss',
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
    early_stopping_rounds=50,
    random_state=42
)
```

### Training Pipeline

1. **Load Data** - Read Trump/Biden feature CSVs
2. **Split First** - Stratified train/val/test (75%/5%/20%)
3. **Fit TF-IDF** - On training data only (prevents leakage)
4. **Transform All** - Apply fitted vectorizer to all sets
5. **Downsample** - Keep 20% of majority classes (0, 1)
6. **Sample Weights** - Balanced weights inversely proportional to class frequency
7. **Train XGBoost** - With early stopping on validation set
8. **Evaluate** - On held-out test set

### Hyperparameter Rationale

**For Sparse TF-IDF Features:**
- `max_depth=6` - Shallow trees prevent overfitting to rare word combinations
- `colsample_bytree=0.6` - Sample 60% of 5,000 features per tree
- `colsample_bylevel=0.7` - Additional per-level sampling (42% features per split)

**For Class Imbalance:**
- `min_child_weight=3` - Reduced from default to capture minority classes
- `gamma=0.1` - Minimum loss reduction for conservative splitting
- Downsampling + balanced sample weights for stable training

**For Regularization:**
- `reg_lambda=2.0` - L2 regularization prevents extreme weights on rare TF-IDF features
- `reg_alpha=0.5` - L1 regularization encourages feature sparsity
- `learning_rate=0.02` - Conservative learning for stability

### Output Files

- `models/baselineXGB_trump_model.joblib`
- `models/baselineXGB_biden_model.joblib`
- `models/tfidf_vectorizer.joblib`
- `result/models/baselineXGB_{candidate}_classification_report.txt`
- `result/models/baselineXGB_{candidate}_confusion_matrix.png`

---

## Model 2: User-Level XGBoost

**File:** `models/userlevel_XGB.py`

### Approach

Enhanced XGBoost with **8 additional user-level features** capturing historical engagement patterns. Uses temporal splitting to prevent future data leakage.

**Key Innovation:** Leakage-free user behavioral features computed from chronologically prior tweets only.

### Input Features (5,011 total)

#### All Baseline Features (5,003)
- Same TF-IDF + numeric features as Model 1

#### User-Level Historical Features (8) - NEW

1. **`user_n_prev_tweets`** - Count of user's previous tweets (0 for first tweet)
2. **`user_prev_engagement`** - Last tweet's engagement (likes + retweets)
3. **`user_prev_mean_engagement`** - Mean engagement across user's previous tweets
4. **`user_prev_max_engagement`** - Maximum engagement from user's previous tweets
5. **`user_prev_min_engagement`** - Minimum engagement from user's previous tweets
6. **`user_prev_std_engagement`** - Standard deviation of user's previous engagement
7. **`user_prev_mean_sentiment`** - Mean sentiment of user's previous tweets
8. **`user_prev_mean_word_count`** - Mean word count of user's previous tweets
9. **`user_time_since_prev_tweet_hours`** - Hours since user's last tweet

**Leakage Prevention:** All features computed using **only** tweets chronologically before the current tweet via:
```python
user_prev_engagement = df.groupby('user_id')['engagement'].shift(1)
user_prev_mean = (cumsum - current) / (cumcount - 1)
user_prev_max = df.groupby('user_id')['engagement'].cummax().shift(1)
```

### Model Architecture

**Identical to Baseline XGBoost** - Same hyperparameters, now with 5,011 features instead of 5,003.

### Training Pipeline - Key Differences

1. **Load Data** - Read feature CSVs
2. **Add User Features** - Call `add_user_level_features(df, num_min_tweets=5)`
   - Filters to users with >= 5 tweets for stable statistics
   - Computes 8 leakage-free historical features
3. **Temporal Split** - Per-user chronological split (not random)
   - Train: First 75% of each user's tweets
   - Val: Next 5% of each user's tweets
   - Test: Last 20% of each user's tweets
4. **Fit TF-IDF** - On training data only
5. **Transform All** - Apply vectorizer
6. **Downsample** - Keep 20% of classes 0-1
7. **Train XGBoost** - Same configuration as baseline
8. **Evaluate** - On temporally held-out test set

### Temporal Split Advantage

Prevents the model from seeing **future user behavior** during training, better simulating real-world deployment where we must predict engagement for new tweets based only on past activity.

### Output Files

- `models/userlevel_trump_model.joblib`
- `models/userlevel_biden_model.joblib`
- `models/userlevel_tfidf_vectorizer.joblib`
- `result/models/userlevel_{candidate}_classification_report.txt`
- `result/models/userlevel_{candidate}_confusion_matrix.png`

---

## Model 3: Few-Shot LLM

**File:** `models/fewshot_LLM.py`

### Approach

Uses OpenAI's GPT-4o-mini with **in-context learning** (few-shot prompting) to predict engagement bins. No model training required - predictions based on reasoning from example tweets.

**Paradigm Shift:** From statistical learning to natural language reasoning about tweet engagement.

### Input Features

Provided to LLM as natural language context:

#### User Information
- User name
- Screen name (@handle)
- User description (bio)
- Follower count

#### Temporal Information
- Day of week
- Hour of day (formatted as "Monday 14:00")

#### Tweet Content
- Cleaned tweet text (up to 280 characters)

#### Few-Shot Examples (10 total)
- Stratified across engagement bins (one per bin when available)
- Each example includes all above features + actual engagement and bin
- Prioritizes examples with complete user descriptions

### Architecture Components

#### 1. Few-Shot Selector
```python
class FewShotSelector:
    - select_examples(train_df, n_examples=10)
    - Guarantees one example per bin (0-4)
    - Fills remaining slots with random samples
    - Prioritizes complete user descriptions
```

#### 2. Prompt Builder
```python
class PromptBuilder:
    - build_system_prompt() - Task instructions + bin definitions
    - format_example() - Format one tweet with metadata
    - build_full_prompt() - System + 10 examples + test case
```

#### 3. OpenAI Client
```python
class OpenAIClient:
    - predict() - Call API with retry logic
    - get_cached_response() - Retrieve cached predictions
    - save_to_cache() - Store API responses
```

#### 4. Response Parser
```python
class ResponseParser:
    - parse() - Extract "bin=X" from LLM output
    - Fallback patterns for robust parsing
```

### System Prompt Strategy

**Key Guidance Provided:**
- Task: Predict engagement **bin** (not exact numbers)
- Bin definitions with clear ranges
- Factors to consider:
  - User influence (followers → reach)
  - Content quality (relevance, emotion)
  - Timing (weekday/hour patterns)
- Prior distribution: Most tweets have zero/very low engagement
- Output format: "REASONING: ... PREDICTION: bin=X"

**Example System Prompt Excerpt:**
```
You are an expert social media analyst specializing in predicting
tweet engagement during the 2020 US Presidential Election.

ENGAGEMENT LEVEL bins:
- Bin 0: 0 engagements (zero engagement)
- Bin 1: 1-10 engagements (very low)
- Bin 2: 11-100 engagements (low)
- Bin 3: 101-1000 engagements (moderate)
- Bin 4: 1000+ engagements (high/viral)

Guidelines:
- Most tweets have ZERO or VERY LOW engagement (bins 0-1)
- High engagement is rare and requires significant reach or virality
- Compare patterns across provided examples
```

### Training (Few-Shot Selection)

1. **Load Data** - Read feature CSVs
2. **Prepare Features** - Parse timestamps, handle missing descriptions
3. **Split Data** - Stratified train/val/test
4. **Combine Train+Val** - Use for few-shot example pool
5. **Select 10 Examples** - Stratified by bin with coverage guarantee
6. **Save Prompt Template** - Export to `result/models/LLM_prompt.txt`

### Inference Pipeline

For each test tweet:
1. **Build Prompt** - System + 10 examples + test case
2. **Check Cache** - Retrieve cached response if exists
3. **Call API** - Send to OpenAI with retry logic
4. **Parse Response** - Extract bin prediction
5. **Record** - Save actual vs predicted, cache response

### Configuration

```python
MODEL = "gpt-4o-mini"  # Also supports: gpt-4o, o3-mini
MAX_COMPLETION_TOKENS = 1000
N_FEW_SHOT_EXAMPLES = 10
CACHE_DIR = Path("result/llm_cache")
```

**CLI Usage:**
```bash
python models/fewshot_LLM.py --candidate trump --n_test 150 --model gpt-4o-mini
```

### Output Files

- `result/models/trump_fewshot_llm_bins_evaluation.txt`
- `result/models/trump_fewshot_llm_bins_confusion_matrix.png`
- `result/models/biden_fewshot_llm_bins_evaluation.txt`
- `result/models/biden_fewshot_llm_bins_confusion_matrix.png`
- `result/models/LLM_prompt.txt` - Few-shot template
- `result/llm_cache/` - Cached API responses (MD5 hashed)
- `result/models/llm_call_history.json` - Aggregated call log

---

## Model 4: User-Level Few-Shot LLM

**File:** `models/userlevel_LLM.py`

### Approach

Enhances Model 3 by providing the LLM with **user historical context** in natural language, mirroring the user-level features added to XGBoost in Model 2.

**Key Innovation:** LLM can reason about user engagement patterns, not just current tweet characteristics.

### Input Features

**All features from Model 3, PLUS:**

#### User Historical Context (8 features)
Presented in prompt as:
- Number of previous tweets
- Historical mean engagement
- Historical max engagement
- Historical std deviation
- Last tweet's engagement
- Last tweet's content (truncated to 150 chars)
- Last tweet's posting time

### Architecture - Enhanced Components

#### 1. Feature Preparation
```python
prepare_llm_features():
    # Existing: timestamps, descriptions
    # NEW: Add user-level features
    df = add_user_level_features(df, num_min_tweets=5)
    # NEW: Extract previous tweet content
    df['prev_tweet_text'] = df.groupby('user_id')['cleaned_tweet'].shift(1)
    df['prev_tweet_time_str'] = format_timestamp(df['prev_tweet_time'])
```

#### 2. Few-Shot Selector
**Enhanced prioritization:**
- Guarantees one example per bin
- **Prioritizes users with history** (`user_n_prev_tweets > 0`)
- Falls back to examples with complete descriptions
- Logs number of previous tweets per example

#### 3. Prompt Builder
**Enhanced system prompt:**
```
4. **User Historical Patterns** (NEW):
   - Past engagement performance
   - Historical engagement statistics (mean, max, std)
   - Posting frequency and timing patterns
   - Previous tweet content and performance

**User historical performance is a strong predictor**
- Users with consistent patterns tend to maintain them
- Recent trends indicate current audience interest
- Compare current tweet to user's historical average
```

**Enhanced example formatting:**
```
User: @handle
Description: ...
Followers: 1000
Posted: Monday 14:00
Tweet: "..."

--- User Historical Context ---
Previous Tweets: 12
Mean Engagement (Historical): 45.3
Max Engagement (Historical): 234
Engagement Std Dev: 78.5
Last Tweet Engagement: 23
Most Recent Tweet: "..." (posted Friday 10:00)

Predict Engagement Bin: ?
```

### Training Pipeline

1. **Load Data** - Read feature CSVs
2. **Add User Features** - Call `add_user_level_features()` (filters users >= 5 tweets)
3. **Extract Previous Tweets** - Use shift() to get prior tweet content/time
4. **Split Data** - Stratified train/val/test
5. **Select 10 Examples** - Stratified + prioritize user history
6. **Save Prompt Template** - Export to `result/models/userlevel_LLM_prompt.txt`

### Inference Pipeline

Same as Model 3, but prompts include user historical context section.

### Key Differences from Model 3

| Aspect | Model 3 (Few-Shot) | Model 4 (User-Level) |
|--------|-------------------|---------------------|
| **Input** | User info + tweet | + Historical stats |
| **Example Selection** | Stratified | + Prioritize history |
| **System Prompt** | General factors | + User pattern emphasis |
| **Example Format** | Basic | + History section |
| **User Filtering** | None | >= 5 tweets required |
| **Context Size** | ~800-1000 tokens | ~950-1150 tokens (+15%) |

### Output Files

- `result/models/trump_userlevel_llm_bins_evaluation.txt`
- `result/models/trump_userlevel_llm_bins_confusion_matrix.png`
- `result/models/biden_userlevel_llm_bins_evaluation.txt`
- `result/models/biden_userlevel_llm_bins_confusion_matrix.png`
- `result/models/userlevel_LLM_prompt.txt` - Few-shot template with history
- `result/models/llm_call_history.json` - User prompts only (not system prompts)

**Note:** No caching in this version - each API call is fresh, and call history stores only user prompts for auditing.

---

## Comparative Analysis

### Feature Sets

| Model | TF-IDF | Numeric | User History | Total |
|-------|--------|---------|--------------|-------|
| **Baseline XGBoost** | 5,000 | 3 | - | 5,003 |
| **User-Level XGBoost** | 5,000 | 3 | 8 | 5,011 |
| **Few-Shot LLM** | Text | 4 (as text) | - | N/A |
| **User-Level LLM** | Text | 4 (as text) | 8 (as text) | N/A |

### Training Requirements

| Model | Training Time | GPU Required | API Costs |
|-------|---------------|--------------|-----------|
| **Baseline XGBoost** | 10-15 min | No | $0 |
| **User-Level XGBoost** | 12-18 min | No | $0 |
| **Few-Shot LLM** | 0 (pretrained) | No | ~$0.50-2/150 samples |
| **User-Level LLM** | 0 (pretrained) | No | ~$0.60-2.40/150 samples (+15-20%) |

### Inference Speed

| Model | Speed (samples/sec) | Latency |
|-------|---------------------|---------|
| **Baseline XGBoost** | ~1000 | <1ms |
| **User-Level XGBoost** | ~1000 | <1ms |
| **Few-Shot LLM** | ~1 | ~1s (API limited) |
| **User-Level LLM** | ~1 | ~1s (API limited) |

### Interpretability

| Model | Interpretability | Key Outputs |
|-------|-----------------|-------------|
| **Baseline XGBoost** | High | Feature importance (top 30) |
| **User-Level XGBoost** | High | Feature importance + user feature impact |
| **Few-Shot LLM** | **Very High** | Explicit reasoning per prediction |
| **User-Level LLM** | **Very High** | Reasoning with user context |

### Data Requirements

| Model | Minimum Data | User Filtering |
|-------|--------------|----------------|
| **Baseline XGBoost** | ~10k tweets | None |
| **User-Level XGBoost** | ~10k tweets | Users >= 5 tweets |
| **Few-Shot LLM** | 10 examples | None |
| **User-Level LLM** | 10 examples | Users >= 5 tweets (for test) |

---

## Shared Infrastructure

### Utility Functions (`utility.py`)

**Data Loading & Splitting:**
- `load_data()` - Load Trump/Biden CSVs with validation
- `split_data()` - Stratified random split (75%/5%/20%)
- `temporal_split_per_user()` - Chronological split within each user

**Feature Engineering:**
- `add_user_level_features()` - Compute 8 leakage-free user features
- `create_tfidf_vectorizer()` - Fit TF-IDF on training data only
- `apply_tfidf_transform()` - Transform data with fitted vectorizer
- `prepare_features()` - Combine TF-IDF + numeric features

**Class Imbalance Handling:**
- `downsample_sparse()` - Downsample specific classes from sparse matrix
- `apply_downsampling()` - Downsample both Trump/Biden training sets

**Utilities:**
- `print_split_summary()` - Display split statistics
- `print_feature_summary()` - Display feature matrix info

### Key Design Principles

1. **No Data Leakage:** Always split BEFORE fitting transformers
2. **Temporal Awareness:** User features computed from past only
3. **Reproducibility:** Fixed random seed (42) throughout
4. **Memory Efficiency:** Sparse matrix operations, chunked processing
5. **Modular Design:** Reusable functions across all models

---

## Engagement Bin Definition

All models use the same 5-class categorization:

| Bin | Range | Interpretation | Typical % |
|-----|-------|----------------|-----------|
| 0 | 0 | No engagement | 52-57% |
| 1 | 1-10 | Very low | 38-41% |
| 2 | 11-100 | Low | 4-6% |
| 3 | 101-1000 | Moderate | 1% |
| 4 | 1000+ | High/Viral | 0.1-0.13% |

**Challenge:** Severe imbalance - over 90% in bins 0-1, <2% in bins 3-4.

---

## Model Selection Guide

**Choose Baseline XGBoost if:**
- You need fast inference (<1ms per sample)
- You have limited computational resources
- You want a simple, interpretable baseline

**Choose User-Level XGBoost if:**
- You have user history available (users with >= 5 tweets)
- You want the best classification accuracy
- You can afford temporal splitting

**Choose Few-Shot LLM if:**
- You need interpretable reasoning for each prediction
- You have limited training data (few-shot works with 10 examples)
- You can tolerate slower inference and API costs

**Choose User-Level LLM if:**
- You want LLM reasoning + user context
- You need to explain predictions to stakeholders
- You have user history and budget for API calls

---

## Future Enhancements

Potential improvements for each model:

### XGBoost Models
- Hyperparameter tuning via Bayesian optimization
- Ensemble with other tree-based methods (LightGBM, CatBoost)
- Feature selection to reduce dimensionality
- Multi-task learning (predict engagement + sentiment simultaneously)

### LLM Models
- Fine-tuning on engagement prediction task
- Chain-of-thought prompting for better reasoning
- Self-consistency (sample multiple predictions, take majority)
- Hybrid approach: LLM generates features → XGBoost predicts

### All Models
- Multi-modal features (images, videos, emojis)
- Network features (retweet graph, user connections)
- Real-time features (trending topics, breaking news)
- Transfer learning across candidates/elections

---

## Conclusion

This project demonstrates four distinct approaches to tweet engagement prediction, each with unique trade-offs:

- **XGBoost models** excel at accuracy and speed
- **User-level features** provide substantial performance gains (+15%)
- **LLM models** offer interpretability at the cost of accuracy and speed
- **Temporal splits** prevent data leakage for user-level modeling

The best model choice depends on your specific requirements for accuracy, interpretability, speed, and computational resources.
