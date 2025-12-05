# Dataset Documentation: 2020 US Presidential Election Twitter Data

## Overview

This project analyzes Twitter data related to the 2020 United States Presidential Election, focusing on tweets about **Donald Trump** and **Joe Biden**. The dataset contains tweets collected during the election period, enriched with sentiment analysis, engagement metrics, and user information.

## Dataset Summary

| Candidate | Raw Tweets | Final Tweets | Time Period | Source |
|-----------|------------|--------------|-------------|--------|
| **Trump** | 1,630,827 | 582,123 | 2020 Election Period | Twitter API |
| **Biden** | 1,295,931 | 468,044 | 2020 Election Period | Twitter API |

**Total Dataset Size:** 1,050,167 processed tweets across both candidates

---

## Data Files

### Raw Cleaned Data
Located in `dataset/` directory:

- **trump_cleaned.csv** (1,630,827 rows)
- **joe_cleaned.csv** (1,295,931 rows)

### Feature-Engineered Data
- **trump_features.csv** (582,123 tweets)
- **joe_features.csv** / **biden_features.csv** (468,044 tweets)

---

## Data Schema

### Original Columns (Before Feature Engineering)

#### Tweet Metadata
- `tweet_id` - Unique identifier for each tweet
- `created_at` - Timestamp when tweet was posted
- `tweet` - Original raw tweet text
- `cleaned_tweet` - Preprocessed tweet text (lowercase, URLs removed)
- `source` - Platform/app used to post tweet (removed during preprocessing)

#### Engagement Metrics
- `likes` - Number of likes received
- `retweet_count` - Number of retweets received
- `engagement` - **Computed:** Total engagement = likes + retweet_count

#### User Information
- `user_id` - Unique user identifier
- `user_name` - Display name
- `user_screen_name` - Twitter handle (@username)
- `user_description` - User bio/description
- `user_join_date` - When user created their account
- `user_followers_count` - Number of followers

#### Geographic Data (Removed)
- `user_location`, `lat`, `long`, `city`, `country`, `continent`, `state`, `state_code`
- **Note:** Removed during preprocessing due to sparsity

#### Collection Metadata
- `collected_at` - Timestamp when tweet was collected

---

### Engineered Features

#### 1. Text Features

**`cleaned_tweet`**
- Preprocessed version of original tweet
- Processing steps:
  - Convert to lowercase
  - Remove URLs
  - Remove special characters (preserve @ mentions and #hashtags)
  - Remove excessive whitespace

**`word_count`**
- Number of tokens in cleaned tweet
- Used to filter very short tweets (< 5 words removed)

**`tfidf_keywords`**
- Top-5 TF-IDF weighted keywords per tweet
- Stored as list: `['keyword1', 'keyword2', ...]`

**`tfidf_scores`**
- Corresponding TF-IDF scores for keywords
- Stored as list: `[score1, score2, ...]`

**`tfidf_keywords_str`**
- Keywords as comma-separated string for easier viewing

#### 2. Sentiment Features

**`sentiment`**
- Compound sentiment score from VADER (Valence Aware Dictionary and sEntiment Reasoner)
- Range: [-1.0, 1.0]
  - -1.0 = Most negative
  - 0.0 = Neutral
  - +1.0 = Most positive
- Computation: Uses VADER's compound score which aggregates positive, neutral, and negative scores

#### 3. Engagement Features

**`engagement`**
- Total engagement = `likes + retweet_count`
- Continuous variable representing overall tweet popularity

**`engagement_bin`**
- Categorical binning of engagement levels
- Categories: `['0', '1-10', '11-100', '101-1000', '1000+']`

**`engagement_bin_numeric`**
- Numeric version of engagement bins for modeling
- Values: `[0, 1, 2, 3, 4]`

| Bin | Label | Range | Description |
|-----|-------|-------|-------------|
| 0 | '0' | 0 | No engagement |
| 1 | '1-10' | 1-10 | Very low engagement |
| 2 | '11-100' | 11-100 | Low engagement |
| 3 | '101-1000' | 101-1000 | Moderate engagement |
| 4 | '1000+' | 1000+ | High/viral engagement |

---

## Exploratory Data Analysis (EDA)

### Dataset Statistics

#### Trump Tweets
| Metric | Value |
|--------|-------|
| **Total Tweets** | 582,123 |
| **Mean Engagement** | 8.27 |
| **Median Engagement** | 0 |
| **Mean Sentiment** | -0.0024 (nearly neutral) |
| **Median Sentiment** | 0.0 |
| **Mean Word Count** | 20.01 words |
| **Median Word Count** | 17 words |
| **Zero Likes %** | 58.99% |

#### Biden Tweets
| Metric | Value |
|--------|-------|
| **Total Tweets** | 468,044 |
| **Mean Engagement** | 12.63 |
| **Median Engagement** | 0 |
| **Mean Sentiment** | 0.1138 (slightly positive) |
| **Median Sentiment** | 0.0 |
| **Mean Word Count** | 18.70 words |
| **Median Word Count** | 15 words |
| **Zero Likes %** | 54.37% |

**Key Observation:** Biden tweets show slightly higher average engagement (12.63 vs 8.27) and more positive sentiment (0.11 vs -0.002).

---

### Engagement Distribution

Severe class imbalance across both candidates:

#### Trump Engagement Bins
| Bin | Label | Count | Percentage |
|-----|-------|-------|------------|
| 0 | 0 | ~329,897 | 56.67% |
| 1 | 1-10 | ~221,893 | 38.12% |
| 2 | 11-100 | ~25,031 | 4.30% |
| 3 | 101-1000 | ~4,716 | 0.81% |
| 4 | 1000+ | ~582 | 0.10% |

#### Biden Engagement Bins
| Bin | Label | Count | Percentage |
|-----|-------|-------|------------|
| 0 | 0 | ~244,774 | 52.29% |
| 1 | 1-10 | ~191,815 | 40.98% |
| 2 | 11-100 | ~25,840 | 5.52% |
| 3 | 101-1000 | ~5,008 | 1.07% |
| 4 | 1000+ | ~609 | 0.13% |

**Challenge:** Over 90% of tweets fall in bins 0-1, while high-engagement tweets (bins 3-4) are extremely rare (<2%).

---

### Sentiment Distribution

#### Trump Tweets
- Mean: -0.0024 (nearly neutral, slight negative skew)
- Median: 0.0
- Standard Deviation: ~0.45
- Near-zero sentiment (|sentiment| < 0.05): ~32%
- Neutral range (|sentiment| < 0.1): ~45%

#### Biden Tweets
- Mean: 0.1138 (slightly positive)
- Median: 0.0
- Standard Deviation: ~0.48
- Near-zero sentiment (|sentiment| < 0.05): ~28%
- Neutral range (|sentiment| < 0.1): ~42%

**Insight:** Both candidates show predominantly neutral sentiment, with Biden tweets skewing slightly more positive.

---

### Correlation Analysis

Correlations between engagement and other features:

#### Trump Dataset
| Feature | Correlation with Engagement |
|---------|---------------------------|
| `word_count` | 0.0077 (minimal) |
| `sentiment` | 0.0020 (minimal) |
| `user_followers_count` | 0.0689 (weak positive) |

#### Biden Dataset
| Feature | Correlation with Engagement |
|---------|---------------------------|
| `word_count` | 0.0106 (minimal) |
| `sentiment` | 0.0042 (minimal) |
| `user_followers_count` | **0.3126** (moderate positive) |

**Key Finding:** For Biden tweets, follower count shows moderate correlation with engagement (0.31), much stronger than Trump tweets (0.07). This suggests Biden engagement is more influenced by user reach.

---

### TF-IDF Keyword Analysis

#### Top Keywords by Candidate

**Trump Top Keywords:**
- win, america, votes, going, time, donald, supporters, great, news, president

**Biden Top Keywords:**
- win, america, joe biden, votes, wins, people, congratulations, president, kamala, harris

**Common Themes:** Election outcome ("win", "votes"), national identity ("america"), candidate names

#### High-Engagement Keyword Enrichment

Keywords that appear disproportionately in high-engagement tweets:

**Trump Enrichment:**
- "great news" (4.94× over-represented)
- "subscribe" (3.66×)
- "cartoon" (3.32×)

**Biden Enrichment:**
- "follow live" (10.45× over-represented)
- "yesterday win" (7.08×)
- "live updates" (4.07×)

**Insight:** High-engagement Biden tweets often contain real-time updates and news tracking, while Trump tweets focus on self-promotion and multimedia content.

---

### Word Count Distribution

| Candidate | Mean | Median | Min | Max | Std Dev |
|-----------|------|--------|-----|-----|---------|
| **Trump** | 20.01 | 17 | 5 | ~200+ | ~12.5 |
| **Biden** | 18.70 | 15 | 5 | ~200+ | ~11.8 |

**Note:** Minimum of 5 words enforced during preprocessing to filter out very short/low-quality tweets.

---

### Follower Count Distribution

Both datasets show heavy right-skewed distributions (log-normal):

- **Trump:** Median ~500 followers, mean ~8,000 followers
- **Biden:** Median ~450 followers, mean ~12,000 followers
- **Geographic coverage:** 49-61% of tweets include location data

---

## Data Quality & Preprocessing

### Filtering Criteria

1. **Minimum word count:** < 5 words removed
2. **Duplicates:** Removed based on tweet_id
3. **Language:** Non-English tweets removed
4. **Geographic sparsity:** Location columns dropped (high missing rate)

### Retention Rates

- **Trump:** 582,123 / 1,630,827 = 35.7% retained
- **Biden:** 468,044 / 1,295,931 = 36.1% retained

**Reason for Loss:** Short tweets (< 5 words), duplicates, non-English content, missing critical fields

---

### Data Challenges

1. **Severe Class Imbalance**
   - 90%+ of tweets in low-engagement bins (0-1)
   - High-engagement tweets (bins 3-4) < 2%
   - **Mitigation:** Downsampling majority classes, balanced sample weights

2. **Sentiment Neutrality**
   - 42-45% of tweets have near-zero sentiment (|s| < 0.1)
   - VADER may struggle with political/sarcastic language
   - **Impact:** Sentiment is weak predictor of engagement

3. **Weak Feature Correlations**
   - Word count, sentiment show minimal correlation with engagement
   - Follower count moderately predictive only for Biden
   - **Implication:** Text-based features (TF-IDF) likely most informative

4. **Extreme Skewness**
   - Engagement distribution heavily right-skewed
   - Mean >> median for all metrics
   - **Solution:** Binning into categories for classification task

---

## Train/Validation/Test Splits

### Standard Split (Used by Baseline Models)
- **Training:** 75% of data
- **Validation:** 5% of data
- **Test:** 20% of data
- **Method:** Stratified random split (preserves class distribution)
- **Random Seed:** 42 (for reproducibility)

### Temporal Split (Used by User-Level Models)
- **Training:** First 75% of each user's tweets (chronologically)
- **Validation:** Next 5% of each user's tweets
- **Test:** Last 20% of each user's tweets
- **Method:** Per-user temporal ordering
- **Advantage:** Prevents temporal data leakage, simulates real-world deployment

---

## Visualizations

The EDA pipeline generated 11 visualizations (located in `result/EDA/`):

1. **Sentiment Distribution** - Histograms for Trump/Biden
2. **Engagement Distribution** - Bar charts showing bin counts
3. **Follower Count Distribution** - Log-scale histograms
4. **Word Count Distribution** - Tweet length patterns
5. **Correlation Heatmaps** - Feature relationships
6. **Top 20 Keywords (Trump)** - TF-IDF weighted
7. **Top 20 Keywords (Biden)** - TF-IDF weighted
8. **Keywords Comparison** - Side-by-side Trump vs Biden
9. **High-Engagement Keywords** - Enrichment analysis
10. **Word Clouds (Full Text)** - All tweets + top 25%
11. **Word Clouds (TF-IDF Keywords)** - All tweets + top 25%

---

## Feature Engineering Pipeline

The complete pipeline (executed in `EDA/EDA.py`):

1. **Load** raw cleaned CSV files
2. **Validate** required columns exist
3. **Remove** irrelevant columns (geographic, source)
4. **Compute Sentiment** using VADER (chunked for memory efficiency)
5. **Calculate Engagement** (likes + retweet_count)
6. **Bin Engagement** into 5 categories
7. **Extract TF-IDF Keywords** (5000 features, unigrams + bigrams)
8. **Filter** tweets with word_count < 5
9. **Generate Statistics** (summary stats, correlations, high-engagement analysis)
10. **Create Visualizations** (11 plots)
11. **Export** feature-enriched datasets to CSV

---

## Data Limitations

1. **Observational Data:** Tweets are not experimental - causality cannot be inferred
2. **Sampling Bias:** Twitter users may not represent general population
3. **Time Period:** Limited to 2020 election cycle - may not generalize to other contexts
4. **Missing Metadata:** Geographic data sparse (40-50% missing)
5. **VADER Limitations:** Sentiment analyzer may not capture political nuance, sarcasm
6. **Engagement Skewness:** Extreme imbalance makes minority class prediction difficult

---

## Usage Recommendations

### For Classification Models
- Use `engagement_bin_numeric` as target variable
- Apply downsampling to majority classes (bins 0-1)
- Use balanced sample weights during training
- Consider per-class evaluation metrics (not just accuracy)

### For Regression Models
- Use `engagement` as target variable
- Consider log transformation to handle skewness
- Expect high variance due to extreme outliers
- Evaluate with RMSE, MAE, R² metrics

### For Text Analysis
- Use `cleaned_tweet` for modeling (not raw `tweet`)
- TF-IDF features capture important keywords
- Consider user-level aggregation to reduce noise

### For User Modeling
- Filter to users with >= 5 tweets for stable statistics
- Use temporal splits to prevent leakage
- Leverage user history features for better predictions

---

## Summary Statistics Reference

### Trump Dataset Quick Stats
- 582,123 tweets
- 56.67% zero engagement
- Mean sentiment: -0.0024 (neutral)
- Follower correlation: 0.07 (weak)

### Biden Dataset Quick Stats
- 468,044 tweets
- 52.29% zero engagement
- Mean sentiment: 0.1138 (slightly positive)
- Follower correlation: 0.31 (moderate)

### Overall Dataset
- **Total Tweets:** 1,050,167
- **Time Period:** 2020 US Presidential Election
- **Engagement Range:** 0 to 10,000+ (heavily right-skewed)
- **Feature Count:** 5,000 TF-IDF + 3-11 numeric features (depending on model)
