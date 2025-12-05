# Tweet Engagement Prediction: 2020 US Presidential Election

A comprehensive machine learning project analyzing tweet engagement patterns during the 2020 US Presidential Election, comparing traditional gradient boosting and large language model approaches with and without user behavioral features.

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## 📊 Project Overview

This project predicts tweet engagement levels (likes + retweets) for **Donald Trump** and **Joe Biden** tweets during the 2020 US Presidential Election. We implement and compare **four distinct models**:

1. **Baseline XGBoost** - Gradient boosting with TF-IDF text features
2. **User-Level XGBoost** - Enhanced with user behavioral history
3. **Few-Shot LLM** - GPT-4o-mini with in-context learning
4. **User-Level LLM** - GPT-4o-mini with user historical context

### Key Results

| Model | Best Accuracy | Candidate | Improvement |
|-------|--------------|-----------|-------------|
| **User-Level XGBoost** | **65.75%** | Trump | **+15%** vs baseline |
| Baseline XGBoost | 51.81% | Trump | Baseline |
| User-Level LLM | 56.00% | Trump | **+16%** vs few-shot |
| Few-Shot LLM | 42.00% | Biden | N/A |

**Key Finding:** User behavioral features improve accuracy by **14-16%** across both traditional ML and LLM approaches.

---

## 📁 Project Structure

```
US_Election_2020/
├── dataset/                          # Raw and processed data
│   ├── trump_cleaned.csv            # 1.6M raw Trump tweets
│   ├── joe_cleaned.csv              # 1.3M raw Biden tweets
│   ├── trump_features.csv           # 582k processed Trump tweets
│   └── joe_features.csv             # 468k processed Biden tweets
│
├── EDA/                             # Exploratory data analysis
│   ├── EDA.py                       # Feature engineering pipeline
│   └── user_based_analysis.py       # User-level feature extraction
│
├── models/                          # Model implementations
│   ├── baseline_XGB.py              # Baseline XGBoost (49-52% acc)
│   ├── userlevel_XGB.py             # User-Level XGBoost (64-66% acc) ⭐
│   ├── fewshot_LLM.py               # Few-Shot LLM (40-42% acc)
│   ├── userlevel_LLM.py             # User-Level LLM (56% acc)
│   ├── utility.py                   # Shared utility functions
│   ├── *.joblib                     # Trained model files
│   ├── HYPERPARAMETER_GUIDE.md      # XGBoost tuning guide
│   └── REFACTORING_NOTES.md         # Data leakage fix notes
│
├── result/                          # Evaluation results
│   ├── models/                      # Model evaluation reports
│   │   ├── *_classification_report.txt
│   │   ├── *_confusion_matrix.png
│   │   └── llm_call_history.json
│   └── EDA/                         # EDA visualizations (11 plots)
│
├── notebook/                        # Jupyter notebooks
│   ├── XGB_baseline.ipynb           # Initial baseline experiments
│   └── user_based_analysis.ipynb    # User feature exploration
│
├── dataset.md                       # Dataset documentation ⭐
├── methods.md                       # Methods documentation ⭐
├── results.md                       # Results documentation ⭐
└── README.md                        # This file
```

---

## 🎯 Task Definition

**Objective:** Predict engagement level (bin) for a tweet

**Target Variable:** `engagement_bin_numeric` (5 classes)
- **Bin 0:** 0 engagements (52-57% of data)
- **Bin 1:** 1-10 engagements (38-41% of data)
- **Bin 2:** 11-100 engagements (4-6% of data)
- **Bin 3:** 101-1000 engagements (~1% of data)
- **Bin 4:** 1000+ engagements (~0.1% of data)

**Engagement:** Total likes + retweets

**Challenge:** Severe class imbalance (>90% in bins 0-1)

---

## 📚 Documentation

Comprehensive documentation available in three markdown files:

### [dataset.md](dataset.md)
- Dataset overview (1M+ tweets, 582k Trump, 468k Biden)
- Data schema and feature engineering
- EDA results (distributions, correlations, keyword analysis)
- 11 visualizations summary
- Data quality and preprocessing notes

### [methods.md](methods.md)
- Detailed documentation for all 4 models
- Architecture and hyperparameters
- Training pipelines and feature sets
- Comparative analysis (complexity, speed, accuracy)
- Model selection guide

### [results.md](results.md)
- Performance comparison across all models
- Per-class metrics (precision, recall, F1)
- Confusion matrix analysis
- Key findings and insights
- Recommendations for production deployment

---

## 🚀 Quick Start

### Prerequisites

```bash
# Python 3.12 required
conda create -n py312 python=3.12
conda activate py312

# Install dependencies
pip install pandas numpy scikit-learn xgboost scipy matplotlib seaborn joblib nltk
```

### 1. Run EDA and Feature Engineering

```bash
# Generate features and EDA visualizations
python EDA/EDA.py

# Output: dataset/*_features.csv, result/EDA/*.png
```

### 2. Train Baseline XGBoost

```bash
# Train baseline model (10-15 min)
python models/baseline_XGB.py

# Output:
#   models/baselineXGB_trump_model.joblib
#   models/baselineXGB_biden_model.joblib
#   result/models/baselineXGB_*_classification_report.txt
```

### 3. Train User-Level XGBoost (Best Performance)

```bash
# Train user-level model (12-18 min)
python models/userlevel_XGB.py

# Output:
#   models/userlevel_trump_model.joblib (~65.75% accuracy)
#   models/userlevel_biden_model.joblib (~64.30% accuracy)
```

### 4. Run LLM Models (Optional, requires OpenAI API key)

```bash
# Set API key
export OPENAI_API_KEY="sk-..."

# Few-shot LLM (baseline)
python models/fewshot_LLM.py --candidate trump --n_test 150

# User-level LLM (enhanced)
python models/userlevel_LLM.py --candidate trump --n_test 150
```

---

## 🔬 Models

### Model 1: Baseline XGBoost

**Features:** 5,003 (5,000 TF-IDF + 3 numeric)
- TF-IDF: Unigrams + bigrams from cleaned tweets
- Numeric: user_followers_count, sentiment, word_count

**Performance:**
- Trump: 51.81% accuracy
- Biden: 49.33% accuracy

**Training Time:** 10-15 minutes

**Use Case:** Simple baseline, fast inference (<1ms)

### Model 2: User-Level XGBoost ⭐ (Best Overall)

**Features:** 5,011 (5,000 TF-IDF + 3 numeric + 8 user history)
- **New:** User historical engagement stats (mean, max, std, etc.)
- **New:** User's previous tweet engagement
- **New:** Temporal patterns (time since last tweet)

**Performance:**
- Trump: **65.75% accuracy** (+14% vs baseline)
- Biden: **64.30% accuracy** (+15% vs baseline)

**Training Time:** 12-18 minutes

**Use Case:** Production deployment (best accuracy + fast inference)

### Model 3: Few-Shot LLM

**Model:** OpenAI GPT-4o-mini
**Approach:** 10-shot in-context learning

**Features:** Natural language context
- User info (name, bio, followers)
- Tweet content
- Temporal info (day, hour)
- 10 stratified example tweets

**Performance:**
- Trump: 40.00% accuracy
- Biden: 42.00% accuracy

**Inference Time:** ~1 second per sample

**Use Case:** Interpretable reasoning, low-data scenarios

### Model 4: User-Level LLM

**Model:** OpenAI GPT-4o-mini + user context
**Approach:** Few-shot learning + user behavioral features

**Features:** All Model 3 features + user history
- Number of previous tweets
- Historical mean/max engagement
- Previous tweet content and engagement

**Performance:**
- Trump: **56.00% accuracy** (+16% vs few-shot)

**Inference Time:** ~1 second per sample

**Use Case:** Interpretable reasoning with user context

---

## 📊 Dataset

### Overview
- **Total Tweets:** 1,050,167 processed
- **Trump Tweets:** 582,123 (from 1.6M raw)
- **Biden Tweets:** 468,044 (from 1.3M raw)
- **Time Period:** 2020 US Presidential Election

### Features

**Original Columns:**
- Tweet metadata: `tweet_id`, `created_at`, `cleaned_tweet`
- Engagement: `likes`, `retweet_count`
- User info: `user_name`, `user_screen_name`, `user_description`, `user_followers_count`

**Engineered Features:**
- `sentiment` - VADER compound score [-1, 1]
- `word_count` - Number of words in tweet
- `engagement` - likes + retweet_count
- `engagement_bin_numeric` - 5-class target (0-4)
- `tfidf_keywords` - Top-5 keywords per tweet
- **User-Level (8 features):**
  - `user_n_prev_tweets`, `user_prev_engagement`, `user_prev_mean_engagement`
  - `user_prev_max_engagement`, `user_prev_std_engagement`
  - `user_prev_mean_sentiment`, `user_prev_mean_word_count`
  - `user_time_since_prev_tweet_hours`

### Statistics

| Metric | Trump | Biden |
|--------|-------|-------|
| Mean Engagement | 8.27 | 12.63 |
| Median Engagement | 0 | 0 |
| Zero Engagement % | 56.67% | 52.29% |
| Mean Sentiment | -0.0024 | 0.1138 |
| Mean Word Count | 20.01 | 18.70 |

---

## 🎨 Exploratory Data Analysis

The EDA pipeline generates **11 visualizations** in `result/EDA/`:

1. **Sentiment Distribution** - Histograms for Trump/Biden
2. **Engagement Distribution** - Bar charts showing bin counts
3. **Follower Count Distribution** - Log-scale patterns
4. **Word Count Distribution** - Tweet length analysis
5. **Correlation Heatmaps** - Feature relationships
6. **Top 20 Keywords (Trump)** - TF-IDF weighted
7. **Top 20 Keywords (Biden)** - TF-IDF weighted
8. **Keywords Comparison** - Side-by-side analysis
9. **High-Engagement Keywords** - Enrichment analysis
10. **Word Clouds (Full Text)** - All tweets + top 25%
11. **Word Clouds (TF-IDF)** - Keyword-based clouds

### Key EDA Findings

1. **Severe Class Imbalance:** >90% tweets in bins 0-1
2. **Weak Feature Correlations:** sentiment and word_count minimally predictive
3. **Follower Count Matters More for Biden:** 0.31 correlation (vs 0.07 for Trump)
4. **Biden More Positive:** Mean sentiment 0.11 vs -0.002 for Trump
5. **High-Engagement Keywords:**
   - Trump: "great news", "subscribe", "cartoon"
   - Biden: "follow live", "yesterday win", "live updates"

---

## 🔧 Utility Functions

Shared infrastructure in `models/utility.py`:

**Data Loading & Splitting:**
- `load_data()` - Load and validate CSV files
- `split_data()` - Stratified random split (75%/5%/20%)
- `temporal_split_per_user()` - Chronological split within users

**Feature Engineering:**
- `add_user_level_features()` - Compute 8 leakage-free user features
- `create_tfidf_vectorizer()` - Fit TF-IDF on training data only
- `apply_tfidf_transform()` - Transform with fitted vectorizer
- `prepare_features()` - Combine TF-IDF + numeric features

**Class Imbalance Handling:**
- `downsample_sparse()` - Downsample majority classes
- `apply_downsampling()` - Apply to Trump/Biden training sets

**Key Design Principle:** Split data **before** fitting transformers to prevent data leakage

---

## 📈 Results Summary

### Performance Ranking

1. **User-Level XGBoost (Trump):** 65.75% ⭐
2. **User-Level XGBoost (Biden):** 64.30%
3. **User-Level LLM (Trump):** 56.00%
4. **Baseline XGBoost (Trump):** 51.81%
5. **Baseline XGBoost (Biden):** 49.33%
6. **Few-Shot LLM (Biden):** 42.00%
7. **Few-Shot LLM (Trump):** 40.00%

### Key Findings

1. **User History is Critical** - Adds +14-16% accuracy
2. **XGBoost Outperforms LLM** - 65% vs 56% (best models)
3. **Class Imbalance is Main Challenge** - All models struggle with bins 3-4
4. **Trump More Predictable** - +1-3% higher accuracy than Biden
5. **LLMs Provide Interpretability** - Trade-off: -10% accuracy for reasoning
6. **Temporal Splitting Matters** - Prevents future data leakage

### Recommendations

**For Production:** Use **User-Level XGBoost (Trump)**
- Best accuracy (65.75%)
- Fast inference (<1ms)
- No API costs
- Interpretable feature importance

**For Analysis:** Use **User-Level LLM**
- Explicit reasoning per prediction
- 56% accuracy acceptable for exploration
- Helps identify qualitative factors

---

## 🛠️ Advanced Usage

### Load Pre-trained Model

```python
import joblib
import pandas as pd
from scipy.sparse import hstack

# Load models
model = joblib.load('models/userlevel_trump_model.joblib')
tfidf = joblib.load('models/userlevel_tfidf_vectorizer.joblib')

# Prepare new tweet
tweet_text = "Breaking news about election results..."
user_followers = 5000
sentiment = 0.5
word_count = 10

# User-level features (example for user's 10th tweet)
user_features = [
    10,      # user_n_prev_tweets
    25,      # user_prev_engagement
    30.5,    # user_prev_mean_engagement
    100,     # user_prev_max_engagement
    5,       # user_prev_min_engagement
    20.3,    # user_prev_std_engagement
    0.2,     # user_prev_mean_sentiment
    15.5,    # user_prev_mean_word_count
    2.5      # user_time_since_prev_tweet_hours
]

# Transform text
tfidf_features = tfidf.transform([tweet_text])

# Combine all features
numeric_features = [[user_followers, sentiment, word_count] + user_features]
X = hstack([tfidf_features, numeric_features])

# Predict
prediction = model.predict(X)[0]
print(f"Predicted engagement bin: {prediction}")
# Output: 0 (0), 1 (1-10), 2 (11-100), 3 (101-1000), or 4 (1000+)
```

### Run Custom LLM Evaluation

```bash
# Evaluate on specific number of samples
python models/userlevel_LLM.py --candidate biden --n_test 250

# Use different OpenAI model
python models/userlevel_LLM.py --candidate trump --n_test 150 --model gpt-4o

# Check call history
cat result/models/llm_call_history.json | jq '.[] | .response' | head -5
```

---

## 📝 Files Output

### Model Files (in `models/`)
- `baselineXGB_trump_model.joblib` (~80 MB)
- `baselineXGB_biden_model.joblib` (~70 MB)
- `userlevel_trump_model.joblib` (~85 MB)
- `userlevel_biden_model.joblib` (~75 MB)
- `tfidf_vectorizer.joblib` (~8 MB)
- `userlevel_tfidf_vectorizer.joblib` (~8 MB)

### Evaluation Reports (in `result/models/`)
- `{model}_{candidate}_classification_report.txt`
- `{model}_{candidate}_confusion_matrix.png`
- `llm_call_history.json` (LLM models only)

### EDA Outputs (in `result/EDA/`)
- 11 visualization PNGs
- `summary_statistics.txt`
- `correlation_analysis.txt`
- `tfidf_keywords_summary.txt`
- `high_engagement_analysis.txt`

---

## 🐛 Troubleshooting

### Common Issues

**1. Memory Error during TF-IDF fitting**
```python
# Reduce max_features in utility.create_tfidf_vectorizer()
tfidf_vectorizer = TfidfVectorizer(max_features=3000)  # instead of 5000
```

**2. OpenAI API Rate Limit**
```python
# Increase sleep time in userlevel_LLM.py
time.sleep(2)  # instead of 1 second
```

**3. User Feature Computation Slow**
```python
# Reduce minimum tweets per user in add_user_level_features()
add_user_level_features(df, num_min_tweets=3)  # instead of 5
```

**4. XGBoost Training Stalls**
```python
# Reduce n_estimators or use GPU
XGBClassifier(n_estimators=1000, tree_method='gpu_hist')
```

---

## 📊 Performance Benchmarks

Tested on MacBook Pro M1, 16GB RAM:

| Task | Time | Memory |
|------|------|--------|
| Load Trump features | ~5s | ~2 GB |
| TF-IDF fitting (5k features) | ~30s | ~4 GB |
| Baseline XGBoost training | ~12 min | ~6 GB |
| User-Level XGBoost training | ~15 min | ~6 GB |
| LLM inference (150 samples) | ~3 min | <1 GB |

---

## 🔮 Future Enhancements

### Short-Term
- Hyperparameter tuning (Bayesian optimization)
- Ensemble methods (XGBoost + LightGBM + CatBoost)
- Cost-sensitive learning for minority classes
- Fine-tune LLM on engagement prediction

### Medium-Term
- Multi-modal features (images, videos, emojis)
- Network features (retweet graph, user connections)
- Real-time features (trending topics, breaking news)
- Transfer learning across candidates

### Long-Term
- Time series modeling (temporal dynamics)
- Causal inference (what drives engagement?)
- Reinforcement learning (optimize posting strategy)
- Hybrid LLM+XGBoost approach

---

## 📖 Citation

If you use this project in your research, please cite:

```bibtex
@misc{us_election_2020_engagement,
  title={Tweet Engagement Prediction: 2020 US Presidential Election},
  author={Your Name},
  year={2024},
  howpublished={\url{https://github.com/yourusername/US_Election_2020}},
  note={Machine learning analysis of Twitter engagement during the 2020 US Presidential Election}
}
```

---

## 📄 License

MIT License - See [LICENSE](LICENSE) file for details

---

## 🙏 Acknowledgments

- **Dataset:** Twitter API data collected during 2020 US Presidential Election
- **Libraries:** scikit-learn, XGBoost, OpenAI, pandas, numpy, matplotlib, seaborn
- **Sentiment Analysis:** VADER (Valence Aware Dictionary and sEntiment Reasoner)
- **LLM:** OpenAI GPT-4o-mini

---

## 📧 Contact

For questions or collaboration:
- Email: your.email@example.com
- GitHub: [@yourusername](https://github.com/yourusername)

---

**Built with ❤️ for understanding social media engagement in political discourse**
