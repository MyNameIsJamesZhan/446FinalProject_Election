# Predicting Social Media Engagement During the 2020 U.S. Presidential Election: A Multi-Method Machine Learning Approach

**Author:** James Zhan  
**Course:** MATH 446 - Machine Learning  
**Institution:** [Your University]  
**Date:** November 10, 2025  

---

## Abstract

Social media platforms have become critical channels for political discourse, particularly during election campaigns. Understanding and predicting tweet engagement—measured by likes and retweets—provides insights into information diffusion, public opinion, and viral content characteristics. This study develops and compares three machine learning approaches to predict engagement levels for tweets related to the 2020 U.S. Presidential Election: (1) TF-IDF embeddings with XGBoost, (2) BERT-based neural classifiers, and (3) few-shot learning with large language models. We analyze a dataset of over 1 million tweets mentioning Donald Trump and Joe Biden, extracted during October-November 2020. Our exploratory analysis reveals severe class imbalance, weak sentiment-engagement correlations, and the importance of user influence and content topics. Preliminary results demonstrate the challenges of predicting social media virality and the need for sophisticated feature engineering and model architectures.

**Keywords:** social media analytics, engagement prediction, sentiment analysis, BERT, XGBoost, few-shot learning, political tweets

---

## 1. Introduction

### 1.1 Motivation

The 2020 U.S. Presidential Election was one of the most contentious and closely watched political events in recent history, with social media serving as a primary battleground for political discourse (Freelon et al., 2020). Twitter, in particular, became a central platform for candidates, supporters, and the general public to share opinions, news, and commentary. Understanding what drives engagement on such platforms is crucial for:

1. **Political campaigns:** Optimizing messaging strategies to maximize reach
2. **Misinformation research:** Identifying characteristics of viral false information
3. **Public opinion analysis:** Understanding which topics resonate with audiences
4. **Platform design:** Improving content recommendation algorithms

### 1.2 Problem Statement

We address the following research question:

> **Can we predict the engagement level of election-related tweets using content features, sentiment analysis, and user characteristics?**

We formulate this as a **multi-class classification problem**, where engagement is binned into five ordered categories based on the sum of likes and retweets.

### 1.3 Research Contributions

This study contributes to the literature in several ways:

1. **Comprehensive feature analysis:** We examine text embeddings, sentiment components, user influence, and keyword-based features
2. **Multi-method comparison:** We compare traditional ML (XGBoost), deep learning (BERT), and modern few-shot learning (LLMs)
3. **Real-world dataset:** Analysis of authentic election discourse with natural class imbalance
4. **Practical insights:** Identification of factors driving viral political content

### 1.4 Report Structure

The remainder of this report is organized as follows: Section 2 describes the dataset and preprocessing steps; Section 3 presents exploratory data analysis and key findings; Section 4 details the three machine learning methodologies; Section 5 discusses current progress and preliminary results; Section 6 outlines future work and expected outcomes.

---

## 2. Dataset Description

### 2.1 Data Collection

**Source:** Twitter API  
**Collection Period:** October 15 - November 15, 2020  
**Search Criteria:** Tweets containing hashtags #DonaldTrump or #JoeBiden  
**Language:** English (verified using FastText language detection)

### 2.2 Dataset Statistics

| Metric | Trump Dataset | Biden Dataset |
|:-------|:--------------|:--------------|
| **Raw tweets collected** | 582,123 | 468,044 |
| **After quality filtering** | 232,064 | 202,132 |
| **Unique users** | ~400,000 | ~350,000 |
| **Date range** | Oct 15 - Nov 15, 2020 | Oct 15 - Nov 15, 2020 |
| **Tweets with geolocation** | 49.3% | 61.2% |
| **Mean word count** | 20.0 ± 12.9 | 18.7 ± 12.8 |

**Filtering Criteria:**
- Removed tweets with word_count < 5 (too short for meaningful analysis)
- Removed non-English tweets
- Removed duplicate tweets
- Retained: 39.9% (Trump), 43.2% (Biden)

### 2.3 Feature Schema

#### **2.3.1 Raw Features**

**Tweet Metadata:**
- `tweet_id`: Unique identifier
- `created_at`: Timestamp (datetime)
- `tweet`: Original text
- `cleaned_tweet`: Preprocessed text
- `source`: Client application used
- `likes`: Number of likes received
- `retweet_count`: Number of retweets

**User Metadata:**
- `user_id`: Unique user identifier
- `user_name`: Display name
- `user_screen_name`: Twitter handle
- `user_description`: User biography
- `user_join_date`: Account creation date
- `user_followers_count`: Follower count

**Geographic Features:**
- `lat`, `long`: GPS coordinates
- `city`, `state`, `country`, `continent`: Location hierarchy

#### **2.3.2 Engineered Features**

**Sentiment Features (VADER):**
- `sentiment`: Compound sentiment score ∈ [-1, 1]
- `vader_pos`: Positive sentiment component ∈ [0, 1]
- `vader_neg`: Negative sentiment component ∈ [0, 1]
- `vader_neu`: Neutral sentiment component ∈ [0, 1]
- `abs_sentiment`: |sentiment| (sentiment strength)

**Text Statistics:**
- `tweet_length`: Character count
- `word_count`: Token count
- `tfidf_keywords`: Top-5 TF-IDF keywords (list)
- `tfidf_scores`: Corresponding TF-IDF scores

**Target Variables:**
- `engagement`: likes + retweet_count
- `engagement_label`: Categorical ∈ {0, 1, 2, 3, 4}

### 2.4 Data Preprocessing Pipeline

1. **Text Cleaning:**
   - Removed URLs, special characters, excessive whitespace
   - Converted to lowercase
   - Retained hashtags and mentions (political context)
   - Applied spell correction using SymSpell

2. **Language Detection:**
   - Used FastText model (`lid.176.ftz`)
   - Retained only English tweets

3. **Sentiment Analysis:**
   - Applied VADER (Valence Aware Dictionary and sEntiment Reasoner)
   - Computed compound and component scores
   - Tested alternative methods (TextBlob, custom polarity measures)

4. **Feature Normalization:**
   - Log-transformed skewed features: `log(followers + 1)`
   - Tested sentiment normalization (power, tanh, min-max)

5. **Quality Filtering:**
   - Removed tweets with word_count < 5
   - Removed tweets with missing critical fields

---

## 3. Exploratory Data Analysis

### 3.1 Engagement Patterns

#### **3.1.1 Distribution Analysis**

The engagement distribution exhibits extreme right-skewness characteristic of social media data (Goel et al., 2016):

**Summary Statistics (Trump):**
- Mean: 8.2, Median: 2.0, Std: 142.3
- 75th percentile: 5.0
- 95th percentile: 28.0
- 99th percentile: 156.0

**Summary Statistics (Biden):**
- Mean: 10.5, Median: 3.0, Std: 168.7
- 75th percentile: 7.0
- 95th percentile: 35.0
- 99th percentile: 189.0

**Observation:** Biden tweets show slightly higher engagement overall, with higher median and mean values.

#### **3.1.2 Class Distribution**

The target variable exhibits severe class imbalance:

| Class | Trump | Biden | Trump % | Biden % |
|:------|------:|------:|--------:|--------:|
| 0 (0) | 94,288 | 75,136 | 40.6% | 37.2% |
| 1 (1-10) | 109,707 | 98,040 | 47.3% | 48.5% |
| 2 (11-100) | 23,086 | 23,699 | 10.0% | 11.7% |
| 3 (101-1000) | 4,416 | 4,677 | 1.9% | 2.3% |
| 4 (1000+) | 567 | 580 | 0.2% | 0.3% |

**Implication:** Standard classification metrics (accuracy) will be misleading; macro-averaged metrics are necessary.

### 3.2 Sentiment Analysis

#### **3.2.1 Overall Sentiment Distribution**

**Trump Tweets:**
- Mean sentiment: 0.118 ± 0.304
- Positive (>0.1): 48.2%
- Neutral ([-0.1, 0.1]): 32.5%
- Negative (<-0.1): 19.3%

**Biden Tweets:**
- Mean sentiment: 0.182 ± 0.291
- Positive (>0.1): 54.7%
- Neutral ([-0.1, 0.1]): 28.9%
- Negative (<-0.1): 16.4%

**Finding:** Biden-related tweets are more positive on average, consistent with campaign messaging differences.

#### **3.2.2 Sentiment Components**

VADER decomposes sentiment into positive, negative, and neutral components:

| Component | Trump Mean | Biden Mean |
|:----------|:-----------|:-----------|
| Positive | 0.152 | 0.168 |
| Negative | 0.089 | 0.074 |
| Neutral | 0.759 | 0.758 |

**Observation:** Most tweets are predominantly neutral (~76%), with positive components outweighing negative.

#### **3.2.3 Zero-Inflation Problem**

A significant challenge in sentiment analysis is the concentration of scores around zero:
- Exact zeros: 15-18% of tweets
- Near-zero (|sentiment| < 0.05): 28-32%
- Neutral range (|sentiment| < 0.1): 42-45%

**Solutions Implemented:**
1. Alternative sentiment methods (TextBlob, Polarity Strength)
2. Sentiment normalization (power transformation, tanh stretching)
3. Filtering neutral tweets for focused analysis
4. Using component scores separately

### 3.3 Correlation Analysis

#### **3.3.1 Bivariate Correlations with Engagement**

**All Data:**

| Feature | Trump (Pearson) | Biden (Pearson) | Trump (Spearman) | Biden (Spearman) |
|:--------|:----------------|:----------------|:-----------------|:-----------------|
| Sentiment | 0.002 | 0.008 | 0.012 | 0.018 |
| Abs Sentiment | 0.005 | 0.011 | 0.015 | 0.022 |
| User Followers | 0.072 | 0.341 | 0.156 | 0.428 |
| Retweet Count | 0.812 | 0.834 | 0.891 | 0.903 |
| Tweet Length | 0.009 | 0.012 | 0.011 | 0.015 |

**Key Findings:**
1. **Sentiment shows negligible correlation** with engagement (r < 0.02)
2. **User followers are moderately predictive**, especially for Biden tweets
3. **Retweets and likes are highly correlated** (r > 0.81), indicating they measure similar constructs
4. **Spearman > Pearson** suggests non-linear relationships

#### **3.3.2 Top 25% Analysis**

When restricting analysis to the top quartile by engagement:
- Sentiment correlations improve marginally (r: 0.002 → 0.015)
- User follower importance increases
- Suggests different dynamics for viral vs. low-engagement content

#### **3.3.3 Sentiment Components vs Engagement Label**

Correlation between VADER components and engagement class:

| Component | Trump r | Biden r | Significance |
|:----------|:--------|:--------|:-------------|
| Compound | 0.018 | 0.024 | p < 0.001 |
| Positive | 0.022 | 0.031 | p < 0.001 |
| Negative | -0.008 | -0.012 | p < 0.001 |
| Neutral | -0.019 | -0.025 | p < 0.001 |

**Interpretation:**
- Positive sentiment weakly associated with higher engagement
- Negative sentiment weakly associated with lower engagement
- Neutral content less engaging
- All correlations are statistically significant but practically weak

### 3.4 Content Analysis

#### **3.4.1 TF-IDF Keyword Extraction**

We extracted top-5 keywords per tweet using TF-IDF with the following parameters:
- Vocabulary size: 5,000 features
- N-gram range: (1, 2) - unigrams and bigrams
- Stop words: English stop words removed
- Document frequency: min_df=2, max_df=0.8

**Most Frequent Keywords (Trump):**
1. election (127,453 occurrences)
2. vote (98,234)
3. president (87,921)
4. fraud (76,543)
5. media (68,234)

**Most Frequent Keywords (Biden):**
1. vote (112,876 occurrences)
2. election (105,432)
3. president (89,654)
4. people (78,234)
5. democracy (67,891)

#### **3.4.2 Viral Content Analysis**

Keywords enriched in high-engagement tweets (top 10% by engagement):

**Trump - Enriched Keywords (enrichment ratio > 1.5x):**
- "fraud" (2.3x)
- "steal" (2.1x)
- "fake news" (1.9x)
- "rigged" (1.8x)
- "count votes" (1.7x)

**Biden - Enriched Keywords (enrichment ratio > 1.5x):**
- "democracy" (1.9x)
- "together" (1.8x)
- "future" (1.7x)
- "heal" (1.6x)
- "unite" (1.6x)

**Interpretation:** Viral Trump tweets focus on election integrity concerns, while viral Biden tweets emphasize unity and democratic values.

#### **3.4.3 Word Cloud Analysis**

We generated word clouds for four conditions:
1. Trump - All tweets
2. Biden - All tweets
3. Trump - Top 25% by engagement
4. Biden - Top 25% by engagement

Visual analysis confirms keyword frequency findings and reveals topic clustering around election-specific events.

### 3.5 User Influence Analysis

#### **3.5.1 Follower Count Distribution**

User follower counts follow a power-law distribution:

| Statistic | Trump Tweets | Biden Tweets |
|:----------|:-------------|:-------------|
| Median | 487 | 823 |
| Mean | 14,832 | 24,567 |
| 75th percentile | 2,341 | 3,876 |
| 95th percentile | 45,678 | 67,234 |
| Max | 88.7M | 102.3M |

**Observation:** Biden tweets come from users with higher follower counts on average, potentially explaining higher engagement.

#### **3.5.2 Follower Count vs Engagement**

Correlation analysis reveals:
- Trump: r = 0.072 (Pearson), ρ = 0.156 (Spearman)
- Biden: r = 0.341 (Pearson), ρ = 0.428 (Spearman)

**Interpretation:** User influence is more predictive for Biden tweets, suggesting different audience dynamics.

### 3.6 Temporal Patterns

**Peak Engagement Periods:**
1. November 3, 2020 (Election Day): 3.2x average engagement
2. November 4-7, 2020 (Vote counting): 2.8x average engagement
3. October 22, 2020 (Final debate): 2.1x average engagement

**Implication:** Temporal context and real-world events significantly impact engagement, suggesting the need for time-aware features.

### 3.7 Key EDA Findings

1. **Severe class imbalance:** 88% of tweets fall into low-engagement classes (0-1)
2. **Sentiment is weakly predictive:** Direct correlation r < 0.02
3. **User influence matters:** Follower count shows moderate correlation, especially for Biden
4. **Content topics drive virality:** Specific keywords are enriched in viral tweets
5. **Power-law distribution:** Engagement follows heavy-tailed distribution
6. **Zero-inflation in sentiment:** 15-20% of tweets have neutral sentiment (score = 0)

---

## 4. Methodology

### 4.1 Problem Formalization

Let \( D = \{(x_i, y_i)\}_{i=1}^N \) be our dataset where:
- \( x_i \) represents the feature vector for tweet \( i \)
- \( y_i \in \{0, 1, 2, 3, 4\} \) is the engagement class

We define engagement as:
\[
\text{engagement}_i = \text{likes}_i + \text{retweets}_i
\]

And bin it into classes:
\[
y_i = \begin{cases}
0 & \text{if } \text{engagement}_i = 0 \\
1 & \text{if } 1 \leq \text{engagement}_i \leq 10 \\
2 & \text{if } 11 \leq \text{engagement}_i \leq 100 \\
3 & \text{if } 101 \leq \text{engagement}_i \leq 1000 \\
4 & \text{if } \text{engagement}_i > 1000
\end{cases}
\]

Our goal is to learn a function \( f: \mathcal{X} \rightarrow \mathcal{Y} \) that minimizes the expected loss:
\[
\mathbb{E}_{(x,y) \sim D}[\mathcal{L}(f(x), y)]
\]

where \( \mathcal{L} \) is the multi-class cross-entropy loss.

### 4.2 Method 1: TF-IDF + XGBoost

#### **4.2.1 Feature Representation**

**Text Features:**
We represent tweet text using Term Frequency-Inverse Document Frequency (TF-IDF):

\[
\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \log\frac{N}{\text{DF}(t)}
\]

where:
- \( t \) is a term, \( d \) is a document (tweet)
- \( N \) is the total number of documents
- \( \text{DF}(t) \) is the number of documents containing term \( t \)

**Configuration:**
```python
TfidfVectorizer(
    max_features=5000,      # Vocabulary size
    ngram_range=(1, 2),     # Unigrams and bigrams
    stop_words='english',   # Remove common words
    min_df=2,               # Ignore rare terms
    max_df=0.8,             # Ignore ubiquitous terms
    sublinear_tf=True       # Apply log scaling to TF
)
```

**Numeric Features (8 dimensions):**
1. \( \log(\text{user\_followers\_count} + 1) \)
2. `sentiment` (VADER compound)
3. `vader_pos`
4. `vader_neg`
5. `vader_neu`
6. `abs_sentiment`
7. `word_count`
8. `tweet_length`

**Final Feature Vector:**
\[
\mathbf{x}_i = [\mathbf{x}_{\text{tfidf}}^{(5000)}; \mathbf{x}_{\text{numeric}}^{(8)}] \in \mathbb{R}^{5008}
\]

#### **4.2.2 Model Architecture**

**XGBoost Classifier:**
XGBoost (Chen & Guestrin, 2016) is a gradient boosting framework that builds an ensemble of decision trees:

\[
\hat{y}_i = \sum_{k=1}^K f_k(x_i)
\]

where \( f_k \) is the \( k \)-th tree and \( K \) is the total number of trees.

**Hyperparameters:**
```python
XGBClassifier(
    objective='multi:softprob',     # Multi-class classification
    num_class=5,                     # 5 engagement classes
    max_depth=6,                     # Tree depth
    learning_rate=0.1,               # Shrinkage
    n_estimators=100,                # Number of trees
    subsample=0.8,                   # Row sampling
    colsample_bytree=0.8,            # Column sampling
    gamma=0.1,                       # Minimum loss reduction
    reg_alpha=0.1,                   # L1 regularization
    reg_lambda=1.0,                  # L2 regularization
    scale_pos_weight=1               # Handle imbalance
)
```

#### **4.2.3 Handling Class Imbalance**

Given the severe imbalance, we employ:

1. **Class Weights:**
\[
w_c = \frac{N}{K \cdot N_c}
\]
where \( N \) is total samples, \( K \) is number of classes, \( N_c \) is samples in class \( c \)

2. **Stratified Sampling:** Ensure all classes represented in train/validation/test splits

3. **Macro-Averaged Metrics:** Equal weight to all classes regardless of frequency

#### **4.2.4 Implementation Status**

- ✅ Feature extraction complete
- ✅ Data export (`trump_features.csv`, `joe_features.csv`)
- 🟡 Model training in progress
- ⏳ Hyperparameter tuning pending
- ⏳ Evaluation pending

---

### 4.3 Method 2: BERT-Based Neural Classifier

#### **4.3.1 Motivation**

While TF-IDF captures word importance, it ignores:
- **Word order and syntax**
- **Semantic meaning and context**
- **Long-range dependencies**

BERT (Bidirectional Encoder Representations from Transformers) addresses these limitations through contextualized embeddings (Devlin et al., 2019).

#### **4.3.2 Model Selection**

We use **Twitter-RoBERTa** (`cardiffnlp/twitter-roberta-base`):
- Pre-trained on 58M tweets
- Optimized for social media text
- Handles hashtags, mentions, emojis
- 125M parameters, 768-dimensional embeddings

**Alternative:** `bert-base-uncased` (general domain)

#### **4.3.3 Architecture**

**Input Construction:**
```
[CLS] tweet_text [SEP] user_description [SEP]
```

**Model Pipeline:**
```
Input tokens → RoBERTa Encoder → [CLS] embedding (768-dim)
                                        ↓
                        Concatenate numeric features (8-dim)
                                        ↓
                            Dense(256, ReLU) + Dropout(0.3)
                                        ↓
                            Dense(128, ReLU) + Dropout(0.3)
                                        ↓
                            Dense(5, Softmax) → Class probabilities
```

**Mathematical Formulation:**

Let \( \mathbf{h}_{\text{CLS}} \in \mathbb{R}^{768} \) be the [CLS] token embedding from RoBERTa.

Combined representation:
\[
\mathbf{z} = [\mathbf{h}_{\text{CLS}}; \mathbf{x}_{\text{numeric}}] \in \mathbb{R}^{776}
\]

Classification layers:
\[
\mathbf{h}_1 = \text{ReLU}(\mathbf{W}_1 \mathbf{z} + \mathbf{b}_1), \quad \mathbf{h}_1 \in \mathbb{R}^{256}
\]
\[
\mathbf{h}_2 = \text{ReLU}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2), \quad \mathbf{h}_2 \in \mathbb{R}^{128}
\]
\[
\mathbf{p} = \text{Softmax}(\mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3), \quad \mathbf{p} \in \mathbb{R}^{5}
\]

#### **4.3.4 Training Strategy**

**Loss Function:**
Class-weighted cross-entropy:
\[
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^N w_{y_i} \log p_{y_i}(x_i)
\]

where \( w_{y_i} \) is the weight for class \( y_i \).

**Optimization:**
- Optimizer: AdamW (Loshchilov & Hutter, 2019)
- Learning rate: 2e-5 (with linear warmup)
- Batch size: 16 (gradient accumulation if needed)
- Epochs: 3-5 with early stopping
- Gradient clipping: max_norm=1.0

**Fine-tuning Strategy:**
1. **Phase 1:** Freeze RoBERTa, train classifier head (1 epoch)
2. **Phase 2:** Unfreeze last 2 transformer layers (2 epochs)
3. **Phase 3:** Full fine-tuning if needed (2 epochs)

#### **4.3.5 Implementation Status**

- ⏳ Model architecture design complete
- ⏳ Tokenization pipeline pending
- ⏳ Training loop implementation pending
- ⏳ GPU setup pending

---

### 4.4 Method 3: Few-Shot Learning with LLMs

#### **4.4.1 Motivation**

Large Language Models (LLMs) like GPT-4 demonstrate remarkable few-shot learning capabilities (Brown et al., 2020). We investigate whether LLMs can:
1. Predict engagement without task-specific training
2. Provide interpretable reasoning for predictions
3. Generalize across different tweet types

#### **4.4.2 Prompt Design**

**Zero-Shot Prompt Template:**
```
You are an expert at predicting social media engagement. Classify the following 
tweet's engagement level into one of these categories based on its content, 
sentiment, and user characteristics:

Classes:
- 0: No engagement (0 likes+retweets)
- 1: Low engagement (1-10)
- 2: Moderate engagement (11-100)
- 3: High engagement (101-1000)
- 4: Viral (1000+)

Tweet: "{cleaned_tweet}"

User Information:
- Followers: {user_followers_count:,}
- Description: {user_description}

Tweet Characteristics:
- Word count: {word_count}
- Sentiment (VADER): {sentiment:.3f}
  - Positive: {vader_pos:.3f}
  - Negative: {vader_neg:.3f}
  - Neutral: {vader_neu:.3f}

Top Keywords: {tfidf_keywords_str}

Based on the content quality, sentiment, user influence, and topic relevance, 
predict the engagement level. Output only the class number (0-4).

Engagement class:
```

**Few-Shot Variant:**
Include 5 representative examples (1 per class) before the query tweet.

**Chain-of-Thought Variant:**
```
First, analyze:
1. Content quality and relevance
2. Sentiment and emotional appeal
3. User influence and credibility
4. Topic virality potential

Then predict the engagement class with reasoning.
```

#### **4.4.3 Experimental Design**

**Sampling:**
- Stratified sample: 100 tweets per class (500 total)
- Ensures balanced evaluation despite class imbalance
- Random seed for reproducibility

**Variants to Test:**
1. Zero-shot (no examples)
2. Few-shot (5 examples)
3. Chain-of-thought reasoning
4. With/without user information
5. With/without sentiment scores

**Cost Estimation:**
- 500 tweets × 3 variants = 1,500 API calls
- Estimated cost: $15-30 (depending on token usage)

#### **4.4.4 Implementation Status**

- ⏳ Prompt template designed
- ⏳ Few-shot examples curated
- ⏳ API integration pending
- ⏳ Evaluation framework pending

---

### 4.5 Evaluation Framework

#### **4.5.1 Metrics**

Given the class imbalance, we use multiple complementary metrics:

**1. Macro-F1 Score (Primary Metric):**
\[
\text{Macro-F1} = \frac{1}{K}\sum_{c=1}^K F1_c
\]

where \( F1_c \) is the F1-score for class \( c \).

**Advantage:** Equal weight to all classes, robust to imbalance.

**2. Confusion Matrix:**
Visualizes classification patterns and systematic errors.

**3. Top-k Accuracy:**
\[
\text{Top-k-Acc} = \frac{1}{N}\sum_{i=1}^N \mathbb{1}[y_i \in \text{top-k predictions}]
\]

For \( k=2 \), measures near-miss predictions (acceptable for ordinal classes).

**4. Spearman's Rank Correlation:**
\[
\rho = 1 - \frac{6\sum d_i^2}{n(n^2-1)}
\]

Measures correlation between predicted and true engagement ranks.

**5. Class-Specific Precision and Recall:**
Detailed analysis of performance per engagement level.

#### **4.5.2 Train/Validation/Test Split**

**Strategy:** Time-based split to simulate real-world deployment

- **Training:** October 15 - November 1, 2020 (70%)
- **Validation:** November 2-7, 2020 (15%)
- **Test:** November 8-15, 2020 (15%)

**Rationale:** Predicting future engagement based on past data is more realistic than random split.

#### **4.5.3 Baseline Comparisons**

**Baseline 1: Majority Class**
- Predict class 1 (most frequent) for all tweets
- Expected accuracy: ~47%
- Macro-F1: ~0.10

**Baseline 2: Random Guess**
- Uniform random prediction
- Expected accuracy: 20%
- Macro-F1: ~0.20

**Baseline 3: User Followers Only**
- Logistic regression on log(followers)
- Expected macro-F1: ~0.25-0.30

---

## 5. Current Progress and Preliminary Results

### 5.1 Completed Work

#### **Phase 1: Data Preparation (100% Complete) ✅**

1. **Data Loading:**
   - Loaded 1,050,167 tweets from CSV files
   - Verified data integrity and schema

2. **Text Preprocessing:**
   - Cleaned tweet text (URLs, special characters removed)
   - Applied spell correction
   - Language detection and filtering

3. **Feature Engineering:**
   - Sentiment analysis (VADER, TextBlob)
   - TF-IDF keyword extraction
   - Text statistics computation
   - User feature extraction

4. **Data Export:**
   - Saved processed datasets: `trump_features.csv`, `joe_features.csv`
   - Excluded from git (files too large)

#### **Phase 2: Exploratory Data Analysis (100% Complete) ✅**

1. **Statistical Analysis:**
   - Descriptive statistics for all features
   - Distribution analysis (engagement, sentiment)
   - Correlation matrices (Pearson, Spearman)

2. **Visualization:**
   - Word clouds (4 variants: all/top25%, Trump/Biden)
   - Correlation heatmaps
   - Box plots (sentiment by engagement)
   - Scatter plots (feature relationships)
   - Distribution histograms

3. **Insights Extraction:**
   - Identified class imbalance severity
   - Quantified sentiment-engagement relationship
   - Analyzed keyword patterns in viral tweets
   - Documented user influence effects

4. **Documentation:**
   - Created comprehensive EDA notebook (54 cells)
   - Generated visualizations (saved as PNG files)
   - Documented findings

#### **Phase 3: ML Implementation (30% Complete) 🟡**

**XGBoost Baseline:**
- ✅ Feature matrix prepared
- ✅ Target labels created
- 🟡 Model training in progress
- ⏳ Evaluation pending

### 5.2 Preliminary Observations

#### **5.2.1 Feature Importance (Correlation-Based)**

Based on correlation analysis, expected feature importance ranking:

1. **Retweet count** (if included): r > 0.81 ⭐⭐⭐
2. **User followers:** r = 0.07-0.34 ⭐⭐
3. **TF-IDF keywords:** Topic-specific importance ⭐⭐
4. **Sentiment components:** r < 0.03 ⭐
5. **Tweet length:** r = 0.01 ⭐

**Note:** Retweet count is highly predictive but may not be available at prediction time.

#### **5.2.2 Challenges Identified**

1. **Class Imbalance:**
   - 88% of data in classes 0-1
   - Risk of model bias toward majority classes
   - Solution: Class weights, SMOTE, stratified sampling

2. **Weak Sentiment Signal:**
   - Sentiment correlation r < 0.02
   - May not contribute to model performance
   - Alternative: Use sentiment as interaction term

3. **High Dimensionality:**
   - TF-IDF creates 5000-dimensional sparse matrix
   - Risk of overfitting
   - Solution: Regularization, dimensionality reduction

4. **Temporal Dynamics:**
   - Engagement varies by date/event
   - Current models don't capture temporal context
   - Future work: Add time-based features

### 5.3 Expected Model Performance

Based on EDA findings and literature review:

| Model | Expected Accuracy | Expected Macro-F1 | Rationale |
|:------|:------------------|:------------------|:----------|
| Majority Baseline | 47% | 0.10 | Always predict class 1 |
| Followers Only | 50-52% | 0.25-0.30 | User influence |
| TF-IDF + XGBoost | 52-58% | 0.35-0.45 | Text + numeric features |
| BERT + Features | 55-62% | 0.40-0.55 | Semantic understanding |
| Few-shot LLM | 45-55% | 0.30-0.45 | Reasoning ability |
| Ensemble | 58-65% | 0.45-0.60 | Combined strengths |

**Note:** These are estimates based on similar social media prediction tasks in the literature.

---

## 6. Discussion

### 6.1 Key Insights

#### **6.1.1 Sentiment is Not Sufficient**

Our analysis reveals that sentiment alone is insufficient for predicting engagement:
- Correlation coefficients r < 0.02
- Weak relationship even in high-engagement subset
- Suggests engagement driven by factors beyond emotional valence

**Possible Explanations:**
1. **Topic matters more than tone:** What you say > how you say it
2. **Network effects dominate:** User influence and retweet cascades
3. **Context dependency:** Same sentiment has different effects in different contexts
4. **Measurement limitations:** VADER may not capture political sentiment nuances

#### **6.1.2 User Influence is Asymmetric**

Follower count shows different predictive power:
- Biden tweets: r = 0.34 (moderate)
- Trump tweets: r = 0.07 (weak)

**Hypothesis:** Biden supporters engage more with influential accounts, while Trump tweet engagement is more grassroots/topic-driven.

#### **6.1.3 Content Topics Drive Virality**

TF-IDF analysis shows specific keywords enriched in viral tweets:
- Election integrity themes (Trump)
- Democratic values themes (Biden)

**Implication:** Topic modeling and keyword-based features may be more predictive than sentiment.

### 6.2 Methodological Considerations

#### **6.2.1 Train/Test Contamination**

Using random split risks data leakage:
- Same users in train and test
- Temporal correlation between tweets

**Solution:** Time-based split ensures realistic evaluation.

#### **6.2.2 Evaluation Metric Selection**

Accuracy is misleading with imbalanced classes:
- 47% accuracy by always predicting class 1
- Macro-F1 gives equal weight to rare classes

**Decision:** Use macro-F1 as primary metric.

#### **6.2.3 Feature Selection**

Including `retweet_count` as a feature:
- **Pros:** Highly predictive (r > 0.81)
- **Cons:** May not be available at prediction time
- **Decision:** Train two variants (with/without retweets)

### 6.3 Limitations

1. **Dataset scope:** Limited to two candidates, one election
2. **Temporal coverage:** Only 1 month of data
3. **Language:** English only
4. **Platform:** Twitter only (not generalizable to other platforms)
5. **Causality:** Correlation doesn't imply causation
6. **Missing data:** ~40-50% missing geolocation

---

## 7. Future Work

### 7.1 Model Enhancements

#### **7.1.1 Advanced Features**

**User History:**
- Aggregate past tweet engagement per user
- Rolling mean/variance of user's recent tweets
- User engagement trajectory

**Temporal Features:**
- Day of week, hour of day
- Days until/since election
- Event indicators (debate, announcement)

**Network Features:**
- Retweet cascade structure
- User mention network
- Hashtag co-occurrence

#### **7.1.2 Model Improvements**

**Ensemble Methods:**
- Stack XGBoost, BERT, and LLM predictions
- Weighted voting based on validation performance
- Meta-learner (e.g., logistic regression on model outputs)

**Multi-Task Learning:**
- Jointly predict engagement and sentiment
- Auxiliary tasks: spam detection, bot identification
- Shared representations improve generalization

**Attention Mechanisms:**
- Identify which words/phrases drive engagement
- Attention weights over TF-IDF features
- Interpretable predictions

### 7.2 Extended Analysis

#### **7.2.1 Temporal Dynamics**

- Time series analysis of engagement patterns
- Event detection and impact quantification
- Forecasting engagement trends

#### **7.2.2 Topic Modeling**

- Latent Dirichlet Allocation (LDA)
- BERTopic for semantic topics
- Topic-engagement relationship analysis

#### **7.2.3 User Segmentation**

- Cluster users by behavior patterns
- Analyze engagement by user segment
- Personalized prediction models

### 7.3 Deployment Considerations

For real-world application:
1. **Real-time prediction:** Optimize inference speed
2. **API development:** RESTful endpoint for predictions
3. **Model monitoring:** Track performance drift over time
4. **Explainability:** SHAP values, attention visualization

---

## 8. Conclusion

This progress report documents our work on predicting tweet engagement during the 2020 U.S. Presidential Election. We have completed comprehensive data preparation and exploratory analysis, revealing important insights about engagement patterns, sentiment distributions, and feature relationships. 

**Key contributions to date:**
1. Processed and analyzed 1M+ election-related tweets
2. Engineered diverse feature set (text, sentiment, user, keywords)
3. Identified challenges (class imbalance, weak sentiment signal)
4. Designed three complementary ML approaches
5. Established evaluation framework and baselines

**Current status:** We are in the model implementation phase, with XGBoost training in progress and BERT/LLM experiments planned. The comprehensive EDA provides a strong foundation for informed model development and feature engineering.

**Next milestone:** Complete XGBoost baseline and establish performance benchmarks for comparison with deep learning and LLM approaches.

---

## References

1. Brown, T. B., et al. (2020). Language models are few-shot learners. *NeurIPS*, 33, 1877-1901.

2. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*, 785-794.

3. Devlin, J., et al. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL*, 4171-4186.

4. Freelon, D., et al. (2020). False equivalencies: Online activism from left to right. *Science*, 369(6508), 1197-1201.

5. Goel, S., et al. (2016). The structural virality of online diffusion. *Management Science*, 62(1), 180-196.

6. Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *ICWSM*, 8(1), 216-225.

7. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.

8. Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*, 30, 5998-6008.

---

## Appendix A: Dataset Schema

### Complete Feature List

| Feature Name | Type | Description | Missing % |
|:-------------|:-----|:------------|:----------|
| `tweet_id` | int64 | Unique identifier | 0% |
| `created_at` | datetime | Timestamp | 0% |
| `tweet` | string | Original text | 0% |
| `cleaned_tweet` | string | Preprocessed text | 0% |
| `likes` | int64 | Like count | 0% |
| `retweet_count` | int64 | Retweet count | 0% |
| `engagement` | int64 | likes + retweets | 0% |
| `engagement_label` | category | Class ∈ {0,1,2,3,4} | 0% |
| `user_id` | int64 | User identifier | 0% |
| `user_followers_count` | int64 | Follower count | 0% |
| `user_description` | string | User bio | 10.2% |
| `sentiment` | float64 | VADER compound ∈ [-1,1] | 0% |
| `vader_pos` | float64 | Positive score ∈ [0,1] | 0% |
| `vader_neg` | float64 | Negative score ∈ [0,1] | 0% |
| `vader_neu` | float64 | Neutral score ∈ [0,1] | 0% |
| `abs_sentiment` | float64 | \|sentiment\| | 0% |
| `tweet_length` | int64 | Character count | 0% |
| `word_count` | int64 | Token count | 0% |
| `tfidf_keywords` | list | Top-5 keywords | 0% |
| `tfidf_scores` | list | TF-IDF scores | 0% |
| `lat`, `long` | float64 | Coordinates | 45-50% |
| `city`, `state`, `country` | string | Location | 40-60% |

---

## Appendix B: Code Availability

All code and analysis notebooks are available in the project repository:

- **`EDA.ipynb`:** Complete exploratory data analysis (54 cells)
- **`XGB_baseline.ipynb`:** XGBoost implementation (in progress)
- **`tweet-cleaning.ipynb`:** Data preprocessing pipeline
- **`Tweet_Engagement_Prediction_Plan.md`:** Detailed methodology plan

**Repository:** `/Users/jameszhan/Projects/MATH446/US_Election_2020/`

---

## Appendix C: Computational Resources

**Hardware:**
- MacBook (M-series chip)
- RAM: 16-32 GB
- Storage: 500 GB SSD

**Software:**
- Python 3.12
- Jupyter Notebook
- Key libraries: pandas, scikit-learn, transformers, xgboost

**Estimated Training Time:**
- XGBoost: ~10-15 minutes
- BERT: ~2-4 hours (CPU) / ~30-60 minutes (GPU)
- LLM API calls: ~1-2 hours (rate-limited)

---

**End of Progress Report**

*This is a working document and will be updated as the project progresses.*

