# Results Documentation: Model Performance Comparison

## Executive Summary

This document presents the performance evaluation of four machine learning models for predicting tweet engagement during the 2020 US Presidential Election. Models were evaluated on their ability to classify tweets into 5 engagement bins (0, 1-10, 11-100, 101-1000, 1000+).

**Key Finding:** User-Level XGBoost achieves the best performance (64-66% accuracy), significantly outperforming the baseline XGBoost (49-52%) and LLM-based approaches (40-56%).

---

## Overall Performance Ranking

| Rank | Model | Candidate | Accuracy | Weighted F1 | Test Samples |
|------|-------|-----------|----------|-------------|--------------|
| 1 | **User-Level XGBoost** | Trump | **65.75%** | 65.70% | 77,773 |
| 2 | **User-Level XGBoost** | Biden | **64.30%** | 64.11% | 48,236 |
| 3 | **User-Level LLM** | Trump | **56.00%** | 56.59% | 250 |
| 4 | **Baseline XGBoost** | Trump | 51.81% | 53.12% | 116,425 |
| 5 | **Baseline XGBoost** | Biden | 49.33% | 50.39% | 93,609 |
| 6 | **Few-Shot LLM** | Biden | 42.00% | 41.96% | 150 |
| 7 | **Few-Shot LLM** | Trump | 40.00% | 41.82% | 150 |

**Winner:** User-Level XGBoost (Trump) at **65.75% accuracy**

---

## Model 1: Baseline XGBoost Results

### Trump Tweets

**Overall Performance:**
- **Accuracy:** 51.81%
- **Test Samples:** 116,425
- **Weighted Precision:** 56.32%
- **Weighted Recall:** 51.81%
- **Weighted F1:** 53.12%

**Per-Class Performance:**

| Bin | Label | Precision | Recall | F1 Score | Support |
|-----|-------|-----------|--------|----------|---------|
| 0 | 0 | 67.76% | 66.18% | 66.96% | ~66,000 |
| 1 | 1-10 | 45.26% | 31.38% | 37.06% | ~44,400 |
| 2 | 11-100 | 13.10% | 44.55% | 20.25% | ~5,000 |
| 3 | 101-1000 | 13.36% | 49.31% | 21.02% | ~950 |
| 4 | 1000+ | 5.29% | 30.83% | 9.02% | ~120 |

### Biden Tweets

**Overall Performance:**
- **Accuracy:** 49.33%
- **Test Samples:** 93,609
- **Weighted Precision:** 54.37%
- **Weighted Recall:** 49.33%
- **Weighted F1:** 50.39%

**Per-Class Performance:**

| Bin | Label | Precision | Recall | F1 Score | Support |
|-----|-------|-----------|--------|----------|---------|
| 0 | 0 | 64.53% | 65.44% | 64.98% | ~49,000 |
| 1 | 1-10 | 48.04% | 29.51% | 36.56% | ~38,400 |
| 2 | 11-100 | 14.09% | 44.05% | 21.35% | ~5,200 |
| 3 | 101-1000 | 13.48% | 50.05% | 21.24% | ~1,000 |
| 4 | 1000+ | 8.63% | 36.07% | 13.92% | ~120 |

### Analysis

**Strengths:**
- Good performance on majority class (Bin 0): 65-68% F1
- Fast inference (<1ms per sample)
- Stable predictions across both candidates

**Weaknesses:**
- Poor performance on minority classes (Bins 3-4): 9-21% F1
- Low recall on Bin 1 (1-10 engagements): ~30%
- High precision on Bin 0 but low on others
- Struggles to distinguish high-engagement tweets

**Confusion Matrix Insights:**
- Over-predicts Bin 0 (zero engagement)
- Under-predicts Bins 3-4 (moderate-high engagement)
- Many Bin 1 samples misclassified as Bin 0

---

## Model 2: User-Level XGBoost Results

### Trump Tweets

**Overall Performance:**
- **Accuracy:** 65.75% (**+13.94% vs baseline**)
- **Test Samples:** 77,773
- **Weighted Precision:** 66.46%
- **Weighted Recall:** 65.75%
- **Weighted F1:** 65.70%

**Per-Class Performance:**

| Bin | Label | Precision | Recall | F1 Score | Support |
|-----|-------|-----------|--------|----------|---------|
| 0 | 0 | 74.56% | 76.69% | 75.61% | ~44,000 |
| 1 | 1-10 | 59.03% | 49.64% | 53.93% | ~29,500 |
| 2 | 11-100 | 36.35% | 66.29% | 46.95% | ~3,300 |
| 3 | 101-1000 | 49.92% | 71.60% | 58.82% | ~630 |
| 4 | 1000+ | 44.44% | 16.53% | 24.10% | ~60 |

### Biden Tweets

**Overall Performance:**
- **Accuracy:** 64.30% (**+14.97% vs baseline**)
- **Test Samples:** 48,236
- **Weighted Precision:** 64.99%
- **Weighted Recall:** 64.30%
- **Weighted F1:** 64.11%

**Per-Class Performance:**

| Bin | Label | Precision | Recall | F1 Score | Support |
|-----|-------|-----------|--------|----------|---------|
| 0 | 0 | 72.17% | 75.82% | 73.95% | ~25,200 |
| 1 | 1-10 | 60.59% | 48.82% | 54.07% | ~19,800 |
| 2 | 11-100 | 40.29% | 67.42% | 50.44% | ~2,700 |
| 3 | 101-1000 | 49.42% | 70.48% | 58.10% | ~515 |
| 4 | 1000+ | 53.52% | 35.51% | 42.70% | ~62 |

### Analysis

**Strengths:**
- **Dramatic improvement** over baseline (+14-15% accuracy)
- Strong performance across all classes
- Excellent recall on Bins 2-3 (66-71%)
- Better class balance (less over-prediction of Bin 0)
- User features highly predictive

**Weaknesses:**
- Still struggles with highest engagement class (Bin 4): 24-43% F1
- Lower recall on Bin 1 (~50%)
- Slightly slower inference due to 8 additional features

**Confusion Matrix Insights:**
- Much better class separation than baseline
- High recall on moderate engagement (Bins 2-3)
- Bin 4 still challenging due to extreme rarity (0.1% of data)

**Feature Importance (Top User-Level Features):**
- `user_prev_mean_engagement` - Most predictive user feature
- `user_n_prev_tweets` - User experience matters
- `user_prev_max_engagement` - Historical peak performance
- `user_followers_count` - Still important, but less so than history

---

## Model 3: Few-Shot LLM Results

### Trump Tweets

**Overall Performance:**
- **Accuracy:** 40.00%
- **Test Samples:** 150 (small sample)
- **Weighted Precision:** 48.57%
- **Weighted Recall:** 40.00%
- **Weighted F1:** 41.82%

**Per-Class Performance:**

| Bin | Label | Precision | Recall | F1 Score | Support |
|-----|-------|-----------|--------|----------|---------|
| 0 | 0 | 66.67% | 43.48% | 52.63% | 46 |
| 1 | 1-10 | 32.76% | 41.30% | 36.54% | 46 |
| 2 | 11-100 | 20.00% | 35.71% | 25.64% | 28 |
| 3 | 101-1000 | 21.05% | 36.36% | 26.67% | 22 |
| 4 | 1000+ | 66.67% | 20.00% | 30.77% | 10 |

### Biden Tweets

**Overall Performance:**
- **Accuracy:** 42.00%
- **Test Samples:** 150 (small sample)
- **Weighted Precision:** 46.42%
- **Weighted Recall:** 42.00%
- **Weighted F1:** 41.96%

**Per-Class Performance:**

| Bin | Label | Precision | Recall | F1 Score | Support |
|-----|-------|-----------|--------|----------|---------|
| 0 | 0 | 60.98% | 37.88% | 46.73% | 66 |
| 1 | 1-10 | 39.13% | 54.00% | 45.38% | 50 |
| 2 | 11-100 | 20.00% | 30.77% | 24.24% | 13 |
| 3 | 101-1000 | 35.29% | 54.55% | 42.86% | 11 |
| 4 | 1000+ | 33.33% | 10.00% | 15.38% | 10 |

### Analysis

**Strengths:**
- Provides **interpretable reasoning** for each prediction
- Can reason about qualitative factors (content quality, relevance)
- No training required (zero-shot capabilities)
- Works with limited examples (10 few-shot samples)

**Weaknesses:**
- **Lowest overall accuracy** (40-42%)
- High variance across small test set
- Struggles with bin boundaries (e.g., 10 vs 11 engagements)
- No access to quantitative engagement patterns
- Slow inference (~1 second per sample)
- API costs (~$0.50-2 per 150 samples)

**Confusion Matrix Insights:**
- Tends to over-predict middle bins (1-2)
- Low recall on Bin 0 (under-predicts zero engagement)
- Inconsistent predictions on minority classes

**Sample Reasoning (Trump, Bin 2 → Predicted 1):**
```
REASONING: User has 1,234 followers (moderate reach). Tweet content
is generic political commentary without strong emotional appeal or
breaking news. Posted on Tuesday afternoon (moderate visibility).
Based on similar examples, expect low engagement.
PREDICTION: bin=1
```

**Parsing Success Rate:** 95% (5% parse errors requiring fallback)

---

## Model 4: User-Level LLM Results

### Trump Tweets

**Overall Performance:**
- **Accuracy:** 56.00% (**+16% vs few-shot LLM**)
- **Test Samples:** 250
- **Weighted Precision:** 59.13%
- **Weighted Recall:** 56.00%
- **Weighted F1:** 56.59%

**Per-Class Performance:**

| Bin | Label | Precision | Recall | F1 Score | Support |
|-----|-------|-----------|--------|----------|---------|
| 0 | 0 | 74.51% | 59.38% | 66.09% | 64 |
| 1 | 1-10 | 44.04% | 57.83% | 50.00% | 83 |
| 2 | 11-100 | 33.33% | 37.50% | 35.29% | 48 |
| 3 | 101-1000 | 42.86% | 23.08% | 30.00% | 39 |
| 4 | 1000+ | 50.00% | 70.00% | 58.33% | 10 |

### Analysis

**Strengths:**
- **Significant improvement** over few-shot LLM (+16% accuracy)
- User context helps LLM reason about engagement patterns
- Best LLM performance on high engagement (Bin 4): 58% F1
- Interpretable reasoning includes user history

**Weaknesses:**
- Still underperforms XGBoost models (56% vs 65%)
- Higher API costs due to longer prompts (+15-20%)
- Limited test sample size (250 vs 77k for XGBoost)
- Struggles with middle bins (2-3)

**Confusion Matrix Insights:**
- Better recall on Bin 0 than few-shot LLM (59% vs 44%)
- More balanced predictions across bins
- User history helps identify consistent high-performers

**Sample Reasoning (Trump, Bin 4 → Predicted 4):**
```
REASONING: User has 45,000 followers (high reach). Historical mean
engagement is 234 (moderate-high). Last tweet received 523 engagements
(trending upward). Current tweet discusses breaking election news with
strong emotional language. Based on user's consistent performance and
viral potential of content, predict high engagement.
PREDICTION: bin=4
```

**Parsing Success Rate:** 97% (improved over few-shot)

---

## Regression Model Results (User-Level XGBoost)

### Trump Tweets

**Overall Performance:**
- **RMSE:** 186.81
- **MAE:** 17.40
- **R² Score:** 0.3917
- **Prediction Range:** 8.68 to 8,969.47

**Interpretation:** Model explains 39% of variance in engagement. Mean absolute error of 17.4 engagements.

### Biden Tweets

**Overall Performance:**
- **RMSE:** 488.58
- **MAE:** 53.58
- **R² Score:** 0.1961
- **Prediction Range:** 38.56 to 8,795.47

**Interpretation:** Model explains only 20% of variance. Higher error than Trump model.

### Analysis

**Strengths:**
- Provides actual engagement value predictions (not just bins)
- Useful for ranking tweets by predicted popularity

**Weaknesses:**
- Limited predictive power (R² < 0.4)
- High variance in predictions
- Extreme outliers difficult to predict
- Biden model struggles more than Trump

**Recommendation:** Use classification models (bins) instead of regression for this task.

---

## Comparative Analysis

### Accuracy by Candidate

| Model | Trump | Biden | Difference |
|-------|-------|-------|------------|
| **Baseline XGBoost** | 51.81% | 49.33% | +2.48% |
| **User-Level XGBoost** | 65.75% | 64.30% | +1.45% |
| **Few-Shot LLM** | 40.00% | 42.00% | -2.00% |
| **User-Level LLM** | 56.00% | N/A | N/A |

**Insight:** Trump tweets are slightly more predictable than Biden tweets across most models.

### Performance by Engagement Bin

**Best F1 Score per Bin (across all models):**

| Bin | Best Model | F1 Score | Support (approx) |
|-----|------------|----------|------------------|
| 0 | User-Level XGBoost (Trump) | 75.61% | ~44,000 |
| 1 | User-Level XGBoost (Biden) | 54.07% | ~19,800 |
| 2 | User-Level XGBoost (Biden) | 50.44% | ~2,700 |
| 3 | User-Level XGBoost (Trump) | 58.82% | ~630 |
| 4 | User-Level LLM (Trump) | 58.33% | 10 |

**Observation:** User-level models dominate across all bins except Bin 4 (viral), where LLM's reasoning helps despite small sample.

### Model Complexity vs Performance

| Model | Complexity | Training Time | Inference Speed | Accuracy |
|-------|-----------|---------------|-----------------|----------|
| **Baseline XGBoost** | Low | 10-15 min | <1ms | 49-52% |
| **User-Level XGBoost** | Medium | 12-18 min | <1ms | **64-66%** |
| **Few-Shot LLM** | High | 0 (pretrained) | ~1s | 40-42% |
| **User-Level LLM** | High | 0 (pretrained) | ~1s | 56% |

**Trade-off:** User-Level XGBoost offers best accuracy-speed-complexity balance.

---

## Key Findings

### 1. User History is Critical
- Adding 8 user-level features improves XGBoost by **+15%** (49-52% → 64-66%)
- User-level LLM improves over baseline LLM by **+16%** (40% → 56%)
- User's historical engagement is the most predictive feature

### 2. XGBoost Outperforms LLM
- User-Level XGBoost: 64-66%
- User-Level LLM: 56%
- **Gap: ~10%** in favor of traditional ML
- LLMs lack access to quantitative patterns in training data

### 3. Class Imbalance is the Main Challenge
- All models struggle with minority classes (Bins 3-4)
- Best F1 on Bin 4: 58% (User-Level LLM, 10 samples)
- Downsampling helps but doesn't fully solve imbalance

### 4. Trump Tweets More Predictable
- Trump: 52-66% accuracy across models
- Biden: 49-64% accuracy across models
- **Difference: +1-3%** for Trump
- Possible reasons: More consistent engagement patterns

### 5. Temporal Splitting Matters
- User-Level XGBoost uses temporal split (not random)
- Prevents future information leakage
- Better simulates real-world deployment

### 6. LLM Interpretability vs Accuracy Trade-off
- LLMs provide reasoning but lower accuracy
- Useful for:
  - Explaining predictions to stakeholders
  - Identifying qualitative factors
  - Low-data scenarios (few-shot learning)
- Not recommended for production deployment (accuracy/cost)

---

## Confusion Matrix Insights

### Baseline XGBoost
- Over-predicts Bin 0 (zero engagement)
- Under-predicts Bins 3-4 (moderate-high)
- Many false negatives for minority classes

### User-Level XGBoost
- Much better class separation
- High recall on Bins 2-3 (66-71%)
- Still struggles with Bin 4 due to extreme rarity

### Few-Shot LLM
- Over-predicts middle bins (1-2)
- Low recall on Bin 0 (under-predicts zero engagement)
- High variance across small test set

### User-Level LLM
- More balanced predictions than few-shot
- Better recall on Bin 0 (59% vs 44%)
- User history helps identify consistent performers

---

## Model Recommendation

### For Production Deployment: **User-Level XGBoost (Trump)**
**Rationale:**
- **Best accuracy:** 65.75%
- Fast inference: <1ms per sample
- No API costs
- Strong performance across all bins
- Interpretable feature importance

### For Interpretable Analysis: **User-Level LLM**
**Rationale:**
- Provides reasoning for each prediction
- Helps identify qualitative factors
- Useful for stakeholder communication
- 56% accuracy acceptable for exploratory analysis

### For Baseline Comparison: **Baseline XGBoost**
**Rationale:**
- Simple, fast, cheap
- 49-52% accuracy establishes minimum performance
- No user history required

### NOT Recommended: **Few-Shot LLM**
**Rationale:**
- Lowest accuracy (40-42%)
- No advantage over user-level LLM
- Same API costs and slow inference

---

## Performance Improvement Summary

| Transition | Accuracy Gain | Key Innovation |
|-----------|---------------|----------------|
| **Baseline → User-Level XGBoost** | **+14-15%** | Add user history features |
| **Few-Shot → User-Level LLM** | **+16%** | Add user context to prompts |
| **XGBoost → LLM** | **-10 to -24%** | Trade accuracy for interpretability |
| **Trump → Biden** | **-1 to -2%** | Trump more predictable |

**Biggest Win:** User-level features (both XGBoost and LLM)

---

## Limitations & Future Work

### Current Limitations

1. **Class Imbalance:** Bins 3-4 still challenging (<2% of data)
2. **Limited Features:** No image, video, network features
3. **Static Model:** Doesn't adapt to changing trends
4. **Single Candidate:** No transfer learning across Trump/Biden

### Future Improvements

#### Short-Term
- Hyperparameter tuning for XGBoost (Bayesian optimization)
- Ensemble XGBoost + LightGBM + CatBoost
- Cost-sensitive learning for minority classes
- Fine-tune LLM on engagement prediction task

#### Medium-Term
- Multi-modal features (images, videos, emojis)
- Network features (retweet graph, user connections)
- Real-time features (trending topics, breaking news)
- Transfer learning across candidates/elections

#### Long-Term
- Time series modeling (temporal dynamics)
- Causal inference (what drives engagement?)
- Reinforcement learning (optimize posting strategy)
- Hybrid LLM+XGBoost (LLM generates features → XGBoost predicts)

---

## Conclusion

This project demonstrates that **user-level features are critical** for tweet engagement prediction, improving accuracy by **14-16%** across both traditional ML and LLM approaches.

**Winner:** User-Level XGBoost achieves **65.75% accuracy**, significantly outperforming baseline methods while maintaining fast inference and low cost.

**Key Takeaway:** Historical user behavior is more predictive than tweet content alone. Models that leverage user engagement patterns perform substantially better than those that don't.

For production deployment, **User-Level XGBoost (Trump)** is recommended due to its superior accuracy (65.75%), fast inference (<1ms), and interpretable feature importance. For exploratory analysis requiring interpretability, **User-Level LLM** provides valuable reasoning at acceptable accuracy (56%).
