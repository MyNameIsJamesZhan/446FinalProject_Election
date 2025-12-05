#!/usr/bin/env python3
"""
User-Level Few-Shot LLM Engagement Bin Prediction using OpenAI

Enhancements over fewshot_LLM.py:
1. Adds user-level features via add_user_level_features() (8 statistical features)
2. Extracts and displays previous tweet content in prompts
3. Guides LLM to consider historical patterns in predictions
4. Prioritizes few-shot examples with user history

This script:
1. Loads Trump and Biden tweet features using utility.py
2. Adds user-level historical features (engagement stats, sentiment, etc.)
3. Selects few-shot examples via stratified sampling across engagement bins
4. Uses OpenAI to predict engagement BINS (0, 1-10, 11-100, 101-1000, 1000+)
5. Evaluates predictions vs XGBoost baseline
6. Generates comprehensive evaluation reports

Usage:
    export OPENAI_API_KEY="sk-..."
    python models/userlevel_LLM.py --candidate trump --n_test 150
    python models/userlevel_LLM.py --candidate biden --n_test 150
"""

import os
import sys
import argparse
import logging
import json
import time
from pathlib import Path
from typing import Dict, List, Optional
import re
import warnings
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

# Import utility functions
from utility import load_data, split_data, add_user_level_features

warnings.filterwarnings('ignore')

# === CONFIGURATION ===
RANDOM_STATE = 42
MODEL = "gpt-4o-mini"  # default model
MAX_COMPLETION_TOKENS = 1000
N_FEW_SHOT_EXAMPLES = 10  # Default total few-shot examples
RESULTS_DIR = Path("result/models")

# Engagement bin definitions (same as baseline)
BIN_LABELS = ['0', '1-10', '11-100', '101-1000', '1000+']
BIN_NAMES = {
    0: '0 engagements',
    1: '1-10 engagements',
    2: '11-100 engagements',
    3: '101-1000 engagements',
    4: '1000+ engagements'
}

# === LOGGING SETUP ===
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# === HELPER FUNCTIONS ===

def prepare_llm_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare additional features needed for LLM prompts, including user-level history.

    Args:
        df: Raw DataFrame from utility.load_data()

    Returns:
        DataFrame with additional LLM-specific features and user-level history
    """
    logger.info("Preparing LLM-specific features...")

    # Handle missing user_description
    df['user_description'] = df['user_description'].fillna('No description provided')

    # Convert created_at to readable format for prompts
    df['created_at_parsed'] = pd.to_datetime(df['created_at'], errors='coerce')
    df['day_of_week'] = df['created_at_parsed'].dt.day_name()
    df['hour'] = df['created_at_parsed'].dt.hour
    df['time_str'] = df['day_of_week'] + ' ' + df['hour'].apply(lambda x: f'{x:02d}:00')

    # Fill missing values
    df['user_followers_count'] = df['user_followers_count'].fillna(0)
    df['likes'] = df['likes'].fillna(0)
    df['retweet_count'] = df['retweet_count'].fillna(0)

    # Calculate engagement (same as baseline)
    df['engagement'] = df['likes'] + df['retweet_count']

    logger.info("  Basic LLM features prepared")

    # NEW: Add user-level features (8 stats + filtering)
    logger.info("  Adding user-level historical features...")
    df = add_user_level_features(df, num_min_tweets=5)

    # NEW: Extract previous tweet content for prompts
    logger.info("  Extracting previous tweet content...")
    df = df.sort_values(['user_id', 'created_at_parsed']).reset_index(drop=True)
    df['prev_tweet_text'] = df.groupby('user_id')['cleaned_tweet'].shift(1)
    df['prev_tweet_time'] = df.groupby('user_id')['created_at_parsed'].shift(1)
    df['prev_tweet_time_str'] = df['prev_tweet_time'].apply(
        lambda x: x.strftime('%A %H:%M') if pd.notna(x) else ''
    )
    df['prev_tweet_text'] = df['prev_tweet_text'].fillna('')

    logger.info(f"  Features prepared ({len(df):,} tweets)")
    logger.info(f"  With history: {(df['user_n_prev_tweets'] > 0).sum():,}")
    logger.info(f"  First tweets: {(df['user_n_prev_tweets'] == 0).sum():,}")

    return df


# === FEW-SHOT SELECTOR CLASS ===

class FewShotSelector:
    """Selects representative few-shot examples across engagement bins."""

    @staticmethod
    def select_examples(train_df: pd.DataFrame, n_examples: int = 10) -> List[Dict]:
        """
        Stratified selection across engagement bins with prioritization for user history.

        Strategy:
        1) Ensure one example per bin (up to 5 total).
        2) Prioritize examples where user has previous tweets (user_n_prev_tweets > 0)
        3) Fill remaining slots with random samples from the leftover pool.

        Args:
            train_df: Training DataFrame
            n_examples: Total number of examples to return (default 10)

        Returns:
            List of example dictionaries
        """
        logger.info(f"Selecting {n_examples} few-shot examples (stratified by engagement bin)...")

        def build_example(sample_row: pd.Series, bin_value: int) -> Dict:
            return {
                'user_name': sample_row['user_name'],
                'user_screen_name': sample_row['user_screen_name'],
                'user_description': sample_row['user_description'],
                'user_followers_count': int(sample_row['user_followers_count']),
                'time_str': sample_row['time_str'],
                'cleaned_tweet': sample_row['cleaned_tweet'],
                'engagement': int(sample_row['engagement']),
                'engagement_bin': bin_value,
                'engagement_bin_label': BIN_LABELS[bin_value],
                # NEW: User-level features
                'user_n_prev_tweets': int(sample_row['user_n_prev_tweets']),
                'user_prev_engagement': float(sample_row['user_prev_engagement']),
                'user_prev_mean_engagement': float(sample_row['user_prev_mean_engagement']),
                'user_prev_max_engagement': float(sample_row['user_prev_max_engagement']),
                'user_prev_std_engagement': float(sample_row['user_prev_std_engagement']),
                'prev_tweet_text': sample_row['prev_tweet_text'],
                'prev_tweet_time_str': sample_row['prev_tweet_time_str']
            }

        examples: List[Dict] = []
        remaining_df = train_df.copy()

        # Step 1: guarantee one example per bin when available
        for bin_value in range(5):
            bin_df = remaining_df[remaining_df['engagement_bin_numeric'] == bin_value]

            if len(bin_df) == 0:
                logger.warning(f"  No samples found for bin {bin_value}, skipping")
                continue

            # NEW: Prioritize users with history
            with_history = bin_df[
                (bin_df['user_n_prev_tweets'] > 0) &
                (bin_df['user_description'] != 'No description provided')
            ]

            if len(with_history) > 0:
                sample_row = with_history.sample(n=1, random_state=RANDOM_STATE + bin_value).iloc[0]
            else:
                complete_desc = bin_df[bin_df['user_description'] != 'No description provided']
                if len(complete_desc) > 0:
                    sample_row = complete_desc.sample(n=1, random_state=RANDOM_STATE + bin_value).iloc[0]
                else:
                    sample_row = bin_df.sample(n=1, random_state=RANDOM_STATE + bin_value).iloc[0]

            examples.append(build_example(sample_row, bin_value))
            remaining_df = remaining_df.drop(sample_row.name)
            logger.info(f"  Bin {bin_value} ({BIN_LABELS[bin_value]}): Selected tweet with {examples[-1]['engagement']} total engagement, {examples[-1]['user_n_prev_tweets']} prev tweets")

            if len(examples) >= n_examples:
                return examples

        # Step 2: fill remaining slots with random samples from leftover pool
        remaining_needed = n_examples - len(examples)
        if remaining_needed > 0 and not remaining_df.empty:
            filler = remaining_df.sample(
                n=min(remaining_needed, len(remaining_df)),
                random_state=RANDOM_STATE
            )
            for _, sample_row in filler.iterrows():
                bin_value = int(sample_row['engagement_bin_numeric'])
                examples.append(build_example(sample_row, bin_value))
                logger.info(f"  Added extra example from bin {bin_value} ({BIN_LABELS[bin_value]}) with {examples[-1]['engagement']} engagement")

        return examples


# === PROMPT BUILDER CLASS ===

class PromptBuilder:
    """Constructs prompts for OpenAI API."""

    @staticmethod
    def build_system_prompt(train_distribution: str = "") -> str:
        """Create system prompt with instructions for engagement bin prediction."""
        base_prompt = """You are an expert social media analyst specializing in predicting tweet engagement during the 2020 US Presidential Election. Your task is to predict the ENGAGEMENT LEVEL (not exact numbers) that a tweet will receive based on:

1. User information (name, description, follower count)
2. Tweet metadata (day of week, time of day)
3. Tweet content (cleaned text)
4. **User Historical Patterns** (NEW):
   - Past engagement performance (previous tweets' likes + retweets)
   - Historical engagement statistics (mean, max, min, std)
   - Posting frequency and timing patterns
   - Previous tweet content and performance

ENGAGEMENT LEVEL is the sum of likes and retweets, categorized into bins:
- Bin 0: 0 engagements (zero engagement)
- Bin 1: 1-10 engagements (very low engagement)
- Bin 2: 11-100 engagements (low engagement)
- Bin 3: 101-1000 engagements (moderate engagement)
- Bin 4: 1000+ engagements (high engagement)

Analyze these factors carefully and provide reasoned predictions.

Output Format (strictly follow):
REASONING: [Your step-by-step analysis considering user influence, content quality, timing, historical patterns, and patterns from examples]
PREDICTION: bin=X

Where X is 0, 1, 2, 3, or 4.

Guidelines:
- Consider user influence (follower count correlates with reach)
- Tweet content quality and emotional resonance matter
- Timing affects visibility (weekday/time patterns)
- **User historical performance is a strong predictor** (NEW)
  - Users with consistent engagement patterns tend to maintain them
  - Recent engagement trends indicate current audience interest
  - Compare current tweet to user's historical average
- Most tweets have ZERO or VERY LOW engagement (bins 0-1)
- High engagement (bins 3-4) is rare and requires significant reach or viral content
- Base predictions on patterns from examples"""
        if train_distribution:
            return base_prompt + "\n\nTRAINING DATA DISTRIBUTION (for context, not a prior to copy blindly):\n" + train_distribution
        return base_prompt

    @staticmethod
    def format_bin_distribution(train_df: pd.DataFrame) -> str:
        """Format per-bin counts and percentages from the training data."""
        lines = []
        total = len(train_df)
        for bin_value in range(5):
            count = (train_df['engagement_bin_numeric'] == bin_value).sum()
            pct = (count / total * 100) if total > 0 else 0
            lines.append(f"  Bin {bin_value} ({BIN_LABELS[bin_value]}): {count:,} ({pct:.1f}%)")
        return "\n".join(lines)

    @staticmethod
    def format_example(example: Dict, include_answer: bool = True) -> str:
        """
        Format single example for prompt with user historical context.

        Args:
            example: Example dictionary
            include_answer: Whether to include actual engagement bin

        Returns:
            Formatted example string
        """
        # Truncate long descriptions and tweets
        description = example['user_description']
        if len(description) > 200:
            description = description[:197] + '...'

        tweet = example['cleaned_tweet']
        if len(tweet) > 280:
            tweet = tweet[:277] + '...'

        formatted = f"""User: @{example['user_screen_name']}
Description: {description}
Followers: {example['user_followers_count']:,}
Posted: {example['time_str']}
Tweet: "{tweet}\""""

        # NEW: Historical context section
        has_history = example.get('user_n_prev_tweets', 0) > 0

        if has_history:
            formatted += f"\n\n--- User Historical Context ---"
            formatted += f"\nPrevious Tweets: {example['user_n_prev_tweets']}"
            formatted += f"\nMean Engagement (Historical): {example['user_prev_mean_engagement']:.1f}"
            formatted += f"\nMax Engagement (Historical): {int(example['user_prev_max_engagement'])}"
            formatted += f"\nEngagement Std Dev: {example['user_prev_std_engagement']:.1f}"
            formatted += f"\nLast Tweet Engagement: {int(example['user_prev_engagement'])}"

            if example.get('prev_tweet_text') and example['prev_tweet_text']:
                prev_tweet = example['prev_tweet_text']
                if len(prev_tweet) > 150:
                    prev_tweet = prev_tweet[:147] + '...'
                formatted += f"\nMost Recent Tweet: \"{prev_tweet}\""
                if example.get('prev_tweet_time_str'):
                    formatted += f" (posted {example['prev_tweet_time_str']})"
        else:
            formatted += f"\n\n--- User Historical Context ---"
            formatted += f"\nThis is the user's first observed tweet (no historical data available)"

        if include_answer:
            formatted += f"\n\nActual Engagement: {example['engagement']} total (likes + retweets)"
            formatted += f"\nEngagement Bin: {example['engagement_bin']} ({example['engagement_bin_label']})"
        else:
            formatted += "\n\nPredict Engagement Bin: ?"

        return formatted

    @staticmethod
    def build_full_prompt(few_shot_examples: List[Dict], test_row: pd.Series, train_distribution: str = "") -> tuple:
        """
        Combine system + examples + test input.

        Args:
            few_shot_examples: List of example dictionaries
            test_row: Test data row (pandas Series)
            train_distribution: Training bin distribution text

        Returns:
            Tuple of (full_prompt, user_prompt_only)
        """
        system_prompt = PromptBuilder.build_system_prompt(train_distribution)

        # Build user portion (examples + test case)
        user_parts = []

        # Add few-shot examples
        for i, example in enumerate(few_shot_examples, 1):
            user_parts.append(f"\n--- Example {i} ---\n")
            user_parts.append(PromptBuilder.format_example(example, include_answer=True))

        # Add test case
        test_example = {
            'user_screen_name': test_row['user_screen_name'],
            'user_description': test_row['user_description'],
            'user_followers_count': int(test_row['user_followers_count']),
            'time_str': test_row['time_str'],
            'cleaned_tweet': test_row['cleaned_tweet'],
            # NEW: User-level features
            'user_n_prev_tweets': int(test_row['user_n_prev_tweets']),
            'user_prev_engagement': float(test_row['user_prev_engagement']),
            'user_prev_mean_engagement': float(test_row['user_prev_mean_engagement']),
            'user_prev_max_engagement': float(test_row['user_prev_max_engagement']),
            'user_prev_std_engagement': float(test_row['user_prev_std_engagement']),
            'prev_tweet_text': test_row['prev_tweet_text'],
            'prev_tweet_time_str': test_row['prev_tweet_time_str']
        }

        user_parts.append("\n\n--- Your Task ---\n")
        user_parts.append(PromptBuilder.format_example(test_example, include_answer=False))

        user_prompt = ''.join(user_parts)
        full_prompt = system_prompt + "\n" + user_prompt

        return full_prompt, user_prompt

    @staticmethod
    def save_prompt_template(few_shot_examples: List[Dict], output_path: Path, train_distribution: str = ""):
        """Save system prompt plus few-shot examples to a text file."""
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        parts = [
            "=== SYSTEM PROMPT ===\n",
            PromptBuilder.build_system_prompt(train_distribution),
            "\n\n=== FEW-SHOT EXAMPLES ===\n"
        ]
        for i, ex in enumerate(few_shot_examples, 1):
            parts.append(f"\n--- Example {i} ---\n")
            parts.append(PromptBuilder.format_example(ex, include_answer=True))
        with open(output_path, 'w') as f:
            f.write(''.join(parts))
        logger.info(f"  Saved prompt template to: {output_path}")


# === OPENAI CLIENT CLASS ===

class OpenAIClient:
    """Handles OpenAI API calls with caching and retry logic."""

    def __init__(self, model: str = MODEL):
        """Initialize OpenAI client."""
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set!")

        self.client = OpenAI(api_key=api_key)
        self.model = model
        logger.info(f"Initialized OpenAI client with model: {model}")

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=60)
    )
    def predict(self, prompt: str) -> str:
        """
        Call OpenAI API with retry logic.

        Args:
            prompt: The prompt to send

        Returns:
            Response text from the model
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_completion_tokens=MAX_COMPLETION_TOKENS
        )

        return response.choices[0].message.content



# === RESPONSE PARSER CLASS ===

class ResponseParser:
    """Parses LLM responses to extract engagement bin predictions."""

    @staticmethod
    def parse(response_text: str) -> Optional[Dict]:
        """
        Extract engagement bin and reasoning.

        Args:
            response_text: Raw response from LLM

        Returns:
            Dictionary with bin, reasoning or None if parsing fails
        """
        # Extract reasoning (optional)
        reasoning_match = re.search(r'REASONING:\s*(.+?)(?=PREDICTION:|$)',
                                    response_text, re.DOTALL)
        reasoning = reasoning_match.group(1).strip() if reasoning_match else ""

        # Extract prediction - primary pattern: "bin=X"
        bin_match = re.search(r'PREDICTION:\s*bin\s*=\s*(\d+)',
                             response_text, re.IGNORECASE)

        if bin_match:
            bin_value = int(bin_match.group(1))
            if 0 <= bin_value <= 4:
                return {
                    "bin": bin_value,
                    "reasoning": reasoning
                }

        # Fallback: look for "bin X" or "Bin X" anywhere in response
        bin_fallback = re.search(r'bin\s+(\d+)', response_text, re.IGNORECASE)
        if bin_fallback:
            bin_value = int(bin_fallback.group(1))
            if 0 <= bin_value <= 4:
                return {
                    "bin": bin_value,
                    "reasoning": reasoning
                }

        # Fallback: look for engagement level descriptions
        text_lower = response_text.lower()
        if 'bin 0' in text_lower or 'zero engagement' in text_lower or 'no engagement' in text_lower:
            return {"bin": 0, "reasoning": reasoning}
        elif 'bin 4' in text_lower or '1000+' in text_lower or 'high engagement' in text_lower or 'viral' in text_lower:
            return {"bin": 4, "reasoning": reasoning}
        elif 'bin 3' in text_lower or 'moderate engagement' in text_lower:
            return {"bin": 3, "reasoning": reasoning}
        elif 'bin 2' in text_lower or 'low engagement' in text_lower:
            return {"bin": 2, "reasoning": reasoning}
        elif 'bin 1' in text_lower or 'very low' in text_lower:
            return {"bin": 1, "reasoning": reasoning}

        return None


def save_call_history(call_history: List[Dict], output_path: Path = RESULTS_DIR / "llm_call_history.json"):
    """Save LLM call history to a JSON file (only user prompts, not system prompts)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(call_history, f, indent=2)
    logger.info(f"  Saved LLM call history to: {output_path} ({len(call_history)} entries)")


# === EVALUATOR CLASS ===

class Evaluator:
    """Evaluates predictions and generates reports."""

    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Calculate classification metrics.

        Args:
            y_true: Actual bin values
            y_pred: Predicted bin values

        Returns:
            Dictionary of metrics
        """
        accuracy = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=BIN_LABELS, digits=4)
        cm = confusion_matrix(y_true, y_pred)

        return {
            "accuracy": accuracy,
            "classification_report": report,
            "confusion_matrix": cm
        }

    @staticmethod
    def generate_report(results_df: pd.DataFrame, candidate: str, train_df: pd.DataFrame):
        """
        Generate comprehensive evaluation report.

        Args:
            results_df: DataFrame with predictions
            candidate: Candidate name
            train_df: Training data for baseline comparison
        """
        logger.info("Generating evaluation report...")

        # Calculate overall metrics
        metrics = Evaluator.calculate_metrics(
            results_df['actual_bin'].values,
            results_df['predicted_bin'].values
        )

        # Create report
        report_lines = [
            "=" * 80,
            "USER-LEVEL FEW-SHOT LLM ENGAGEMENT BIN PREDICTION EVALUATION",
            "=" * 80,
            "",
            f"Model: {MODEL}",
            f"Candidate: {candidate.capitalize()}",
            f"Test Samples: {len(results_df)}",
            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            f"Overall Accuracy: {metrics['accuracy']:.4f}",
            "",
            "--- CLASSIFICATION REPORT ---",
            metrics['classification_report'],
            "",
            "--- CONFUSION MATRIX ---",
            "Rows: Actual bin, Columns: Predicted bin",
            str(metrics['confusion_matrix']),
            "",
            "--- PER-BIN ACCURACY ---"
        ]

        # Per-bin accuracy
        cm = metrics['confusion_matrix']
        for i in range(len(cm)):
            class_total = cm[i].sum()
            class_correct = cm[i, i]
            class_acc = class_correct / class_total if class_total > 0 else 0
            report_lines.append(f"  Bin {i} ({BIN_LABELS[i]}): {class_acc:.4f} ({class_correct}/{class_total})")

        report_lines.extend([
            "",
            "--- TRAINING DATA DISTRIBUTION ---",
            f"Train samples by bin:"
        ])

        for bin_val in range(5):
            count = (train_df['engagement_bin_numeric'] == bin_val).sum()
            pct = count / len(train_df) * 100
            report_lines.append(f"  Bin {bin_val} ({BIN_LABELS[bin_val]}): {count:,} ({pct:.1f}%)")

        report_lines.extend([
            "",
            "--- PARSING SUCCESS RATE ---",
            f"Successfully Parsed: {(~results_df['parse_error']).sum()} / {len(results_df)} ({(~results_df['parse_error']).mean()*100:.1f}%)",
            f"Parse Errors: {results_df['parse_error'].sum()}",
            "",
            "--- SAMPLE PREDICTIONS ---"
        ])

        # Add sample predictions
        for idx, (i, row) in enumerate(results_df.head(10).iterrows(), 1):
            report_lines.extend([
                "",
                f"Example {idx}:",
                f"  Tweet: {row['cleaned_tweet'][:100]}...",
                f"  Actual Bin: {row['actual_bin']} ({BIN_LABELS[row['actual_bin']]}) - {row['actual_engagement']} engagement",
                f"  Predicted Bin: {row['predicted_bin']} ({BIN_LABELS[int(row['predicted_bin'])]})",
                f"  Correct: {'✓' if row['actual_bin'] == row['predicted_bin'] else '✗'}",
                f"  Reasoning: {row['reasoning'][:150]}..." if len(row['reasoning']) > 150 else f"  Reasoning: {row['reasoning']}"
            ])

        report_lines.append("")
        report_lines.append("=" * 80)

        # Save report
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        report_path = RESULTS_DIR / f"{candidate}_userlevel_llm_bins_evaluation.txt"

        with open(report_path, 'w') as f:
            f.write('\n'.join(report_lines))

        logger.info(f"  Report saved to: {report_path}")

        # Print to console
        print('\n'.join(report_lines))

    @staticmethod
    def plot_confusion_matrix(results_df: pd.DataFrame, candidate: str):
        """
        Create confusion matrix visualization.

        Args:
            results_df: DataFrame with predictions
            candidate: Candidate name
        """
        logger.info("Creating confusion matrix plot...")

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        # Calculate confusion matrix
        cm = confusion_matrix(results_df['actual_bin'], results_df['predicted_bin'])

        # Normalize for coloring
        cm_normalized = np.zeros_like(cm, dtype=float)
        for i in range(cm.shape[0]):
            row_sum = cm[i].sum()
            if row_sum > 0:
                cm_normalized[i] = cm[i] / row_sum

        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))

        im = ax.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues, vmin=0, vmax=1)
        ax.set_title(f'User-Level Few-Shot LLM: Confusion Matrix ({candidate.capitalize()})', fontsize=14, pad=20)

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Proportion within row', rotation=270, labelpad=20)

        # Set ticks
        tick_marks = np.arange(len(BIN_LABELS))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(BIN_LABELS, rotation=45, ha='right')
        ax.set_yticklabels(BIN_LABELS)

        # Add counts
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                thresh = 0.5
                text_color = "white" if cm_normalized[i, j] > thresh else "black"
                ax.text(j, i, format(cm[i, j], 'd'),
                       ha="center", va="center", color=text_color, fontsize=12)

        ax.set_ylabel('Actual Engagement Bin', fontsize=12)
        ax.set_xlabel('Predicted Engagement Bin', fontsize=12)

        plt.tight_layout()
        cm_path = RESULTS_DIR / f"{candidate}_userlevel_llm_bins_confusion_matrix.png"
        plt.savefig(cm_path, dpi=150, bbox_inches='tight')
        plt.close()

        logger.info(f"  Saved confusion matrix to: {cm_path}")


# === MAIN PIPELINE ===

def main(candidate: str, n_test: int = 150, model: str = MODEL):
    """
    Main execution pipeline.

    Args:
        candidate: 'trump' or 'biden'
        n_test: Number of test samples to evaluate
        model: OpenAI model to use
    """
    logger.info("=" * 80)
    logger.info(f"USER-LEVEL FEW-SHOT LLM ENGAGEMENT BIN PREDICTION - {candidate.upper()}")
    logger.info("=" * 80)

    # 1. Load data using utility functions
    logger.info("\n[1/7] Loading data...")
    trump_df, biden_df = load_data('dataset/trump_features.csv', 'dataset/joe_features.csv')

    # Select candidate data
    if candidate.lower() == 'trump':
        df = trump_df
    elif candidate.lower() == 'biden':
        df = biden_df
    else:
        raise ValueError(f"Invalid candidate: {candidate}. Must be 'trump' or 'biden'")

    # Prepare LLM-specific features (includes user-level features)
    df = prepare_llm_features(df)

    # Split data using utility function
    train_df, val_df, test_df = split_data(df)

    # Combine train and val for LLM few-shot examples
    train_df = pd.concat([train_df, val_df], ignore_index=True)
    logger.info(f"  Train (including val): {len(train_df):,} samples")
    logger.info(f"  Test: {len(test_df):,} samples")

    # Sample test set if too large
    if len(test_df) > n_test:
        logger.info(f"Sampling {n_test} test samples with balanced coverage for the first 50...")

        prioritized_samples = []
        remaining_df = test_df.copy()

        # Aim for 10 per bin (5 bins = 50) when n_test allows; otherwise scale down
        target_per_bin = 10 if n_test >= 50 else max(1, n_test // 5)
        remaining_slots = n_test

        for bin_value in range(5):
            if remaining_slots <= 0:
                break

            bin_subset = remaining_df[remaining_df['engagement_bin_numeric'] == bin_value]
            if bin_subset.empty:
                logger.warning(f"  No samples available for bin {bin_value} in test set")
                continue

            take = min(len(bin_subset), target_per_bin, remaining_slots)
            sampled = bin_subset.sample(n=take, random_state=RANDOM_STATE + bin_value)
            prioritized_samples.append(sampled)
            remaining_df = remaining_df.drop(sampled.index)
            remaining_slots -= take

        selected_df = pd.concat(prioritized_samples) if prioritized_samples else pd.DataFrame(columns=test_df.columns)

        # Fill remaining slots with random samples
        if remaining_slots > 0 and not remaining_df.empty:
            extra = remaining_df.sample(
                n=min(remaining_slots, len(remaining_df)),
                random_state=RANDOM_STATE
            )
            selected_df = pd.concat([selected_df, extra], ignore_index=False)

        test_df = selected_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
        logger.info(f"  Selected {len(test_df)} samples")

    # 2. Select few-shot examples
    logger.info(f"\n[2/7] Selecting few-shot examples...")
    few_shot_examples = FewShotSelector.select_examples(train_df, N_FEW_SHOT_EXAMPLES)
    train_distribution_text = PromptBuilder.format_bin_distribution(train_df)
    PromptBuilder.save_prompt_template(
        few_shot_examples,
        RESULTS_DIR / "userlevel_LLM_prompt.txt",
        train_distribution=train_distribution_text
    )

    # 3. Initialize API client
    logger.info(f"\n[3/7] Initializing OpenAI client...")
    client = OpenAIClient(model=model)

    # Calculate training mode for fallback (most common bin)
    train_mode_bin = train_df['engagement_bin_numeric'].mode()[0]
    logger.info(f"  Training mode (most common bin): {train_mode_bin} ({BIN_LABELS[train_mode_bin]})")

    # 4. Make predictions
    logger.info(f"\n[4/7] Making predictions...")
    results = []
    call_history = []

    for idx, (_, row) in enumerate(test_df.iterrows(), 1):
        # Build prompt (returns full_prompt and user_prompt_only)
        full_prompt, user_prompt = PromptBuilder.build_full_prompt(
            few_shot_examples,
            row,
            train_distribution=train_distribution_text
        )

        # Make API call (no caching)
        try:
            response_text = client.predict(full_prompt)
            logger.info(f"  [{idx}/{len(test_df)}] API call successful")
            time.sleep(1)  # Rate limiting
        except Exception as e:
            logger.error(f"  [{idx}/{len(test_df)}] API call failed: {e}")
            response_text = "ERROR"

        # Parse response
        parsed = ResponseParser.parse(response_text)

        # Record result
        results.append({
            'tweet_id': row['tweet_id'],
            'cleaned_tweet': row['cleaned_tweet'],
            'actual_bin': row['engagement_bin_numeric'],
            'actual_engagement': row['engagement'],
            'predicted_bin': parsed['bin'] if parsed else train_mode_bin,
            'reasoning': parsed['reasoning'] if parsed else 'PARSE_ERROR',
            'parse_error': parsed is None
        })

        # Record call history (only user prompt, not system prompt)
        call_history.append({
            'tweet_id': row['tweet_id'],
            'user_prompt': user_prompt,
            'response': response_text,
            'timestamp': datetime.now().isoformat()
        })

        if idx % 10 == 0:
            logger.info(f"  Progress: {idx}/{len(test_df)} samples processed")

    results_df = pd.DataFrame(results)

    # 5. Save results
    logger.info(f"\n[5/7] Saving predictions...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / f"{candidate}_userlevel_llm_bins_predictions.csv"
    results_df.to_csv(output_path, index=False)
    logger.info(f"  Predictions saved to: {output_path}")

    # 6. Evaluate
    logger.info(f"\n[6/7] Evaluating predictions...")
    Evaluator.generate_report(results_df, candidate, train_df)

    # 7. Create visualizations
    logger.info(f"\n[7/7] Creating visualizations...")
    Evaluator.plot_confusion_matrix(results_df, candidate)

    # Save call history
    save_call_history(call_history)

    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="User-Level Few-Shot LLM Engagement Bin Prediction using OpenAI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python models/userlevel_LLM.py --candidate trump --n_test 150
  python models/userlevel_LLM.py --candidate biden --n_test 100 --model gpt-4o
        """
    )

    parser.add_argument(
        "--candidate",
        type=str,
        choices=['trump', 'biden'],
        default='trump',
        help="Candidate to analyze (default: trump)"
    )

    parser.add_argument(
        "--n_test",
        type=int,
        default=150,
        help="Number of test samples to evaluate (default: 150)"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        choices=['gpt-4o-mini', 'gpt-4o', 'o3-mini'],
        help="OpenAI model to use (default: gpt-4o-mini)"
    )

    args = parser.parse_args()

    # Check API key
    if not os.environ.get("OPENAI_API_KEY"):
        logger.error("ERROR: OPENAI_API_KEY environment variable not set!")
        logger.error("Please set it with: export OPENAI_API_KEY='sk-...'")
        sys.exit(1)

    # Run pipeline
    try:
        main(args.candidate, args.n_test, args.model)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)
