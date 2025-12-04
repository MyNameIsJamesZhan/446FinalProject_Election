#!/usr/bin/env python3
"""
Exploratory Data Analysis Script for 2020 US Election Tweet Data

This script performs comprehensive EDA on tweet data related to the 2020
U.S. Presidential Election, analyzing tweets mentioning Donald Trump and Joe Biden.

Author: Generated from EDA.ipynb
Date: 2025-12-03
"""

import sys
import os
import argparse
import logging
import time
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, Dict, List, Any
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set style for matplotlib
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


# ============================================
# CUSTOM EXCEPTIONS
# ============================================

class EDAError(Exception):
    """Base exception for EDA errors"""
    pass


class DataLoadError(EDAError):
    """Raised when data cannot be loaded"""
    pass


class FeatureEngineeringError(EDAError):
    """Raised during feature engineering"""
    pass


class VisualizationError(EDAError):
    """Raised during visualization generation"""
    pass


# ============================================
# CONFIGURATION
# ============================================

@dataclass
class EDAConfig:
    """Configuration for EDA analysis"""

    # Input paths
    input_dir: Path = Path("dataset")
    trump_input_file: str = "trump_cleaned.csv"
    joe_input_file: str = "joe_cleaned.csv"

    # Output paths
    output_dir: Path = Path("result/EDA")

    # Analysis parameters
    tfidf_max_features: int = 5000
    tfidf_top_k: int = 5
    tfidf_min_df: int = 20
    tfidf_max_df: float = 0.05

    # Visualization parameters
    figure_dpi: int = 300
    wordcloud_width: int = 800
    wordcloud_height: int = 600
    wordcloud_max_words: int = 100
    no_display: bool = False

    # Engagement thresholds
    engagement_bins: List[float] = field(default_factory=lambda: [-1, 0, 10, 100, 1000, float('inf')])
    engagement_labels: List[str] = field(default_factory=lambda: ['0', '1-10', '11-100', '101-1000', '1000+'])

    # Performance settings
    chunk_size: int = 50000
    n_jobs: int = -1

    def __post_init__(self):
        """Convert paths to Path objects"""
        self.input_dir = Path(self.input_dir)
        self.output_dir = Path(self.output_dir)


# ============================================
# LOGGING SETUP
# ============================================

def setup_logging(verbose: bool = False, quiet: bool = False, log_file: Path = None) -> logging.Logger:
    """
    Configure logging with appropriate level and format.

    Args:
        verbose: Enable DEBUG level logging
        quiet: Only show WARNING and above
        log_file: Optional file path for log output

    Returns:
        Configured logger instance
    """
    # Determine logging level
    if quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO

    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # Configure root logger
    logger = logging.getLogger()
    logger.setLevel(level)
    logger.handlers = []  # Clear existing handlers
    logger.addHandler(console_handler)

    # Optional file handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ============================================
# MAIN ANALYZER CLASS
# ============================================

class EDAAnalyzer:
    """Main EDA analyzer class encapsulating all functionality"""

    def __init__(self, config: EDAConfig):
        """
        Initialize analyzer with configuration.

        Args:
            config: EDAConfig instance with all parameters
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.trump_df = None
        self.joe_df = None

    # ============================================
    # DATA MANAGEMENT
    # ============================================

    def setup_output_directory(self) -> None:
        """Create output directory structure"""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info(f"Output directory ready: {self.config.output_dir}")

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load Trump and Biden tweet datasets.

        Returns:
            Tuple of (trump_df, joe_df)

        Raises:
            DataLoadError: If files cannot be loaded
        """
        try:
            trump_path = self.config.input_dir / self.config.trump_input_file
            joe_path = self.config.input_dir / self.config.joe_input_file

            self.logger.info(f"Loading Trump data from {trump_path}")
            if not trump_path.exists():
                raise DataLoadError(f"Trump data file not found: {trump_path}")

            trump_df = pd.read_csv(trump_path, lineterminator='\n')
            self.logger.info(f"Loaded {len(trump_df):,} Trump tweets")

            self.logger.info(f"Loading Biden data from {joe_path}")
            if not joe_path.exists():
                raise DataLoadError(f"Biden data file not found: {joe_path}")

            joe_df = pd.read_csv(joe_path, lineterminator='\n')
            self.logger.info(f"Loaded {len(joe_df):,} Biden tweets")

            return trump_df, joe_df

        except pd.errors.ParserError as e:
            self.logger.error(f"CSV parsing error: {e}")
            raise DataLoadError(f"Failed to parse CSV: {e}")
        except Exception as e:
            self.logger.error(f"Unexpected error loading data: {e}")
            raise DataLoadError(f"Data loading failed: {e}")

    def preprocess_data(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """
        Clean and preprocess data.

        Args:
            trump_df: Trump tweets DataFrame
            joe_df: Biden tweets DataFrame
        """
        self.logger.info("Preprocessing data...")

        # Remove 'index' column from joe_df if it exists
        if 'index' in joe_df.columns:
            joe_df.drop(columns=['index'], inplace=True)
            self.logger.debug("Removed 'index' column from Biden dataset")

        # Drop unnecessary columns
        columns_to_drop = ['source', 'user_location', 'lat', 'long',
                          'city', 'country', 'continent', 'state', 'state_code', 'tweet']

        for df, name in [(trump_df, "Trump"), (joe_df, "Biden")]:
            existing_cols = [col for col in columns_to_drop if col in df.columns]
            if existing_cols:
                df.drop(columns=existing_cols, inplace=True)
                self.logger.debug(f"Dropped {len(existing_cols)} columns from {name} dataset")

        self.logger.info("Preprocessing completed")

    def validate_data(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> bool:
        """
        Validate required columns exist.

        Args:
            trump_df: Trump tweets DataFrame
            joe_df: Biden tweets DataFrame

        Returns:
            True if validation passes

        Raises:
            DataLoadError: If required columns are missing
        """
        required_columns = ['cleaned_tweet', 'likes', 'retweet_count', 'user_followers_count']

        for df, name in [(trump_df, "Trump"), (joe_df, "Biden")]:
            missing = [col for col in required_columns if col not in df.columns]
            if missing:
                raise DataLoadError(f"{name} dataset missing required columns: {missing}")

        self.logger.debug("Data validation passed")
        return True

    # ============================================
    # FEATURE ENGINEERING
    # ============================================

    def engineer_features(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """
        Create all derived features.

        Args:
            trump_df: Trump tweets DataFrame
            joe_df: Biden tweets DataFrame
        """
        self.logger.info("Engineering features...")

        # Generate sentiment scores
        self.generate_sentiment_analysis(trump_df, joe_df)

        # Create engagement features
        self.create_engagement_features(trump_df, joe_df)

        # Create text metrics
        for df, name in [(trump_df, "Trump"), (joe_df, "Biden")]:
            df['word_count'] = df['cleaned_tweet'].astype(str).str.split().str.len()
            self.logger.debug(f"{name} word count: mean={df['word_count'].mean():.2f}, median={df['word_count'].median():.2f}")

        self.logger.info("Feature engineering completed")

    def generate_sentiment_analysis(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """
        Compute VADER sentiment scores.

        Args:
            trump_df: Trump tweets DataFrame
            joe_df: Biden tweets DataFrame
        """
        self.logger.info("Starting sentiment analysis...")

        # Download NLTK data if needed
        try:
            nltk.data.find('vader_lexicon')
        except LookupError:
            self.logger.info("Downloading VADER lexicon...")
            nltk.download('vader_lexicon', quiet=True)

        sia = SentimentIntensityAnalyzer()

        # Process each dataset
        for df, name in [(trump_df, "Trump"), (joe_df, "Biden")]:
            self.logger.info(f"Computing sentiment for {len(df):,} {name} tweets")

            sentiments = []
            chunk_size = self.config.chunk_size

            for i in range(0, len(df), chunk_size):
                chunk = df['cleaned_tweet'].iloc[i:i+chunk_size]
                chunk_sentiments = chunk.astype(str).apply(
                    lambda x: sia.polarity_scores(x)['compound']
                )
                sentiments.extend(chunk_sentiments)

                if (i + chunk_size) % 100000 == 0:
                    self.logger.debug(f"  Processed {min(i + chunk_size, len(df)):,} tweets...")

            df['sentiment'] = sentiments
            self.logger.info(f"Completed {name} sentiment analysis: mean={df['sentiment'].mean():.4f}")

    def create_engagement_features(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """
        Create engagement and engagement_bin features.

        Args:
            trump_df: Trump tweets DataFrame
            joe_df: Biden tweets DataFrame
        """
        for df, name in [(trump_df, "Trump"), (joe_df, "Biden")]:
            # Calculate total engagement
            df['engagement'] = df['likes'] + df['retweet_count']

            # Create categorical bins
            df['engagement_bin'] = pd.cut(
                df['engagement'],
                bins=self.config.engagement_bins,
                labels=self.config.engagement_labels
            )

            # Create numeric version
            df['engagement_bin_numeric'] = df['engagement_bin'].cat.codes

            # Log distribution
            dist = df['engagement_bin'].value_counts().sort_index()
            self.logger.debug(f"{name} engagement distribution:\n{dist}")

    # ============================================
    # STATISTICAL ANALYSIS
    # ============================================

    def compute_summary_statistics(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute comprehensive summary statistics.

        Args:
            trump_df: Trump tweets DataFrame
            joe_df: Biden tweets DataFrame

        Returns:
            Dictionary with summary statistics
        """
        self.logger.info("Computing summary statistics...")

        stats = {}

        for df, name in [(trump_df, "Trump"), (joe_df, "Biden")]:
            stats[name] = {
                'total_tweets': len(df),
                'word_count_mean': df['word_count'].mean(),
                'word_count_median': df['word_count'].median(),
                'word_count_std': df['word_count'].std(),
                'sentiment_mean': df['sentiment'].mean(),
                'sentiment_median': df['sentiment'].median(),
                'sentiment_std': df['sentiment'].std(),
                'engagement_mean': df['engagement'].mean(),
                'engagement_median': df['engagement'].median(),
                'engagement_std': df['engagement'].std(),
                'zero_likes_pct': (df['likes'] == 0).mean() * 100,
                'zero_engagement_pct': (df['engagement'] == 0).mean() * 100,
                'engagement_distribution': df['engagement_bin'].value_counts().to_dict(),
            }

        return stats

    def compute_correlations(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculate correlation matrices and key correlations.

        Args:
            trump_df: Trump tweets DataFrame
            joe_df: Biden tweets DataFrame

        Returns:
            Dictionary with correlation data
        """
        self.logger.info("Computing correlations...")

        correlations = {}
        features = ['engagement', 'word_count', 'sentiment', 'user_followers_count']

        for df, name in [(trump_df, "Trump"), (joe_df, "Biden")]:
            corr_matrix = df[features].corr()
            correlations[name] = {
                'matrix': corr_matrix,
                'engagement_word_count': corr_matrix.loc['engagement', 'word_count'],
                'engagement_sentiment': corr_matrix.loc['engagement', 'sentiment'],
                'engagement_followers': corr_matrix.loc['engagement', 'user_followers_count'],
            }

            self.logger.debug(f"{name} key correlations:")
            self.logger.debug(f"  engagement vs word_count: {correlations[name]['engagement_word_count']:.4f}")
            self.logger.debug(f"  engagement vs sentiment: {correlations[name]['engagement_sentiment']:.4f}")
            self.logger.debug(f"  engagement vs followers: {correlations[name]['engagement_followers']:.4f}")

        return correlations

    def analyze_high_engagement_tweets(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze top engagement tweets.

        Args:
            trump_df: Trump tweets DataFrame
            joe_df: Biden tweets DataFrame

        Returns:
            Dictionary with high engagement analysis
        """
        self.logger.info("Analyzing high engagement tweets...")

        analysis = {}

        for df, name in [(trump_df, "Trump"), (joe_df, "Biden")]:
            # Top 10% threshold
            top10_threshold = df['engagement'].quantile(0.9)
            top10_tweets = df[df['engagement'] >= top10_threshold]

            # Top 25% threshold
            top25_threshold = df['engagement'].quantile(0.75)
            top25_tweets = df[df['engagement'] >= top25_threshold]

            analysis[name] = {
                'top10_threshold': top10_threshold,
                'top10_count': len(top10_tweets),
                'top25_threshold': top25_threshold,
                'top25_count': len(top25_tweets),
                'top10_mean_sentiment': top10_tweets['sentiment'].mean(),
                'top10_mean_word_count': top10_tweets['word_count'].mean(),
            }

            self.logger.debug(f"{name} high engagement: top10%={top10_threshold:.0f}, top25%={top25_threshold:.0f}")

        return analysis

    # ============================================
    # TF-IDF & KEYWORD EXTRACTION
    # ============================================

    def extract_tfidf_keywords(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> Tuple:
        """
        Extract TF-IDF keywords for all tweets.

        Args:
            trump_df: Trump tweets DataFrame
            joe_df: Biden tweets DataFrame

        Returns:
            Tuple of (trump_vectorizer, joe_vectorizer)
        """
        self.logger.info("Extracting TF-IDF keywords...")

        vectorizers = {}

        for df, name in [(trump_df, "Trump"), (joe_df, "Biden")]:
            self.logger.info(f"Processing {len(df):,} {name} tweets")

            # Create vectorizer
            vectorizer = TfidfVectorizer(
                max_features=self.config.tfidf_max_features,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=self.config.tfidf_min_df,
                max_df=self.config.tfidf_max_df,
                dtype=np.float32
            )

            # Fit and transform
            tfidf_matrix = vectorizer.fit_transform(df['cleaned_tweet'].astype(str))
            feature_names = vectorizer.get_feature_names_out()

            self.logger.debug(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
            self.logger.debug(f"Memory usage: {tfidf_matrix.data.nbytes / 1e6:.2f} MB")

            # Extract top keywords per tweet
            keywords_list = []
            scores_list = []

            for i in range(tfidf_matrix.shape[0]):
                doc_vector = tfidf_matrix[i].toarray().flatten()
                top_indices = doc_vector.argsort()[-self.config.tfidf_top_k:][::-1]
                keywords = [feature_names[idx] for idx in top_indices if doc_vector[idx] > 0]
                scores = [float(doc_vector[idx]) for idx in top_indices if doc_vector[idx] > 0]
                keywords_list.append(keywords)
                scores_list.append(scores)

                if (i + 1) % 100000 == 0:
                    self.logger.debug(f"  Extracted keywords for {i+1:,} tweets")

            df['tfidf_keywords'] = keywords_list
            df['tfidf_scores'] = scores_list
            df['tfidf_keywords_str'] = df['tfidf_keywords'].apply(lambda x: ', '.join(x) if x else '')

            vectorizers[name] = vectorizer

        self.logger.info("TF-IDF extraction completed")
        return vectorizers

    def analyze_keyword_frequencies(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute keyword frequency distributions.

        Args:
            trump_df: Trump tweets DataFrame
            joe_df: Biden tweets DataFrame

        Returns:
            Dictionary with keyword frequencies
        """
        self.logger.info("Analyzing keyword frequencies...")

        keyword_data = {}

        for df, name in [(trump_df, "Trump"), (joe_df, "Biden")]:
            # Flatten all keywords
            all_keywords = []
            for keywords in df['tfidf_keywords']:
                all_keywords.extend(keywords)

            # Count frequencies
            keyword_counts = Counter(all_keywords)
            top_keywords = keyword_counts.most_common(30)

            keyword_data[name] = {
                'top_keywords': top_keywords,
                'total_unique': len(keyword_counts),
            }

            self.logger.debug(f"{name} top 10 keywords:")
            for kw, count in top_keywords[:10]:
                self.logger.debug(f"  {kw}: {count:,}")

        return keyword_data

    def compute_keyword_enrichment(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculate keyword enrichment in high-engagement tweets.

        Args:
            trump_df: Trump tweets DataFrame
            joe_df: Biden tweets DataFrame

        Returns:
            Dictionary with enrichment data
        """
        self.logger.info("Computing keyword enrichment...")

        enrichment = {}

        for df, name in [(trump_df, "Trump"), (joe_df, "Biden")]:
            # Top 25% threshold
            top25_threshold = df['engagement'].quantile(0.75)
            top_tweets = df[df['engagement'] >= top25_threshold]
            bottom_tweets = df[df['engagement'] < top25_threshold]

            # Get keywords from each group
            top_keywords = []
            for keywords in top_tweets['tfidf_keywords']:
                top_keywords.extend(keywords)

            bottom_keywords = []
            for keywords in bottom_tweets['tfidf_keywords']:
                bottom_keywords.extend(keywords)

            # Count frequencies
            top_counts = Counter(top_keywords)
            bottom_counts = Counter(bottom_keywords)

            # Calculate enrichment ratios
            enrichment_ratios = {}
            for keyword in top_counts.keys():
                if keyword in bottom_counts:
                    top_freq = top_counts[keyword] / len(top_tweets)
                    bottom_freq = bottom_counts[keyword] / len(bottom_tweets)
                    if bottom_freq > 0:
                        enrichment_ratios[keyword] = top_freq / bottom_freq

            # Sort by enrichment
            sorted_enrichment = sorted(enrichment_ratios.items(), key=lambda x: x[1], reverse=True)

            enrichment[name] = {
                'top_enriched': sorted_enrichment[:20],
                'top_keywords_high_engagement': top_counts.most_common(20),
            }

            self.logger.debug(f"{name} top enriched keywords:")
            for kw, ratio in sorted_enrichment[:5]:
                self.logger.debug(f"  {kw}: {ratio:.2f}x")

        return enrichment

    # ============================================
    # VISUALIZATION METHODS
    # ============================================

    def create_all_visualizations(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """Generate all visualizations"""
        self.logger.info("Creating visualizations...")

        self.plot_sentiment_distribution(trump_df, joe_df)
        self.plot_engagement_distribution(trump_df, joe_df)
        self.plot_follower_distribution(trump_df, joe_df)
        self.plot_tweet_length_distribution(trump_df, joe_df)
        self.plot_correlation_heatmap(trump_df, joe_df)

    def plot_sentiment_distribution(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """Create sentiment distribution histogram"""
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # Trump
            axes[0].hist(trump_df['sentiment'], bins=50, color='red', alpha=0.7, edgecolor='black')
            axes[0].axvline(trump_df['sentiment'].mean(), color='darkred', linestyle='--', linewidth=2,
                           label=f'Mean: {trump_df["sentiment"].mean():.3f}')
            axes[0].set_xlabel('Sentiment Score')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title('Trump Tweets - Sentiment Distribution')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # Biden
            axes[1].hist(joe_df['sentiment'], bins=50, color='blue', alpha=0.7, edgecolor='black')
            axes[1].axvline(joe_df['sentiment'].mean(), color='darkblue', linestyle='--', linewidth=2,
                           label=f'Mean: {joe_df["sentiment"].mean():.3f}')
            axes[1].set_xlabel('Sentiment Score')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title('Biden Tweets - Sentiment Distribution')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            output_path = self.config.output_dir / '01_sentiment_distribution.png'
            plt.savefig(output_path, dpi=self.config.figure_dpi, bbox_inches='tight')
            self.logger.info(f"Saved: {output_path}")

            if not self.config.no_display:
                plt.show()
            plt.close()

        except Exception as e:
            self.logger.error(f"Failed to create sentiment distribution: {e}")
            plt.close('all')

    def plot_engagement_distribution(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """Create engagement category bar chart"""
        try:
            fig, ax = plt.subplots(figsize=(12, 6))

            # Get value counts
            trump_counts = trump_df['engagement_bin'].value_counts().sort_index()
            joe_counts = joe_df['engagement_bin'].value_counts().sort_index()

            # Create bar positions
            x = np.arange(len(trump_counts))
            width = 0.35

            # Plot bars
            ax.bar(x - width/2, trump_counts.values, width, label='Trump', color='red', alpha=0.7)
            ax.bar(x + width/2, joe_counts.values, width, label='Biden', color='blue', alpha=0.7)

            ax.set_xlabel('Engagement Category')
            ax.set_ylabel('Number of Tweets')
            ax.set_title('Engagement Distribution by Category')
            ax.set_xticks(x)
            ax.set_xticklabels(trump_counts.index)
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')

            plt.tight_layout()
            output_path = self.config.output_dir / '02_engagement_distribution.png'
            plt.savefig(output_path, dpi=self.config.figure_dpi, bbox_inches='tight')
            self.logger.info(f"Saved: {output_path}")

            if not self.config.no_display:
                plt.show()
            plt.close()

        except Exception as e:
            self.logger.error(f"Failed to create engagement distribution: {e}")
            plt.close('all')

    def plot_follower_distribution(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """Create follower count distribution (log scale)"""
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # Trump
            axes[0].hist(np.log10(trump_df['user_followers_count'] + 1), bins=50,
                        color='red', alpha=0.7, edgecolor='black')
            axes[0].set_xlabel('Log10(Followers + 1)')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title('Trump Tweets - Follower Count Distribution')
            axes[0].grid(True, alpha=0.3)

            # Biden
            axes[1].hist(np.log10(joe_df['user_followers_count'] + 1), bins=50,
                        color='blue', alpha=0.7, edgecolor='black')
            axes[1].set_xlabel('Log10(Followers + 1)')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title('Biden Tweets - Follower Count Distribution')
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            output_path = self.config.output_dir / '03_follower_count_distribution.png'
            plt.savefig(output_path, dpi=self.config.figure_dpi, bbox_inches='tight')
            self.logger.info(f"Saved: {output_path}")

            if not self.config.no_display:
                plt.show()
            plt.close()

        except Exception as e:
            self.logger.error(f"Failed to create follower distribution: {e}")
            plt.close('all')

    def plot_tweet_length_distribution(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """Create tweet length (word count) histogram"""
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # Trump
            axes[0].hist(trump_df['word_count'], bins=50, range=(0, 50),
                        color='red', alpha=0.7, edgecolor='black')
            axes[0].axvline(trump_df['word_count'].mean(), color='darkred', linestyle='--',
                           linewidth=2, label=f'Mean: {trump_df["word_count"].mean():.1f}')
            axes[0].set_xlabel('Word Count')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title('Trump Tweets - Length Distribution')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # Biden
            axes[1].hist(joe_df['word_count'], bins=50, range=(0, 50),
                        color='blue', alpha=0.7, edgecolor='black')
            axes[1].axvline(joe_df['word_count'].mean(), color='darkblue', linestyle='--',
                           linewidth=2, label=f'Mean: {joe_df["word_count"].mean():.1f}')
            axes[1].set_xlabel('Word Count')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title('Biden Tweets - Length Distribution')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            output_path = self.config.output_dir / '04_tweet_length_distribution.png'
            plt.savefig(output_path, dpi=self.config.figure_dpi, bbox_inches='tight')
            self.logger.info(f"Saved: {output_path}")

            if not self.config.no_display:
                plt.show()
            plt.close()

        except Exception as e:
            self.logger.error(f"Failed to create tweet length distribution: {e}")
            plt.close('all')

    def plot_correlation_heatmap(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """Create correlation heatmaps"""
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            features = ['engagement', 'word_count', 'sentiment', 'user_followers_count']

            # Trump
            trump_corr = trump_df[features].corr()
            sns.heatmap(trump_corr, annot=True, fmt='.3f', cmap='Reds', ax=axes[0],
                       cbar_kws={'label': 'Correlation'})
            axes[0].set_title('Trump Tweets - Correlation Matrix')

            # Biden
            joe_corr = joe_df[features].corr()
            sns.heatmap(joe_corr, annot=True, fmt='.3f', cmap='Blues', ax=axes[1],
                       cbar_kws={'label': 'Correlation'})
            axes[1].set_title('Biden Tweets - Correlation Matrix')

            plt.tight_layout()
            output_path = self.config.output_dir / '05_correlation_heatmap.png'
            plt.savefig(output_path, dpi=self.config.figure_dpi, bbox_inches='tight')
            self.logger.info(f"Saved: {output_path}")

            if not self.config.no_display:
                plt.show()
            plt.close()

        except Exception as e:
            self.logger.error(f"Failed to create correlation heatmap: {e}")
            plt.close('all')

    def plot_top_keywords(self, keyword_data: Dict[str, Any]) -> None:
        """Create keyword frequency bar charts"""
        try:
            # Trump keywords
            fig, ax = plt.subplots(figsize=(10, 8))
            trump_keywords = keyword_data['Trump']['top_keywords'][:20]
            words, counts = zip(*trump_keywords)

            y_pos = np.arange(len(words))
            ax.barh(y_pos, counts, color='red', alpha=0.7)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(words)
            ax.invert_yaxis()
            ax.set_xlabel('Frequency')
            ax.set_title('Trump Tweets - Top 20 Keywords')
            ax.grid(True, alpha=0.3, axis='x')

            plt.tight_layout()
            output_path = self.config.output_dir / '06_top_keywords_trump.png'
            plt.savefig(output_path, dpi=self.config.figure_dpi, bbox_inches='tight')
            self.logger.info(f"Saved: {output_path}")
            if not self.config.no_display:
                plt.show()
            plt.close()

            # Biden keywords
            fig, ax = plt.subplots(figsize=(10, 8))
            joe_keywords = keyword_data['Biden']['top_keywords'][:20]
            words, counts = zip(*joe_keywords)

            y_pos = np.arange(len(words))
            ax.barh(y_pos, counts, color='blue', alpha=0.7)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(words)
            ax.invert_yaxis()
            ax.set_xlabel('Frequency')
            ax.set_title('Biden Tweets - Top 20 Keywords')
            ax.grid(True, alpha=0.3, axis='x')

            plt.tight_layout()
            output_path = self.config.output_dir / '07_top_keywords_biden.png'
            plt.savefig(output_path, dpi=self.config.figure_dpi, bbox_inches='tight')
            self.logger.info(f"Saved: {output_path}")
            if not self.config.no_display:
                plt.show()
            plt.close()

            # Comparison
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))

            # Trump side
            words_t, counts_t = zip(*keyword_data['Trump']['top_keywords'][:20])
            y_pos = np.arange(len(words_t))
            axes[0].barh(y_pos, counts_t, color='red', alpha=0.7)
            axes[0].set_yticks(y_pos)
            axes[0].set_yticklabels(words_t)
            axes[0].invert_yaxis()
            axes[0].set_xlabel('Frequency')
            axes[0].set_title('Trump - Top 20 Keywords')
            axes[0].grid(True, alpha=0.3, axis='x')

            # Biden side
            words_b, counts_b = zip(*keyword_data['Biden']['top_keywords'][:20])
            y_pos = np.arange(len(words_b))
            axes[1].barh(y_pos, counts_b, color='blue', alpha=0.7)
            axes[1].set_yticks(y_pos)
            axes[1].set_yticklabels(words_b)
            axes[1].invert_yaxis()
            axes[1].set_xlabel('Frequency')
            axes[1].set_title('Biden - Top 20 Keywords')
            axes[1].grid(True, alpha=0.3, axis='x')

            plt.tight_layout()
            output_path = self.config.output_dir / '08_top_keywords_comparison.png'
            plt.savefig(output_path, dpi=self.config.figure_dpi, bbox_inches='tight')
            self.logger.info(f"Saved: {output_path}")
            if not self.config.no_display:
                plt.show()
            plt.close()

        except Exception as e:
            self.logger.error(f"Failed to create keyword plots: {e}")
            plt.close('all')

    def plot_high_engagement_keywords(self, enrichment: Dict[str, Any]) -> None:
        """Create high-engagement keyword visualization"""
        try:
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))

            # Trump enriched keywords
            trump_enriched = enrichment['Trump']['top_enriched'][:15]
            if trump_enriched:
                words, ratios = zip(*trump_enriched)
                y_pos = np.arange(len(words))
                axes[0].barh(y_pos, ratios, color='red', alpha=0.7)
                axes[0].set_yticks(y_pos)
                axes[0].set_yticklabels(words)
                axes[0].invert_yaxis()
                axes[0].set_xlabel('Enrichment Ratio')
                axes[0].set_title('Trump - Top Enriched Keywords (High vs Low Engagement)')
                axes[0].grid(True, alpha=0.3, axis='x')

            # Biden enriched keywords
            joe_enriched = enrichment['Biden']['top_enriched'][:15]
            if joe_enriched:
                words, ratios = zip(*joe_enriched)
                y_pos = np.arange(len(words))
                axes[1].barh(y_pos, ratios, color='blue', alpha=0.7)
                axes[1].set_yticks(y_pos)
                axes[1].set_yticklabels(words)
                axes[1].invert_yaxis()
                axes[1].set_xlabel('Enrichment Ratio')
                axes[1].set_title('Biden - Top Enriched Keywords (High vs Low Engagement)')
                axes[1].grid(True, alpha=0.3, axis='x')

            plt.tight_layout()
            output_path = self.config.output_dir / '09_high_engagement_keywords.png'
            plt.savefig(output_path, dpi=self.config.figure_dpi, bbox_inches='tight')
            self.logger.info(f"Saved: {output_path}")
            if not self.config.no_display:
                plt.show()
            plt.close()

        except Exception as e:
            self.logger.error(f"Failed to create high engagement keywords plot: {e}")
            plt.close('all')

    # ============================================
    # WORD CLOUD GENERATION
    # ============================================

    def generate_wordclouds_text(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """Generate word clouds from full tweet text (2x2 grid)"""
        try:
            self.logger.info("Generating word clouds from full text...")

            # Stopwords including candidate names
            stopwords = set([
                'trump', 'donald', 'donaldtrump', 'biden', 'joe', 'joebiden',
                'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during',
                'is', 'are', 'was', 'were', 'be', 'been', 'being',
                'have', 'has', 'had', 'do', 'does', 'did',
                'will', 'would', 'could', 'should',
                'https', 'http', 'com', 'www', 'co',
            ])

            fig, axes = plt.subplots(2, 2, figsize=(16, 16))

            # Trump - All tweets
            trump_text = ' '.join(trump_df['cleaned_tweet'].astype(str))
            wc_trump_all = WordCloud(
                width=self.config.wordcloud_width,
                height=self.config.wordcloud_height,
                max_words=self.config.wordcloud_max_words,
                background_color='white',
                stopwords=stopwords,
                colormap='Reds'
            ).generate(trump_text)
            axes[0, 0].imshow(wc_trump_all, interpolation='bilinear')
            axes[0, 0].axis('off')
            axes[0, 0].set_title('Trump - All Tweets', fontsize=14, fontweight='bold')

            # Trump - Top 25%
            top25_trump = trump_df[trump_df['engagement'] >= trump_df['engagement'].quantile(0.75)]
            trump_text_top = ' '.join(top25_trump['cleaned_tweet'].astype(str))
            wc_trump_top = WordCloud(
                width=self.config.wordcloud_width,
                height=self.config.wordcloud_height,
                max_words=self.config.wordcloud_max_words,
                background_color='white',
                stopwords=stopwords,
                colormap='Reds'
            ).generate(trump_text_top)
            axes[0, 1].imshow(wc_trump_top, interpolation='bilinear')
            axes[0, 1].axis('off')
            axes[0, 1].set_title('Trump - Top 25% Engagement', fontsize=14, fontweight='bold')

            # Biden - All tweets
            joe_text = ' '.join(joe_df['cleaned_tweet'].astype(str))
            wc_joe_all = WordCloud(
                width=self.config.wordcloud_width,
                height=self.config.wordcloud_height,
                max_words=self.config.wordcloud_max_words,
                background_color='white',
                stopwords=stopwords,
                colormap='Blues'
            ).generate(joe_text)
            axes[1, 0].imshow(wc_joe_all, interpolation='bilinear')
            axes[1, 0].axis('off')
            axes[1, 0].set_title('Biden - All Tweets', fontsize=14, fontweight='bold')

            # Biden - Top 25%
            top25_joe = joe_df[joe_df['engagement'] >= joe_df['engagement'].quantile(0.75)]
            joe_text_top = ' '.join(top25_joe['cleaned_tweet'].astype(str))
            wc_joe_top = WordCloud(
                width=self.config.wordcloud_width,
                height=self.config.wordcloud_height,
                max_words=self.config.wordcloud_max_words,
                background_color='white',
                stopwords=stopwords,
                colormap='Blues'
            ).generate(joe_text_top)
            axes[1, 1].imshow(wc_joe_top, interpolation='bilinear')
            axes[1, 1].axis('off')
            axes[1, 1].set_title('Biden - Top 25% Engagement', fontsize=14, fontweight='bold')

            plt.tight_layout()
            output_path = self.config.output_dir / '10_wordclouds_all_tweets.png'
            plt.savefig(output_path, dpi=self.config.figure_dpi, bbox_inches='tight')
            self.logger.info(f"Saved: {output_path}")
            if not self.config.no_display:
                plt.show()
            plt.close()

        except Exception as e:
            self.logger.error(f"Failed to create text word clouds: {e}")
            plt.close('all')

    def generate_wordclouds_tfidf(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """Generate word clouds from TF-IDF keywords (2x2 grid)"""
        try:
            self.logger.info("Generating word clouds from TF-IDF keywords...")

            fig, axes = plt.subplots(2, 2, figsize=(16, 16))

            # Trump - All tweets (from TF-IDF keywords)
            trump_keywords = ' '.join(trump_df['tfidf_keywords_str'].astype(str))
            wc_trump_all = WordCloud(
                width=self.config.wordcloud_width,
                height=self.config.wordcloud_height,
                max_words=self.config.wordcloud_max_words,
                background_color='white',
                colormap='Reds'
            ).generate(trump_keywords)
            axes[0, 0].imshow(wc_trump_all, interpolation='bilinear')
            axes[0, 0].axis('off')
            axes[0, 0].set_title('Trump - TF-IDF Keywords (All)', fontsize=14, fontweight='bold')

            # Trump - Top 25%
            top25_trump = trump_df[trump_df['engagement'] >= trump_df['engagement'].quantile(0.75)]
            trump_keywords_top = ' '.join(top25_trump['tfidf_keywords_str'].astype(str))
            wc_trump_top = WordCloud(
                width=self.config.wordcloud_width,
                height=self.config.wordcloud_height,
                max_words=self.config.wordcloud_max_words,
                background_color='white',
                colormap='Reds'
            ).generate(trump_keywords_top)
            axes[0, 1].imshow(wc_trump_top, interpolation='bilinear')
            axes[0, 1].axis('off')
            axes[0, 1].set_title('Trump - TF-IDF Keywords (Top 25%)', fontsize=14, fontweight='bold')

            # Biden - All tweets (from TF-IDF keywords)
            joe_keywords = ' '.join(joe_df['tfidf_keywords_str'].astype(str))
            wc_joe_all = WordCloud(
                width=self.config.wordcloud_width,
                height=self.config.wordcloud_height,
                max_words=self.config.wordcloud_max_words,
                background_color='white',
                colormap='Blues'
            ).generate(joe_keywords)
            axes[1, 0].imshow(wc_joe_all, interpolation='bilinear')
            axes[1, 0].axis('off')
            axes[1, 0].set_title('Biden - TF-IDF Keywords (All)', fontsize=14, fontweight='bold')

            # Biden - Top 25%
            top25_joe = joe_df[joe_df['engagement'] >= joe_df['engagement'].quantile(0.75)]
            joe_keywords_top = ' '.join(top25_joe['tfidf_keywords_str'].astype(str))
            wc_joe_top = WordCloud(
                width=self.config.wordcloud_width,
                height=self.config.wordcloud_height,
                max_words=self.config.wordcloud_max_words,
                background_color='white',
                colormap='Blues'
            ).generate(joe_keywords_top)
            axes[1, 1].imshow(wc_joe_top, interpolation='bilinear')
            axes[1, 1].axis('off')
            axes[1, 1].set_title('Biden - TF-IDF Keywords (Top 25%)', fontsize=14, fontweight='bold')

            plt.tight_layout()
            output_path = self.config.output_dir / '11_wordclouds_tfidf.png'
            plt.savefig(output_path, dpi=self.config.figure_dpi, bbox_inches='tight')
            self.logger.info(f"Saved: {output_path}")
            if not self.config.no_display:
                plt.show()
            plt.close()

        except Exception as e:
            self.logger.error(f"Failed to create TF-IDF word clouds: {e}")
            plt.close('all')

    # ============================================
    # EXPORT & REPORTING
    # ============================================

    def export_results(self, trump_df: pd.DataFrame, joe_df: pd.DataFrame) -> None:
        """
        Save feature-enhanced datasets to CSV.

        Args:
            trump_df: Trump tweets DataFrame with all features
            joe_df: Biden tweets DataFrame with all features
        """
        self.logger.info("Exporting enhanced datasets...")

        # Save Trump dataset
        trump_output = self.config.output_dir / 'trump_features.csv'
        trump_df.to_csv(trump_output, index=False)
        self.logger.info(f"Saved Trump features: {trump_output} ({len(trump_df):,} rows)")

        # Save Biden dataset
        joe_output = self.config.output_dir / 'joe_features.csv'
        joe_df.to_csv(joe_output, index=False)
        self.logger.info(f"Saved Biden features: {joe_output} ({len(joe_df):,} rows)")

    def generate_summary_report(self, stats: Dict[str, Any]) -> None:
        """Create summary_statistics.txt report"""
        self.logger.info("Generating summary statistics report...")

        output_path = self.config.output_dir / 'summary_statistics.txt'

        with open(output_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("EXPLORATORY DATA ANALYSIS - SUMMARY STATISTICS\n")
            f.write("2020 US Election Tweet Data\n")
            f.write("=" * 80 + "\n\n")

            for candidate in ['Trump', 'Biden']:
                s = stats[candidate]
                f.write(f"\n{'='*80}\n")
                f.write(f"{candidate.upper()} TWEETS\n")
                f.write(f"{'='*80}\n\n")

                f.write(f"Dataset Size: {s['total_tweets']:,} tweets\n\n")

                f.write("Word Count Statistics:\n")
                f.write(f"  Mean:   {s['word_count_mean']:.2f} words\n")
                f.write(f"  Median: {s['word_count_median']:.2f} words\n")
                f.write(f"  Std:    {s['word_count_std']:.2f} words\n\n")

                f.write("Sentiment Statistics:\n")
                f.write(f"  Mean:   {s['sentiment_mean']:.4f}\n")
                f.write(f"  Median: {s['sentiment_median']:.4f}\n")
                f.write(f"  Std:    {s['sentiment_std']:.4f}\n\n")

                f.write("Engagement Statistics:\n")
                f.write(f"  Mean:   {s['engagement_mean']:.2f}\n")
                f.write(f"  Median: {s['engagement_median']:.2f}\n")
                f.write(f"  Std:    {s['engagement_std']:.2f}\n\n")

                f.write("Zero Engagement:\n")
                f.write(f"  Zero Likes:      {s['zero_likes_pct']:.2f}%\n")
                f.write(f"  Zero Engagement: {s['zero_engagement_pct']:.2f}%\n\n")

                f.write("Engagement Distribution:\n")
                for bin_label, count in sorted(s['engagement_distribution'].items()):
                    pct = (count / s['total_tweets']) * 100
                    f.write(f"  {bin_label:10s}: {count:8,} tweets ({pct:5.2f}%)\n")

        self.logger.info(f"Saved: {output_path}")

    def generate_correlation_report(self, correlations: Dict[str, Any]) -> None:
        """Create correlation_analysis.txt report"""
        self.logger.info("Generating correlation analysis report...")

        output_path = self.config.output_dir / 'correlation_analysis.txt'

        with open(output_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("CORRELATION ANALYSIS\n")
            f.write("=" * 80 + "\n\n")

            for candidate in ['Trump', 'Biden']:
                corr = correlations[candidate]
                f.write(f"\n{'='*80}\n")
                f.write(f"{candidate.upper()} TWEETS - KEY CORRELATIONS\n")
                f.write(f"{'='*80}\n\n")

                f.write("Engagement Correlations:\n")
                f.write(f"  Engagement vs Word Count:    {corr['engagement_word_count']:7.4f}\n")
                f.write(f"  Engagement vs Sentiment:     {corr['engagement_sentiment']:7.4f}\n")
                f.write(f"  Engagement vs Follower Count: {corr['engagement_followers']:7.4f}\n\n")

                f.write("Full Correlation Matrix:\n")
                f.write(str(corr['matrix']))
                f.write("\n\n")

                f.write("Interpretation:\n")
                if abs(corr['engagement_word_count']) < 0.1:
                    f.write("  - Word count has minimal correlation with engagement\n")
                if abs(corr['engagement_sentiment']) < 0.1:
                    f.write("  - Sentiment has minimal correlation with engagement\n")
                if corr['engagement_followers'] > 0.2:
                    f.write("  - Follower count shows moderate positive correlation with engagement\n")
                elif corr['engagement_followers'] > 0.1:
                    f.write("  - Follower count shows weak positive correlation with engagement\n")
                f.write("\n")

        self.logger.info(f"Saved: {output_path}")

    def generate_keyword_report(self, keyword_data: Dict[str, Any]) -> None:
        """Create tfidf_keywords_summary.txt report"""
        self.logger.info("Generating keyword analysis report...")

        output_path = self.config.output_dir / 'tfidf_keywords_summary.txt'

        with open(output_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("TF-IDF KEYWORD ANALYSIS\n")
            f.write("=" * 80 + "\n\n")

            for candidate in ['Trump', 'Biden']:
                kw_data = keyword_data[candidate]
                f.write(f"\n{'='*80}\n")
                f.write(f"{candidate.upper()} TWEETS - TOP KEYWORDS\n")
                f.write(f"{'='*80}\n\n")

                f.write(f"Total Unique Keywords: {kw_data['total_unique']:,}\n\n")

                f.write("Top 30 Keywords (by frequency):\n")
                for i, (keyword, count) in enumerate(kw_data['top_keywords'], 1):
                    f.write(f"  {i:2d}. {keyword:25s} - {count:8,} occurrences\n")
                f.write("\n")

        self.logger.info(f"Saved: {output_path}")

    def generate_high_engagement_report(self, enrichment: Dict[str, Any]) -> None:
        """Create high_engagement_analysis.txt report"""
        self.logger.info("Generating high engagement analysis report...")

        output_path = self.config.output_dir / 'high_engagement_analysis.txt'

        with open(output_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("HIGH ENGAGEMENT TWEET ANALYSIS\n")
            f.write("=" * 80 + "\n\n")

            for candidate in ['Trump', 'Biden']:
                enrich = enrichment[candidate]
                f.write(f"\n{'='*80}\n")
                f.write(f"{candidate.upper()} TWEETS - KEYWORD ENRICHMENT\n")
                f.write(f"{'='*80}\n\n")

                f.write("Top 20 Enriched Keywords (High vs Low Engagement):\n")
                f.write("(Ratio > 1.0 means more frequent in high-engagement tweets)\n\n")
                for i, (keyword, ratio) in enumerate(enrich['top_enriched'], 1):
                    f.write(f"  {i:2d}. {keyword:25s} - {ratio:6.2f}x enrichment\n")
                f.write("\n")

                f.write("Top 20 Keywords in High-Engagement Tweets (by frequency):\n\n")
                for i, (keyword, count) in enumerate(enrich['top_keywords_high_engagement'], 1):
                    f.write(f"  {i:2d}. {keyword:25s} - {count:8,} occurrences\n")
                f.write("\n")

        self.logger.info(f"Saved: {output_path}")

    # ============================================
    # ORCHESTRATION
    # ============================================

    def run_full_analysis(self) -> None:
        """Execute complete EDA pipeline"""
        try:
            # Step 1: Data Loading & Preprocessing
            self.logger.info("="*80)
            self.logger.info("STEP 1: Loading data...")
            self.logger.info("="*80)
            self.trump_df, self.joe_df = self.load_data()

            self.logger.info("\n" + "="*80)
            self.logger.info("STEP 2: Preprocessing data...")
            self.logger.info("="*80)
            self.preprocess_data(self.trump_df, self.joe_df)
            self.validate_data(self.trump_df, self.joe_df)

            # Step 2: Feature Engineering
            self.logger.info("\n" + "="*80)
            self.logger.info("STEP 3: Engineering features...")
            self.logger.info("="*80)
            self.engineer_features(self.trump_df, self.joe_df)

            # Step 3: Statistical Analysis
            self.logger.info("\n" + "="*80)
            self.logger.info("STEP 4: Computing statistics...")
            self.logger.info("="*80)
            stats = self.compute_summary_statistics(self.trump_df, self.joe_df)
            correlations = self.compute_correlations(self.trump_df, self.joe_df)
            high_engagement_analysis = self.analyze_high_engagement_tweets(self.trump_df, self.joe_df)

            # Step 4: TF-IDF Keywords
            self.logger.info("\n" + "="*80)
            self.logger.info("STEP 5: Extracting TF-IDF keywords...")
            self.logger.info("="*80)
            vectorizers = self.extract_tfidf_keywords(self.trump_df, self.joe_df)
            keyword_data = self.analyze_keyword_frequencies(self.trump_df, self.joe_df)
            enrichment = self.compute_keyword_enrichment(self.trump_df, self.joe_df)

            # Step 5: Visualizations
            self.logger.info("\n" + "="*80)
            self.logger.info("STEP 6: Creating visualizations...")
            self.logger.info("="*80)
            self.create_all_visualizations(self.trump_df, self.joe_df)
            self.plot_top_keywords(keyword_data)
            self.plot_high_engagement_keywords(enrichment)

            # Step 6: Word Clouds
            self.logger.info("\n" + "="*80)
            self.logger.info("STEP 7: Generating word clouds...")
            self.logger.info("="*80)
            self.generate_wordclouds_text(self.trump_df, self.joe_df)
            self.generate_wordclouds_tfidf(self.trump_df, self.joe_df)

            # Step 7: Export Results
            self.logger.info("\n" + "="*80)
            self.logger.info("STEP 8: Exporting results...")
            self.logger.info("="*80)
            self.export_results(self.trump_df, self.joe_df)

            # Step 8: Generate Reports
            self.logger.info("\n" + "="*80)
            self.logger.info("STEP 9: Generating text reports...")
            self.logger.info("="*80)
            self.generate_summary_report(stats)
            self.generate_correlation_report(correlations)
            self.generate_keyword_report(keyword_data)
            self.generate_high_engagement_report(enrichment)

            self.logger.info("\nAll analysis steps completed successfully!")

        except Exception as e:
            self.logger.error(f"Analysis pipeline failed: {e}", exc_info=True)
            raise


# ============================================
# ARGUMENT PARSING
# ============================================

def parse_arguments():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description='Perform Exploratory Data Analysis on 2020 US Election tweet data',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input/Output
    parser.add_argument('--input-dir', type=str, default='dataset',
                       help='Directory containing input CSV files')
    parser.add_argument('--output-dir', type=str, default='result/EDA',
                       help='Directory for output files')
    parser.add_argument('--trump-file', type=str, default='trump_cleaned.csv',
                       help='Trump tweets CSV filename')
    parser.add_argument('--joe-file', type=str, default='joe_cleaned.csv',
                       help='Biden tweets CSV filename')

    # Analysis parameters
    parser.add_argument('--tfidf-max-features', type=int, default=5000,
                       help='Maximum features for TF-IDF vectorizer')
    parser.add_argument('--tfidf-top-k', type=int, default=5,
                       help='Number of top keywords per tweet')

    # Visualization
    parser.add_argument('--dpi', type=int, default=300,
                       help='DPI for saved figures')
    parser.add_argument('--no-display', action='store_true',
                       help='Do not display plots (only save)')

    # Verbosity
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='Suppress progress messages')

    return parser.parse_args()


# ============================================
# MAIN EXECUTION
# ============================================

def main():
    """Main execution flow"""

    # 1. Parse arguments and setup
    args = parse_arguments()

    config = EDAConfig(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        trump_input_file=args.trump_file,
        joe_input_file=args.joe_file,
        figure_dpi=args.dpi,
        tfidf_max_features=args.tfidf_max_features,
        tfidf_top_k=args.tfidf_top_k,
        no_display=args.no_display
    )

    # 2. Setup logging
    log_file = config.output_dir / "eda_execution.log"
    setup_logging(verbose=args.verbose, quiet=args.quiet, log_file=log_file)

    logger = logging.getLogger(__name__)

    logger.info("=" * 80)
    logger.info("EXPLORATORY DATA ANALYSIS - 2020 US ELECTION TWEETS")
    logger.info("=" * 80)
    logger.info(f"Input directory:  {config.input_dir}")
    logger.info(f"Output directory: {config.output_dir}")
    logger.info(f"TF-IDF features:  {config.tfidf_max_features}")
    logger.info(f"Figure DPI:       {config.figure_dpi}")

    # 3. Initialize analyzer
    analyzer = EDAAnalyzer(config)

    # 4. Setup output directory
    analyzer.setup_output_directory()

    # 5. Execute analysis pipeline
    try:
        start_time = time.time()
        analyzer.run_full_analysis()
        elapsed = time.time() - start_time

        logger.info("\n" + "=" * 80)
        logger.info(f"ANALYSIS COMPLETE - Elapsed time: {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")
        logger.info(f"Results saved to: {config.output_dir}")
        logger.info("=" * 80)

        # List output files
        output_files = sorted(config.output_dir.glob('*'))
        logger.info(f"\nGenerated {len(output_files)} output files:")
        for f in output_files:
            size_mb = f.stat().st_size / (1024 * 1024)
            logger.info(f"  {f.name:40s} ({size_mb:8.2f} MB)")

        return 0

    except EDAError as e:
        logger.error(f"Analysis failed: {e}")
        return 1
    except Exception as e:
        logger.critical(f"Unexpected error: {e}", exc_info=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
