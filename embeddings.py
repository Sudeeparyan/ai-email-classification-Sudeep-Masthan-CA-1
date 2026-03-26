# Methods related to converting text into numeric representation and then returning numeric representation may go here
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from Config import Config

# Global vectorizer for consistent vocabulary across train/test
_tfidf_vectorizer = None


def get_tfidf_embd(df: pd.DataFrame) -> np.ndarray:
    """
    Generate TF-IDF embeddings combining Ticket Summary and Interaction Content.

    Parameters:
    - df: DataFrame with text columns (TICKET_SUMMARY and INTERACTION_CONTENT)

    Returns:
    - np.ndarray: TF-IDF feature matrix
    """
    global _tfidf_vectorizer

    # Combine both text fields for richer features
    combined_text = (
        df[Config.TICKET_SUMMARY].fillna('').astype(str) + ' ' +
        df[Config.INTERACTION_CONTENT].fillna('').astype(str)
    )

    # Initialize TF-IDF vectorizer with optimized parameters
    _tfidf_vectorizer = TfidfVectorizer(
        max_features=5000,           # Limit vocabulary size
        min_df=2,                    # Minimum document frequency
        max_df=0.95,                 # Maximum document frequency (remove too common)
        ngram_range=(1, 2),          # Unigrams and bigrams
        stop_words='english',        # Remove English stop words
        sublinear_tf=True,           # Apply sublinear scaling
        norm='l2'                    # L2 normalization
    )

    # Fit and transform
    X = _tfidf_vectorizer.fit_transform(combined_text)

    print(f"TF-IDF embeddings generated. Shape: {X.shape}")
    return X.toarray()  # Convert sparse to dense for compatibility


def transform_tfidf(texts: list) -> np.ndarray:
    """
    Transform new texts using fitted vectorizer (for prediction on new data).

    Parameters:
    - texts: List of text strings to transform

    Returns:
    - np.ndarray: TF-IDF feature matrix for new texts
    """
    global _tfidf_vectorizer
    if _tfidf_vectorizer is None:
        raise ValueError("TF-IDF vectorizer not fitted. Call get_tfidf_embd first.")

    return _tfidf_vectorizer.transform(texts).toarray()


def get_vectorizer():
    """
    Get the fitted TF-IDF vectorizer.

    Returns:
    - TfidfVectorizer: The fitted vectorizer
    """
    global _tfidf_vectorizer
    return _tfidf_vectorizer


def get_text_features(df):
    """
    Generate TF-IDF features for a filtered subset of data.
    Creates a new vectorizer for each subset (used in hierarchical classification).

    Parameters:
    - df: DataFrame with text columns

    Returns:
    - Sparse TF-IDF matrix
    """
    text = df[Config.TICKET_SUMMARY] + ' ' + df[Config.INTERACTION_CONTENT]
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(text)
    return X
