# Any extra functionality that need to be reused will go here
import numpy as np
import pandas as pd


def remove_low_frequency_classes(df: pd.DataFrame, column: str, min_count: int = 5) -> pd.DataFrame:
    """
    Remove rows where the class appears fewer than min_count times.

    Parameters:
    - df: Input DataFrame
    - column: Column name to check frequency
    - min_count: Minimum number of samples required per class

    Returns:
    - DataFrame with low frequency classes removed
    """
    value_counts = df[column].value_counts()
    valid_classes = value_counts[value_counts >= min_count].index.tolist()
    return df[df[column].isin(valid_classes)]


def handle_nan_labels(df: pd.DataFrame, columns: list, strategy: str = 'drop') -> pd.DataFrame:
    """
    Handle NaN values in label columns.

    Strategies:
    - 'drop': Remove rows with NaN
    - 'fill': Fill with 'UNKNOWN'
    - 'propagate': Keep NaN (handle during prediction)

    Parameters:
    - df: Input DataFrame
    - columns: List of columns to handle
    - strategy: Strategy for handling NaN

    Returns:
    - DataFrame with NaN handled
    """
    df = df.copy()
    if strategy == 'drop':
        return df.dropna(subset=columns)
    elif strategy == 'fill':
        for col in columns:
            df[col] = df[col].fillna('UNKNOWN')
        return df
    return df


def get_class_distribution(df: pd.DataFrame, column: str) -> pd.Series:
    """
    Get class distribution for analysis.

    Parameters:
    - df: Input DataFrame
    - column: Column name to analyze

    Returns:
    - Series with value counts
    """
    return df[column].value_counts()


def string2any(value: str):
    """
    Convert string to appropriate type (for BaseModel.build).

    Parameters:
    - value: String value to convert

    Returns:
    - Converted value (bool, int, float, or original string)
    """
    if isinstance(value, str):
        if value.lower() == 'true':
            return True
        if value.lower() == 'false':
            return False
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return value
    return value
