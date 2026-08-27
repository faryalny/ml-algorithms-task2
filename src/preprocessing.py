"""
preprocessing.py

Turns the raw Telco Customer Churn dataframe into model-ready X, y,
and produces a stratified train/test split.
"""

import logging
import pandas as pd
from sklearn.model_selection import train_test_split

from src.settings import RANDOM_STATE, TEST_SIZE

logger = logging.getLogger(__name__)

# customerID is a unique identifier with no predictive value - keeping
# it would let the model "memorize" rows instead of learning patterns.
DROP_COLS = ["customerID"]
TARGET_COL = "Churn"


def clean_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts TotalCharges to numeric and fills missing values with 0.

    Missing TotalCharges corresponds to customers with tenure == 0
    (brand-new customers who haven't completed a billing cycle yet),
    so 0 is the factually correct value, not an imputed guess.

    Args:
        df: dataframe with a TotalCharges column stored as text.

    Returns:
        df with TotalCharges converted to float and nulls filled with 0.
    """
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Maps Churn from 'Yes'/'No' text to 1/0 integers so it can be used
    as a numeric binary classification target. 1 = churned (positive
    class, the outcome we care about detecting).

    Args:
        df: dataframe with a Churn column of 'Yes'/'No' strings.

    Returns:
        df with Churn mapped to 1/0.
    """
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encodes all remaining text columns.

    Justification: the categorical columns here (gender, Contract,
    PaymentMethod, InternetService, etc.) are nominal - there is no
    natural order between e.g. "DSL" and "Fiber optic". One-hot
    encoding avoids implying a false ranking that label/ordinal
    encoding would introduce, which matters especially for Logistic
    Regression, whose coefficients would otherwise misread that
    ordering as meaningful.

    Args:
        df: dataframe with categorical text columns (target already
            numeric by this point).

    Returns:
        dataframe with categorical columns replaced by one-hot columns.
    """
    categorical_cols = df.select_dtypes(include='object').columns
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Full feature-building pipeline: cleans TotalCharges, encodes the
    target, drops non-feature columns, one-hot encodes categoricals,
    and splits into X (features) and y (target).

    Problem type: binary classification. Target column: Churn.

    Args:
        df: raw dataframe as loaded from the CSV.

    Returns:
        (X, y) tuple - X is the feature dataframe, y is the target series.
    """
    df = clean_total_charges(df)
    df = encode_target(df)
    df = df.drop(columns=DROP_COLS)
    df = encode_categoricals(df)  # after encode_target, so Churn isn't one-hot encoded

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    logger.info(f"Built features: X shape {X.shape}, y shape {y.shape}")
    return X, y


def get_train_test_split(
    X: pd.DataFrame, y: pd.Series, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
):
    """
    Splits X, y into stratified train/test sets.

    Uses stratify=y because Churn is imbalanced (~73/27). Without
    stratification, a random split could put almost no churn cases
    in the test set, silently inflating accuracy and making
    evaluation meaningless.

    Args:
        X: feature dataframe.
        y: target series.
        test_size: fraction of data to hold out for testing.
        random_state: seed for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)