"""
utils.py

Shared helpers: data loading with validation, and centralized logging
configuration used across the whole pipeline.
"""

import os
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)


def load_data(path: str, expected_shape: tuple = (7043, 21)) -> pd.DataFrame:
    """
    Loads the Telco Customer Churn dataset from disk, validating that
    the file exists and that the loaded data matches the expected shape
    before returning it, so downstream steps fail fast and clearly if
    something is wrong with the input file.

    Args:
        path: path to the CSV file.
        expected_shape: the (rows, cols) shape the dataset should have.

    Returns:
        The loaded DataFrame.

    Raises:
        FileNotFoundError: if no file exists at `path`.
        ValueError: if the loaded data doesn't match `expected_shape`.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"No file found at {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        logger.error(f"Failed to read CSV at {path}: {exc}")
        raise

    if df.shape != expected_shape:
        raise ValueError(
            f"Loaded data has shape {df.shape}, expected {expected_shape}. "
            "Check the source file hasn't changed or been corrupted."
        )

    logger.info(f"Loaded data from {path} with shape {df.shape}")
    return df