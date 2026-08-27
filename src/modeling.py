"""
modeling.py

Trains and cross-validates models, and runs hyperparameter tuning
on the best candidate.
"""

import logging
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline

from src.settings import PRIMARY_METRIC, CV_FOLDS, RANDOM_STATE

logger = logging.getLogger(__name__)

# Primary metric (imported from settings.py, defined there so it's
# declared once): for churn prediction, missing a customer who will
# leave (false negative) is costlier than a false alarm (false
# positive) - a false alarm just costs an unnecessary retention offer,
# a missed churner is lost revenue. Recall - "of customers who
# actually churned, how many did we catch?" - is therefore the right
# primary metric, ahead of raw accuracy.


def get_models() -> dict:
    """
    Returns the dict of candidate models to compare.

    Logistic Regression needs scaled numeric features since it's
    sensitive to feature magnitude (it optimizes via gradients over
    distances). Random Forest is tree-based and needs no scaling -
    trees split on per-feature thresholds independently of scale.

    Logistic Regression is wrapped in a Pipeline with StandardScaler
    so scaling happens correctly inside cross-validation (fit only on
    each training fold, avoiding leakage from the validation fold).

    Returns:
        dict mapping model name -> unfitted sklearn estimator/pipeline.
    """
    log_reg = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    random_forest = RandomForestClassifier(random_state=RANDOM_STATE)
    return {
        "Logistic Regression": log_reg,
        "Random Forest": random_forest,
    }


def train_and_evaluate(model, X, y) -> dict:
    """
    Runs k-fold cross-validation for a single model and returns
    summary stats. This is the one function all models loop through,
    so training logic isn't copy-pasted per model.

    Args:
        model: an unfitted sklearn estimator or Pipeline.
        X: feature dataframe.
        y: target series.

    Returns:
        dict with keys: 'cv_scores' (per-fold scores), 'mean', 'std'.
    """
    scores = cross_val_score(model, X, y, cv=CV_FOLDS, scoring=PRIMARY_METRIC)
    mean = scores.mean()
    std = scores.std()
    logger.info(f"{model}: {PRIMARY_METRIC} = {mean:.4f} +/- {std:.4f}")
    return {'cv_scores': scores, 'mean': mean, 'std': std}


def compare_models(models: dict, X, y) -> dict:
    """
    Loops train_and_evaluate over every model in the dict.

    Args:
        models: dict of model name -> unfitted estimator.
        X: feature dataframe.
        y: target series.

    Returns:
        dict mapping model name -> result dict from train_and_evaluate().
    """
    results = {}
    for name, model in models.items():
        results[name] = train_and_evaluate(model, X, y)
    return results


def tune_random_forest(X, y) -> GridSearchCV:
    """
    Runs GridSearchCV over a small, sensible parameter grid for
    Random Forest.

    Args:
        X: feature dataframe.
        y: target series.

    Returns:
        the fitted GridSearchCV object.
    """
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5, 10],
    }
    base_model = RandomForestClassifier(random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        base_model, param_grid, cv=CV_FOLDS, scoring=PRIMARY_METRIC, n_jobs=-1
    )
    grid_search.fit(X, y)
    logger.info(f"Best params: {grid_search.best_params_}")
    logger.info(f"Best CV {PRIMARY_METRIC}: {grid_search.best_score_:.4f}")
    return grid_search