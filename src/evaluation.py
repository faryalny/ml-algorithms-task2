"""
evaluation.py

Final holdout-set evaluation: confusion matrix, precision/recall/F1/
ROC-AUC, the model comparison CSV, the paired t-test between the top
two models' CV fold scores, and error analysis by customer segment.
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
)
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def evaluate_on_test_set(model, X_test, y_test) -> dict:
    """
    Computes final holdout-set metrics for a fitted model, on data it
    never saw during training or cross-validation.

    Args:
        model: a FITTED sklearn estimator/pipeline.
        X_test: held-out feature dataframe.
        y_test: held-out true labels.

    Returns:
        dict with precision, recall, f1, roc_auc, and confusion_matrix.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]  # probability of class 1 (churn)

    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    logger.info(
        f"Test set - precision: {precision:.4f}, recall: {recall:.4f}, "
        f"f1: {f1:.4f}, roc_auc: {roc_auc:.4f}"
    )

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'y_pred': y_pred,
    }


def save_confusion_matrix_plot(cm, labels, output_path: str) -> None:
    """
    Saves a confusion matrix plot to disk as a PNG.

    Args:
        cm: 2x2 confusion matrix array.
        labels: display labels for the two classes.
        output_path: where to save the PNG.
    """
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap='Blues')
    plt.title("Confusion Matrix - Tuned Random Forest (Test Set)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved confusion matrix plot to {output_path}")


def build_comparison_table(results: dict, baseline_name: str, output_path: str) -> pd.DataFrame:
    """
    Builds and saves the final model comparison table, ranking all
    models by the primary metric and including the baseline, with
    each model's improvement over the baseline shown explicitly.

    Args:
        results: dict mapping model name -> dict of its metrics
            (must include 'recall' for every model).
        baseline_name: key in `results` identifying the baseline model.
        output_path: where to save the CSV.

    Returns:
        the comparison dataframe, sorted best-to-worst on recall.
    """
    df = pd.DataFrame(results).T
    df = df.sort_values(by='recall', ascending=False)
    baseline_recall = df.loc[baseline_name, 'recall']
    df['improvement_over_baseline'] = df['recall'] - baseline_recall
    df.to_csv(output_path)
    logger.info(f"Saved comparison table to {output_path}")
    return df


def paired_ttest_cv_scores(scores_a, scores_b) -> tuple[float, float]:
    """
    Runs a paired t-test comparing per-fold CV scores of two models.
    Paired because both models were evaluated on the same folds, so
    fold-to-fold pairing carries information a two-sample test would
    discard.

    Args:
        scores_a: per-fold CV scores for model A.
        scores_b: per-fold CV scores for model B.

    Returns:
        (t_statistic, p_value). p < 0.05 conventionally indicates the
        difference is statistically significant, not random noise.
    """
    t_stat, p_value = stats.ttest_rel(scores_a, scores_b)
    logger.info(f"Paired t-test: t={t_stat:.4f}, p={p_value:.4f}")
    return t_stat, p_value


def error_rate_by_contract_segment(X_test: pd.DataFrame, y_test, y_pred) -> pd.Series:
    """
    Computes the model's error rate broken down by Contract type
    (Month-to-month / One year / Two year), answering "which customer
    segment has the worst error, and why might that be?"

    Contract was one-hot encoded during preprocessing into
    Contract_One year and Contract_Two year dummy columns, with
    Month-to-month as the dropped baseline category (both dummies 0).

    Args:
        X_test: held-out feature dataframe (with one-hot Contract cols).
        y_test: held-out true labels.
        y_pred: model's predictions on X_test.

    Returns:
        Series of error rate per contract segment, sorted worst-first.
    """
    errors = (np.asarray(y_test) != np.asarray(y_pred))

    conditions = [
        X_test['Contract_One year'] == 1,
        X_test['Contract_Two year'] == 1,
    ]
    choices = ['One year', 'Two year']
    segment = np.select(conditions, choices, default='Month-to-month')

    error_df = pd.DataFrame({'segment': segment, 'is_error': errors})
    error_rate = error_df.groupby('segment')['is_error'].mean().sort_values(ascending=False)

    logger.info("Error rate by contract segment:\n" + error_rate.to_string())
    return error_rate