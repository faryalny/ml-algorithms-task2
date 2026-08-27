"""
main.py

Single entry point. Runs the full pipeline end-to-end:
load data -> preprocess -> train baseline -> train and compare all
models -> tune the best one -> save the best model to models/ ->
save all metrics/plots to results/.
"""

import logging
import joblib

from src.utils import load_data
from src.preprocessing import build_features, get_train_test_split
from src.modeling import get_models, compare_models, tune_random_forest
from src.evaluation import (
    evaluate_on_test_set,
    save_confusion_matrix_plot,
    build_comparison_table,
    paired_ttest_cv_scores,
    error_rate_by_contract_segment,
)
from src import settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)


def main():
    # Step 1: load + validate
    df = load_data(settings.RAW_DATA_PATH, settings.EXPECTED_SHAPE)

    # Step 2: preprocess
    # Step 2: preprocess
    X, y = build_features(df)

    # Save cleaned, feature-ready data to data/processed/ (per project structure)
    processed = X.copy()
    processed["Churn"] = y
    processed.to_csv(settings.PROCESSED_DATA_PATH, index=False)
    logger.info(f"Saved processed data to {settings.PROCESSED_DATA_PATH}")

    X_train, X_test, y_train, y_test = get_train_test_split(
        X, y, test_size=settings.TEST_SIZE, random_state=settings.RANDOM_STATE
    )
    # Step 3: baseline + comparison (5-fold CV on training data only)
    models = get_models()
    cv_results = compare_models(models, X_train, y_train)

    # Step 4: tune Random Forest per the grid.

    grid_search = tune_random_forest(X_train, y_train)
    best_model = grid_search.best_estimator_  # GridSearchCV refits on all of X_train by default

    tuned_rf_cv_mean = grid_search.best_score_
    untuned_rf_cv_mean = cv_results["Random Forest"]["mean"]
    logger.info(f"Random Forest tuning improvement: {tuned_rf_cv_mean - untuned_rf_cv_mean:.4f}")

    # Step 5: evaluate the tuned model on the held-out test set
    test_metrics = evaluate_on_test_set(best_model, X_test, y_test)

    # Step 5.5: error analysis by segment (Required Analysis Q4)
    error_by_segment = error_rate_by_contract_segment(
        X_test, y_test, test_metrics['y_pred']
    )

    # Step 6: statistical significance between top two models (Q2)
    t_stat, p_value = paired_ttest_cv_scores(
        cv_results["Logistic Regression"]["cv_scores"],
        cv_results["Random Forest"]["cv_scores"],
    )

    # Step 7: save the trained model
    joblib.dump(best_model, settings.MODEL_OUTPUT_PATH)
    logger.info(f"Saved best model to {settings.MODEL_OUTPUT_PATH}")

    # Step 8: save confusion matrix plot
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        labels=["No Churn", "Churn"],
        output_path=settings.CONFUSION_MATRIX_PATH,
    )

    # Step 9: build final comparison table (baseline + all models + tuned)
    comparison = {
        "Logistic Regression (baseline)": {
            "recall": cv_results["Logistic Regression"]["mean"],
            "cv_std": cv_results["Logistic Regression"]["std"],
            "precision": None,
            "f1": None,
            "roc_auc": None,
        },
        "Random Forest (untuned)": {
            "recall": cv_results["Random Forest"]["mean"],
            "cv_std": cv_results["Random Forest"]["std"],
            "precision": None,
            "f1": None,
            "roc_auc": None,
        },
        "Random Forest (tuned, test set)": {
            "recall": test_metrics["recall"],
            "cv_std": None,
            "precision": test_metrics["precision"],
            "f1": test_metrics["f1"],
            "roc_auc": test_metrics["roc_auc"],
        },
    }
    build_comparison_table(
        comparison,
        baseline_name="Logistic Regression (baseline)",
        output_path=settings.COMPARISON_CSV_PATH,
    )

    # Step 10: feature importance (Required Analysis Q3)
    importances = best_model.feature_importances_
    feature_importance = sorted(
        zip(X.columns, importances), key=lambda x: x[1], reverse=True
    )
    logger.info("Top 10 features:")
    for name, score in feature_importance[:10]:
        logger.info(f"  {name}: {score:.4f}")

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()