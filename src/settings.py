"""
settings.py

Central place for hardcoded values, declared once and imported
everywhere else.
"""

RAW_DATA_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = "data/processed/telco_churn_processed.csv"
EXPECTED_SHAPE = (7043, 21)

MODEL_OUTPUT_PATH = "models/best_model.joblib"

RESULTS_DIR = "results/"
COMPARISON_CSV_PATH = "results/model_comparison.csv"
CONFUSION_MATRIX_PATH = "results/confusion_matrix.png"

REPORT_PATH = "reports/final_report.pdf"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
PRIMARY_METRIC = "recall"