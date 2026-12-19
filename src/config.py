"""Project paths and constants for Spotter Freight Rate Prediction."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT_DIR / "train-test.csv"
VALIDATION_PATH = ROOT_DIR / "validation.csv"
TEMPLATE_PATH = ROOT_DIR / "validation-predictions-template.csv"
DECEMBER_INPUTS_PATH = ROOT_DIR / "december-chart-inputs.csv"

VALIDATION_PREDICTIONS_PATH = ROOT_DIR / "validation_predictions.csv"
DECEMBER_PREDICTIONS_PATH = ROOT_DIR / "december_predictions.csv"

OUTPUTS_DIR = ROOT_DIR / "outputs"
EDA_DIR = OUTPUTS_DIR / "eda"
MODELS_DIR = OUTPUTS_DIR / "models"
METRICS_DIR = OUTPUTS_DIR / "metrics"
SCORER_RESULTS_DIR = ROOT_DIR / "scorer_results"
REPORT_PATH = ROOT_DIR / "Spotter_Freight_Rate_Assessment_Report.pdf"

RANDOM_STATE = 42
TARGET_COL = "posted_rate"

NUMERICAL_BASE_COLS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
]

CATEGORICAL_BASE_COLS = ["pickup", "delivery", "equipment"]
