"""Constants and variables for import."""

import os

# ----------------------------------------------------------------------------
# Environment Detection
# ----------------------------------------------------------------------------
IS_LOCAL = os.environ.get("LOCAL") == "yes"
INFERENCE_DATA_MODE = os.environ.get("INFERENCE_DATA_MODE") == "yes"
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
AWS_ACCOUNT_ID = os.environ.get("AWS_ACCOUNT_ID")

# ----------------------------------------------------------------------------
# General
# ----------------------------------------------------------------------------
FREQ: str = "4h"
SEED: int = 42
LOOKBACK_DAYS: int = 60  # Historical window for LSTM input
FORECAST_DAYS: int = 2  # Future prediction horizon
TRAIN_START_DT: str = "2023-01-01"
TRAIN_START_DT_LOCAL: str = "2025-09-01"
VAL_DAYS: int = 42  # 6 weeks for validation split
TEST_DAYS: int = 42  # 6 weeks for test split

NYC_STATIONS: list[str] = ["LGA", "JFK", "EWR"]
LAX_STATIONS: list[str] = ["ONT", "SNA", "BUR", "LGB"]

CATEGORIES: list[str] = [
    "220_A_NYC",
    "220_A_SEA",
    "220_A_SLC",
    "220_B_NYC",
    "220_B_SEA",
    "220_B_SLC",
    "320_A_ATL",
    "320_A_DTW",
    "320_A_LAX",
    "320_A_MSP",
    "320_A_NYC",
    "320_A_SEA",
    "320_A_SLC",
    "320_B_ATL",
    "320_B_DTW",
    "320_B_LAX",
    "320_B_MSP",
    "320_B_NYC",
    "320_B_SEA",
    "320_B_SLC",
    "330_A_ATL",
    "330_A_DTW",
    "330_A_MSP",
    "330_A_NYC",
    "330_A_SEA",
    "330_B_ATL",
    "330_B_DTW",
    "330_B_MSP",
    "330_B_NYC",
    "330_B_SEA",
    "350_A_ATL",
    "350_A_DTW",
    "350_A_LAX",
    "350_B_ATL",
    "350_B_DTW",
    "350_B_LAX",
    "717_A_ATL",
    "717_A_DTW",
    "717_B_ATL",
    "717_B_DTW",
    "73N_A_ATL",
    "73N_A_DTW",
    "73N_A_LAX",
    "73N_A_MSP",
    "73N_A_NYC",
    "73N_A_SEA",
    "73N_A_SLC",
    "73N_B_ATL",
    "73N_B_DTW",
    "73N_B_LAX",
    "73N_B_MSP",
    "73N_B_NYC",
    "73N_B_SEA",
    "73N_B_SLC",
    "765_A_ATL",
    "765_A_NYC",
    "765_B_ATL",
    "765_B_NYC",
    "7ER_A_ATL",
    "7ER_A_LAX",
    "7ER_A_NYC",
    "7ER_B_ATL",
    "7ER_B_LAX",
    "7ER_B_NYC",
    "330_A_BOS",
    "330_B_BOS",
    "350_A_SEA",
    "350_B_SEA",
    "220_A_MSP",
    "220_B_MSP",
]
EASTERN_OFFSETS: dict = {
    "DTW": 0,
    "SEA": 3,
    "SLC": 2,
    "ATL": 0,
    "LAX": 3,
    "MSP": 1,
    "NYC": 0,
    "BOS": 0,
}
EARLIETST_EST_START_TIME: str = (
    "7:30:00"  # 7:30am EST is the earliest report time that a short call can be placed
)

SLIP_TYPES_TO_EXCLUDE: list[str] = ["INGS", "NPPROT"]

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
DATASET_FILENAME: str = "dataset.parquet"
TRAIN_DATASET_FILENAME: str = "train.parquet"
VAL_DATASET_FILENAME: str = "val.parquet"
TEST_DATASET_FILENAME: str = "test.parquet"
RESPONSE_COL_NAME: str = "demand"

# ----------------------------------------------------------------------------
# Model / Preprocessor
# ----------------------------------------------------------------------------
NUM_CLASSES: int = 11  # demand cap = 10, so 11 ordinal classes
CONTINUOUS_COLS: list[str] = ["year"]
CYCLIC_COLS: list[str] = ["dow", "woy", "month", "quarter"]
CAT_COLS: list[str] = ["fleet", "seat", "base", "hour_bin", "timezone"]
BINARY_COLS: list[str] = [
    "weekend_ind",
    "holiday_ind",
    "within_2d_holiday_ind",
    "within_3d_holiday_ind",
    "within_7d_holiday_ind",
]
FEATURE_PREPROCESSOR_FILENAME: str = "feature_preprocessor.joblib"
MODEL_FILENAME: str = "model_scripted.pt"
CHECKPOINT_FILENAME: str = "checkpoint.pt"

# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
try:
    import torch

    HAS_GPU = torch.cuda.is_available()
except ImportError:
    HAS_GPU = False

TRAIN_BATCH_SIZE: int = 2048 if HAS_GPU else 64
TRAIN_NUM_WORKERS: int = 16 if HAS_GPU else 0

# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------
INFERENCE_BATCH_SIZE: int = 32
INFERENCE_NUM_WORKERS: int = os.cpu_count()

REC_FILE_COLUMNS: list[str] = [
    "placement_date",
    "crew_fleet_cd",
    "seat",
    "crew_bs_cd",
    "priority",
    "FRMS",
    "flt_num",
    "hour_bin_lcl",
    "hour_bin_end_lcl",
    "prob_of_need",
]

PCS_THRESHOLDS: dict = {
    "73N": 0.1,
    "320": 0.1,
    "7ER": 0.1,
    "220": 0.1,
    "717": 0.1,
    "350": 0.05,
    "330": 0.05,
    "765": 0.05,
}

# ----------------------------------------------------------------------------
# AWS / S3
# ----------------------------------------------------------------------------
BUCKET: str = "242201299133-aiml-artifacts-us-east-1"
LOCAL_BUCKET: str = "dl-short-call-occdatascience-bucket"
TC_FILE_KEY: str = "tc_demand.parquet"
TARGETS_PATH: str = "pcs_shortcall_daily"

SECRET = os.environ.get("PCS_SECRET_ID", "ods_de_dev_secret")
CAIRO_SECRET = os.environ.get("CAIRO_SECRET_ID", "cairo")
BLOCKCODE_TAG = "test"

# ----------------------------------------------------------------------------
# SageMaker Standard Paths
# ----------------------------------------------------------------------------
# These paths are defined by SageMaker and MUST NOT be changed

# Processing Job Paths
SM_PROCESSING_INPUT_DIR = "/opt/ml/processing/input"  # Source code location
SM_PROCESSING_OUTPUT_DIR = "/opt/ml/processing/output"  # General outputs
SM_PROCESSING_TRAIN_DIR = "/opt/ml/processing/train"  # Training data output

# Training Job Paths
SM_TRAINING_INPUT_DIR = "/opt/ml/input/data/train"  # Training data input
SM_TRAINING_OUTPUT_DIR = "/opt/ml/output/data"  # Analysis outputs (not deployed)
SM_MODEL_DIR = "/opt/ml/model"  # Model artifacts (deployed)

# Inference Paths
SM_INFERENCE_INPUT_DIR = "/opt/ml/input/data"  # Batch transform input
SM_INFERENCE_OUTPUT_DIR = "/opt/ml/output"  # Batch transform output

# ----------------------------------------------------------------------------
# Local Development Paths
# ----------------------------------------------------------------------------
if IS_LOCAL:
    LOCAL_DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")
    LOCAL_MODEL_DIR = os.path.join(os.path.dirname(__file__), "../../models")
    LOCAL_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "../../output")

    for directory in [LOCAL_DATA_DIR, LOCAL_MODEL_DIR, LOCAL_OUTPUT_DIR]:
        os.makedirs(directory, exist_ok=True)
else:
    LOCAL_DATA_DIR = None
    LOCAL_MODEL_DIR = None
    LOCAL_OUTPUT_DIR = None

# ----------------------------------------------------------------------------
# Path Aliases - Auto-switching
# ----------------------------------------------------------------------------
TRAINING_DATA_DIR = (
    LOCAL_DATA_DIR if IS_LOCAL else SM_TRAINING_INPUT_DIR
)  # Training step input
OUTPUT_DATA_DIR = (
    LOCAL_OUTPUT_DIR if IS_LOCAL else SM_TRAINING_OUTPUT_DIR
)  # Training step outputs
MODEL_DIR = LOCAL_MODEL_DIR if IS_LOCAL else SM_MODEL_DIR  # Model artifacts
PROCESSING_TRAIN_DIR = (
    LOCAL_DATA_DIR if IS_LOCAL else SM_PROCESSING_TRAIN_DIR
)  # Processing step training data output
PROCESSING_OUTPUT_DIR = (
    LOCAL_OUTPUT_DIR if IS_LOCAL else SM_PROCESSING_OUTPUT_DIR
)  # Processing step general output
