"""SageMaker-compatible inference module for model deployment."""

import json
import logging

import joblib
import numpy as np
import pandas as pd
import torch
from config import (
    DATASET_FILENAME,
    FEATURE_PREPROCESSOR_FILENAME,
    FORECAST_DAYS,
    INFERENCE_BATCH_SIZE,
    INFERENCE_NUM_WORKERS,
    IS_LOCAL,
    LOOKBACK_DAYS,
    MODEL_FILENAME,
    NUM_CLASSES,
    SEED,
)
from preprocessor import TimeSeriesDataset, prepare_raw_sequences, preprocess_sequences
from torch.utils.data import DataLoader
from utils import predict_proba_timeseries

# Initialize logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("inference")

accepted_types = ["application/jsonlines"]

# Ordered fields expected in each JSONL input record (one historical demand slot).
INPUT_RECORD_COLUMNS = [
    "prediction_id",
    "demand",
    "date",
    "fleet",
    "seat",
    "base",
    "hour_bin",
    "dow",
    "month",
    "quarter",
    "woy",
    "weekend_ind",
    "holiday_ind",
    "within_2d_holiday_ind",
    "within_3d_holiday_ind",
    "within_7d_holiday_ind",
    "timezone",
    "year",
]


def model_fn(model_dir: str):
    """Load model and preprocessor for SageMaker inference.
    This is the first function called during SageMaker endpoint initialization.

    Args:
        model_dir (str): Path to the directory containing model artifacts.
                         SageMaker automatically mounts the S3 model artifacts here.

    Returns:
        dict: Dictionary containing model and preprocessor that will be passed to predict_fn.
    """
    logger.info(
        "Loading model artifacts from: %s",
        str(model_dir).replace("\n", " ").replace("\r", " "),
    )
    try:
        model = torch.jit.load(
            f"{model_dir}/{MODEL_FILENAME}", map_location=torch.device("cpu")
        )
        model.eval()
        logger.info(
            "Model loaded successfully: %s",
            str(MODEL_FILENAME).replace("\n", " ").replace("\r", " "),
        )

        feature_preprocessor_tuple = joblib.load(
            f"{model_dir}/{FEATURE_PREPROCESSOR_FILENAME}"
        )
        # Extract preprocessor and demand scaler from tuple
        feature_preprocessor, demand_scaler = feature_preprocessor_tuple
        logger.info(
            "Feature preprocessor and demand scaler loaded successfully: %s",
            str(FEATURE_PREPROCESSOR_FILENAME).replace("\n", " ").replace("\r", " "),
        )

        # Load feature types metadata
        feature_types_path = (
            f"{model_dir}/{DATASET_FILENAME.replace('.parquet', '_feature_types.json')}"
        )
        with open(feature_types_path, "r", encoding="utf-8") as f:
            feature_types = json.load(f)
        logger.info(
            "Feature types loaded: %d categorical, %d binary, %d cyclic, %d continuous, %d ordinal",
            len(feature_types["categorical"]),
            len(feature_types["binary"]),
            len(feature_types["cyclic"]),
            len(feature_types["continuous"]),
            len(feature_types["ordinal"]),
        )
    except (FileNotFoundError, RuntimeError, OSError) as e:
        logger.error("Failed to load model artifacts: %s", str(e))
        raise RuntimeError(f"Model loading failed: {e}") from e

    return {
        "model": model,
        "preprocessor": feature_preprocessor,
        "demand_scaler": demand_scaler,
        "feature_types": feature_types,
    }


# pylint: disable=unused-argument
def input_fn(request_body, request_content_type) -> pd.DataFrame:
    """Parse input data for SageMaker inference into a DataFrame.

    This is a thin JSONL parser. The forecast skeleton is now generated upstream
    in the inference preprocessing step (data_fetch_preprocess.main), so the
    request body already carries the COMBINED history+future frame. Each non-empty
    line is a JSON object with the 18 ordered input fields.

    Args:
        request_body: JSONL string. Each non-empty line is a JSON object with the
            18 fields: prediction_id, demand, date, fleet, seat, base, hour_bin,
            dow, month, quarter, woy, weekend_ind, holiday_ind,
            within_2d_holiday_ind, within_3d_holiday_ind, within_7d_holiday_ind,
            timezone, year
        request_content_type: Content type of the request (must be
            'application/jsonlines')

    Returns:
        pd.DataFrame: The combined history+future frame (complete_df) with the 18
            ordered columns and a datetime ``date`` column.

    Raises:
        ValueError: If request body format is invalid or content type unsupported
    """
    logger.info("Loading preprocessed data from data fetch step")

    if request_content_type not in accepted_types:
        raise ValueError(f"Unsupported content type: {request_content_type}")

    # Parse JSONL: one JSON object per non-empty line. With split_type="None" the
    # whole combined frame arrives as one payload (all lines together).
    records = [json.loads(line) for line in request_body.splitlines() if line.strip()]

    complete_df = pd.DataFrame(records, columns=INPUT_RECORD_COLUMNS)
    complete_df["date"] = pd.to_datetime(complete_df["date"])
    logger.info("Combined history+future frame loaded: %d records", len(complete_df))

    return complete_df


# pylint: enable=unused-argument


def predict_fn(input_data: pd.DataFrame, model_dict: dict) -> pd.DataFrame:
    """Run model inference and format recommendations.

    This function performs the core prediction logic by:
    1. Creating time series sequences from the combined historical + future data
    2. Preprocessing sequences using the trained preprocessor and demand scaler
    3. Running LSTM model inference to get probability predictions
    4. Formatting predictions into recommendation format with metadata

    Args:
        input_data: DataFrame from input_fn — the combined history+future frame
            (complete_df) with the 18 ordered input columns.
        model_dict: Dictionary from model_fn containing:
            - model: Trained TorchScript model (TimeSeriesOrdinalModel with temperature)
            - preprocessor: Fitted feature preprocessor
            - demand_scaler: Fitted demand scaler for LSTM input normalization
            - feature_types: Feature type metadata dict

    Returns:
        pd.DataFrame: Wide DataFrame with one row per slot and columns
                     ["prediction_id", "demand_level_1", ..., "demand_level_N"]
                     where N == NUM_CLASSES-1. Each demand_level_* column holds
                     the raw probability (float in [0, 1]) for that ordinal level.
    """
    logger.info("Starting prediction process")

    try:
        # Extract model components
        trained_model = model_dict["model"]
        feature_preprocessor = model_dict["preprocessor"]
        demand_scaler = model_dict["demand_scaler"]
        # feature_types = model_dict["feature_types"]

        # input_data is the combined history+future frame produced upstream.
        inference_features = input_data

        inference_sequences = prepare_raw_sequences(
            inference_features,
            lookback_days=LOOKBACK_DAYS,
            forecast_days=FORECAST_DAYS,
        )
        logger.info("Total sequences created: %d", len(inference_sequences))

        if len(inference_sequences) == 0:
            raise ValueError(
                "No valid sequences found for the provided inference window"
            )

        processed_sequences = preprocess_sequences(
            inference_sequences, inference_features, feature_preprocessor, demand_scaler
        )

        num_workers = 0 if IS_LOCAL else INFERENCE_NUM_WORKERS
        worker_init_fn = (
            None if IS_LOCAL else lambda worker_id: np.random.seed(worker_id + SEED)
        )

        inference_dataloader = DataLoader(
            TimeSeriesDataset(processed_sequences),
            batch_size=INFERENCE_BATCH_SIZE,
            shuffle=False,
            num_workers=num_workers,
            worker_init_fn=worker_init_fn,
        )

        # Generate probability predictions using trained model
        logger.info("Running model inference")
        probability_predictions = predict_proba_timeseries(
            trained_model, inference_dataloader
        )
        logger.info(
            "Inference completed. Predictions shape: %s",
            str(probability_predictions.shape),
        )

        # Shape: (n_sequences, forecast_days, num_classes-1) -> (n_sequences * forecast_days, num_classes-1)
        probability_predictions_long = probability_predictions.reshape(
            -1, probability_predictions.shape[-1]
        )
        logger.info("Reshaped predictions: %s", probability_predictions_long.shape)

        # Build prediction_id skeleton from sequences
        prediction_id_list = []
        for seq in inference_sequences:
            series_id = seq["series_id"]  # format: fleet_seat_base_hour_bin
            for future_date in seq["future_dates"]:
                # Reconstruct prediction_id: date_fleet_seat_base_hour_bin
                prediction_id = f"{future_date.strftime('%Y-%m-%d')}_{series_id}"
                prediction_id_list.append(prediction_id)

        logger.info(
            "Built prediction_id skeleton with %d records", len(prediction_id_list)
        )

    except Exception as e:
        logger.error("Error during prediction process: %s", str(e))
        raise RuntimeError(f"Prediction failed: {e}") from e

    # Emit one wide row per slot: prediction_id plus one column per ordinal demand
    # level (demand_level_1..demand_level_{NUM_CLASSES-1}) holding the raw
    # probability for that level. Column order is preserved for output_fn.
    demand_level_columns = [f"demand_level_{i}" for i in range(1, NUM_CLASSES)]
    # Cast to native Python float so json.dumps in output_fn can serialize each
    # value (numpy float32/float64 are not JSON-serializable).
    predictions = pd.DataFrame(
        np.asarray(probability_predictions_long, dtype=float),
        columns=demand_level_columns,
    )
    predictions.insert(0, "prediction_id", prediction_id_list)
    logger.info(
        "Built prediction frame with %d records (%d demand levels each)",
        len(predictions),
        NUM_CLASSES - 1,
    )
    return predictions


def output_fn(prediction: pd.DataFrame, accept: str) -> str:
    """Format prediction output for SageMaker response.

    Serializes the prediction DataFrame to JSON Lines (JSONL): one JSON object per
    line, each ``{"prediction_id": <id>, "demand_level_1": <float>, ...,
    "demand_level_N": <float>}`` where N == NUM_CLASSES-1. Full float precision is
    preserved (no rounding or truncation).

    Args:
        prediction: Wide DataFrame with columns ["prediction_id", "demand_level_1",
                   ..., "demand_level_N"], one row per slot.
        accept: Requested response content type (must be 'application/jsonlines')

    Returns:
        str: Newline-separated JSONL string (trailing newline included)

    Raises:
        ValueError: If the requested accept type is not supported
    """
    # Sanitize accept parameter for logging to prevent log injection
    sanitized_accept = (
        str(accept).replace("\n", " ").replace("\r", " ").replace("\t", " ")
    )
    logger.info("Formatting output for content type: %s", sanitized_accept)

    if accept not in accepted_types:
        logger.error("Unsupported accept type: %s", sanitized_accept)
        raise ValueError(f"Unsupported accept type: {accept}")

    logger.info("Returning JSONL format")
    demand_level_columns = [c for c in prediction.columns if c != "prediction_id"]
    lines = [
        json.dumps(
            {
                "prediction_id": row["prediction_id"],
                **{col: float(row[col]) for col in demand_level_columns},
            }
        )
        for _, row in prediction.iterrows()
    ]
    return "\n".join(lines) + "\n"
