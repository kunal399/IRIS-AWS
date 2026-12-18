"""Data Fetch and Preprocessing Module for PCS Inference.

This module handles fetching historical data for inference by calling create_dataset
with INFERENCE_DATA_MODE enabled to pull the lookback window needed for predictions,
then generating the future forecast skeleton and combining the two into a single
history+future frame ready for the LSTM.
"""

import os
import sys

# Enable inference data mode BEFORE any imports
os.environ["INFERENCE_DATA_MODE"] = "yes"

# pylint: disable=wrong-import-position
import logging
from warnings import filterwarnings

import pandas as pd
from config import CATEGORIES, FREQ, FORECAST_DAYS, IS_LOCAL
from create_dataset import main as create_dataset_main
from fe import assemble_features
from inference import INPUT_RECORD_COLUMNS
from utils import generate_uuid_skeleton

# pylint: enable=wrong-import-position

# Add appropriate path based on environment
if not IS_LOCAL:
    sys.path.append("/opt/ml/processing/input/utils/")


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())

# Suppress pandas SQLAlchemy warning
filterwarnings("ignore", message="pandas only supports SQLAlchemy connectable")


def fetch_data_fn() -> pd.DataFrame:
    """Fetch historical demand data for LSTM inference.

    Calls create_dataset with INFERENCE_DATA_MODE=yes to pull the 60-day
    lookback window of historical demand data needed by the LSTM encoder,
    plus generates the future forecast skeleton.

    Returns:
        DataFrame containing historical demand records with 18 columns
        (uuid, demand, date, fleet, seat, base, hour_bin, dow, month,
        quarter, woy, weekend_ind, holiday_ind, within_2d_holiday_ind,
        within_3d_holiday_ind, within_7d_holiday_ind, timezone, year)
    """
    logger.info("Starting data fetch for inference")
    inference_df = create_dataset_main()
    logger.info("Data fetch completed")

    return inference_df


def main():
    """Main entry point for inference data fetch.

    Fetches the history-only lookback window, generates the future forecast
    skeleton (today+1 anchored window), and returns the COMBINED history+future
    frame sorted per series. This is the complete frame the LSTM needs (history
    for the encoder plus the future slots to predict), so inference.input_fn can
    stay a thin JSONL parser.

    Returns:
        str (local): JSONL string of the combined history+future frame (one JSON
            object per line using the 18 ordered input columns)
        pd.DataFrame (SageMaker): Combined history+future DataFrame
    """
    logger.info("Fetching historical data for inference...")
    inference_data = fetch_data_fn()

    # Generate future forecast skeleton (same today+1 anchored logic previously
    # in inference.input_fn). Kept here so the skeleton lives in preprocessing.
    today = pd.Timestamp.today()
    inference_start = (today + pd.Timedelta(days=1)).floor(freq="D")
    inference_end = (inference_start + pd.Timedelta(days=FORECAST_DAYS)) - pd.Timedelta(
        seconds=1
    )
    skeleton_start_date = inference_start
    skeleton_end_date = inference_end + pd.Timedelta(days=1)

    logger.info(
        "Generating forecast skeleton from %s to %s",
        skeleton_start_date,
        skeleton_end_date,
    )

    uuid_skeleton_dataframe = generate_uuid_skeleton(
        start_ts=skeleton_start_date,
        end_ts=skeleton_end_date,
        categories=CATEGORIES,
        freq=FREQ,
    )

    feature_dataframe = assemble_features(uuid_skeleton_dataframe)

    # Create forecast dataframe with demand=0 (placeholder for future dates).
    forecast_dataframe = pd.concat([uuid_skeleton_dataframe, feature_dataframe], axis=1)
    forecast_dataframe["date"] = pd.to_datetime(
        forecast_dataframe["uuid"].str.split("_").str[0]
    )
    forecast_dataframe["demand"] = 0
    logger.info("Forecast skeleton created: %d records", len(forecast_dataframe))

    # Combine historical and forecast data into the complete per-series frame.
    inference_data["date"] = pd.to_datetime(inference_data["date"])
    complete_df = pd.concat([inference_data, forecast_dataframe], ignore_index=True)
    complete_df = complete_df.sort_values(
        ["fleet", "seat", "base", "hour_bin", "date"]
    ).reset_index(drop=True)
    logger.info(
        "Complete dataset: %d records (historical + forecast)", len(complete_df)
    )

    # Rename the internal "uuid" column to "prediction_id" at the emission boundary
    # so the inference wire record matches INPUT_RECORD_COLUMNS (and the identifier
    # naming used across inference input/output). Feature engineering upstream still
    # uses "uuid" internally; only the emitted frame is renamed here.
    complete_df = complete_df.rename(columns={"uuid": "prediction_id"})

    if IS_LOCAL:
        # For local execution, emit JSONL (one JSON object per row) to match the
        # inference wire format expected by inference.input_fn.
        logger.info("Generated inference features with %d records", len(complete_df))
        jsonl_string = complete_df[INPUT_RECORD_COLUMNS].to_json(
            orient="records", lines=True, date_format="iso"
        )
        return jsonl_string

    # SageMaker execution - return combined history+future dataset
    return complete_df


if __name__ == "__main__":
    main()
