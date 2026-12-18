"""Module for creating and processing the training dataset for PCS demand prediction.

This module handles the complete data pipeline from raw demand data extraction
to feature engineering and final dataset preparation for model training.
"""

import logging
import os
from warnings import filterwarnings

import boto3
import pandas as pd
from config import (
    CATEGORIES,
    DATASET_FILENAME,
    FREQ,
    IS_LOCAL,
    LOOKBACK_DAYS,
    PROCESSING_OUTPUT_DIR,
    PROCESSING_TRAIN_DIR,
    SLIP_TYPES_TO_EXCLUDE,
    TC_FILE_KEY,
    TRAIN_START_DT,
    TRAIN_START_DT_LOCAL,
)
from fe import assemble_features
from psycopg2 import connect
from utils import (
    generate_uuid_skeleton,
    get_ich_connection,
    read_parquet_from_s3,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("create_dataset")

filterwarnings("ignore", message="pandas only supports SQLAlchemy connectable")

# Use local bucket for local development, production bucket otherwise
account_id = boto3.client("sts").get_caller_identity()["Account"]
DEMAND_BUCKET = f"pcs-shortcall-tcdemand-data-{account_id}"
logger.info("Using demand bucket: %s", DEMAND_BUCKET)


def get_actual_demand(start_date: str) -> pd.DataFrame:
    """Extract actual crew demand data from ICH database.

    Args:
        start_date (str): Start date in YYYY-MM-DD format (inclusive)
        end_date (str): End date in YYYY-MM-DD format (inclusive)

    Returns:
        pd.DataFrame: Raw demand data from cairo.tc_demand_hist

    Raises:
        Exception: If database connection or query execution fails
    """
    logger.info("Extracting demand data from %s", start_date)

    demand_query = """
    SELECT
        tdh.*
    FROM
        cairo.tc_demand_hist tdh
    WHERE
        CAST(
        (
            tdh.rotn_rpt_gdttm AT TIME ZONE 'UTC' AT TIME ZONE 'America/New_York'
        ) AS DATE
        ) >= DATE %(start_date)s;
    """

    try:
        with connect(**get_ich_connection()) as conn:
            actual_demand = pd.read_sql(
                demand_query,
                conn,
                params={"start_date": start_date},
                parse_dates=[
                    "run_date",
                    "rotn_beg_dt",
                    "rotn_rpt_ldttm",
                    "rotn_rpt_gdttm",
                    "rotn_rls_ldttm",
                    "rotn_rls_gdttm",
                    "rotn_asgnd_ldttm",
                    "rotn_asgnd_gdttm",
                    "last_updt_gdttm",
                ],
            )
        logger.info("Successfully extracted %d raw demand records", len(actual_demand))
    except Exception as e:
        logger.error("Failed to extract demand data: %s", str(e))
        raise

    actual_demand.columns = actual_demand.columns.str.lower()
    logger.info("Completed demand extraction: %d total records", len(actual_demand))
    return actual_demand


def format_demand(
    raw_demand_data: pd.DataFrame, start_date: str, end_date: str
) -> pd.DataFrame:
    """Process and aggregate raw demand data for model training.

    Args:
        raw_demand_data (pd.DataFrame): Raw demand data from get_actual_demand()
        start_date (str): Start date in YYYY-MM-DD format (inclusive)
        end_date (str): End date in YYYY-MM-DD format (inclusive)

    Returns:
        pd.DataFrame: Aggregated demand with columns: uuid, demand
    """
    logger.info("Formatting demand data: %s to %s", start_date, end_date)
    logger.info("Input records: %d", len(raw_demand_data))

    # Keep only short-call eligible placements (reported within 18 hours of rotation start)
    sc_demand = raw_demand_data[raw_demand_data["within_18_hrs"] == 1].reset_index(
        drop=True
    )
    logger.info("Records after within_18_hrs filter: %d", len(sc_demand))

    # Fill null FRMS with 0 and keep only non-FRMS eligible placements
    null_frms_count = sc_demand["frms_ind"].isna().sum()
    sc_demand["frms_ind"] = sc_demand["frms_ind"].fillna(0)
    logger.info("Filled %d null FRMS values with 0", null_frms_count)
    sc_demand = sc_demand[sc_demand["frms_ind"] == 0].reset_index(drop=True)
    logger.info("Records after frms_ind filter: %d", len(sc_demand))

    # Coalesce rotn_crew_bs_cd (rotation-level base) with crew_bs_cd (fallback)
    rebased_count = sc_demand["rotn_crew_bs_cd"].isna().sum()
    sc_demand["base"] = sc_demand["rotn_crew_bs_cd"].fillna(sc_demand["crew_bs_cd"])
    logger.info("Rebased %d rows using crew_bs_cd", rebased_count)

    # Select and rename columns needed for aggregation
    sc_demand = (
        sc_demand[["rotn_rpt_gdttm", "crew_fleet_cd", "crew_seat_cd", "base"]]
        .rename(
            columns={
                "crew_fleet_cd": "fleet",
                "crew_seat_cd": "seat",
            }
        )
        .copy()
    )

    # Convert report time from UTC to Eastern for correct hour binning
    sc_demand["rotn_rpt_gdttm"] = sc_demand["rotn_rpt_gdttm"].dt.tz_localize("UTC")
    sc_demand["rotn_rpt_edttm"] = sc_demand["rotn_rpt_gdttm"].dt.tz_convert(
        "US/Eastern"
    )
    sc_demand["rotn_rpt_edttm"] = sc_demand["rotn_rpt_edttm"].dt.tz_localize(None)

    # Derive placement date and 4-hour bin from Eastern report time
    # Bins: 0-3→0, 4-7→4, 8-11→8, 12-15→12, 16-19→16, 20-23→20
    sc_demand["hour"] = sc_demand["rotn_rpt_edttm"].dt.hour
    sc_demand["placement_date"] = sc_demand["rotn_rpt_edttm"].dt.normalize()
    sc_demand["hour_bin"] = pd.cut(
        sc_demand["hour"].astype(int),
        bins=[-1, 3, 7, 11, 15, 19, 23],
        labels=[0, 4, 8, 12, 16, 20],
    )

    # Filter to the requested date window
    start_date_parsed = pd.to_datetime(start_date)
    end_date_parsed = pd.to_datetime(end_date)
    actual_demand = sc_demand[
        sc_demand["placement_date"].between(start_date_parsed, end_date_parsed)
    ]
    logger.info(
        "Records after date filter [%s, %s]: %d",
        start_date,
        end_date,
        len(actual_demand),
    )

    # Count placements per (date, fleet, seat, base, hour_bin) — each row is one demand unit
    grouping_columns = ["placement_date", "fleet", "seat", "base", "hour_bin"]
    actual_demand_aggregated = (
        actual_demand.groupby(grouping_columns, observed=True)
        .size()
        .reset_index(name="demand")
    )
    logger.info("Aggregated to %d unique demand groups", len(actual_demand_aggregated))

    # Build UUID as YYYY-MM-DD_fleet_seat_base_hour_bin
    actual_demand_aggregated["uuid"] = (
        actual_demand_aggregated["placement_date"].dt.strftime("%Y-%m-%d")
        + "_"
        + actual_demand_aggregated["fleet"]
        + "_"
        + actual_demand_aggregated["seat"]
        + "_"
        + actual_demand_aggregated["base"]
        + "_"
        + actual_demand_aggregated["hour_bin"].astype(str)
    )

    return actual_demand_aggregated[["uuid", "demand"]]


def get_category_ranges(data: pd.DataFrame) -> dict[str, tuple]:
    """Extract date ranges for each fleet_seat_base category from target data.

    Args:
        data: DataFrame with uuid and date columns

    Returns:
        Dictionary mapping each category to its (start_datetime, end_datetime) tuple.
    """
    # Parse fleet_seat_base from UUID (format: YYYY-MM-DD_fleet_seat_base_hour_bin)
    uuid_components = data["uuid"].str.split("_", expand=True)
    category = uuid_components[1] + "_" + uuid_components[2] + "_" + uuid_components[3]

    # Only include categories defined in config
    valid_category_data = data[category.isin(CATEGORIES)].copy()
    valid_category_data["category"] = category[category.isin(CATEGORIES)].values

    # Each category starts at its own earliest date; all share the same global end date
    category_start_dates = valid_category_data.groupby("category")["date"].min()
    global_end_date = valid_category_data["date"].max()

    date_ranges_df = pd.DataFrame(
        {
            "start": category_start_dates.dt.strftime("%Y-%m-%d") + " 00:00:00",
            "end": global_end_date.strftime("%Y-%m-%d") + " 23:59:59",
        }
    )

    return date_ranges_df.apply(tuple, axis=1).to_dict()


# pylint: disable=too-many-statements
def main():
    """Main function for dataset creation."""
    logger.info("Starting dataset creation process")

    # Determine run mode from environment variable
    inference_mode = os.environ.get("INFERENCE_DATA_MODE") == "yes"

    today = pd.Timestamp.now(tz="US/Eastern").normalize().tz_localize(None)
    end_date = (today - pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    if inference_mode:
        # The inference window is anchored to the last date actually present in the
        # data (computed after loading below), not to `today`. This keeps the 60-day
        # LSTM lookback populated even when the test data is not refreshed daily.
        # Provisional values are set here and overwritten once `raw_demand` is loaded.
        start_date = (today - pd.Timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        end_date = today.strftime("%Y-%m-%d")
        if IS_LOCAL:
            # Query a generous window so enough history is available to slice the
            # last LOOKBACK_DAYS from whatever the latest available date turns out
            # to be. The final window is trimmed after load, not by this query.
            query_start_date = (today - pd.Timedelta(days=LOOKBACK_DAYS + 5)).strftime(
                "%Y-%m-%d"
            )
            raw_demand = get_actual_demand(start_date=query_start_date)
            logger.info("Loaded %d records from tc_demand_hist", len(raw_demand))
        else:
            file_key = f"postgres-output/{TC_FILE_KEY}"
            raw_demand = read_parquet_from_s3(bucket=DEMAND_BUCKET, key=file_key)
            logger.info(
                "Loaded %d records from s3://%s/%s",
                len(raw_demand),
                DEMAND_BUCKET,
                file_key,
            )
    elif IS_LOCAL:
        start_date = TRAIN_START_DT_LOCAL
        raw_demand = get_actual_demand(start_date=start_date)
        logger.info("Loaded %d records from tc_demand_hist", len(raw_demand))
    else:
        start_date = TRAIN_START_DT
        file_key = f"postgres-output/{TC_FILE_KEY}"
        raw_demand = read_parquet_from_s3(bucket=DEMAND_BUCKET, key=file_key)
        logger.info(
            "Loaded %d records from s3://%s/%s",
            len(raw_demand),
            DEMAND_BUCKET,
            file_key,
        )

    raw_demand = raw_demand[
        ~raw_demand["plt_slip_typ_cd"].isin(SLIP_TYPES_TO_EXCLUDE)
    ].reset_index(drop=True)

    if inference_mode:
        # Anchor the lookback window to the latest date actually present in the data
        # rather than to `today`. Derive the placement date the same way format_demand
        # does (UTC report time -> US/Eastern -> normalized date) so the window aligns
        # with the UUID skeleton. The downstream "future look" is appended later in
        # inference.py (input_fn) and is unaffected by this change.
        rpt_eastern = (
            raw_demand["rotn_rpt_gdttm"]
            .dt.tz_localize("UTC")
            .dt.tz_convert("US/Eastern")
            .dt.tz_localize(None)
        )
        max_available_date = rpt_eastern.dt.normalize().max()
        if pd.isna(max_available_date):
            raise ValueError(
                "No demand records available to anchor the inference lookback window"
            )
        # Drop the most recent date: it may be a partial/incomplete day if the data
        # was pulled mid-day. Anchor to max_date - 1 and look back LOOKBACK_DAYS.
        end_date_ts = max_available_date - pd.Timedelta(days=1)
        end_date = end_date_ts.strftime("%Y-%m-%d")
        start_date = (end_date_ts - pd.Timedelta(days=LOOKBACK_DAYS)).strftime(
            "%Y-%m-%d"
        )
        logger.info(
            "Inference window anchored to latest available data (max %s, "
            "using max-1 to avoid partial day): %s to %s (last %d days)",
            max_available_date.strftime("%Y-%m-%d"),
            start_date,
            end_date,
            LOOKBACK_DAYS,
        )

    logger.info(
        "%s mode (IS_LOCAL=%s): %s to %s",
        "Inference" if inference_mode else "Training",
        IS_LOCAL,
        start_date,
        end_date,
    )

    # Check for duplicate rows before aggregation
    duplicate_count = raw_demand.duplicated(subset=["empl_rotn_id", "empl_id"]).sum()
    if duplicate_count > 0:
        logger.warning("Found %d duplicate rows in raw tc demand", duplicate_count)
        # raw_demand = raw_demand.drop_duplicates(subset=["empl_rotn_id", "crew_seat_cd"])

    # Aggregate raw demand into (uuid, demand) pairs
    target_data = format_demand(raw_demand, start_date=start_date, end_date=end_date)
    logger.info("Formatted target data: %s rows", target_data.shape[0])

    # Parse date from UUID for downstream skeleton alignment
    target_data["date"] = pd.to_datetime(
        target_data["uuid"].str.split("_", expand=True)[0]
    )

    # Build a complete UUID skeleton covering every (category, date, hour_bin) slot
    # This ensures zero-demand slots are represented in the training data
    logger.info("Building UUID skeleton for %d categories", len(CATEGORIES))
    if inference_mode:
        # Use global skeleton
        start_ts = start_date + " 00:00:00"
        end_ts = end_date + " 23:59:59"

        uuid_skeleton = generate_uuid_skeleton(
            start_ts=start_ts,
            end_ts=end_ts,
            categories=CATEGORIES,
            freq=FREQ,
        )
    else:
        # Use category-specific skeleton
        category_date_ranges = get_category_ranges(target_data)
        uuid_skeleton = generate_uuid_skeleton(
            start_ts=None,
            end_ts=None,
            categories=None,
            freq=FREQ,
            category_ranges=category_date_ranges,
        )
    logger.info("UUID skeleton: %d slots across all categories", len(uuid_skeleton))

    # Left-join actual demand onto the skeleton; missing slots get demand=0
    response_dataframe = (
        uuid_skeleton.merge(target_data, on="uuid", how="left", validate="1:1")
        .fillna(0)
        .reset_index(drop=True)
    )
    response_dataframe["demand"] = response_dataframe["demand"].astype(int)
    response_dataframe["date"] = pd.to_datetime(
        response_dataframe["uuid"].str.split("_", expand=True)[0]
    )
    non_zero = (response_dataframe["demand"] > 0).sum()
    logger.info(
        "Demand merged: %d/%d slots have non-zero demand",
        non_zero,
        len(response_dataframe),
    )

    # Generate temporal and holiday features from the UUID skeleton
    features_dataframe = assemble_features(uuid_skeleton)
    logger.info("Features assembled: %s", features_dataframe.shape)

    # Combine demand labels with features to produce the final dataset
    final_dataset = pd.concat([response_dataframe, features_dataframe], axis=1)
    logger.info("Final dataset: %s", final_dataset.shape)

    # Sort on date for downstream sequence creation
    final_dataset = final_dataset.sort_values(
        ["fleet", "seat", "base", "hour_bin", "date"]
    ).reset_index(drop=True)

    if inference_mode:
        logger.info("Inference mode: returning dataset without saving")
        return final_dataset

    # Slice the last LOOKBACK_DAYS of data to use as the inference input CSV.
    # This simulates what the test batch-transform in the training pipeline receives.
    # Anchor to the last complete date actually present in the data rather than to
    # `today`/`end_date`, so the slice stays populated when the source data is stale.
    # Drop the most recent date (max - 1) since it may be a partial/incomplete day,
    # then look back LOOKBACK_DAYS from there.
    max_dataset_date = final_dataset["date"].max()
    if pd.isna(max_dataset_date):
        raise ValueError("No data available to build the inference input slice")
    lookback_end = max_dataset_date - pd.Timedelta(days=1)
    lookback_start = lookback_end - pd.Timedelta(days=LOOKBACK_DAYS)
    inference_df = final_dataset[
        (final_dataset["date"] >= lookback_start)
        & (final_dataset["date"] <= lookback_end)
    ]
    logger.info(
        "Inference input slice: %d records from %s to %s "
        "(max date %s dropped as possible partial day)",
        len(inference_df),
        lookback_start.date(),
        lookback_end.date(),
        max_dataset_date.date(),
    )

    # Save inference CSV (no header — matches inference.py input_fn expectations)
    inference_output_path = f"{PROCESSING_OUTPUT_DIR}/results.csv"
    inference_df.to_csv(inference_output_path, index=False, header=False)
    logger.info("Inference CSV saved to: %s", inference_output_path)

    # Save full training dataset as parquet for the training step
    train_output_path = f"{PROCESSING_TRAIN_DIR}/{DATASET_FILENAME}"
    final_dataset.to_parquet(train_output_path, index=False)
    logger.info("Training dataset saved to: %s", train_output_path)
    logger.info("Dataset creation completed successfully")
    return None


if __name__ == "__main__":
    main()
