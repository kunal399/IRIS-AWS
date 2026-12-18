"""Daily 4-day inference post-processing module.

This module handles post-processing of daily 4-day inference results by:
1. Loading model predictions from CSV output
2. Fetching additional recommendations (SEA350, MSP220)
3. Combining all recommendations with metadata
4. Formatting recommendations for SPT consumption
5. Saving both raw and formatted outputs to S3 with daily paths
"""

import logging
import os
import sys
from io import StringIO
from warnings import filterwarnings

import boto3
import pandas as pd
from botocore.exceptions import ClientError
from config import AWS_REGION, EASTERN_OFFSETS, IS_LOCAL, PCS_THRESHOLDS

# Add appropriate path based on environment
if not IS_LOCAL:
    sys.path.append("/opt/ml/processing/input/utils/")

# pylint: disable=wrong-import-position

# pylint: enable=wrong-import-position

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())

# Suppress pandas SQLAlchemy warning
filterwarnings("ignore", message="pandas only supports SQLAlchemy connectable")


def get_model_version() -> str:
    """Get model version from Service Catalog deployment.

    Queries AWS Service Catalog to find the latest sc-pcs provisioned product,
    then extracts the SageMaker model package version from its CloudFormation
    stack parameters.

    Returns:
        str: Model version in one of three formats:
            - 'LOCAL': When running in local development environment
            - 'v{version}': Version number prefixed with 'v' (e.g., 'v8')
            - 'UNKNOWN': When version cannot be determined due to errors
    """
    if IS_LOCAL:
        logger.info("Running locally, returning LOCAL version")
        return "LOCAL"

    logger.info("Retrieving model version from Service Catalog")
    try:
        scp_client = boto3.client("servicecatalog", region_name=AWS_REGION)
        response = scp_client.search_provisioned_products()

        matching_products = [
            p
            for p in response.get("ProvisionedProducts", [])
            if p.get("Name", "").startswith("sc-pcs-")
            and "common-kms" not in p.get("Name", "")
        ]

        if not matching_products:
            logger.warning("No sc-pcs provisioned products found")
            return "UNKNOWN"

        latest = max(matching_products, key=lambda p: p.get("CreatedTime", ""))
        logger.info(
            "Found %d sc-pcs product(s), using latest: %s",
            len(matching_products),
            latest.get("Name"),
        )

        stack_name = latest["PhysicalId"].split("/")[1]
        logger.info("Using CloudFormation stack: %s", stack_name)

        cf_client = boto3.client("cloudformation", region_name=AWS_REGION)
        response = cf_client.describe_stacks(StackName=stack_name)
        stack_parameters = response["Stacks"][0]["Parameters"]

        param = next(
            (
                p
                for p in stack_parameters
                if p.get("ParameterKey") == "SageMakerModelPackageArn"
            ),
            None,
        )

        if param is None:
            logger.warning("SageMakerModelPackageArn parameter not found in stack")
            return "UNKNOWN"

        value = param.get("ParameterValue", "")
        if not value or "/" not in value:
            logger.warning("Invalid SageMakerModelPackageArn format: %s", value)
            return "UNKNOWN"

        model_package_version = value.split("/")[-1]
        logger.info("Successfully retrieved model version: v%s", model_package_version)
        return "v" + model_package_version

    # pylint: disable=broad-exception-caught
    except Exception as e:
        logger.error("Error retrieving model version: %s", str(e))
        return "UNKNOWN"
    # pylint: enable=broad-exception-caught


def get_environment(ssm_parameter_name: str) -> str:
    """Get current environment or return LOCAL for local runs.

    Returns:
        Environment string (e.g., 'dev', 'prod') or 'LOCAL' for local runs
    """
    if IS_LOCAL:
        return "LOCAL"

    # Environment name mapping for database
    env_mapping = {
        "development": "dev",
        "systems-integration": "si",
        "production": "prod",
    }

    try:
        logger.info(
            "Retrieving active environment from SSM parameter: %s",
            str(ssm_parameter_name).replace("\n", " ").replace("\r", " "),
        )
        ssm_client = boto3.client("ssm", region_name=AWS_REGION)
        response = ssm_client.get_parameter(Name=ssm_parameter_name)
        logger.info("Successfully retrieved environment from SSM")
        env_value = response["Parameter"]["Value"]
        return env_mapping.get(env_value, env_value)
    except (ClientError, KeyError) as e:
        logger.error("Error retrieving environment: %s", str(e))
        return "UNKNOWN"


def get_bucket_name(ssm_parameter_name: str):
    """Get bucket name from SSM parameter.

    Args:
        ssm_parameter_name: SSM parameter name

    Returns:
        Bucket name
    """
    logger.info(
        "Retrieving bucket name from SSM parameter: %s",
        str(ssm_parameter_name).replace("\n", " ").replace("\r", " "),
    )
    ssm_client = boto3.client("ssm", region_name=AWS_REGION)
    try:
        response = ssm_client.get_parameter(Name=ssm_parameter_name)
        logger.info("Successfully retrieved bucket name from SSM")
    except ClientError as e:
        logger.error("Error retrieving parameter: %s", str(e))
        return None
    return response["Parameter"]["Value"]


def save_to_s3(
    bucket_name: str, daily_id: str, file_name: str, data: pd.DataFrame
) -> None:
    """Save pandas DataFrame to S3 bucket.

    S3 prefix: s3://{bucket_name}/pcs-shortcall-daily/{daily_id}/{file_name}

    Args:
        bucket_name: S3 bucket name
        daily_id: Daily identifier (YYYYMMDD) for the S3 path
        file_name: File name to save to
        data: Pandas DataFrame to save
    """
    logger.info(
        "Saving %d records to S3: %s/%s",
        len(data),
        str(daily_id).replace("\n", " ").replace("\r", " "),
        str(file_name).replace("\n", " ").replace("\r", " "),
    )
    try:
        # Initialize S3 client
        s3_client = boto3.client("s3", region_name=AWS_REGION)

        # Construct the S3 key with daily prefix structure
        s3_key = f"pcs-shortcall-daily/{daily_id}/{file_name}"
        logger.info(
            "Uploading to S3 key: %s", str(s3_key).replace("\n", " ").replace("\r", " ")
        )

        # Convert DataFrame to CSV format in memory
        csv_buffer = StringIO()
        data.to_csv(csv_buffer, index=False)
        csv_content = csv_buffer.getvalue()

        # Upload to S3
        s3_client.put_object(
            Bucket=bucket_name, Key=s3_key, Body=csv_content, ContentType="text/csv"
        )

        logger.info(
            "Successfully saved data to s3://%s/%s",
            str(bucket_name).replace("\n", " ").replace("\r", " "),
            str(s3_key).replace("\n", " ").replace("\r", " "),
        )

    except Exception as e:
        logger.error("Error saving to S3: %s", str(e))
        raise


def get_current_timestamp() -> str:
    """Get current timestamp in local system time.

    Returns:
        Current timestamp formatted as 'YYYY-MM-DD HH:MM:SS' string.
    """
    timestamp = pd.Timestamp.now(tz="US/Eastern").strftime("%Y-%m-%d %H:%M:%S")
    logger.info("Generated timestamp: %s", timestamp)
    return timestamp


def format_pcs_recommendations(
    data: pd.DataFrame,
    inference_window_start: pd.Timestamp,
    inference_window_end: pd.Timestamp,
) -> pd.DataFrame:
    """
    Format PCS recommendations for SPT consumption with datetime processing and priority recalculation.

    Processes recommendations by:
    1. Creating datetime columns from placement date and short call times
    2. Filtering by 4-day inference window boundaries
    3. Recalculating priorities based on probability rankings

    Args:
        data: DataFrame containing combined recommendations
        inference_window_start: Start of 4-day inference window for filtering
        inference_window_end: End of 4-day inference window for filtering

    Returns:
        Formatted DataFrame ready for SPT consumption
    """
    logger.info("Formatting %d recommendations for SPT consumption", len(data))
    df = data.copy()

    # Create datetime columns
    logger.info("Creating datetime columns")
    df = _create_datetime_columns(df)

    # Filter by 4-day inference window
    logger.info(
        "Filtering by inference window: %s to %s",
        str(inference_window_start).replace("\n", " ").replace("\r", " "),
        str(inference_window_end).replace("\n", " ").replace("\r", " "),
    )
    df = df[
        df["datetime_start"].between(inference_window_start, inference_window_end)
    ].copy()
    logger.info("Filtered to %d records within inference window", len(df))

    # Update placement date and time columns
    logger.info("Updating time columns from adjusted datetime values")
    df = _update_time_columns(df)

    # Apply PCS threshold indicator
    logger.info("Adding PCS threshold indicator column")
    df = _apply_pcs_thresholds(df)

    # Recalculate priorities
    logger.info("Recalculating priority rankings")
    df = _recalculate_priorities(df)
    logger.info("Completed SPT formatting with %d final records", len(df))

    return df


def _create_datetime_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Create datetime start and end columns.

    Converts placement date and short call times to datetime.
    """
    # Create demand bin start datetime
    df["datetime_start"] = pd.to_datetime(
        pd.to_datetime(df["placement_date"], format="%Y%m%d")
        + pd.to_timedelta(
            df["hour_bin_lcl"].astype(str).str.zfill(4).str[:2]
            + ":"
            + df["hour_bin_lcl"].astype(str).str.zfill(4).str[2:]
            + ":00"
        )
    )

    return df


def _update_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Update placement date and time columns from adjusted datetime values.

    Converts datetime back to string format and removes temporary datetime columns.
    """
    df["placement_date"] = df["datetime_start"].dt.strftime("%Y%m%d")
    df["hour_bin_lcl"] = df["datetime_start"].dt.strftime("%H%M")
    # df["hour_bin_end_lcl"] = df["datetime_end"].dt.strftime("%H%M")

    df.drop(columns=["datetime_start"], inplace=True)

    return df


def _apply_pcs_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    """Add PCS threshold indicator column with minimum 3 predictions per fleet/seat/base/day.

    Adds 'pcs_threshold_pass' column (0/1) indicating if prediction would pass PCS filtering.
    At least 3 predictions per fleet/seat/base/day combination get 1, ranked by probability.
    If more than 3 predictions exceed the threshold, all above threshold get 1.
    """
    df = df.copy()
    df["pcs_threshold_pass"] = 0

    # MSP 220s are always included regardless of probability threshold
    # msp220_mask = (df["crew_bs_cd"] == "MSP") & (df["crew_fleet_cd"] == "220")
    # df.loc[msp220_mask, "pcs_threshold_pass"] = 1

    for (_, fleet, _, _), group_idx in (
        # df[~msp220_mask]
        df.groupby(
            ["placement_date", "crew_fleet_cd", "seat", "crew_bs_cd"]
        ).groups.items()
    ):
        # Get threshold for this fleet type
        threshold = PCS_THRESHOLDS.get(fleet, 0.1)  # Default to 0.1 if fleet not found

        # Get group data sorted by probability descending
        group = df.loc[group_idx].sort_values("prob_of_need", ascending=False)

        # Find predictions above threshold
        above_threshold_idx = group[group["prob_of_need"] >= threshold * 100].index

        if len(above_threshold_idx) >= 3:
            # Mark all above threshold if 3 or more
            df.loc[above_threshold_idx, "pcs_threshold_pass"] = 1
        else:
            # Mark top 3 if fewer than 3 above threshold
            df.loc[group.head(3).index, "pcs_threshold_pass"] = 1

    return df


def _recalculate_priorities(df: pd.DataFrame) -> pd.DataFrame:
    """Recalculate priority rankings based on probability and special cases.

    Sets priority 1 for non-model recommendations (SEA350)
    and ranks model recommendations by probability within each group.
    """
    # Identify non-model recommendations
    # non_model_rec_mask = (df["crew_bs_cd"] == "SEA") & (df["crew_fleet_cd"] == "350")

    priority_cols = ["placement_date", "crew_fleet_cd", "seat", "crew_bs_cd"]
    df = df.sort_values(
        priority_cols + ["prob_of_need"],
        ascending=[True, True, True, True, False],
    )

    # Set priorities for model recommendations
    df["priority"] = (
        df.groupby(priority_cols)["prob_of_need"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    # # Rank non-model recommendations within each date/fleet/seat/base/hour_bin group
    # non_model_priority_cols = priority_cols + ["hour_bin_lcl"]
    # df.loc[non_model_rec_mask, "priority"] = (
    #     df.loc[non_model_rec_mask].groupby(non_model_priority_cols).cumcount() + 1
    # )

    return df.reset_index(drop=True)


def _create_database_structure(df: pd.DataFrame) -> pd.DataFrame:
    """Create database-ready dataframe with PostgreSQL-compatible structure.

    Transforms the input DataFrame by:
    - Converting timestamps to proper datetime format
    - Renaming columns to match database schema
    - Replacing -1 flight numbers with NULL
    - Creating UUID from concatenated key fields

    Args:
        df: Input DataFrame with recommendation data

    Returns:
        DataFrame with 17 columns ready for PostgreSQL insertion
    """
    db_df = df.copy()

    # Create bin_start_et and bin_end_et timestamps
    db_df["eastern_offset"] = db_df["crew_bs_cd"].map(EASTERN_OFFSETS)
    db_df["bin_start_et"] = pd.to_datetime(
        db_df["placement_date"]
        + " "
        + db_df["hour_bin_lcl"].str[:2]
        + ":"
        + db_df["hour_bin_lcl"].str[2:]
        + ":00"
    ) + pd.to_timedelta(db_df["eastern_offset"], unit="hour")
    db_df["bin_end_et"] = pd.to_datetime(
        db_df["placement_date"]
        + " "
        + db_df["hour_bin_end_lcl"].str[:2]
        + ":"
        + db_df["hour_bin_end_lcl"].str[2:]
        + ":00"
    ) + pd.to_timedelta(db_df["eastern_offset"], unit="hour")

    # Create hour_bin as integer
    db_df["hour_bin"] = db_df["bin_start_et"].dt.hour.astype(int)

    # Rename columns to match database schema
    db_df = db_df.rename(
        columns={"crew_fleet_cd": "fleet", "crew_bs_cd": "base", "FRMS": "frms"}
    )

    # Extract placement date
    db_df["placement_date"] = db_df["bin_start_et"].dt.normalize().dt.date

    # Ensure inference_ts_et is datetime for UUID creation
    db_df["inference_ts_et"] = pd.to_datetime(db_df["inference_ts_et"])

    # Create UUID column as concatenation of specified columns
    db_df["uuid"] = (
        pd.to_datetime(db_df["placement_date"]).dt.strftime("%Y%m%d")
        + "_"
        + db_df["fleet"].astype(str)
        + "_"
        + db_df["seat"].astype(str)
        + "_"
        + db_df["base"].astype(str)
        + "_"
        + db_df["hour_bin"].astype(str)
        + "_"
        + db_df["demand_level"].astype(str)
        + "_"
        + db_df["flt_num"].astype(str)
        + "_"
        + db_df["forecast_horizon"].astype(str)
        + "_"
        + pd.to_datetime(db_df["inference_ts_et"]).dt.strftime("%Y%m%d%H%M%S")
        + "_"
        + db_df["environment"].astype(str)
    )

    # Convert pcs_threshold_pass to boolean to match DDL
    db_df["pcs_threshold_pass"] = db_df["pcs_threshold_pass"].astype(bool)

    # Convert prob_of_need back to a true probability between 0 and 1
    db_df["prob_of_need"] = db_df["prob_of_need"] / 100

    # Select and order columns to match DDL specification
    db_columns = [
        "placement_date",
        "fleet",
        "seat",
        "base",
        "bin_start_et",
        "bin_end_et",
        "hour_bin",
        "prob_of_need",
        "demand_level",
        "frms",
        "flt_num",
        "model_version",
        "forecast_horizon",
        "inference_ts_et",
        "environment",
        "pcs_threshold_pass",
        "uuid",
    ]

    return db_df[db_columns].copy()


def _create_ich_structure(df: pd.DataFrame) -> pd.DataFrame:
    """Create ICH-ready dataframe filtered to threshold-passing records.

    Filters to records with pcs_threshold_pass = 1 and transforms for ICH consumption:
    - Renames columns to match ICH schema (seat -> crew_seat_cd, etc.)
    - Converts inference timestamp to UTC for ICH compatibility
    - Returns 14-column structure without pcs_threshold_pass column

    Args:
        df: Input DataFrame with all recommendations

    Returns:
        DataFrame with 14 columns containing only threshold-passing records
    """
    # Filter to only records that pass PCS threshold
    ich_df = df[df["pcs_threshold_pass"] == 1].copy()

    # Rename columns to match ICH schema
    ich_df = ich_df.rename(
        columns={
            "seat": "crew_seat_cd",
            "inference_ts_et": "last_updt_gdttm",
            "FRMS": "frms",
        }
    )

    # Convert timestamp to UTC for ICH compatibility (inference_ts_et is a string)
    ich_df["last_updt_gdttm"] = pd.to_datetime(ich_df["last_updt_gdttm"])
    ich_df["last_updt_gdttm"] = (
        ich_df["last_updt_gdttm"]
        .dt.tz_localize("US/Eastern")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )

    # Select and order columns for ICH (14 columns, no pcs_threshold_pass)
    ich_columns = [
        "placement_date",
        "crew_fleet_cd",
        "crew_seat_cd",
        "crew_bs_cd",
        "priority",
        "frms",
        "hour_bin_lcl",
        "hour_bin_end_lcl",
        "prob_of_need",
        "flt_num",
        "model_version",
        "forecast_horizon",
        "last_updt_gdttm",
        "environment",
    ]

    return ich_df[ich_columns].copy()


# pylint: disable=too-many-statements
def _convert_capture_csv_to_json(capture_path: str) -> str:
    """Convert DataCapture JSONL from CSV-string format to JSON-dict format.

    The SC product's DataCapture writes endpointInput/endpointOutput data as
    CSV-encoded strings. batch_model_analysis.py expects them as JSON dicts.
    This reads each envelope, parses the CSV strings into dicts using the known
    column names, and writes a new JSONL file.

    Args:
        capture_path: Path to the original DataCapture JSONL file.

    Returns:
        str: Path to the converted JSONL file (or original if already JSON dicts).
    """
    import json as _json  # pylint: disable=import-outside-toplevel
    import tempfile as _tempfile  # pylint: disable=import-outside-toplevel

    # Input columns from inference.py
    input_columns = [
        "prediction_id", "demand", "date", "fleet", "seat", "base", "hour_bin",
        "dow", "month", "quarter", "woy", "weekend_ind", "holiday_ind",
        "within_2d_holiday_ind", "within_3d_holiday_ind", "within_7d_holiday_ind",
        "timezone", "year",
    ]

    converted_path = _tempfile.mktemp(suffix=".jsonl")
    converted_count = 0

    with open(capture_path, "r", encoding="utf-8") as infile, \
         open(converted_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            if not line.strip():
                continue
            try:
                envelope = _json.loads(line)
                capture = envelope.get("captureData", {})

                # Convert input data if it's a string (CSV format)
                inp = capture.get("endpointInput", {})
                if isinstance(inp.get("data"), str):
                    values = inp["data"].split("\n")
                    if len(values) >= len(input_columns):
                        inp["data"] = dict(zip(input_columns, values[:len(input_columns)]))
                        inp["encoding"] = "JSON"

                # Convert output data if it's a string
                out = capture.get("endpointOutput", {})
                if isinstance(out.get("data"), str):
                    try:
                        out["data"] = _json.loads(out["data"])
                        out["encoding"] = "JSON"
                    except _json.JSONDecodeError:
                        # Try CSV parsing for output too
                        pass

                outfile.write(_json.dumps(envelope) + "\n")
                converted_count += 1
            except _json.JSONDecodeError:
                continue

    logger.info("Converted %d capture envelopes from CSV to JSON format", converted_count)
    return converted_path


def post_processing_fn(
    batch_inference_result_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Post-process daily inference results and save the Arize inference output.

    The active output is now the Arize inference frame produced upstream by
    ``inference.output_fn`` (columns per ``arize-inference-example.csv``:
    ``prediction_id, date, fleet, seat, base, hour_bin, ..., model_version,
    demand_level, prob_of_need``). This function reads that frame, ensures the
    ``model_version`` column is populated via the existing ``get_model_version()``
    resolution (the post-processor is the model-version resolver, per design 5.1),
    and saves it through the existing ``save_to_s3`` wiring using the same
    ``pcs-shortcall-daily/{daily_id}/{file_name}`` bucket/prefix/daily-id
    conventions.

    The SPT-formatting, Postgres-write, and ICH outputs are disabled for the Arize
    integration (see the marked disabled region below). Their function definitions
    are retained in this module for future reinstatement (Req 7.2).

    Args:
        batch_inference_result_path: File path to the daily Arize inference CSV.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The Arize inference frame is the single
        active artifact; it is returned in both tuple positions to preserve the
        existing caller unpacking contract while SPT/DB/ICH outputs are not
        produced.

    Raises:
        FileNotFoundError: If the inference result file doesn't exist.
        pd.errors.EmptyDataError: If the CSV file is empty or malformed.
    """
    logger.info(
        "Processing daily inference results from: %s",
        str(batch_inference_result_path).replace("\n", " ").replace("\r", " "),
    )

    try:
        # The inference CSV IS the Arize inference frame produced by output_fn.
        arize_inference_df = pd.read_csv(batch_inference_result_path)
        logger.info("Loaded %d Arize inference records", len(arize_inference_df))
    except Exception as error:
        # Fail closed: surface the load failure rather than emitting partial output.
        logger.error(
            "Failed to load daily inference results: %s",
            str(error).replace("\n", " ").replace("\r", " "),
        )
        raise

    # Resolve the model version via the existing Service Catalog resolution
    # (LOCAL locally / UNKNOWN on failure). The model step (inference.py) no longer
    # emits model_version, so the post-processor is the authoritative place that
    # populates it; only set it if absent or unpopulated so any upstream value is
    # not overwritten.
    if (
        "model_version" not in arize_inference_df.columns
        or arize_inference_df["model_version"].isna().all()
    ):
        resolved_model_version = get_model_version()
        logger.info(
            "Populating missing model_version with resolved value: %s",
            str(resolved_model_version).replace("\n", " ").replace("\r", " "),
        )
        arize_inference_df["model_version"] = resolved_model_version

    # Derive the daily identifier for the S3 path from the Arize frame's `date`
    # column (YYYY-MM-DD), reusing the same YYYYMMDD daily-id convention as before.
    daily_identifier = (
        pd.to_datetime(arize_inference_df["date"].iloc[0]).strftime("%Y%m%d")
        if len(arize_inference_df) > 0
        else pd.Timestamp.now(tz="US/Eastern").strftime("%Y%m%d")
    )

    # --- SPT/ICH output disabled for Arize integration (Req 7); retained for future reinstatement ---
    # The SPT formatting, Postgres write, and ICH S3 save below are intentionally
    # commented out (not deleted). The function definitions (format_pcs_recommendations,
    # _create_database_structure, _create_ich_structure, and the private helpers
    # _create_datetime_columns, _update_time_columns, _apply_pcs_thresholds,
    # _recalculate_priorities) remain in this module. To reinstate, uncomment this
    # region and restore the ICH save_to_s3(ich_df) call (and the Postgres write).
    #
    # current_timestamp = get_current_timestamp()
    # combined_recommendations = arize_inference_df.copy()
    #
    # # SPT formatting for the legacy recommendation output.
    # formatted_recommendations = format_pcs_recommendations(
    #     combined_recommendations,
    #     inference_window_start=inference_start_datetime,
    #     inference_window_end=inference_end_datetime,
    # )
    #
    # # Database-ready dataframe + Postgres write (disabled).
    # database_df = _create_database_structure(formatted_recommendations)
    # database_df_write = database_df.copy()
    # database_df_write["frms"] = False
    # if not IS_LOCAL:
    #     try:
    #         write_dataframe_to_postgres(
    #             df=database_df_write,
    #             schema="sc_probs",
    #             table="demand_forecast",
    #         )
    #     # pylint: disable=broad-exception-caught
    #     except Exception as e:
    #         logger.warning(
    #             "Database write failed: %s - continuing pipeline",
    #             str(e).replace("\n", " ").replace("\r", " "),
    #         )
    #
    # # ICH-ready dataframe + ICH S3 save (disabled).
    # ich_df = _create_ich_structure(formatted_recommendations)
    # save_to_s3(
    #     bucket_name=bucket_name,
    #     daily_id=daily_identifier,
    #     file_name=f"{current_timestamp.replace(' ', '_').replace(':', '-')}.csv",
    #     data=ich_df,
    # )
    # --- end disabled SPT/ICH region ---

    # Active output: save the Arize inference frame through the existing S3 wiring,
    # reusing the same bucket/prefix/daily-id conventions (Req 6.2, 7.1, 7.3).
    logger.info("Initiating S3 save process for Arize inference output")
    bucket_name = get_bucket_name("/pcs/output-model/bucket-name")
    if bucket_name is None:
        logger.warning("Failed to retrieve bucket name from SSM parameter")
        logger.info("Skipping S3 save operation")
    else:
        current_timestamp = get_current_timestamp()
        # Filename convention preserved: 2023-09-01_00-00-00.csv
        # This is required by the downstream API, DO NOT CHANGE IT!!
        save_to_s3(
            bucket_name=bucket_name,
            daily_id=daily_identifier,
            file_name=f"{current_timestamp.replace(' ', '_').replace(':', '-')}.csv",
            data=arize_inference_df,
        )
        logger.info("S3 save process completed successfully")
        combined_result_path = batch_inference_result_path.replace("raw", "combined")
        arize_inference_df.to_csv(combined_result_path, index=False)
        logger.info(
            "Successfully saved final Arize inference data to: %s",
            str(combined_result_path).replace("\n", " ").replace("\r", " "),
        )

    # The Arize inference frame is the single active output. Returned in both tuple
    # positions to preserve the existing caller's unpacking contract.

    # --- Arize prediction transform ---
    # Format inference output according to arize-schema.json.
    # Reads results.csv.out and produces arize_predictions.jsonl in the exact
    # format defined by the 3 Arize files (batch_model_analysis format).
    try:
        import json as _json  # pylint: disable=import-outside-toplevel

        _bucket = os.environ.get("BUCKET_NAME", "")
        _pipeline = os.environ.get("PIPELINE_NAME", "")

        # Load arize-schema.json from utils/ path or model.tar.gz
        _schema = None
        for _search in [
            "/opt/ml/processing/input/utils/arize-schema.json",
            "/opt/ml/processing/input/utils/inference/arize-schema.json",
        ]:
            if os.path.exists(_search):
                with open(_search, "r", encoding="utf-8") as _sf:
                    _schema = _json.load(_sf)
                logger.info("Loaded arize-schema.json from %s", _search)
                break

        if not _schema:
            # Fallback: extract from model.tar.gz
            _tar_path = None
            for _search in [
                "/opt/ml/processing/input/utils/model.tar.gz",
                "/opt/ml/processing/input/utils/inference/model.tar.gz",
            ]:
                if os.path.exists(_search):
                    _tar_path = _search
                    break
            if _tar_path:
                import tarfile as _tarfile  # pylint: disable=import-outside-toplevel
                with _tarfile.open(_tar_path, "r:gz") as _tar:
                    for _member in _tar.getmembers():
                        if _member.name.endswith("arize-schema.json"):
                            _f = _tar.extractfile(_member)
                            if _f:
                                _schema = _json.loads(_f.read().decode("utf-8"))
                                logger.info("Loaded arize-schema.json from tar")

        # Format predictions according to schema
        if _schema and not arize_inference_df.empty:
            logger.info("Formatting predictions according to arize-schema.json")
            _features = _schema.get("prediction_mapping", {}).get("features", [])
            _inference_ts = pd.Timestamp.now(tz="US/Eastern").strftime("%Y-%m-%dT%H:%M:%SZ")
            _inference_date = pd.Timestamp.now(tz="US/Eastern").normalize().tz_localize(None)

            # Group by prediction_id base (without demand_level suffix) to build
            # multi-class prediction_score per slot
            _df = arize_inference_df.copy()
            _base_id = _df["prediction_id"].str.rsplit("_", n=1).str[0]
            _df["_base_id"] = _base_id

            _records = []
            for _bid, _group in _df.groupby("_base_id"):
                # Build multi-class prediction_score
                _scores = []
                for _, _row in _group.sort_values("demand_level").iterrows():
                    _scores.append({
                        "class_name": "demand_level_{}".format(int(_row["demand_level"])),
                        "score": float(_row["prob_of_need"]),
                    })

                # Calculate forecast horizon
                try:
                    _event_date = pd.to_datetime(_bid.split("_")[0])
                    _horizon = max((_event_date - _inference_date).days, 0)
                except (ValueError, IndexError):
                    _horizon = 0

                # Build features dict from first row
                _first = _group.iloc[0]
                _feat = {}
                for _col in _features:
                    if _col in _first.index:
                        _val = _first[_col]
                        _feat[_col] = int(_val) if isinstance(_val, (int, float)) and _val == int(_val) else str(_val)

                _record = {
                    "prediction_id": "{}_{}d".format(_bid, _horizon),
                    "event_id": _bid,
                    "prediction_timestamp": _inference_ts,
                    "forecast_horizon": _horizon,
                    "prediction_score": _scores,
                }
                _record.update(_feat)
                _records.append(_record)

            # Write arize_predictions.jsonl
            _output_path = batch_inference_result_path.replace(
                "results.csv.out", "arize_predictions.jsonl"
            )
            with open(_output_path, "w", encoding="utf-8") as _out:
                for _rec in _records:
                    _out.write(_json.dumps(_rec) + "\n")
            logger.info(
                "Produced %d Arize prediction records at %s", len(_records), _output_path
            )

            # Upload schema to arize-model-schema bucket
            if _bucket:
                _s3 = boto3.client("s3", region_name=AWS_REGION)
                _acct = boto3.client("sts").get_caller_identity()["Account"]
                _schema_bucket = "arize-model-schema-{}".format(_acct)
                _model_name = _schema.get("model", {}).get("name", _pipeline)
                _s3.put_object(
                    Bucket=_schema_bucket,
                    Key="schemas/{}-schema.json".format(_model_name),
                    Body=_json.dumps(_schema, indent=2).encode(),
                    ContentType="application/json",
                )
                logger.info("Uploaded arize-schema.json to s3://%s/schemas/", _schema_bucket)

            # Stage delayed_actuals.py from utils/ or tar
            if _bucket and _pipeline:
                _da_path = None
                for _search in [
                    "/opt/ml/processing/input/utils/delayed_actuals.py",
                    "/opt/ml/processing/input/utils/inference/delayed_actuals.py",
                ]:
                    if os.path.exists(_search):
                        _da_path = _search
                        break
                if _da_path:
                    _s3 = boto3.client("s3", region_name=AWS_REGION)
                    with open(_da_path, "rb") as _df:
                        _s3.put_object(
                            Bucket=_bucket,
                            Key="sagemaker/{}/code/delayed_actuals.py".format(_pipeline),
                            Body=_df.read(),
                        )
                    logger.info("Staged delayed_actuals.py to S3")
        else:
            logger.info("No schema or empty dataframe, skipping Arize formatting")

    except ImportError:
        logger.info("Missing imports, skipping Arize formatting")
    except (FileNotFoundError, ValueError, OSError, AttributeError, TypeError) as exc:
        logger.warning("Arize formatting failed (non-fatal): %s", str(exc))

    return arize_inference_df, arize_inference_df
