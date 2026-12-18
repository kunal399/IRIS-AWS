# pylint: disable=too-many-lines
"""Utility functions for PCS demand prediction model.

This module provides utility functions for:
- Data processing and skeleton generation
- Model training utilities (early stopping, prediction)
- Database connectivity and credential management
- Inference output formatting and S3 operations
"""

import io
import json
import os
import random

import boto3
import numpy as np
import pandas as pd
import psycopg2
import torch
import torch.nn.functional as F
from config import (
    BUCKET,
    CAIRO_SECRET,
    CHECKPOINT_FILENAME,
    EARLIETST_EST_START_TIME,
    EASTERN_OFFSETS,
    IS_LOCAL,
    MODEL_DIR,
    NUM_CLASSES,
    REC_FILE_COLUMNS,
    SECRET,
    TARGETS_PATH,
)
from psycopg2 import sql
from psycopg2.extras import execute_values
from teradatasql import connect
from torch import nn
from torch.utils.data import DataLoader

_MSP_OFFSET = EASTERN_OFFSETS["MSP"]
_MSP_EARLIEST_START = (
    pd.Timestamp(EARLIETST_EST_START_TIME) - pd.Timedelta(hours=_MSP_OFFSET)
).time()


# ----------------------------------------------------------------------------
# General
# ----------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible model training and inference.

    Configures random number generators for Python, NumPy, and PyTorch
    to ensure deterministic behavior across runs.

    Args:
        seed: Random seed value for all generators
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------------
# Credentials & Connections
# ----------------------------------------------------------------------------
def get_dwprod_creds() -> dict[str, dict[str, str]]:
    """Retrieve database credentials from AWS Secrets Manager.

    Fetches Teradata database connection credentials for DWPROD_CREW
    from AWS Secrets Manager for secure database access.

    Returns:
        Dictionary containing database connection parameters including
        host, username, password, port, logmech, and database name

    Raises:
        ValueError: If PCS_SECRET_ID environment variable is not set
        ClientError: If secret retrieval fails
        JSONDecodeError: If secret format is invalid
    """
    if not SECRET:
        raise ValueError("PCS_SECRET_ID environment variable must be set")

    # Initialize AWS Secrets Manager client
    secrets_client = boto3.client("secretsmanager", region_name="us-east-1")

    # Retrieve and parse secret
    secrets_response = secrets_client.get_secret_value(SecretId=SECRET)
    credentials_dict = json.loads(secrets_response["SecretString"])

    return credentials_dict


def get_teradata_connection(database: str = "CSS") -> dict[str, str]:
    """Get Teradata connection parameters for use with context manager.

    Args:
        database: Target database name (CSS, CRU, etc.)

    Returns:
        dict: Connection parameters for teradatasql.connect()

    Usage:
        with connect(**get_teradata_connection("CSS")) as conn:
            df = pd.read_sql(query, conn)
    """
    credentials = get_dwprod_creds()

    if IS_LOCAL:
        creds = credentials["prod"]["teradata"]["DWPROD_CREW"]
        return {
            "host": creds["host"],
            "user": creds["user"],
            "password": creds["password"],
            "dbs_port": creds["port"],
            "database": database,
            "logmech": creds["log_mech"],
        }
    creds = credentials["DWPROD_CREW"]
    return {
        "host": creds["host"],
        "user": creds["username"],
        "password": creds["password"],
        "dbs_port": creds["port"],
        "database": database,
        "logmech": creds["log_mech"],
    }


def get_ich_connection() -> dict[str, str]:
    """Get Teradata connection parameters for use with context manager.

    Args:
        database: Target database name (CSS, CRU, etc.)

    Returns:
        dict: Connection parameters for teradatasql.connect()

    Usage:
        with connect(**get_teradata_connection("CSS")) as conn:
            df = pd.read_sql(query, conn)
    """
    # Initialize AWS Secrets Manager client
    secrets_client = boto3.client("secretsmanager", region_name="us-east-1")

    # Retrieve and parse secret
    secrets_response = secrets_client.get_secret_value(SecretId=CAIRO_SECRET)
    credentials = json.loads(secrets_response["SecretString"])

    creds = credentials["cairo_prod"]
    return {
        "host": creds["host"],
        "user": creds["user"],
        "password": creds["password"],
        "port": creds["port"],
        "database": creds["database"],
    }


# ----------------------------------------------------------------------------
# Data Processing
# ----------------------------------------------------------------------------
def generate_uuid_skeleton(
    start_ts: str,
    end_ts: str,
    categories: list[str],
    freq: str,
    category_ranges: dict[str, tuple[str, str]] = None,
) -> pd.DataFrame:
    """Generate complete time series skeleton for multi-series data.

    Creates a comprehensive DataFrame containing all possible combinations of
    categories and time periods. Supports both global date ranges and
    category-specific date ranges for heterogeneous time series.

    Args:
        start_ts: Start datetime in 'YYYY-MM-DD HH:MM:SS' format (global range)
        end_ts: End datetime in 'YYYY-MM-DD HH:MM:SS' format (global range)
        categories: List of fleet_seat_base category strings (e.g., '320_A_ATL')
        freq: Pandas frequency string for time series (e.g., '4H' for 4-hour bins)
        category_ranges: Optional dict mapping categories to their specific
                        (start_date, end_date) tuples. When provided, overrides
                        global start_ts/end_ts for individual categories.

    Returns:
        DataFrame with 'uuid' column containing unique identifiers for each
        category-datetime combination in format: YYYY-MM-DD_category_hour

    Examples:
        Global range for all categories:
        >>> generate_uuid_skeleton('2024-01-01 00:00:00', '2024-01-02 23:59:59',
        ...                        ['320_A_ATL'], '4H')

        Category-specific ranges:
        >>> ranges = {'320_A_ATL': ('2024-01-01 00:00:00', '2024-01-15 23:59:59')}
        >>> generate_uuid_skeleton(None, None, None, '4H', ranges)
    """

    if category_ranges is None:
        # Create global date grid for all categories
        date_range = pd.date_range(
            start=start_ts,
            end=end_ts,
            freq=freq,
        )

        # Generate cartesian product of categories and datetime periods
        skeleton_index = pd.MultiIndex.from_product(
            iterables=(categories, date_range), names=["category", "date_hourbin"]
        )
        skeleton_df = pd.DataFrame(index=skeleton_index).reset_index()
    else:
        # Create category-specific date grids with heterogeneous ranges
        category_dataframes = []
        for category_name in category_ranges:
            category_start, category_end = category_ranges.get(
                category_name, (start_ts, end_ts)
            )
            category_dates = pd.date_range(
                start=category_start, end=category_end, freq=freq
            )
            category_df = pd.DataFrame(
                {"category": category_name, "date_hourbin": category_dates}
            )
            category_dataframes.append(category_df)
        skeleton_df = pd.concat(category_dataframes, axis=0, ignore_index=True)

    # Extract date and hour components for UUID generation
    skeleton_df["date"] = pd.to_datetime(skeleton_df["date_hourbin"].dt.date)
    skeleton_df["hour_bin"] = skeleton_df["date_hourbin"].dt.hour.astype(int)

    # Generate unique identifier for each category-datetime combination
    skeleton_df["uuid"] = (
        skeleton_df["date"].dt.strftime("%Y-%m-%d")
        + "_"
        + skeleton_df["category"]
        + "_"
        + skeleton_df["hour_bin"].astype(str)
    )

    # Return only UUID column for downstream processing
    return skeleton_df[["uuid"]]


# ----------------------------------------------------------------------------
# Model Training
# ----------------------------------------------------------------------------
def predict_proba_timeseries(model: nn.Module, data_loader: DataLoader) -> np.ndarray:
    """Generate probability predictions for time series forecasting model.

    Runs inference on a trained model using the provided data loader, applying
    sigmoid activation to convert logits to probabilities. Handles device
    placement automatically and processes data in batches.

    Args:
        model (nn.Module): Trained PyTorch model for time series forecasting.
            Expected to accept (hist_demand, static_features, future_features)
            and return logits of shape (batch, forecast_days, num_classes-1).
        data_loader (DataLoader): PyTorch DataLoader containing TimeSeriesDataset
            with preprocessed sequences for inference.

    Returns:
        np.ndarray: Probability predictions with shape (n_samples, forecast_days, num_classes-1)
            where values are in [0, 1] range after sigmoid activation.

    Note:
        Model is automatically moved to GPU if available, otherwise uses CPU.
        All predictions are moved back to CPU and converted to numpy arrays.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    predictions = []  # List of (batch, forecast_days, num_classes-1) tensors
    with torch.no_grad():
        for hist_demand, static_feat, future_feat, _ in data_loader:
            # Move to device
            hist_demand = hist_demand.to(device)  # (batch, enc_len, 1)
            static_feat = static_feat.to(device)  # (batch, static_dim)
            future_feat = future_feat.to(device)  # (batch, forecast_days, future_dim)

            # Forward pass: -> (batch, forecast_days, num_classes-1)
            logits = model(hist_demand, static_feat, future_feat)
            probs = F.sigmoid(logits)
            predictions.append(probs.cpu().numpy())

    # Concatenate all batches: List of (batch, forecast_days, num_classes-1) -> (n_samples, forecast_days, num_classes-1)
    return np.concatenate(predictions, axis=0)


class EarlyStopping:
    """Early stopping helper."""

    def __init__(
        self,
        patience: int = 5,
        verbose: bool = False,
    ):
        """Initialize the early stopping helper.

        Args:
            patience (int, optional): Number of epochs to wait for improvement before stopping. Default 5.
            verbose (bool, optional): Whether to print progress messages. Defaults to False.
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_loss = np.inf
        self.early_stop = False
        self.best_epoch = 0
        self.current_epoch = 0

    def __call__(self, val_loss, model) -> None:
        """Check if training should be stopped based on validation loss.

        Args:
            val_loss (float): Current validation loss.
            model (torch.nn.Module): The model to save if validation loss improves.

        Returns:
            None: Updates internal state and may set early_stop flag to True.
        """
        self.current_epoch += 1

        if val_loss < self.best_loss:
            if self.verbose:
                print(f"Val Loss Decreased {self.best_loss:.6f} -> {val_loss:.6f}")

            # Save checkpoint - use basename to prevent path traversal
            checkpoint_path = os.path.join(
                MODEL_DIR, os.path.basename(CHECKPOINT_FILENAME)
            )
            torch.save(model.state_dict(), checkpoint_path)

            # Reset counter
            self.counter = 0

            # Set the new best loss and epoch
            self.best_loss = val_loss
            self.best_epoch = self.current_epoch

        else:
            if self.verbose:
                print(f"Early Stopping Counter: {self.counter} / {self.patience}")

            # Increment counter
            self.counter += 1

            # Terminate if patience is exceeded
            if self.counter >= self.patience:
                self.early_stop = True

    def should_stop(self) -> bool:
        """
        Returns
        -------
        bool
            True if the stopping criterion has been met.
        """
        return self.early_stop

    def reset(self) -> None:
        """Reset the early stopping state so you can re-use the same
        instance."""
        self.counter = 0
        self.best_loss = np.inf
        self.early_stop = False
        self.best_epoch = 0
        self.current_epoch = 0


# ----------------------------------------------------------------------------
# Inference / Output Formatting
# ----------------------------------------------------------------------------
def _trim_after_first_zero(group):
    """Helper for reducing filesize via dropping redundant recs."""
    # Create a boolean mask where the probability equals zero
    zero_mask = group["prob_of_need"] == 0
    # Check if there is at least one zero value
    if zero_mask.any():
        # Find the index label of the first occurrence of 0 using idxmax,
        # which returns the first index where the condition is True
        first_zero_index = zero_mask.idxmax()
        # Return all rows up to and including the first 0%
        return group.loc[:first_zero_index]

    # If there is no 0% in the group, return the whole group
    return group


def format_model_recs(uuid_df: pd.DataFrame, level_probs: np.ndarray) -> pd.DataFrame:
    """Formats model predictions for export."""
    model_recs = uuid_df.copy()
    level_probs = level_probs.copy()

    if (level_probs.shape[1] + 1) != NUM_CLASSES:
        raise ValueError("level_probs must have shape (num_samples, num_classes - 1)")

    # Append level probabilities as columns
    for i in range(1, NUM_CLASSES, 1):
        model_recs[f"prob_{i}"] = level_probs[:, i - 1]

    # wide -> long
    model_recs = model_recs.melt(
        id_vars=["uuid"],
        value_vars=[f"prob_{i}" for i in range(1, NUM_CLASSES, 1)],
        value_name="prob_of_need",
        var_name="placement_number",
    )

    # prob -> pct
    model_recs["prob_of_need"] = (model_recs["prob_of_need"] * 100).round(1)

    # Extract Category
    model_recs["crew_fleet_cd"] = model_recs["uuid"].str.split("_", expand=True)[1]
    model_recs["seat"] = model_recs["uuid"].str.split("_", expand=True)[2]
    model_recs["crew_bs_cd"] = model_recs["uuid"].str.split("_", expand=True)[3]

    # Convert to local timezone
    model_recs["EASTERN_OFFSET"] = model_recs["crew_bs_cd"].map(EASTERN_OFFSETS)
    model_recs["sc_start_datetime_local"] = (
        # Date at 00:00:00, Eastern
        pd.to_datetime(model_recs["uuid"].str.split("_", expand=True)[0])
        # + Hour of demand bin start, Eastern
        + pd.to_timedelta(
            model_recs["uuid"].str.split("_", expand=True)[4].astype(int), unit="hour"
        )
        # - EASTERN_OFFSET
        - pd.to_timedelta(model_recs["EASTERN_OFFSET"], unit="hour")
    )
    model_recs["placement_date"] = model_recs["sc_start_datetime_local"].dt.strftime(
        "%Y%m%d"
    )
    model_recs["hour_bin_lcl"] = model_recs["sc_start_datetime_local"].dt.strftime(
        "%H%M"
    )

    model_recs["hour_bin_end_lcl"] = (
        model_recs["sc_start_datetime_local"] + pd.Timedelta(hours=3, minutes=59)
    ).dt.strftime("%H%M")

    priority_cols = [
        "placement_date",
        "crew_fleet_cd",
        "seat",
        "crew_bs_cd",
        "hour_bin_lcl",
    ]
    model_recs = model_recs.sort_values(
        priority_cols + ["prob_of_need"],
        ascending=[True, True, True, True, True, False],
    )
    model_recs["priority"] = (
        model_recs.groupby(priority_cols)["prob_of_need"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    # Trim redundant zeros
    model_recs = (
        model_recs.groupby(
            [
                "placement_date",
                "crew_fleet_cd",
                "seat",
                "crew_bs_cd",
                "hour_bin_lcl",
            ],
        )
        .apply(_trim_after_first_zero, include_groups=False)
        .reset_index(
            level=[
                "placement_date",
                "crew_fleet_cd",
                "seat",
                "crew_bs_cd",
                "hour_bin_lcl",
            ],
        )
    )

    # Placeholder FRMS and flt_num columns
    model_recs["FRMS"] = ""
    model_recs["flt_num"] = -1

    return model_recs[REC_FILE_COLUMNS]


def floor_to_half_hour(dt_series):
    """Floor a datetime series to the nearest half hour."""
    return dt_series.dt.floor("30min")


# ----------------------------------------------------------------------------
# Invidiual Flight Recommendations
# ----------------------------------------------------------------------------
def get_bos330_recs(start_dt: str, end_dt: str) -> pd.DataFrame:
    """Gets BOS330 Recommendations over some time period."""

    bos_330_query = f"""
        SELECT
          CAST(fl.sch_dprt_ldttm - interval '1' hour as DATE) as flt_orig_dt,
          fl.mkd_flt_nb,
          fl.sch_dprt_ldttm - interval '1' hour as rotn_rpt_ldttm,
          fl.sch_Dprt_Arpt_Cd AS crew_bs_cd,
          '330' AS crew_fleet_cd
        FROM
          CSS.Flt_Leg fl
        WHERE
          1=1
          AND CAST(fl.sch_dprt_ldttm - interval '1' hour as DATE) BETWEEN DATE '{start_dt}' AND DATE '{end_dt}'
          AND fl.Oprtd_Crr_Cd = 'DL'
          AND fl.Mkd_Crr_Cd = 'DL'
          AND (fl.Dl_Ac_Typ_Cd LIKE '33%' or fl.Dl_Ac_Typ_Cd = '3M2')
          AND fl.sch_Dprt_Arpt_Cd = 'BOS'
          AND fl.DB_Op_Stt_Cd IN ('ADD', 'UPDATE');
    """
    with connect(**get_teradata_connection("CSS")) as conn:
        bos330_recs = pd.read_sql(
            bos_330_query, conn, parse_dates=["flt_orig_dt", "rotn_rpt_ldttm"]
        )
    bos330_recs["placement_date"] = bos330_recs["flt_orig_dt"].dt.strftime("%Y%m%d")
    bos330_recs["rotn_rpt_ldttm"] = floor_to_half_hour(bos330_recs["rotn_rpt_ldttm"])
    bos330_recs["hour_bin_lcl"] = (bos330_recs["rotn_rpt_ldttm"]).dt.strftime("%H%M")
    bos330_recs["hour_bin_end_lcl"] = (
        bos330_recs["rotn_rpt_ldttm"] + pd.Timedelta(hours=3, minutes=59)
    ).dt.strftime("%H%M")
    bos330_recs = bos330_recs.rename(columns={"Mkd_Flt_Nb": "flt_num"})

    # Not considered FRMS anymore, but 100% probability
    bos330_recs["prob_of_need"] = 100.0
    bos330_recs["FRMS"] = ""
    bos330_recs["pcs_threshold_pass"] = 1
    bos330_recs["priority"] = 1

    # Create two recs for each flight, CA and FO
    bos330_recs_expanded = bos330_recs.loc[bos330_recs.index.repeat(2)].reset_index(
        drop=True
    )
    bos330_recs_expanded["seat"] = ["A", "B"] * (len(bos330_recs) // 1)

    return bos330_recs_expanded[REC_FILE_COLUMNS]


def get_sea350_recs(start_dt: str, end_dt: str) -> pd.DataFrame:
    """Gets SEA350 Recommendations over some time period."""

    sea_350_query = f"""
        SELECT
          CAST(fl.sch_dprt_ldttm - interval '1' hour as DATE) as flt_orig_dt,
          fl.mkd_flt_nb,
          fl.sch_dprt_ldttm - interval '1' hour as rotn_rpt_ldttm,
          fl.sch_Dprt_Arpt_Cd AS crew_bs_cd,
          '350' AS crew_fleet_cd
        FROM
          CSS.Flt_Leg fl
        WHERE
          1=1
          AND CAST(fl.sch_dprt_ldttm - interval '1' hour as DATE) BETWEEN DATE '{start_dt}' AND DATE '{end_dt}'
          AND fl.Oprtd_Crr_Cd = 'DL'
          AND fl.Mkd_Crr_Cd = 'DL'
          AND (fl.Dl_Ac_Typ_Cd LIKE '35%' or fl.Dl_Ac_Typ_Cd = '3TC')
          AND fl.sch_Dprt_Arpt_Cd = 'SEA'
          AND fl.DB_Op_Stt_Cd IN ('ADD', 'UPDATE');
    """
    with connect(**get_teradata_connection("CSS")) as conn:
        sea350_recs = pd.read_sql(
            sea_350_query, conn, parse_dates=["flt_orig_dt", "sch_dprt_ldttm"]
        )
    sea350_recs["placement_date"] = sea350_recs["flt_orig_dt"].dt.strftime("%Y%m%d")
    sea350_recs["rotn_rpt_ldttm"] = floor_to_half_hour(sea350_recs["rotn_rpt_ldttm"])
    sea350_recs["hour_bin_lcl"] = (sea350_recs["rotn_rpt_ldttm"]).dt.strftime("%H%M")
    sea350_recs["hour_bin_end_lcl"] = (
        sea350_recs["rotn_rpt_ldttm"] + pd.Timedelta(hours=3, minutes=59)
    ).dt.strftime("%H%M")
    sea350_recs = sea350_recs.rename(columns={"Mkd_Flt_Nb": "flt_num"})

    # Not considered FRMS anymore, but 100% probability
    sea350_recs["prob_of_need"] = 100.0
    sea350_recs["FRMS"] = ""
    sea350_recs["pcs_threshold_pass"] = 1
    sea350_recs["priority"] = 1

    # Create two recs for each flight, CA and FO
    sea350_recs_expanded = sea350_recs.loc[sea350_recs.index.repeat(2)].reset_index(
        drop=True
    )
    sea350_recs_expanded["seat"] = ["A", "B"] * (len(sea350_recs) // 1)

    return sea350_recs_expanded[REC_FILE_COLUMNS]


def get_msp220_flts(start_dt: str, end_dt: str) -> pd.DataFrame:
    """Gets MSP220 Recommendations over some time period."""

    msp_220_query = """
        SELECT
            cast(fl.sch_dprt_ldttm - interval '1' HOUR AS DATE) AS placement_date,
            fl.mkd_flt_nb AS flt_num,
            fl.sch_dprt_ldttm - interval '1' HOUR AS rotn_rpt_ldttm,
            fl.sch_Dprt_Arpt_Cd AS crew_bs_cd,
            '220' AS crew_fleet_cd
        FROM
            CSS.Flt_Leg fl
        WHERE 1=1
            AND CAST(fl.sch_dprt_ldttm - INTERVAL '1' HOUR AS DATE) BETWEEN ? AND ?
            AND fl.Oprtd_Crr_Cd = 'DL'
            AND fl.Mkd_Crr_Cd = 'DL'
            AND fl.Dl_Ac_Typ_Cd LIKE '22%'
            AND fl.sch_Dprt_Arpt_Cd = 'MSP'
            AND fl.DB_Op_Stt_Cd IN ('ADD', 'UPDATE')
        ORDER BY 1,3;
    """
    with connect(**get_teradata_connection("CSS")) as conn:
        msp220_recs = pd.read_sql(
            msp_220_query,
            conn,
            params=[start_dt, end_dt],
            parse_dates=["placement_date", "rotn_rpt_ldttm"],
        )

    msp220_recs["sc_end_lcl"] = msp220_recs["rotn_rpt_ldttm"] + pd.Timedelta(
        hours=3, minutes=59
    )

    return msp220_recs


def _generate_msp220_buckets(placement_date: pd.Timestamp) -> pd.DataFrame:
    """Generate 30-min interval buckets for a single placement date.

    Creates a special pre-earliest bucket (00:00-06:29:59) and normal 30-min
    interval buckets from the earliest start time through end of day.

    Args:
        placement_date: Date to generate buckets for

    Returns:
        DataFrame with bucket_start, bucket_end, and is_special columns
    """
    date = placement_date.normalize()
    earliest_offset = pd.Timedelta(
        hours=_MSP_EARLIEST_START.hour, minutes=_MSP_EARLIEST_START.minute
    )

    special_start = date - pd.Timedelta(minutes=1)
    special_end = date + earliest_offset - pd.Timedelta(seconds=1)

    normal_starts = pd.date_range(
        start=date + earliest_offset,
        end=date + pd.Timedelta(hours=23, minutes=30),
        freq="30min",
    )

    return pd.DataFrame(
        {
            "bucket_start": [special_start] + list(normal_starts),
            "bucket_end": [special_end]
            + list(normal_starts + pd.Timedelta(hours=3, minutes=59)),
            "is_special": [True] + [False] * len(normal_starts),
        }
    )


def _assign_flights_to_buckets(flts: pd.DataFrame, buckets: pd.DataFrame) -> dict:
    """Map each bucket to the set of flight indices it covers.

    Special bucket: flights >= 00:00 and < earliest start time.
    Normal buckets: flights within [bucket_start, bucket_end].
    """
    dep_times = flts["rotn_rpt_ldttm"].values
    coverage = {}
    for idx, row in buckets.iterrows():
        if row["is_special"]:
            midnight = (
                row["bucket_end"]
                - pd.Timedelta(
                    hours=_MSP_EARLIEST_START.hour, minutes=_MSP_EARLIEST_START.minute
                )
                + pd.Timedelta(seconds=1)
            )
            mask = (dep_times >= midnight) & (dep_times <= row["bucket_end"])
        else:
            mask = (dep_times >= row["bucket_start"]) & (dep_times <= row["bucket_end"])
        coverage[idx] = frozenset(np.where(mask)[0])
    return coverage


def _prune_no_new_flights(buckets: pd.DataFrame, coverage: dict) -> list:
    """Remove buckets whose flight set contains no new flights vs the previous kept bucket."""
    kept = []
    prev_flights = frozenset()
    for idx in buckets.index:
        current_flights = coverage[idx]
        if not current_flights:
            continue
        if current_flights - prev_flights:
            kept.append(idx)
            prev_flights = current_flights
    return kept


def _greedy_rank_buckets(
    kept_indices: list, coverage: dict, num_flights: int, buckets: pd.DataFrame
) -> list:
    """Greedy ranking by effective_new² / total, with later-start tie-breaking.

    Returns list of (bucket_index, score) tuples in ranked order.
    """
    counts = [0] * num_flights
    remaining = list(kept_indices)
    ranked = []

    def _score(idx):
        cov = coverage[idx]
        if not cov:
            return 0
        effective_new = sum(1 / (counts[j] + 1) for j in cov)
        return (effective_new**2) / len(cov)

    while remaining:
        best = max(remaining, key=lambda i: (_score(i), buckets.loc[i, "bucket_start"]))
        ranked.append((best, _score(best)))
        for j in coverage[best]:
            counts[j] += 1
        remaining.remove(best)

    return ranked


def _expand_special_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """Expand special bucket rows into 0200/0230/0300 records.

    All special rows: placement_date +1 day, hour_bin_lcl=0200, hour_bin_end_lcl=0559.
    >4 flights: add 0230 record at half prob_of_need.
    >8 flights: add 0300 record at quarter prob_of_need.
    """
    normal = df[~df["is_special"]].copy()
    special = df[df["is_special"]].copy()

    if special.empty:
        return normal

    special["placement_date"] = special["placement_date"] + pd.Timedelta(days=1)
    special["hour_bin_lcl"] = "0200"
    special["hour_bin_end_lcl"] = "0559"

    rows = [special]

    extra_0230 = special[special["num_flights"] > 4].copy()
    if not extra_0230.empty:
        extra_0230["hour_bin_lcl"] = "0230"
        extra_0230["hour_bin_end_lcl"] = "0629"
        extra_0230["prob_of_need"] = (extra_0230["prob_of_need"] / 2).round(1)
        rows.append(extra_0230)

    extra_0300 = special[special["num_flights"] > 8].copy()
    if not extra_0300.empty:
        extra_0300["hour_bin_lcl"] = "0300"
        extra_0300["hour_bin_end_lcl"] = "0659"
        extra_0300["prob_of_need"] = (extra_0300["prob_of_need"] / 4).round(1)
        rows.append(extra_0300)

    return pd.concat([normal] + rows, ignore_index=True)


def generate_msp220_recs(flts: pd.DataFrame) -> pd.DataFrame:
    """Generate MSP 220 SC recommendations using 30-min bucketed windows.

    For each placement date:
    1. Generates 30-min interval buckets with a special pre-earliest bucket
    2. Assigns flights to buckets and prunes buckets with no new flights
    3. Greedy-ranks remaining buckets (ties broken by later start time)
    4. Expands special bucket into 0200/0230/0300 records based on flight count
    5. Reassigns priorities by prob_of_need and duplicates for seat A and B

    Args:
        flts: Output of get_msp220_flts(), one or more placement dates

    Returns:
        DataFrame with REC_FILE_COLUMNS, 2 rows per ranked window (seat A and B),
        sorted by placement_date and priority
    """
    all_ranked = []

    for placement_date, day_flts in flts.groupby("placement_date"):
        day_flts = day_flts.sort_values("rotn_rpt_ldttm").reset_index(drop=True)

        buckets = _generate_msp220_buckets(pd.Timestamp(placement_date))
        coverage = _assign_flights_to_buckets(day_flts, buckets)

        kept = _prune_no_new_flights(buckets, coverage)
        if not kept:
            continue

        ranked_results = _greedy_rank_buckets(kept, coverage, len(day_flts), buckets)

        for _, (bucket_idx, score) in enumerate(ranked_results):
            row = buckets.loc[bucket_idx]
            cov = coverage[bucket_idx]

            all_ranked.append(
                {
                    "placement_date": placement_date,
                    "crew_fleet_cd": "220",
                    "crew_bs_cd": "MSP",
                    "is_special": row["is_special"],
                    "hour_bin_lcl": row["bucket_start"].strftime("%H%M"),
                    "hour_bin_end_lcl": row["bucket_end"].strftime("%H%M"),
                    "num_flights": len(cov),
                    "score": round(score, 3),
                }
            )

    if not all_ranked:
        return pd.DataFrame(columns=REC_FILE_COLUMNS)

    result = pd.DataFrame(all_ranked)

    # Normalize scores: top-ranked per day = 99.9%
    result["prob_of_need"] = result.groupby("placement_date")["score"].transform(
        lambda s: (s / s.max() * 99.9).round(1)
    )

    # Expand special bucket rows into 0200/0230/0300 records
    result = _expand_special_buckets(result)

    # Reassign priorities per day by prob_of_need
    result = result.sort_values(
        ["placement_date", "prob_of_need"], ascending=[True, False]
    ).reset_index(drop=True)
    result["priority"] = result.groupby("placement_date").cumcount() + 1

    result["FRMS"] = ""
    result["flt_num"] = -1

    # Duplicate for seat A and B
    expanded = result.loc[result.index.repeat(2)].reset_index(drop=True)
    expanded["seat"] = ["A", "B"] * len(result)

    # Format placement_date
    expanded["placement_date"] = pd.to_datetime(expanded["placement_date"]).dt.strftime(
        "%Y%m%d"
    )

    return expanded[REC_FILE_COLUMNS].copy()


# ----------------------------------------------------------------------------
# S3 / Storage
# ----------------------------------------------------------------------------
def write_recommendations_to_s3(recommendations_df: pd.DataFrame) -> None:
    """Upload recommendation results to S3 bucket.

    Serializes the recommendations DataFrame to CSV format and uploads
    to the configured S3 bucket with filename based on bid period.

    Args:
        recommendations_df: DataFrame containing formatted recommendations
    """
    # Initialize S3 client
    s3_client = boto3.client("s3")

    # Generate filename based on bid period
    recommendations_df["placement_date"] = pd.to_datetime(
        recommendations_df["placement_date"]
    )
    earliest_date = recommendations_df["placement_date"].min()
    bid_period_string = earliest_date.strftime("%m%Y")

    # Convert DataFrame to CSV in memory
    csv_buffer = io.StringIO()
    recommendations_df.to_csv(csv_buffer, index=False, float_format="%.1f")
    csv_buffer.seek(0)

    # Upload to S3
    s3_key = f"{TARGETS_PATH}/batch_output/shortcall_pcs_{bid_period_string}.csv"
    s3_client.put_object(Bucket=BUCKET, Key=s3_key, Body=csv_buffer.getvalue())


def write_dataframe_to_postgres(
    df: pd.DataFrame, *, schema: str = "sc_probs", table: str = "demand_forecast"
) -> None:
    """Write DataFrame to PostgreSQL table with error handling.

    Args:
        df: DataFrame with columns matching table schema
        schema: PostgreSQL schema name
        table: PostgreSQL table name
    """
    if df is None or df.empty:
        print("Info: DataFrame empty; nothing to insert.")
        return

    try:
        # Get credentials
        secrets_client = boto3.client("secretsmanager", region_name="us-east-1")
        pg_creds = json.loads(
            secrets_client.get_secret_value(SecretId="shortcall_writer")["SecretString"]
        )

        # Convert NaN/NaT to None for PostgreSQL
        df_clean = df.where(pd.notnull(df), None)
        records = [tuple(row) for row in df_clean.itertuples(index=False, name=None)]

        # Build safe SQL with identifiers
        cols = list(df_clean.columns)
        insert_stmt = sql.SQL("INSERT INTO {}.{} ({}) VALUES %s").format(
            sql.Identifier(schema),
            sql.Identifier(table),
            sql.SQL(", ").join(map(sql.Identifier, cols)),
        )

        with psycopg2.connect(
            host=pg_creds["host"],
            database=pg_creds["database"],
            user=pg_creds["username"],
            password=pg_creds["password"],
            port=pg_creds["port"],
        ) as conn, conn.cursor() as cur:
            template = "(" + ", ".join(["%s"] * len(cols)) + ")"
            execute_values(cur, insert_stmt.as_string(conn), records, template=template)
        print(f"Inserted {len(records)} rows into {schema}.{table}.")

    except (ConnectionError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(
            f"Warning: Failed to write to PostgreSQL: {str(e).replace(chr(10), ' ').replace(chr(13), ' ')}"
        )
        raise
    except Exception as e:  # pylint: disable=broad-exception-caught
        print(
            f"Warning: Unexpected error writing to PostgreSQL: {str(e).replace(chr(10), ' ').replace(chr(13), ' ')}"
        )
        raise


def read_parquet_from_s3(bucket: str, key: str) -> pd.DataFrame:
    """Read Parquet file from S3 bucket.

    Args:
        bucket: S3 bucket name
        key: S3 object key path

    Returns:
        DataFrame containing the Parquet file data

    Raises:
        Exception: If S3 read operation fails
    """
    try:
        # Initialize S3 client
        s3_client = boto3.client("s3", region_name="us-east-1")

        # Retrieve object from S3
        obj = s3_client.get_object(Bucket=bucket, Key=key)

        # Read Parquet data from bytes
        return pd.read_parquet(io.BytesIO(obj["Body"].read()))
    except Exception as e:
        print(
            f"Warning: Failed to read Parquet from s3://{bucket}/{key}: {str(e).replace(chr(10), ' ').replace(chr(13), ' ')}"
        )
        raise


def upload_parquet_to_s3(df: pd.DataFrame, bucket: str, key: str) -> None:
    """Upload DataFrame to S3 as Parquet file.

    Args:
        df: DataFrame to upload
        bucket: S3 bucket name
        key: S3 object key path

    Raises:
        Exception: If S3 upload operation fails
    """
    try:
        # Initialize S3 client
        s3_client = boto3.client("s3", region_name="us-east-1")

        # Serialize DataFrame to Parquet in memory
        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False)
        buffer.seek(0)

        # Upload to S3
        s3_client.put_object(Bucket=bucket, Key=key, Body=buffer.getvalue())
        print(f"Uploaded Parquet to s3://{bucket}/{key}")
    except Exception as e:
        print(
            f"Warning: Failed to upload Parquet to s3://{bucket}/{key}: {str(e).replace(chr(10), ' ').replace(chr(13), ' ')}"
        )
        raise
