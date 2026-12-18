"""Produce delayed actuals for Arize.

Arize supports attaching ground-truth actuals to previously logged inference
predictions once the truth becomes available (a "delayed actuals" join). This
module fetches realized short-call demand, reshapes it into the Arize actuals
format, and writes it out so an external process (scheduled job, Lambda, etc.)
can upload it.

The output mimics the Arize "Step 5: Actuals Ingestion" record and carries only
the join key, a single actual label, and the raw count:

    {prediction_id, actual_label, actual_count}

- ``prediction_id`` matches the id emitted by ``batch_model_analysis`` for each
  predicted forecast horizon. Predictions suffix the base id
  (``YYYY-MM-DD_fleet_seat_base_hour_bin``) with ``_<horizon>d``, and the model
  forecasts every horizon in ``1..FORECAST_DAYS``. Because one event is forecast
  at multiple horizons, each actual is fanned out to one row per horizon so Arize
  can join the same ground truth to every forecast of that event.
- ``actual_label`` is the single highest demand level the realized demand meets:
  ``demand_level_{min(demand, NUM_CLASSES-1)}`` for ``demand >= 1``, and
  ``demand_level_0`` when ``demand`` is 0. This mirrors the per-class
  ``demand_level_N`` naming used by the prediction scores.
- ``actual_count`` is the raw (uncapped) placement count.

------------------------------------------------------------------------------
HOW THIS FILE IS ORGANIZED
------------------------------------------------------------------------------
Like ``batch_model_analysis.py``, this file is split into a GENERIC core and a
PROJECT section so the actuals machinery can be reused by other model projects:

  1. ``ArizeActualsCore`` -- the GENERIC, project-agnostic actuals engine. It
     knows how to fan a set of (join-key, actual-value) events out to one Arize
     Step-5 row per prediction horizon, how to resolve a delayed lookback window,
     and how to write / hand off the result. It does NOT know anything about
     demand levels, the short-call demand source, or the slot skeleton. Treat it
     as shared library code. (See the "CORE" banner below.)

  2. The PROJECT section -- the short-call-specific hooks: the ``demand_level``
     label, how realized demand is loaded and aggregated, and how the complete
     slot skeleton is built so zero-demand slots are represented. This is the
     part a new project rewrites. (See the "PROJECT" banner below.)

The core is wired to the project hooks only at the bottom, in ``build_actuals``
and ``main``.

Deployment pattern is not yet decided, so this module exposes a plain ``main``
entry point (and a reusable ``build_actuals`` helper) rather than binding to any
particular runtime. It can be invoked directly (``python delayed_actuals.py``)
or imported and called from a handler.
"""

import argparse
import logging
import os
from collections.abc import Callable, Sequence

import pandas as pd
from config import (
    CATEGORIES,
    FORECAST_DAYS,
    FREQ,
    IS_LOCAL,
    NUM_CLASSES,
    PROCESSING_OUTPUT_DIR,
    SLIP_TYPES_TO_EXCLUDE,
    TC_FILE_KEY,
)
from create_dataset import (
    DEMAND_BUCKET,
    format_demand,
    get_actual_demand,
)
from utils import generate_uuid_skeleton, read_parquet_from_s3

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("arize_actuals")


# =============================================================================
# =====  🔒 CORE  -- GENERIC ARIZE ACTUALS ENGINE  ===========================
# =============================================================================
# You CAN edit this, but you probably shouldn't. ``ArizeActualsCore`` implements
# the generic Arize "Step 5: Actuals Ingestion" contract and is meant to be
# reused UNCHANGED across model projects. It is intentionally ignorant of this
# project's domain: it never mentions demand levels, the demand source, or the
# slot skeleton. All of that lives in the ✏️ PROJECT section further down and is
# injected via hooks (``label_fn``, ``prediction_id_fn``, ``horizons``).
#
# Only touch anything in here if you are deliberately changing core behavior for
# EVERY project that depends on it, and you understand the Arize actuals
# contract. Project-specific changes belong in the PROJECT section instead.
# =============================================================================
class ArizeActualsCore:
    """Project-agnostic engine for producing and emitting Arize Step-5 actuals.

    The engine turns a frame of realized events into Arize actuals rows and knows
    nothing about what the events mean. Projects supply three hooks:

    * ``label_fn(value) -> str`` -- maps a realized actual value to its Arize
      ``actual_label`` (e.g. an ordinal class name). Called per event.
    * ``prediction_id_fn(base_id, horizon) -> str`` -- builds the join key for one
      (event, horizon) pair, so the ``prediction_id`` matches the corresponding
      prediction record. ``horizon`` is whatever element the project put in
      ``horizons`` (an int for forecasting, or ``None`` for a non-horizon model).
    * ``horizons`` -- the sequence of horizons each event is fanned out across.
      Forecasting projects pass e.g. ``range(1, FORECAST_DAYS + 1)``; a model with
      no horizon passes ``(None,)`` to emit exactly one row per event.

    All methods are static: ``ArizeActualsCore`` is a namespace, not a stateful
    object, and the methods copy rather than mutate their inputs.
    """

    @staticmethod
    def fan_out_actuals(
        events: pd.DataFrame,
        *,
        id_column: str,
        value_column: str,
        label_fn: Callable[[int], str],
        prediction_id_fn: Callable[[str, object], str],
        horizons: Sequence = (None,),
    ) -> pd.DataFrame:
        """Reshape realized events into the Arize Step-5 actuals format.

        Produces the minimal "Step 5: Actuals Ingestion" record -- ``prediction_id``,
        ``actual_label``, and ``actual_count`` -- and fans each event out to one row
        per element of ``horizons``. The join key for each (event, horizon) pair comes
        from ``prediction_id_fn`` so it matches the prediction record; the same ground
        truth therefore joins to every forecast of that event. ``actual_label`` is
        ``label_fn(value)`` and ``actual_count`` is the raw (uncapped) value.

        Args:
            events: Realized events. Must contain ``id_column`` (the base join id)
                and ``value_column`` (the realized actual value).
            id_column: Name of the base-id column in ``events``.
            value_column: Name of the realized-value column in ``events``.
            label_fn: Maps a realized value to its ``actual_label`` string.
            prediction_id_fn: Builds the ``prediction_id`` from ``(base_id, horizon)``.
            horizons: Sequence of horizons to fan each event across. Defaults to
                ``(None,)`` -- a single row per event (no horizon fan-out).

        Returns:
            pd.DataFrame: Columns ``["prediction_id", "actual_label", "actual_count"]``,
                with ``len(horizons)`` rows per source event.
        """
        base = events[[id_column, value_column]].copy()
        base[value_column] = base[value_column].astype(int)
        actual_labels = base[value_column].map(label_fn)

        rows = []
        for horizon in horizons:
            horizon_rows = pd.DataFrame(
                {
                    "prediction_id": base[id_column]
                    .astype(str)
                    .map(lambda base_id, h=horizon: prediction_id_fn(base_id, h)),
                    "actual_label": actual_labels,
                    "actual_count": base[value_column],
                }
            )
            rows.append(horizon_rows)

        actuals = pd.concat(rows, ignore_index=True)
        logger.info(
            "Formatted %d actuals for Arize (%d source events x %d horizon(s))",
            len(actuals),
            len(base),
            len(horizons),
        )
        return actuals

    @staticmethod
    def resolve_delayed_window(
        start_date: str | None,
        end_date: str | None,
        *,
        lookback_days: int,
        end_offset_days: int,
        tz: str = "US/Eastern",
    ) -> tuple[str, str]:
        """Resolve an actuals date window, defaulting to a delayed lookback.

        Actuals arrive on a delay, so when the window is not given explicitly it
        defaults to a span that ends far enough in the past that the source data is
        expected to be complete: the end defaults to today (in ``tz``) minus
        ``end_offset_days``, and the start defaults to ``lookback_days`` before the
        resolved end.

        Args:
            start_date: Optional explicit start (YYYY-MM-DD).
            end_date: Optional explicit end (YYYY-MM-DD).
            lookback_days: Days before the end date when start is not given.
            end_offset_days: Days before today when end is not given.
            tz: Timezone used to resolve "today". Defaults to US/Eastern.

        Returns:
            tuple[str, str]: ``(start_date, end_date)`` as YYYY-MM-DD strings.
        """
        today = pd.Timestamp.now(tz=tz).normalize().tz_localize(None)

        if end_date is None:
            resolved_end = today - pd.Timedelta(days=end_offset_days)
        else:
            resolved_end = pd.to_datetime(end_date)

        if start_date is None:
            resolved_start = resolved_end - pd.Timedelta(days=lookback_days)
        else:
            resolved_start = pd.to_datetime(start_date)

        return resolved_start.strftime("%Y-%m-%d"), resolved_end.strftime("%Y-%m-%d")

    @staticmethod
    def write_actuals_jsonl(actuals: pd.DataFrame, output_path: str) -> str:
        """Write the actuals to a local JSON Lines file (one record per line).

        JSONL mirrors the training export format and is a convenient shape for the
        downstream Arize upload.

        Args:
            actuals: Formatted actuals frame (see ``fan_out_actuals``).
            output_path: Destination path.

        Returns:
            str: The path the actuals file was written to.
        """
        actuals.to_json(output_path, orient="records", lines=True, date_format="iso")
        logger.info(
            "Wrote %d Arize actuals to: %s",
            len(actuals),
            str(output_path).replace("\n", " ").replace("\r", " "),
        )
        return output_path

    @staticmethod
    def upload_actuals(actuals: pd.DataFrame, end_date: str) -> str:
        """Hand the actuals off to Arize for deployed runs.

        PLACEHOLDER: the deployment/upload mechanism is not yet decided (e.g. write
        to S3, POST to the Arize SDK/API, publish to a queue). Implement this once
        the pattern is finalized. The formatted ``actuals`` frame and the window
        ``end_date`` (useful for a dated object key) are provided so this can be
        wired up without changing ``main``.

        Args:
            actuals: Formatted actuals frame (see ``fan_out_actuals``).
            end_date: Inclusive window end (YYYY-MM-DD), e.g. for a dated destination.

        Returns:
            str: The destination the actuals were written to (e.g. an S3 URI).

        Raises:
            NotImplementedError: Always, until the deployed upload path is implemented.
        """
        raise NotImplementedError(
            "Deployed Arize actuals upload is not implemented yet. "
            f"Would upload {len(actuals)} actuals (window end {end_date})."
        )


# =============================================================================
# =====  ✏️ PROJECT  -- SHORT-CALL SPECIFIC HOOKS  ============================
# =============================================================================
# EDIT THIS SECTION per project. These functions and constants teach the generic
# ``ArizeActualsCore`` how this project's actuals are labeled, loaded, and
# aggregated. A different model only needs to rewrite the pieces here --
# ``ArizeActualsCore`` above stays untouched.
#
# To adapt this file to a new project you typically change:
#   * actual_label      -- how a realized value maps to an Arize actual_label
#   * ACTUALS_HORIZONS / prediction_id_for_horizon -- the horizon fan-out (or none)
#   * _load_raw_demand / _build_demand_skeleton    -- the project's data source
#   * build_actuals     -- wiring the project loaders into the core reshape
# =============================================================================

# Default filename for the delayed-actuals export.
ACTUALS_FILENAME: str = "arize_actuals.jsonl"

# Actuals arrive on a delay; default to a window that ends far enough in the past
# that the source demand data for those dates is expected to be complete.
DEFAULT_ACTUALS_LOOKBACK_DAYS: int = 7
DEFAULT_ACTUALS_END_OFFSET_DAYS: int = 2

# Short-call forecasts every horizon in 1..FORECAST_DAYS, so each realized event
# is fanned out to one actuals row per horizon. A non-forecasting project would
# use ``(None,)`` here (a single row per event).
ACTUALS_HORIZONS: tuple[int, ...] = tuple(range(1, FORECAST_DAYS + 1))


def actual_label(demand: int) -> str:
    """Return the single highest demand-level label the realized demand meets.

    ``demand_level_{min(demand, NUM_CLASSES-1)}`` for ``demand >= 1`` (capped at the
    top ordinal level exactly as the training labels and prediction scores are
    capped), and ``demand_level_0`` when ``demand`` is 0. This is the actuals-side
    twin of ``batch_model_analysis.score_formatter``'s ``demand_level_*`` vocabulary;
    keep the two in sync so prediction scores and actual labels never drift apart.
    """
    capped = min(int(demand), NUM_CLASSES - 1)
    return f"demand_level_{capped}"


def prediction_id_for_horizon(base_id: str, horizon: int) -> str:
    """Build the horizon-suffixed join key, matching the prediction record id.

    Suffixes the base id with ``_<horizon>d`` so this actual joins to the prediction
    emitted at the same horizon by ``batch_model_analysis``.
    """
    return f"{base_id}_{horizon}d"


def _load_raw_demand(start_date: str) -> pd.DataFrame:
    """Load raw demand records from the local DB (LOCAL) or S3 (deployed).

    Mirrors the load + slip-type filter that ``create_dataset.main`` performs
    before aggregation.

    Args:
        start_date: Inclusive start date (YYYY-MM-DD) for the local DB query. The
            S3 path is not date-filtered at load time; the date window is applied
            during aggregation.

    Returns:
        pd.DataFrame: Raw demand records with slip types excluded.
    """
    if IS_LOCAL:
        raw_demand = get_actual_demand(start_date=start_date)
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

    raw_demand = raw_demand[
        ~raw_demand["plt_slip_typ_cd"].isin(SLIP_TYPES_TO_EXCLUDE)
    ].reset_index(drop=True)
    return raw_demand


def _build_demand_skeleton(
    aggregated: pd.DataFrame, start_date: str, end_date: str
) -> pd.DataFrame:
    """Left-join realized demand onto the complete slot skeleton for the window.

    ``format_demand`` only returns the slots that had realized demand, so any
    predicted slot with zero demand would otherwise have no actual. This builds the
    full ``(category, date, hour_bin)`` grid for the window -- the same skeleton the
    inference/training path uses via ``generate_uuid_skeleton`` with the global
    ``CATEGORIES`` x ``FREQ`` grid -- and left-joins the aggregated demand onto it,
    filling missing slots with ``demand = 0`` (which maps to ``demand_level_0``).

    Args:
        aggregated: Output of ``format_demand`` with columns ["uuid", "demand"],
            covering only slots that had demand.
        start_date: Inclusive placement-date window start (YYYY-MM-DD).
        end_date: Inclusive placement-date window end (YYYY-MM-DD).

    Returns:
        pd.DataFrame: Frame with columns ["uuid", "demand"] for every slot in the
            window, with zero-demand slots present and ``demand = 0``.
    """
    skeleton = generate_uuid_skeleton(
        start_ts=f"{start_date} 00:00:00",
        end_ts=f"{end_date} 23:59:59",
        categories=CATEGORIES,
        freq=FREQ,
    )

    complete = skeleton.merge(
        aggregated[["uuid", "demand"]], on="uuid", how="left", validate="1:1"
    )
    complete["demand"] = complete["demand"].fillna(0).astype(int)

    logger.info(
        "Demand skeleton: %d total slots (%d with demand, %d zero-filled)",
        len(complete),
        int((complete["demand"] > 0).sum()),
        int((complete["demand"] == 0).sum()),
    )
    return complete


def format_actuals_for_arize(demand_data: pd.DataFrame) -> pd.DataFrame:
    """Reshape aggregated short-call demand into the Arize Step-5 actuals format.

    Thin project wrapper over ``ArizeActualsCore.fan_out_actuals``: supplies the
    short-call column names, the ``demand_level`` label hook, the ``_<h>d`` id hook,
    and the ``1..FORECAST_DAYS`` horizon fan-out.

    Args:
        demand_data: DataFrame with columns ["uuid", "demand"], e.g. the output of
            ``create_dataset.format_demand`` (or the zero-filled skeleton). ``uuid``
            uses the same base ``YYYY-MM-DD_fleet_seat_base_hour_bin`` layout as the
            prediction ids (before the horizon suffix).

    Returns:
        pd.DataFrame: Actuals frame with columns
            ["prediction_id", "actual_label", "actual_count"], containing
            ``FORECAST_DAYS`` rows per source event.
    """
    return ArizeActualsCore.fan_out_actuals(
        demand_data,
        id_column="uuid",
        value_column="demand",
        label_fn=actual_label,
        prediction_id_fn=prediction_id_for_horizon,
        horizons=ACTUALS_HORIZONS,
    )


def build_actuals(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch and format delayed actuals for the given date window.

    Builds a complete slot skeleton for the window and left-joins realized demand
    onto it so that zero-demand slots are represented (as ``demand_level_0``), then
    reshapes into the Arize actuals format.

    Args:
        start_date: Inclusive placement-date window start (YYYY-MM-DD).
        end_date: Inclusive placement-date window end (YYYY-MM-DD).

    Returns:
        pd.DataFrame: Arize actuals frame (see ``format_actuals_for_arize``).
    """
    logger.info("Building Arize actuals for window [%s, %s]", start_date, end_date)
    raw_demand = _load_raw_demand(start_date)
    aggregated = format_demand(raw_demand, start_date=start_date, end_date=end_date)
    complete = _build_demand_skeleton(aggregated, start_date, end_date)
    return format_actuals_for_arize(complete)


# =============================================================================
# ENTRY POINT -- wires the ✏️ PROJECT loaders into the 🔒 CORE engine
# =============================================================================
def main(
    start_date: str | None = None,
    end_date: str | None = None,
    output_path: str | None = None,
) -> str:
    """Produce the delayed-actuals output for Arize.

    Obeys ``IS_LOCAL``: local runs write a JSONL file to disk; deployed runs hand
    the actuals off to the (not-yet-implemented) upload path.

    Args:
        start_date: Optional inclusive window start (YYYY-MM-DD). Defaults to a
            delayed lookback (see ``ArizeActualsCore.resolve_delayed_window``).
        end_date: Optional inclusive window end (YYYY-MM-DD). Defaults to a
            delayed lookback.
        output_path: Optional destination path for the local JSONL output. Defaults
            to ``{PROCESSING_OUTPUT_DIR}/{ACTUALS_FILENAME}``. Ignored for deployed
            runs.

    Returns:
        str: The destination the actuals were written to (local path, or the S3
            URI once the deployed path is implemented).
    """
    resolved_start, resolved_end = ArizeActualsCore.resolve_delayed_window(
        start_date,
        end_date,
        lookback_days=DEFAULT_ACTUALS_LOOKBACK_DAYS,
        end_offset_days=DEFAULT_ACTUALS_END_OFFSET_DAYS,
    )
    actuals = build_actuals(resolved_start, resolved_end)

    if IS_LOCAL:
        if output_path is None:
            output_path = os.path.join(PROCESSING_OUTPUT_DIR, ACTUALS_FILENAME)
        return ArizeActualsCore.write_actuals_jsonl(actuals, output_path)
    return ArizeActualsCore.upload_actuals(actuals, resolved_end)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for standalone invocation."""
    parser = argparse.ArgumentParser(
        description="Build delayed actuals for Arize upload."
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="Inclusive window start (YYYY-MM-DD). Defaults to a delayed lookback.",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Inclusive window end (YYYY-MM-DD). Defaults to a delayed lookback.",
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help="Destination JSONL path. Defaults to PROCESSING_OUTPUT_DIR/"
        + ACTUALS_FILENAME,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        start_date=args.start_date,
        end_date=args.end_date,
        output_path=args.output_path,
    )
