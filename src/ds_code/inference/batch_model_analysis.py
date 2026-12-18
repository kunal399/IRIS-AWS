"""Transform inference captures into Arize prediction records.

Arize's "Step 4: Prediction Ingestion" expects one prediction record per
forecast. This module reads SageMaker-style capture envelopes from
``output/inference_capture.jsonl`` (one envelope per line) and transforms each
into a flat Arize prediction record, written one record per line to a JSONL file
under ``output/`` (default ``output/arize_predictions.jsonl``).

------------------------------------------------------------------------------
HOW THIS FILE IS ORGANIZED
------------------------------------------------------------------------------
The file is split into two parts so the same machinery can be reused by other
model projects (regression, binary classification, forecasting, etc.):

  1. ``ArizeCore`` -- the GENERIC, project-agnostic transform engine. It knows
     how to walk a capture envelope, pass through input features, and assemble a
     flat Arize record. It does NOT know anything about demand levels, forecast
     horizons, or this project's id layout. Treat it as shared library code.
     (See the "CORE" banner below -- you can edit it, but you usually shouldn't.)

  2. The PROJECT section -- the short-call-specific hooks that teach the core
     what this model's scores, reserved fields, and excluded features look like.
     This is the part a new project rewrites. (See the "PROJECT" banner below.)

The core is wired to the project hooks only at the bottom, in ``main``.

The module is deliberately **fail-loud**: any malformed envelope or invalid
horizon raises immediately with a descriptive message; nothing is skipped,
dropped, or coerced.

It can be invoked directly (``python batch_model_analysis.py``) or imported and
called from a handler.
"""

import argparse
import json
import logging
import os
from collections.abc import Callable, Iterable
from datetime import date, datetime

from config import (
    NUM_CLASSES,
    PROCESSING_OUTPUT_DIR,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("batch_model_analysis")


# =============================================================================
# ERRORS (shared by core and project)
# =============================================================================
class MalformedEnvelopeError(ValueError):
    """Raised when a Capture_Envelope is structurally invalid or unparseable.

    Covers invalid JSON, missing required keys, wrong ``demand_level_*`` width,
    and unparseable event dates or inference timestamps. Messages include the
    1-based source line number and/or the prediction id along with the specific
    failing condition.
    """


class NegativeHorizonError(ValueError):
    """Raised when a computed Forecast_Horizon is negative.

    Signals inference-after-event data. The message includes the offending
    prediction id and the computed (negative) horizon value.
    """


# =============================================================================
# =====  🔒 CORE  -- GENERIC ARIZE TRANSFORM ENGINE  ==========================
# =============================================================================
# You CAN edit this, but you probably shouldn't. ``ArizeCore`` implements the
# generic Arize record contract and is meant to be reused UNCHANGED across model
# projects. It is intentionally ignorant of this project's domain: it never
# mentions demand levels, forecast horizons, or the prediction_id layout. All of
# that lives in the ✏️ PROJECT section further down and is injected via the two
# hooks ``feature_exclude`` and ``build_reserved``.
#
# Only touch anything in here if you are deliberately changing core behavior for
# EVERY project that depends on it, and you understand the Arize ingestion
# contract. Project-specific changes belong in the PROJECT section instead.
# =============================================================================
class ArizeCore:
    """Project-agnostic engine that turns capture envelopes into Arize records.

    The engine makes exactly one structural assumption about its input: a capture
    envelope is a SageMaker data-capture object shaped like::

        {
          "captureData": {
            "endpointInput":  {"data": { ...input features... }},
            "endpointOutput": {"data": { ...model outputs...   }}
          },
          "eventMetadata": { ... },   # whatever the project needs, read by its hook
          ...
        }

    Everything that varies between models is supplied by two project hooks:

    * ``feature_exclude`` -- an iterable of input keys to drop from the flat
      record (e.g. the raw join id, the actual label). See ``build_features``.
    * ``build_reserved(envelope, input_data, output_data, line_number) -> dict``
      -- returns the Arize "reserved" fields THIS project emits (prediction_id,
      event_id, prediction_timestamp, prediction_score, and any extras such as a
      forecast_horizon). The returned dict is layered on top of the passed-through
      features, so reserved keys always win over colliding feature keys.

    All methods are static: ``ArizeCore`` is a namespace, not a stateful object.
    The methods are pure -- they copy rather than mutate their inputs -- so the
    caller's envelopes and dicts are never modified in place.
    """

    # ---- generic extraction helpers -----------------------------------------
    @staticmethod
    def require(mapping: dict, key: str, context: str, line_number: int):
        """Return ``mapping[key]`` or raise MalformedEnvelopeError with a precise message.

        Used for nested extraction (e.g. ``captureData`` -> ``endpointInput`` ->
        ``data``) so a missing key yields a descriptive dotted-path message naming
        the failing ``context`` and the 1-based source ``line_number`` rather than a
        bare ``KeyError``. Also guards against a non-mapping container (e.g. a list
        or scalar where an object is expected). External strings are
        newline-sanitized before being placed in the message.
        """
        safe_context = str(context).replace("\n", " ").replace("\r", " ")
        if not isinstance(mapping, dict):
            raise MalformedEnvelopeError(
                f"Malformed Capture_Envelope on line {line_number}: expected a mapping "
                f"at {safe_context!r} but found {type(mapping).__name__}."
            )
        if key not in mapping:
            raise MalformedEnvelopeError(
                f"Malformed Capture_Envelope on line {line_number}: missing required "
                f"key {safe_context!r}."
            )
        return mapping[key]

    @staticmethod
    def parse_iso_timestamp(timestamp: str) -> datetime:
        """Parse an ISO 8601 timestamp, tolerating a trailing ``Z`` (UTC).

        e.g. ``2026-09-22T18:41:08Z`` -> ``datetime(2026, 9, 22, 18, 41, 8, tzinfo=UTC)``.
        A trailing ``Z`` is replaced with ``+00:00`` so ``datetime.fromisoformat``
        can parse it. An unparseable value is re-raised as MalformedEnvelopeError.
        Callers that only need the calendar date can take ``.date()`` on the result.
        """
        try:
            return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except (ValueError, TypeError, AttributeError) as exc:
            safe = str(timestamp).replace("\n", " ").replace("\r", " ")
            raise MalformedEnvelopeError(
                f"Could not parse ISO timestamp (value={safe!r}): {exc}"
            ) from exc

    # ---- generic assembly ----------------------------------------------------
    @staticmethod
    def build_features(input_data: dict, exclude: Iterable[str] = ()) -> dict:
        """Return a shallow copy of ``input_data`` with ``exclude`` keys removed.

        This is the dynamic feature passthrough: it enumerates no fixed field list,
        so if the input schema gains or loses a feature the passthrough follows
        automatically with no code change. ``exclude`` is the project's decision --
        e.g. drop the raw join id (because the record's top-level id is remapped) and
        the actual outcome (which belongs to the Step 5 actuals flow). A shallow copy
        is sufficient because feature values are JSON scalars.
        """
        excluded = set(exclude)
        return {k: v for k, v in input_data.items() if k not in excluded}

    @staticmethod
    def assemble_record(features: dict, reserved: dict) -> dict:
        """Merge passed-through ``features`` with ``reserved`` fields into one flat record.

        Reserved fields are written last so a reserved key always wins over any
        colliding passed-through feature key. The result is FLAT: reserved fields and
        features are top-level sibling keys (no nested ``tags`` container). Neither
        input dict is mutated.
        """
        record = dict(features)
        record.update(reserved)
        return record

    @staticmethod
    def transform_envelope(
        envelope: dict,
        line_number: int,
        *,
        feature_exclude: Iterable[str],
        build_reserved_fn: Callable[[dict, dict, dict, int], dict],
    ) -> dict:
        """Transform one capture envelope into one flat Arize prediction record.

        Walks the fixed capture structure (``captureData.endpointInput.data`` and
        ``captureData.endpointOutput.data``) via ``require`` so a missing key raises
        MalformedEnvelopeError naming the precise dotted path and the 1-based
        ``line_number``. The project's ``build_reserved_fn`` hook turns the envelope,
        input data, and output data into the reserved fields; ``build_features``
        passes the remaining inputs through (minus ``feature_exclude``). The record
        is assembled features-first so reserved keys win over colliding features.

        Note the core reads ONLY the two ``captureData`` data payloads here; anything
        else the project needs from the envelope (e.g. ``eventMetadata.inferenceTime``)
        is read inside ``build_reserved_fn``, keeping all project knowledge in one place.
        """
        capture_data = ArizeCore.require(
            envelope, "captureData", "captureData", line_number
        )
        endpoint_input = ArizeCore.require(
            capture_data, "endpointInput", "captureData.endpointInput", line_number
        )
        input_data = ArizeCore.require(
            endpoint_input, "data", "captureData.endpointInput.data", line_number
        )
        endpoint_output = ArizeCore.require(
            capture_data, "endpointOutput", "captureData.endpointOutput", line_number
        )
        output_data = ArizeCore.require(
            endpoint_output, "data", "captureData.endpointOutput.data", line_number
        )

        features = ArizeCore.build_features(input_data, exclude=feature_exclude)
        reserved = build_reserved_fn(envelope, input_data, output_data, line_number)
        return ArizeCore.assemble_record(features, reserved)

    @staticmethod
    def transform_capture_file(
        input_path: str,
        output_path: str,
        *,
        feature_exclude: Iterable[str],
        build_reserved_fn: Callable[[dict, dict, dict, int], dict],
    ) -> int:
        """Stream ``input_path`` line by line, writing one Arize record per line to output.

        Reads the capture JSONL one line at a time (tracking a 1-based line number),
        transforms each non-blank line into an Arize record via ``transform_envelope``,
        and writes it as a single JSON line to ``output_path``. Streaming preserves
        input ordering and keeps memory flat regardless of file size.

        Blank / whitespace-only lines are skipped: neither counted nor written. Every
        non-blank line must yield exactly one record, so the output line count equals
        the number of processed input lines.

        Fail-loud: a line that is not valid JSON is re-raised as MalformedEnvelopeError
        carrying the 1-based line number, and any error raised by the project hooks or
        ``transform_envelope`` propagates immediately and stops processing. There is no
        partial-success coercion. Both files are opened with ``with`` so their handles
        are released on success and error paths alike.

        Returns the number of records written.
        """
        safe_input = str(input_path).replace("\n", " ").replace("\r", " ")
        safe_output = str(output_path).replace("\n", " ").replace("\r", " ")
        logger.info("Transforming capture file %r -> %r", safe_input, safe_output)

        records_written = 0
        with open(input_path, "r", encoding="utf-8") as infile, open(
            output_path, "w", encoding="utf-8"
        ) as outfile:
            for line_number, line in enumerate(infile, start=1):
                if not line.strip():
                    # Skip blank / whitespace-only lines: not counted, not written.
                    continue

                try:
                    envelope = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise MalformedEnvelopeError(
                        f"Malformed Capture_Envelope on line {line_number}: "
                        f"line is not valid JSON: {exc}"
                    ) from exc

                record = ArizeCore.transform_envelope(
                    envelope,
                    line_number,
                    feature_exclude=feature_exclude,
                    build_reserved_fn=build_reserved_fn,
                )
                outfile.write(json.dumps(record) + "\n")
                records_written += 1

        logger.info(
            "Wrote %d Arize prediction record(s) to %r", records_written, safe_output
        )
        return records_written


# =============================================================================
# =====  ✏️ PROJECT  -- SHORT-CALL SPECIFIC HOOKS  ============================
# =============================================================================
# EDIT THIS SECTION per project. These functions and constants teach the generic
# ``ArizeCore`` what this particular model's records look like. A different model
# (regression, binary classifier, non-forecasting) only needs to rewrite the
# pieces here -- ``ArizeCore`` above stays untouched.
#
# To adapt this file to a new project you typically change:
#   * FEATURE_EXCLUDE   -- which input keys to drop from the flat record
#   * score_formatter   -- the shape of ``prediction_score``
#   * build_reserved    -- which reserved fields exist (horizon? remapped id?)
# =============================================================================

# Number of demand-level outputs: demand_level_1 .. demand_level_{NUM_CLASSES-1}.
DEMAND_LEVEL_COUNT: int = NUM_CLASSES - 1

# Default filename for the Arize prediction export.
PREDICTIONS_FILENAME: str = "arize_predictions.jsonl"

# Input keys that must NOT pass through to the flat record:
#   * "prediction_id" -- the record's top-level prediction_id is the remapped,
#     horizon-suffixed id built in ``build_reserved``, not the raw input value.
#   * "demand" -- the actual outcome, handled by the Step 5 actuals flow
#     (delayed_actuals.py), not carried on the prediction record.
FEATURE_EXCLUDE: tuple[str, ...] = ("prediction_id", "demand")


def _parse_event_date(prediction_id: str) -> date:
    """Parse the Event_Date from the leading ``YYYY-MM-DD`` prefix of prediction_id.

    prediction_id layout: ``YYYY-MM-DD_<fleet>_<seat>_<base>_<hour_bin>``. Only the
    leading date prefix (up to the first underscore) is parsed. ``strptime`` rejects
    the wrong shape, non-numeric parts, and impossible dates (e.g. month 13), so any
    such failure is re-raised as MalformedEnvelopeError.
    """
    prefix = prediction_id.split("_", 1)[0]
    try:
        # A bare YYYY-MM-DD is a calendar date with no time-of-day, so a naive
        # parse is intentional here: the horizon is a calendar-day delta and
        # timezone does not apply. (ruff DTZ007 is not relevant for date-only input.)
        return datetime.strptime(prefix, "%Y-%m-%d").date()  # noqa: DTZ007
    except (ValueError, TypeError) as exc:
        safe_id = str(prediction_id).replace("\n", " ").replace("\r", " ")
        raise MalformedEnvelopeError(
            f"Could not parse Event_Date from prediction_id prefix "
            f"(prediction_id={safe_id!r}): {exc}"
        ) from exc


def compute_forecast_horizon(prediction_id: str, inference_time: str) -> int:
    """Return the whole-day Forecast_Horizon: Event_Date minus Inference_Date.

    Parses the Event_Date from the ``prediction_id`` prefix and the Inference_Date
    from ``inference_time`` (date part only, so intraday time-of-day does not affect
    the horizon), then returns ``(event_date - inference_date).days``. A horizon of 0
    (same-day forecast) is valid. Raises NegativeHorizonError, including the offending
    prediction_id and the computed horizon, when the result is ``< 0``
    (inference-after-event data).
    """
    event_date = _parse_event_date(prediction_id)
    inference_date = ArizeCore.parse_iso_timestamp(inference_time).date()
    horizon = (event_date - inference_date).days
    if horizon < 0:
        safe_id = str(prediction_id).replace("\n", " ").replace("\r", " ")
        raise NegativeHorizonError(
            f"Negative Forecast_Horizon={horizon} for prediction_id={safe_id!r}: "
            f"Inference_Date is after Event_Date (inference-after-event data)."
        )
    return horizon


def score_formatter(output_data: dict) -> list[dict]:
    """Build the Arize multi-class ``prediction_score`` list from the model output.

    Short-call is a multi-class demand model, so the score is a list of
    ``{"class_name": "demand_level_N", "score": float(...)}`` dictionaries, one per
    demand level, in ascending level order ``demand_level_1`` ..
    ``demand_level_{NUM_CLASSES-1}`` (the same ordering ``scheduled_process_batch_result``
    uses). A regression project would return a single float here instead; a binary
    classifier a label + score. ``ArizeCore`` never inspects the return value -- put
    whatever Arize needs for this model type.

    Validates width: the count of ``demand_level_*`` fields present in ``output_data``
    must equal DEMAND_LEVEL_COUNT (catches both too-few and too-many). A non-numeric
    score raises MalformedEnvelopeError rather than coercing to NaN, keeping the
    transform fail-loud.
    """
    demand_level_keys = [f"demand_level_{i}" for i in range(1, NUM_CLASSES)]

    present_count = sum(
        1 for key in output_data if str(key).startswith("demand_level_")
    )
    if present_count != DEMAND_LEVEL_COUNT:
        raise MalformedEnvelopeError(
            f"Endpoint_Output_Data has {present_count} demand_level_* field(s); "
            f"expected exactly {DEMAND_LEVEL_COUNT}."
        )

    prediction_score: list[dict] = []
    for key in demand_level_keys:
        if key not in output_data:
            raise MalformedEnvelopeError(
                f"Endpoint_Output_Data is missing required demand-level field {key!r}."
            )
        raw_value = output_data[key]
        try:
            score = float(raw_value)
        except (ValueError, TypeError) as exc:
            safe_value = str(raw_value).replace("\n", " ").replace("\r", " ")
            raise MalformedEnvelopeError(
                f"Non-numeric score for {key!r} in Endpoint_Output_Data "
                f"(value={safe_value!r}): {exc}"
            ) from exc
        prediction_score.append({"class_name": key, "score": score})

    return prediction_score


def build_reserved(
    envelope: dict, input_data: dict, output_data: dict, line_number: int
) -> dict:
    """Build the Arize reserved fields for one short-call prediction (project hook).

    This is the hook ``ArizeCore.transform_envelope`` calls to learn which reserved
    fields this model emits. Short-call forecasts one event at a horizon, so the ids
    are remapped for unique traceability:

      * ``event_id`` = the original (raw) prediction_id,
      * ``prediction_id`` = that id suffixed with ``_<horizon>d``.

    ``prediction_timestamp`` carries ``eventMetadata.inferenceTime`` through unchanged,
    ``forecast_horizon`` is the whole-day event-minus-inference delta, and
    ``prediction_score`` is the multi-class list from ``score_formatter``.

    A project WITHOUT a horizon would simply omit ``forecast_horizon`` and set
    ``prediction_id`` to the raw id. ``modelVersion`` is intentionally not read or
    emitted.
    """
    event_metadata = ArizeCore.require(
        envelope, "eventMetadata", "eventMetadata", line_number
    )
    inference_time = ArizeCore.require(
        event_metadata, "inferenceTime", "eventMetadata.inferenceTime", line_number
    )
    prediction_id = ArizeCore.require(
        input_data,
        "prediction_id",
        "captureData.endpointInput.data.prediction_id",
        line_number,
    )

    horizon = compute_forecast_horizon(prediction_id, inference_time)
    return {
        "prediction_id": f"{prediction_id}_{horizon}d",
        "event_id": prediction_id,
        "prediction_timestamp": inference_time,
        "forecast_horizon": horizon,
        "prediction_score": score_formatter(output_data),
    }


# =============================================================================
# ENTRY POINT -- wires the ✏️ PROJECT hooks into the 🔒 CORE engine
# =============================================================================
def main(input_path: str | None = None, output_path: str | None = None) -> str:
    """Transform an inference capture file into Arize prediction records.

    Resolves default paths, runs the streaming transform (``ArizeCore`` driven by this
    project's ``FEATURE_EXCLUDE`` and ``build_reserved`` hooks), logs a summary, and
    returns the output path. Path defaults are drawn from ``PROCESSING_OUTPUT_DIR``,
    which already switches between the local ``output/`` directory and the SageMaker
    path via ``IS_LOCAL`` in ``config.py``, so this entry point introduces no new path
    logic.

    Args:
        input_path: Optional path to the capture JSONL. Defaults to
            ``{PROCESSING_OUTPUT_DIR}/inference_capture.jsonl``.
        output_path: Optional destination path for the Arize predictions JSONL.
            Defaults to ``{PROCESSING_OUTPUT_DIR}/{PREDICTIONS_FILENAME}``.

    Returns:
        str: The path the Arize prediction records were written to.
    """
    if input_path is None:
        input_path = os.path.join(PROCESSING_OUTPUT_DIR, "inference_capture.jsonl")
    if output_path is None:
        output_path = os.path.join(PROCESSING_OUTPUT_DIR, PREDICTIONS_FILENAME)

    records_written = ArizeCore.transform_capture_file(
        input_path,
        output_path,
        feature_exclude=FEATURE_EXCLUDE,
        build_reserved_fn=build_reserved,
    )

    safe_output = str(output_path).replace("\n", " ").replace("\r", " ")
    logger.info(
        "Produced %d Arize prediction record(s) at: %s",
        records_written,
        safe_output,
    )
    return output_path


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for standalone invocation."""
    parser = argparse.ArgumentParser(
        description="Transform inference captures into Arize prediction records."
    )
    parser.add_argument(
        "--input-path",
        default=None,
        help="Source capture JSONL path. Defaults to PROCESSING_OUTPUT_DIR/"
        + "inference_capture.jsonl",
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help="Destination JSONL path. Defaults to PROCESSING_OUTPUT_DIR/"
        + PREDICTIONS_FILENAME,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(input_path=args.input_path, output_path=args.output_path)
