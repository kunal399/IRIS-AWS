"""Local mimic of the SageMaker/deployment data-capture process.

The deployment team runs a SageMaker data-capture process that persists each
inference's input and output together as JSON (one envelope per invocation). This
module reproduces that behavior for LOCAL runs ONLY so the local pipeline can
exercise the same capture -> post-processing reassembly flow.

In production this module should be REPLACED by the real SageMaker data-capture
output; nothing here should run in the deployed environment.

This module does ONLY data capture: it pairs input records with their output
records and writes one capture envelope per line (JSONL). It performs no feature
engineering and no reassembly - post-processing consumes the envelopes via
``read_capture``.
"""

import json
import logging
import uuid as uuid_lib
from datetime import datetime, timezone

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())

OBSERVED_CONTENT_TYPE = "application/jsonlines"


def write_capture(
    input_records: list[dict],
    output_records: list[dict],
    capture_path: str,
    model_version: str = "LOCAL",
) -> None:
    """Write one capture envelope per record to a JSONL file.

    Mimics the SageMaker SingleRecord data-capture envelope: each line pairs a
    single input record with its single output record.

    Args:
        input_records: List of input record dicts (each the 18-field slot object).
        output_records: List of output record dicts (each {"uuid", "prob_of_need"}).
            Paired positionally with ``input_records`` (SingleRecord => same
            order and length).
        capture_path: Destination JSONL file path.
        model_version: Model version stamped on each envelope (default "LOCAL").

    Raises:
        ValueError: If input_records and output_records differ in length.
    """
    if len(input_records) != len(output_records):
        raise ValueError(
            "input_records and output_records must have equal length "
            f"({len(input_records)} != {len(output_records)})"
        )

    logger.info("Writing %d capture envelopes to file", len(input_records))

    with open(capture_path, "w", encoding="utf-8") as capture_file:
        for input_record, output_record in zip(input_records, output_records):
            inference_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            envelope = {
                "captureData": {
                    "endpointInput": {
                        "observedContentType": OBSERVED_CONTENT_TYPE,
                        "mode": "INPUT",
                        "data": input_record,
                        "encoding": "JSON",
                    },
                    "endpointOutput": {
                        "observedContentType": OBSERVED_CONTENT_TYPE,
                        "mode": "OUTPUT",
                        "data": output_record,
                        "encoding": "JSON",
                    },
                },
                "eventMetadata": {
                    "eventId": str(uuid_lib.uuid4()),
                    "inferenceTime": inference_time,
                },
                "eventVersion": "0",
                "modelVersion": model_version,
            }
            capture_file.write(json.dumps(envelope) + "\n")

    logger.info("Capture file written successfully")


def read_capture(capture_path: str) -> list[dict]:
    """Read capture envelopes back from a JSONL file.

    Args:
        capture_path: Path to a capture JSONL file produced by ``write_capture``.

    Returns:
        List of envelope dicts, one per non-empty line, in file order.
    """
    logger.info("Reading capture envelopes from file")
    with open(capture_path, "r", encoding="utf-8") as capture_file:
        envelopes = [json.loads(line) for line in capture_file if line.strip()]
    logger.info("Read %d capture envelopes", len(envelopes))
    return envelopes
