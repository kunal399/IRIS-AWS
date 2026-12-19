#!/usr/bin/env python3
"""Seed S3, update lab-iris-inference-pipeline from this repo, start an execution.

Inference only: no training. Uses env credentials. Does not print secrets.
"""
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.pipeline import INFERENCE_STEPS, inference_pipeline_definition  # noqa: E402


def _repo_bytes(relpath):
    with open(os.path.join(ROOT, relpath), "rb") as handle:
        return handle.read()


def main():
    import boto3
    from botocore.exceptions import ClientError

    region = os.environ.get("AWS_REGION", "us-east-1")
    name = os.environ.get("LAB_INFERENCE_PIPELINE_NAME", "lab-iris-inference-pipeline")
    pkg = os.environ.get(
        "MODEL_PACKAGE_ARN",
        "arn:aws:sagemaker:us-east-1:837851420512:model-package/iris-packages/1",
    )
    sm = boto3.client("sagemaker", region_name=region)
    s3 = boto3.client("s3")
    print(boto3.client("sts").get_caller_identity()["Arn"], flush=True)
    desc = sm.describe_pipeline(PipelineName=name)
    role = desc["RoleArn"]
    import re

    match = re.search(r"s3://([^/]+)/", desc.get("PipelineDefinition") or "")
    bucket = os.environ.get("LAB_OUTPUT_BUCKET") or (match.group(1) if match else None)
    if not bucket:
        raise SystemExit("set LAB_OUTPUT_BUCKET")
    print("pipeline", name, "bucket", bucket, flush=True)
    s3.put_object(Bucket=bucket, Key="lab/code/batch_preprocess.py", Body=_repo_bytes("src/ds_code/inference/batch_preprocess.py"))
    s3.put_object(Bucket=bucket, Key="lab/code/preprocess.py", Body=_repo_bytes("src/ds_code/inference/batch_preprocess.py"))
    s3.put_object(Bucket=bucket, Key="lab/code/process.py", Body=_repo_bytes("src/ds_code/inference/process.py"))
    s3.put_object(Bucket=bucket, Key="lab/code/publish.py", Body=_repo_bytes("src/ds_code/inference/publish.py"))
    body = json.dumps(inference_pipeline_definition(bucket, role, pkg))
    steps = [s["Name"] for s in json.loads(body)["Steps"]]
    if steps != INFERENCE_STEPS:
        raise SystemExit(f"unexpected steps {steps}")
    if any(s["Type"] == "Training" for s in json.loads(body)["Steps"]):
        raise SystemExit("inference pipeline must not contain Training")
    sm.update_pipeline(PipelineName=name, PipelineDefinition=body, RoleArn=role)
    for execution in sm.list_pipeline_executions(PipelineName=name, MaxResults=8).get(
        "PipelineExecutionSummaries", []
    ):
        if execution["PipelineExecutionStatus"] == "Executing":
            try:
                sm.stop_pipeline_execution(PipelineExecutionArn=execution["PipelineExecutionArn"])
            except ClientError:
                pass
    time.sleep(3)
    started = sm.start_pipeline_execution(
        PipelineName=name,
        ClientRequestToken=("iris-inf-" + str(int(time.time()))).ljust(32, "x"),
    )
    print("started", started["PipelineExecutionArn"], flush=True)


if __name__ == "__main__":
    main()
