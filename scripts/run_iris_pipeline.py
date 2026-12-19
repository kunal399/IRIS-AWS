#!/usr/bin/env python3
"""Seed S3, update iris-training-pipeline from this repo, and start an execution.

Uses env credentials. Does not print secrets.
"""
import io
import json
import os
import re
import sys
import tarfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.pipeline import TRAINING_STEPS, training_pipeline_definition  # noqa: E402


def _repo_bytes(relpath):
    path = os.path.join(ROOT, relpath)
    with open(path, "rb") as handle:
        return handle.read()


def _sourcedir():
    train = _repo_bytes("src/ds_code/training/iris_train.py")
    infer = _repo_bytes("src/ds_code/inference/sklearn_inference.py")
    pre = _repo_bytes("src/ds_code/training/preprocess.py")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, raw in (("train.py", train), ("inference.py", infer), ("preprocess.py", pre)):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    buf.seek(0)
    return buf.read()


def main():
    import boto3
    from botocore.exceptions import ClientError

    region = os.environ.get("AWS_REGION", "us-east-1")
    name = os.environ.get("LAB_PIPELINE_NAME", "iris-training-pipeline")
    family = os.environ.get("MODEL_FAMILY", "iris")
    sm = boto3.client("sagemaker", region_name=region)
    s3 = boto3.client("s3")
    iam = boto3.client("iam")
    print(boto3.client("sts").get_caller_identity()["Arn"], flush=True)
    desc = sm.describe_pipeline(PipelineName=name)
    role = desc["RoleArn"]
    role_name = role.split("/")[-1]
    match = re.search(r"s3://([^/]+)/", desc.get("PipelineDefinition") or "")
    bucket = os.environ.get("LAB_OUTPUT_BUCKET") or (match.group(1) if match else None)
    if not bucket:
        raise SystemExit("set LAB_OUTPUT_BUCKET")
    print("pipeline", name, "bucket", bucket, flush=True)
    iam.put_role_policy(
        RoleName=role_name,
        PolicyName="lab-output-bucket",
        PolicyDocument=json.dumps({
            "Version": "2012-10-17",
            "Statement": [
                {"Effect": "Allow", "Action": ["s3:ListBucket"], "Resource": f"arn:aws:s3:::{bucket}"},
                {
                    "Effect": "Allow",
                    "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
                    "Resource": f"arn:aws:s3:::{bucket}/*",
                },
            ],
        }),
    )
    s3.put_object(Bucket=bucket, Key="lab/code/preprocess.py", Body=_repo_bytes("src/ds_code/training/preprocess.py"))
    s3.put_object(Bucket=bucket, Key="lab/sourcedir.tar.gz", Body=_sourcedir())
    body = json.dumps(training_pipeline_definition(bucket, role, family))
    steps = [s["Name"] for s in json.loads(body)["Steps"]]
    if steps != TRAINING_STEPS:
        raise SystemExit(f"unexpected steps {steps}")
    sm.update_pipeline(PipelineName=name, PipelineDefinition=body, RoleArn=role)
    try:
        sm.create_model_package_group(ModelPackageGroupName=f"{family}-packages")
    except ClientError as err:
        print("mpg", err.response["Error"].get("Code"), flush=True)
    for execution in sm.list_pipeline_executions(PipelineName=name, MaxResults=10).get(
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
        ClientRequestToken=("iris-repo-" + str(int(time.time()))).ljust(32, "x"),
    )
    print("started", started["PipelineExecutionArn"], flush=True)


if __name__ == "__main__":
    main()
