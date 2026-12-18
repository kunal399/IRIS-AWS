#!/usr/bin/env python3
"""Personal-AWS lab E2E after images are in ECR: train, register, launch SC."""
import json
import os
import time
import boto3
from botocore.exceptions import ClientError

REGION = os.environ.get("AWS_REGION", "us-east-1")
ACCOUNT = os.environ.get("AWS_ACCOUNT_ID", "837851420512")
ROLE = os.environ.get(
    "SAGEMAKER_ROLE_ARN",
    f"arn:aws:iam::{ACCOUNT}:role/mlops-lab-sagemaker-domain-role",
)
BUCKET = os.environ.get("LAB_BUCKET", "mlops-ui-dkai-837851420512")
TRAIN_REPO = os.environ.get("TRAIN_ECR_REPO", "iris-lab-training")
INF_REPO = os.environ.get("INF_ECR_REPO", "iris-lab-inference")
TAG = os.environ.get("IMAGE_TAG", "latest")
GROUP = os.environ.get("MODEL_PACKAGE_GROUP", "mlops-lab-inference")


def images(account):
    train = f"{account}.dkr.ecr.{REGION}.amazonaws.com/{TRAIN_REPO}:{TAG}"
    inf = f"{account}.dkr.ecr.{REGION}.amazonaws.com/{INF_REPO}:{TAG}"
    return train, inf


def wait_training(sm, name):
    while True:
        d = sm.describe_training_job(TrainingJobName=name)
        status = d["TrainingJobStatus"]
        print("training", status, flush=True)
        if status == "Completed":
            return d
        if status in ("Failed", "Stopped"):
            raise SystemExit(d.get("FailureReason") or status)
        time.sleep(20)


def register(sm, train_desc, inf_image):
    artifact = train_desc["ModelArtifacts"]["S3ModelArtifacts"]
    try:
        sm.create_model_package_group(ModelPackageGroupName=GROUP)
    except ClientError:
        pass
    pkg = sm.create_model_package(
        ModelPackageGroupName=GROUP,
        ModelApprovalStatus="Approved",
        InferenceSpecification={
            "Containers": [{
                "Image": inf_image,
                "ModelDataUrl": artifact,
            }],
            "SupportedContentTypes": ["application/json"],
            "SupportedResponseMIMETypes": ["application/json"],
        },
    )
    arn = pkg["ModelPackageArn"]
    print("package", arn, flush=True)
    return arn


def main():
    session = boto3.Session(region_name=REGION)
    ident = session.client("sts").get_caller_identity()
    account = ident["Account"]
    print("identity", ident["Arn"], flush=True)
    train_image, inf_image = images(account)
    print("train image", train_image, flush=True)
    print("inf image", inf_image, flush=True)
    sm = session.client("sagemaker")
    job = f"iris-lab-{int(time.time())}"
    sm.create_training_job(
        TrainingJobName=job,
        RoleArn=ROLE,
        AlgorithmSpecification={
            "TrainingImage": train_image,
            "TrainingInputMode": "File",
        },
        OutputDataConfig={"S3OutputPath": f"s3://{BUCKET}/iris-lab/output"},
        ResourceConfig={
            "InstanceType": "ml.m5.large",
            "InstanceCount": 1,
            "VolumeSizeInGB": 10,
        },
        StoppingCondition={"MaxRuntimeInSeconds": 1800},
        EnableNetworkIsolation=False,
    )
    print("started", job, flush=True)
    desc = wait_training(sm, job)
    arn = register(sm, desc, inf_image)
    os.environ["MODEL_PACKAGE_ARN"] = arn
    # launch_lab_sc reads MODEL_PACKAGE_ARN
    from launch_lab_sc import main as launch_main
    import sys
    sys.argv = ["launch_lab_sc.py", "--training", "--inference", "--wait"]
    launch_main()
    print(json.dumps({"training_job": job, "model_package": arn}, indent=2), flush=True)


if __name__ == "__main__":
    main()
