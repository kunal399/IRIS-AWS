#!/usr/bin/env python3
"""Launch the personal-AWS lab training and/or inference Service Catalog products.

Uses GitHub repo identity (GITHUB_REPOSITORY = owner/name). Does not call GitLab.
"""
import argparse
import json
import os
import time
import boto3
from botocore.exceptions import ClientError

REGION = os.environ.get("AWS_REGION", "us-east-1")
TRAINING_PRODUCT = os.environ.get("TRAINING_PRODUCT_ID", "prod-3bbpkvj3jnv6y")
TRAINING_ARTIFACT = os.environ.get("TRAINING_ARTIFACT_ID", "pa-oezhukkt6lquy")
TRAINING_PATH = os.environ.get("TRAINING_PATH_ID", "lpv3-2siznaixp7u3c")
INFERENCE_PRODUCT = os.environ.get("INFERENCE_PRODUCT_ID", "prod-4rjbkhcugxnoo")
INFERENCE_ARTIFACT = os.environ.get("INFERENCE_ARTIFACT_ID", "pa-bg5zzl6gpbtge")
INFERENCE_PATH = os.environ.get("INFERENCE_PATH_ID", "lpv3-ah6qc5cqpve7k")
PACKAGE = os.environ.get(
    "MODEL_PACKAGE_ARN",
    "arn:aws:sagemaker:us-east-1:837851420512:model-package/mlops-lab-inference/1",
)


def repo():
    return os.environ.get("GITHUB_REPOSITORY") or os.environ.get("GITHUB_REPO") or ""


def branch():
    return os.environ.get("GITHUB_REF_NAME") or os.environ.get("GITHUB_BRANCH") or "main"


def family(github_repo):
    slug = github_repo.strip("/").split("/")[-1].lower()
    return "".join(c if c.isalnum() or c == "-" else "" for c in slug)[:20] or "iris"


def sync_ssm(ssm, github_repo, model_family):
    slug = github_repo.replace("/", "-").replace("_", "-").lower()
    for key in (
        f"/dl/mlops/github-models/{slug}",
        f"/dl/mlops/gitlab-models/{slug}",
    ):
        ssm.put_parameter(Name=key, Value=model_family, Type="String", Overwrite=True)
        print("ssm", key, "=", model_family)


def filter_params(sc, product_id, artifact_id, path_id, params):
    try:
        tmpl = sc.describe_provisioning_parameters(
            ProductId=product_id,
            ProvisioningArtifactId=artifact_id,
            PathId=path_id,
        )
        accepted = {p["ParameterKey"] for p in tmpl.get("ProvisioningArtifactParameters", [])}
        if accepted:
            params = {k: v for k, v in params.items() if k in accepted}
    except ClientError as err:
        print("describe_provisioning_parameters", err)
    return params


def provision(sc, product_id, artifact_id, path_id, name, params):
    params = filter_params(sc, product_id, artifact_id, path_id, params)
    try:
        result = sc.provision_product(
            ProductId=product_id,
            ProvisioningArtifactId=artifact_id,
            PathId=path_id,
            ProvisionedProductName=name,
            ProvisioningParameters=[{"Key": k, "Value": str(v)} for k, v in params.items() if v is not None],
        )
    except ClientError as err:
        if err.response["Error"].get("Code") == "DuplicateResourceException":
            print("already exists", name)
            return None
        raise
    pp = result["RecordDetail"]["ProvisionedProductId"]
    print("launched", name, pp)
    return pp


def wait(sc, pp_id, timeout=600):
    if not pp_id:
        return
    deadline = time.time() + timeout
    while time.time() < deadline:
        d = sc.describe_provisioned_product(Id=pp_id)["ProvisionedProductDetail"]
        print("status", d["Name"], d["Status"])
        if d["Status"] in ("AVAILABLE", "ERROR", "TAINTED"):
            if d["Status"] != "AVAILABLE":
                raise SystemExit(d.get("StatusMessage") or d["Status"])
            return
        time.sleep(15)
    raise SystemExit("timeout waiting for " + pp_id)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", action="store_true")
    parser.add_argument("--inference", action="store_true")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    github_repo = repo()
    if not github_repo:
        raise SystemExit("Set GITHUB_REPOSITORY (owner/iris-deploy-955-v5)")
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "..", "src", "sm-config.json"), encoding="utf-8"))
    model_family = cfg.get("ModelFamilyName") or family(github_repo)
    session = boto3.Session(region_name=REGION)
    print("identity", session.client("sts").get_caller_identity()["Arn"])
    print("github", github_repo, "branch", branch(), "family", model_family)
    sync_ssm(session.client("ssm"), github_repo, model_family)
    sc = session.client("servicecatalog")
    stamp = str(int(time.time()))[-6:]
    github_url = f"https://github.com/{github_repo}"
    if args.training:
        pp = provision(
            sc, TRAINING_PRODUCT, TRAINING_ARTIFACT, TRAINING_PATH,
            f"train-{model_family}-{stamp}",
            {
                "GitHubRepo": github_repo,
                "GitHubBranch": branch(),
                "GitLabProjectPath": github_repo,
                "GitLabBranch": branch(),
                "CronExpressions": "",
                "LocalTimezone": "UTC",
                "NotificationEmailList": "",
                "EnvironmentValue": "/delta/account/environment",
            },
        )
        if args.wait:
            wait(sc, pp)
    if args.inference:
        api = (model_family.replace("-", "")[:8] or "iris")
        pp = provision(
            sc, INFERENCE_PRODUCT, INFERENCE_ARTIFACT, INFERENCE_PATH,
            f"inf-{model_family}-{stamp}",
            {
                "APIName": api,
                "APIDomainName": f"{api}-api",
                "Description": f"Lab inference for {github_repo}",
                "GitlabLink": github_url,
                "SageMakerModelPackageArn": PACKAGE,
                "ModelPackageArn": PACKAGE,
                "InstanceType": "ml.m5.large",
                "InstanceCount": "1",
            },
        )
        if args.wait:
            wait(sc, pp)


if __name__ == "__main__":
    main()
