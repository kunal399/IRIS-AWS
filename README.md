# IRIS-AWS (personal AWS lab)

Account **837851420512**, region **us-east-1**. GitHub: https://github.com/kunal399/IRIS-AWS

This repo is the GitHub source for both lab Service Catalog products. Docker images are **public `python:3.11-slim`**, not Delta Nexus.

| Step | What runs |
|------|-----------|
| **CI** (every push) | Lab sklearn tests + `docker build` of training and inference images + a container smoke-train |
| **Lab E2E** (manual) | Push images to ECR in 837851420512 → SageMaker training job → model package → launch **training** and **inference** SC |

Lab UI: https://d10wzi17tkpcs4.cloudfront.net/

## GitHub secrets (required for E2E)

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_SESSION_TOKEN` (Identity Center)

IAM needs ECR, SageMaker, S3, Service Catalog, SSM, `iam:PassRole` on `mlops-lab-sagemaker-domain-role`.

Then **Actions → Lab E2E (ECR, SageMaker train, Service Catalog) → Run workflow**.

Images:

- `837851420512.dkr.ecr.us-east-1.amazonaws.com/iris-lab-training`
- `837851420512.dkr.ecr.us-east-1.amazonaws.com/iris-lab-inference`

Training uses sklearn Iris (lab). Original PCS/LSTM + Nexus Dockerfiles are `Dockerfile.delta`.

## SageMaker training pipeline (lab)

Live pipeline name: **`iris-training-pipeline`**. Definition in repo: `src/pipeline.py` (`training_pipeline_definition`).

Studio step names are **PCS** (not iris): `CreatePCSDataset` → `TrainOrdinalMLP` → `CreatePCSModel` → `RegisterModel` → `BatchInferencePCS`. Inside those steps the lab still trains sklearn `LogisticRegression` on `load_iris`. Artifact prefixes are `s3://…/pcs/…`.

Working execution in 837851420512: `vtfwl9dtvw9e` (Succeeded). Model package `iris-packages/1`.

From a machine with AWS creds:

```bash
pip install -r requirements-lab.txt boto3
PYTHONPATH=. python scripts/run_iris_pipeline.py
```

That seeds `preprocess.py` + `sourcedir.tar.gz`, updates the pipeline from this repo, and starts a run. The SageMaker execution role needs `s3:GetObject`/`PutObject`/`ListBucket` on the lab output bucket (`AmazonSageMakerFullAccess` does not cover `sc-*` buckets).

## SageMaker inference pipeline (lab)

Live pipeline name: **`lab-iris-inference-pipeline`**. Same file: `src/pipeline.py` (`inference_pipeline_definition`).

This graph does **not** train. It scores with registered package `iris-packages/1`:

`CreatePCSDataset` → `CreatePCSModel` → `BatchInferencePCS` → `ProcessBatchResults` → `PublishBatchOutput`

Working execution: `d1y56n9hqau9` (Succeeded). Batch output twelve class-0 predictions on the first 12 setosa rows. Endpoint from SC launch: `lab-iris-ep`.

```bash
PYTHONPATH=. python scripts/run_iris_inference_pipeline.py
```

**Run Inference → scheduled batch** (UI)

| Parameter | Value |
|-----------|--------|
| Provisioned product name | `lab-iris-2` (already launched) |
| SageMakerModelPackageArn | `arn:aws:sagemaker:us-east-1:837851420512:model-package/iris-packages/1` |
| APIName | `lab-iris` |
| Repository URL | `https://github.com/kunal399/IRIS-AWS` |

## UI (same GitHub repo)

**Train Model**

| Parameter | Value |
|-----------|--------|
| GitHubRepo | `kunal399/IRIS-AWS` |
| GitHubBranch | `main` |

**Run Inference → Realtime v1.3.0**

| Parameter | Value |
|-----------|--------|
| APIName | `iris` |
| Repository URL | `https://github.com/kunal399/IRIS-AWS` |
| SageMakerModelPackageArn | ARN printed by the E2E job (or `mlops-lab-inference/1` until the first E2E run) |

## Local

```bash
pip install -r requirements-lab.txt pytest
PYTHONPATH=. pytest tests/test_sklearn_pipelines.py -q
docker build -f training_docker_script/Dockerfile -t iris-lab-training .
docker build -f inference_docker_script/Dockerfile -t iris-lab-inference .
```
