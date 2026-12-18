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
PYTHONPATH=. pytest tests/lab -q
docker build -f training_docker_script/Dockerfile -t iris-lab-training .
docker build -f inference_docker_script/Dockerfile -t iris-lab-inference .
```
