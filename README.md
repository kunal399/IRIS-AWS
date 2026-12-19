# IRIS-AWS (personal AWS lab)

Account **837851420512**, region **us-east-1**.  
GitHub: https://github.com/kunal399/IRIS-AWS  
Lab UI: https://d10wzi17tkpcs4.cloudfront.net/

This repo is **only** the model source for lab Service Catalog:

- `src/sm-config.json` — family `iris`, package group `iris-packages`
- `src/ds_code/training/` — sklearn train + preprocess
- `src/ds_code/inference/` — batch preprocess, process, publish, serve helpers
- `src/pipeline.py` — SageMaker graph JSON used by the lab pipelines

CloudFront **Train Model / Run Inference / Launch Agent** download this zip and run it on the **AWS SageMaker sklearn image**  
(`683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3`).  
SageMaker pulls that image. This repo does not build or push Docker.

## Train Model

| Parameter | Value |
|-----------|--------|
| GitHubRepo | `kunal399/IRIS-AWS` |
| GitHubBranch | `main` |

## Run Inference (scheduled batch)

| Parameter | Value |
|-----------|--------|
| Repository URL | `https://github.com/kunal399/IRIS-AWS` |
| SageMakerModelPackageArn | latest Approved `iris-packages` ARN |
| APIName | short name, hyphens allowed (e.g. `iris-test`) |

## Local tests

```bash
pip install -r requirements-lab.txt pytest
PYTHONPATH=. pytest tests/test_sklearn_pipelines.py -q
```
