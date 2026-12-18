# iris-deploy-955-v5

Iris / short-call model repo for the **personal AWS lab** (account `837851420512`). GitLab CI is replaced with GitHub. Use this repository to launch both lab Service Catalog products.

| Product | UI | Catalog |
|---------|----|---------|
| Training | Train Model | `MLOps Training Pipeline` **v15.1.0** |
| Inference | Run Inference → Realtime v1.3.0 | `sagemaker-realtime-endpoint-product` |

Lab UI: https://d10wzi17tkpcs4.cloudfront.net/

## Push to GitHub

Remote: https://github.com/kunal399/IRIS-AWS.git

```bash
git remote add origin https://github.com/kunal399/IRIS-AWS.git
git branch -M main
git push -u origin main
```

GitHub repo secrets (for **Actions → Launch lab training and inference SC**):

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_SESSION_TOKEN` (if you use Identity Center short-lived keys)

Then **Actions → Launch lab training and inference SC → Run workflow**. That registers `/dl/mlops/github-models/<owner>-<repo>` = `iris` and provisions both products.

## Launch from the UI (same GitHub repo)

**Train Model**

| Parameter | Value |
|-----------|--------|
| GitHubRepo | `kunal399/IRIS-AWS` |
| GitHubBranch | `main` |
| CronExpressions | leave empty |
| EnvironmentValue | `/delta/account/environment` |

**Run Inference** (Realtime v1.3.0)

| Parameter | Value |
|-----------|--------|
| APIName | `iris` (short, lowercase) |
| Repository URL (`GitlabLink`) | `https://github.com/kunal399/IRIS-AWS` |
| SageMakerModelPackageArn | `arn:aws:sagemaker:us-east-1:837851420512:model-package/mlops-lab-inference/1` |

Family name is the last segment of the GitHub repo (`iris-deploy-955-v5` → sanitized for the training state machine). `sm-config.json` sets `"ModelFamilyName": "iris"`.

## Local checks

```bash
pip install -r requirements.txt
bash scripts/prepare_sc_files.sh
pytest tests/unit -q
```

`.gitlab-ci.yml` is the original Delta pipeline (Nexus, `mlops-enterprise-pipelines`, account 738556365955). Do not use it in this lab; GitHub Actions is the path here.
