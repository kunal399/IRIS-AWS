"""Lab inference SageMaker pipeline (no training).

Live name: lab-iris-inference-pipeline in account 837851420512.
Uses registered model package iris-packages/1. Step names match Studio.
"""
SKLEARN_IMAGE = (
    "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"
)
STEP_NAMES = [
    "CreatePCSDataset",
    "CreatePCSModel",
    "BatchInferencePCS",
    "ProcessBatchResults",
    "PublishBatchOutput",
]


def _proc_step(name, script, s3_out, extra_inputs=None, role_arn="${SageMakerRole.Arn}", bucket="${OutputBucket}"):
    inputs = [{
        "InputName": "code",
        "AppManaged": False,
        "S3Input": {
            "S3Uri": f"s3://{bucket}/lab/code",
            "LocalPath": "/opt/ml/processing/input/code",
            "S3DataType": "S3Prefix",
            "S3InputMode": "File",
            "S3DataDistributionType": "FullyReplicated",
        },
    }]
    inputs.extend(extra_inputs or [])
    return {
        "Name": name,
        "Type": "Processing",
        "Arguments": {
            "AppSpecification": {
                "ImageUri": SKLEARN_IMAGE,
                "ContainerEntrypoint": ["python3", f"/opt/ml/processing/input/code/{script}"],
            },
            "RoleArn": role_arn,
            "ProcessingResources": {
                "ClusterConfig": {
                    "InstanceCount": 1,
                    "InstanceType": "ml.m5.large",
                    "VolumeSizeInGB": 5,
                }
            },
            "ProcessingInputs": inputs,
            "ProcessingOutputConfig": {
                "Outputs": [{
                    "OutputName": "out",
                    "AppManaged": False,
                    "S3Output": {
                        "S3Uri": s3_out,
                        "LocalPath": "/opt/ml/processing/output",
                        "S3UploadMode": "EndOfJob",
                    },
                }]
            },
        },
    }


def pipeline_definition(bucket, role_arn, package_arn):
    s3_in = {
        "S3DataType": "S3Prefix",
        "S3InputMode": "File",
        "S3DataDistributionType": "FullyReplicated",
    }
    batch_get = {
        "Get": "Steps.CreatePCSDataset.ProcessingOutputConfig.Outputs['out'].S3Output.S3Uri"
    }
    model_name_get = {"Get": "Steps.CreatePCSModel.ModelName"}
    xform_get = {"Get": "Steps.BatchInferencePCS.TransformOutput.S3OutputPath"}
    proc_get = {
        "Get": "Steps.ProcessBatchResults.ProcessingOutputConfig.Outputs['out'].S3Output.S3Uri"
    }
    return {
        "Version": "2020-12-01",
        "Steps": [
            _proc_step(
                "CreatePCSDataset",
                "batch_preprocess.py",
                f"s3://{bucket}/iris/batch-in",
                role_arn=role_arn,
                bucket=bucket,
            ),
            {
                "Name": "CreatePCSModel",
                "Type": "Model",
                "Arguments": {
                    "ExecutionRoleArn": role_arn,
                    "PrimaryContainer": {"ModelPackageName": package_arn},
                },
            },
            {
                "Name": "BatchInferencePCS",
                "Type": "Transform",
                "DependsOn": ["CreatePCSModel", "CreatePCSDataset"],
                "Arguments": {
                    "ModelName": model_name_get,
                    "TransformInput": {
                        "DataSource": {"S3DataSource": {
                            "S3DataType": "S3Prefix",
                            "S3Uri": batch_get,
                        }},
                        "ContentType": "text/csv",
                        "SplitType": "Line",
                    },
                    "TransformOutput": {"S3OutputPath": f"s3://{bucket}/iris/infer-out"},
                    "TransformResources": {
                        "InstanceCount": 1,
                        "InstanceType": "ml.m5.large",
                    },
                },
            },
            _proc_step(
                "ProcessBatchResults",
                "process.py",
                f"s3://{bucket}/iris/processed",
                role_arn=role_arn,
                bucket=bucket,
                extra_inputs=[{
                    "InputName": "preds",
                    "AppManaged": False,
                    "S3Input": {
                        "S3Uri": xform_get,
                        "LocalPath": "/opt/ml/processing/input/preds",
                        **s3_in,
                    },
                }],
            ),
            _proc_step(
                "PublishBatchOutput",
                "publish.py",
                f"s3://{bucket}/iris/published",
                role_arn=role_arn,
                bucket=bucket,
                extra_inputs=[{
                    "InputName": "summary",
                    "AppManaged": False,
                    "S3Input": {
                        "S3Uri": proc_get,
                        "LocalPath": "/opt/ml/processing/input/summary",
                        **s3_in,
                    },
                }],
            ),
        ],
    }
