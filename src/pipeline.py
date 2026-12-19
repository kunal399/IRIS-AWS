"""SageMaker pipeline definitions for the iris lab in account 837851420512.

One module for both graphs:
- training_pipeline_definition -> iris-training-pipeline
- inference_pipeline_definition -> lab-iris-inference-pipeline (no training)

Sklearn LogisticRegression on load_iris, not PCS short-call LSTM.
"""
SKLEARN_IMAGE = (
    "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"
)
TRAINING_STEPS = [
    "CreateIrisDataset",
    "TrainIris",
    "CreateIrisModel",
    "RegisterModel",
    "BatchInferenceIris",
]
INFERENCE_STEPS = [
    "CreateIrisDataset",
    "CreateIrisModel",
    "BatchInferenceIris",
    "ProcessBatchResults",
    "PublishBatchOutput",
]


def training_pipeline_definition(bucket, role_arn, family="iris"):
    img = SKLEARN_IMAGE
    train_get = {
        "Get": "Steps.CreateIrisDataset.ProcessingOutputConfig.Outputs['train'].S3Output.S3Uri"
    }
    batch_get = {
        "Get": "Steps.CreateIrisDataset.ProcessingOutputConfig.Outputs['bid_dates'].S3Output.S3Uri"
    }
    model_get = {"Get": "Steps.TrainIris.ModelArtifacts.S3ModelArtifacts"}
    model_name_get = {"Get": "Steps.CreateIrisModel.ModelName"}
    return {
        "Version": "2020-12-01",
        "Steps": [
            {
                "Name": "CreateIrisDataset",
                "Type": "Processing",
                "Arguments": {
                    "AppSpecification": {
                        "ImageUri": img,
                        "ContainerEntrypoint": [
                            "python3",
                            "/opt/ml/processing/input/code/preprocess.py",
                        ],
                    },
                    "RoleArn": role_arn,
                    "ProcessingResources": {
                        "ClusterConfig": {
                            "InstanceCount": 1,
                            "InstanceType": "ml.m5.large",
                            "VolumeSizeInGB": 5,
                        }
                    },
                    "ProcessingInputs": [{
                        "InputName": "code",
                        "AppManaged": False,
                        "S3Input": {
                            "S3Uri": f"s3://{bucket}/lab/code",
                            "LocalPath": "/opt/ml/processing/input/code",
                            "S3DataType": "S3Prefix",
                            "S3InputMode": "File",
                            "S3DataDistributionType": "FullyReplicated",
                        },
                    }],
                    "ProcessingOutputConfig": {
                        "Outputs": [
                            {
                                "OutputName": "train",
                                "AppManaged": False,
                                "S3Output": {
                                    "S3Uri": f"s3://{bucket}/iris/train",
                                    "LocalPath": "/opt/ml/processing/train",
                                    "S3UploadMode": "EndOfJob",
                                },
                            },
                            {
                                "OutputName": "bid_dates",
                                "AppManaged": False,
                                "S3Output": {
                                    "S3Uri": f"s3://{bucket}/iris/batch-input-df",
                                    "LocalPath": "/opt/ml/processing/output",
                                    "S3UploadMode": "EndOfJob",
                                },
                            },
                        ]
                    },
                },
            },
            {
                "Name": "TrainIris",
                "Type": "Training",
                "Arguments": {
                    "AlgorithmSpecification": {
                        "TrainingImage": img,
                        "TrainingInputMode": "File",
                    },
                    "InputDataConfig": [{
                        "ChannelName": "train",
                        "DataSource": {"S3DataSource": {
                            "S3DataType": "S3Prefix",
                            "S3Uri": train_get,
                            "S3DataDistributionType": "FullyReplicated",
                        }},
                        "ContentType": "text/csv",
                    }],
                    "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/pipeline-output"},
                    "ResourceConfig": {
                        "InstanceCount": 1,
                        "InstanceType": "ml.m5.large",
                        "VolumeSizeInGB": 5,
                    },
                    "RoleArn": role_arn,
                    "StoppingCondition": {"MaxRuntimeInSeconds": 1200},
                    "HyperParameters": {
                        "sagemaker_program": '"train.py"',
                        "sagemaker_submit_directory": f'"s3://{bucket}/lab/sourcedir.tar.gz"',
                        "sagemaker_container_log_level": "20",
                        "sagemaker_region": '"us-east-1"',
                    },
                },
            },
            {
                "Name": "CreateIrisModel",
                "Type": "Model",
                "Arguments": {
                    "ExecutionRoleArn": role_arn,
                    "PrimaryContainer": {
                        "Image": img,
                        "ModelDataUrl": model_get,
                        "Environment": {
                            "SAGEMAKER_PROGRAM": "inference.py",
                            "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                            "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
                            "SAGEMAKER_REGION": "us-east-1",
                        },
                    },
                },
            },
            {
                "Name": "RegisterModel",
                "Type": "RegisterModel",
                "Arguments": {
                    "ModelPackageGroupName": f"{family}-packages",
                    "ModelApprovalStatus": "PendingManualApproval",
                    "InferenceSpecification": {
                        "Containers": [{
                            "Image": img,
                            "ModelDataUrl": model_get,
                            "Environment": {
                                "SAGEMAKER_PROGRAM": "inference.py",
                                "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                            },
                        }],
                        "SupportedContentTypes": ["text/csv", "application/json"],
                        "SupportedResponseMIMETypes": ["text/csv", "application/json"],
                    },
                },
            },
            {
                "Name": "BatchInferenceIris",
                "Type": "Transform",
                "DependsOn": ["CreateIrisModel"],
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
                    "TransformOutput": {"S3OutputPath": f"s3://{bucket}/iris/batch-out"},
                    "TransformResources": {
                        "InstanceCount": 1,
                        "InstanceType": "ml.m5.large",
                    },
                },
            },
        ],
    }


def _proc_step(name, script, s3_out, extra_inputs=None, role_arn=None, bucket=None):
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


def inference_pipeline_definition(bucket, role_arn, package_arn):
    s3_in = {
        "S3DataType": "S3Prefix",
        "S3InputMode": "File",
        "S3DataDistributionType": "FullyReplicated",
    }
    batch_get = {
        "Get": "Steps.CreateIrisDataset.ProcessingOutputConfig.Outputs['out'].S3Output.S3Uri"
    }
    model_name_get = {"Get": "Steps.CreateIrisModel.ModelName"}
    xform_get = {"Get": "Steps.BatchInferenceIris.TransformOutput.S3OutputPath"}
    proc_get = {
        "Get": "Steps.ProcessBatchResults.ProcessingOutputConfig.Outputs['out'].S3Output.S3Uri"
    }
    return {
        "Version": "2020-12-01",
        "Steps": [
            _proc_step(
                "CreateIrisDataset",
                "batch_preprocess.py",
                f"s3://{bucket}/iris/batch-in",
                role_arn=role_arn,
                bucket=bucket,
            ),
            {
                "Name": "CreateIrisModel",
                "Type": "Model",
                "Arguments": {
                    "ExecutionRoleArn": role_arn,
                    "PrimaryContainer": {"ModelPackageName": package_arn},
                },
            },
            {
                "Name": "BatchInferenceIris",
                "Type": "Transform",
                "DependsOn": ["CreateIrisModel", "CreateIrisDataset"],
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


def get_pipeline_session(region, default_bucket):
    """Used by existing unit tests; not required for the sklearn JSON pipelines."""
    import boto3
    from sagemaker.workflow.pipeline_context import PipelineSession

    return PipelineSession(
        boto_session=boto3.Session(region_name=region),
        default_bucket=default_bucket,
    )


# Back-compat aliases
STEP_NAMES = TRAINING_STEPS
pipeline_definition = training_pipeline_definition

