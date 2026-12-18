"""SageMaker pipeline that actually runs in account 837851420512.

Step names match the live pipeline (CreatePCSDataset, TrainOrdinalMLP, ...).
The model is sklearn LogisticRegression on load_iris, not PCS short-call LSTM.
"""
SKLEARN_IMAGE = (
    "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"
)
STEP_NAMES = [
    "CreatePCSDataset",
    "TrainOrdinalMLP",
    "CreatePCSModel",
    "RegisterModel",
    "BatchInferencePCS",
]


def pipeline_definition(bucket, role_arn, family="iris"):
    img = SKLEARN_IMAGE
    train_get = {
        "Get": "Steps.CreatePCSDataset.ProcessingOutputConfig.Outputs['train'].S3Output.S3Uri"
    }
    batch_get = {
        "Get": "Steps.CreatePCSDataset.ProcessingOutputConfig.Outputs['bid_dates'].S3Output.S3Uri"
    }
    model_get = {"Get": "Steps.TrainOrdinalMLP.ModelArtifacts.S3ModelArtifacts"}
    model_name_get = {"Get": "Steps.CreatePCSModel.ModelName"}
    return {
        "Version": "2020-12-01",
        "Steps": [
            {
                "Name": "CreatePCSDataset",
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
                "Name": "TrainOrdinalMLP",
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
                "Name": "CreatePCSModel",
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
                "Name": "BatchInferencePCS",
                "Type": "Transform",
                "DependsOn": ["CreatePCSModel"],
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
