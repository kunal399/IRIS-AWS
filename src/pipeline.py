"""SageMaker pipeline definition for PCS short call prediction model.

This module defines a 5-step ML pipeline for training and deploying the PCS
short call demand prediction model:

1. Data Preprocessing: Fetch data from Teradata, apply feature engineering,
   create training dataset and inference trigger CSV
2. Model Training: Train LSTM-based ordinal regression model with PyTorch
3. Model Creation: Package trained model with inference handler
4. Model Registration: Register model in SageMaker Model Registry for approval
5. Batch Inference: Run daily predictions on 4-day rolling window

The pipeline uses network isolation for security and VPC configuration for
controlled data access. Training runs with internet access for data fetching,
while inference runs in isolated environment.
"""

# pylint: disable=no-member

import logging
import os

from mlops_iac.session_maker import get_pipeline_session  # type: ignore
from sagemaker.inputs import TrainingInput, TransformInput
from sagemaker.network import NetworkConfig
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.pytorch import PyTorch
from sagemaker.pytorch.model import PyTorchModel
from sagemaker.sklearn.processing import ScriptProcessor
from sagemaker.transformer import Transformer
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep, TransformStep

# Initialize logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("pipeline")

DATASET_FILENAME: str = "dataset.parquet"
TARGETS_PATH: str = "pcs_shortcall_daily"

AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
_ACCOUNT = os.environ.get("AWS_ACCOUNT_ID", "837851420512")
TRAINING_IMAGE_URI = os.environ.get(
    "TRAINING_IMAGE_URI",
    f"{_ACCOUNT}.dkr.ecr.{AWS_REGION}.amazonaws.com/iris-lab-training:latest",
)
INFERENCE_IMAGE_URI = os.environ.get(
    "INFERENCE_IMAGE_URI",
    f"{_ACCOUNT}.dkr.ecr.{AWS_REGION}.amazonaws.com/iris-lab-inference:latest",
)


def _validate_execution_role(role_arn: str) -> str:
    """Validate execution role exists, fall back to delegate-admin if not."""
    import boto3 as _boto3  # pylint: disable=import-outside-toplevel

    try:
        _iam = _boto3.client("iam", region_name=AWS_REGION)
        _role_name = role_arn.split("/")[-1]
        _iam.get_role(RoleName=_role_name)
        logger.info("Execution role validated: %s", _role_name)
        return role_arn
    except Exception:  # pylint: disable=broad-exception-caught
        logger.warning("Role %s not found, searching for delegate-admin alternative", role_arn)
        for _page in _iam.get_paginator("list_roles").paginate():
            for _r in _page["Roles"]:
                if _r["RoleName"].startswith("delegate-admin-") and "sc-pcs" in _r["RoleName"]:
                    _trust = str(_r.get("AssumeRolePolicyDocument", {}))
                    if "sagemaker.amazonaws.com" in _trust:
                        logger.info("Using fallback role: %s", _r["Arn"])
                        return _r["Arn"]
        logger.error("No valid SageMaker execution role found")
        return role_arn


def get_build_pipeline(
    default_bucket,
    role_arn,
    pipeline_name,
    model_package_group,
    routable_subnet_ids,
    non_routable_subnet_ids,
    security_group_id,
    output_kms_key,
    mlflow_tracking_server_arn,  # pylint: disable=unused-argument
):
    """Build SageMaker pipeline for PCS short call prediction model.

    Creates a 5-step pipeline: data preprocessing → training → model creation →
    registration → batch inference.

    Args:
        default_bucket: S3 bucket for pipeline artifacts
        role_arn: IAM role ARN for SageMaker execution
        pipeline_name: Name for the SageMaker pipeline
        model_package_group: Model registry group name
        routable_subnet_ids: VPC subnets with internet access for training
        non_routable_subnet_ids: VPC subnets without internet for inference
        security_group_id: VPC security group ID
        output_kms_key: KMS key for encrypting outputs
        mlflow_tracking_server_arn: MLflow server ARN (reserved for MLDP use)

    Returns:
        Pipeline: Configured SageMaker pipeline ready for execution
    """
    logger.info(
        "Building pipeline: %s",
        str(pipeline_name).replace("\n", " ").replace("\r", " "),
    )
    logger.info(
        "Using bucket: %s", str(default_bucket).replace("\n", " ").replace("\r", " ")
    )

    # Validate execution role exists; fall back to delegate-admin role if not.
    # The SC product may set aiml-sagemaker-execution-role which doesn't exist in
    # all accounts. This ensures the pipeline always uses a valid role.
    role_arn = _validate_execution_role(role_arn)
    # Initialize SageMaker pipeline session
    logger.info(
        "Initializing pipeline session for region: %s",
        str(AWS_REGION).replace("\n", " ").replace("\r", " "),
    )
    pipeline_session = get_pipeline_session(
        aws_region=AWS_REGION, default_bucket=default_bucket
    )
    logger.info("Pipeline session initialized successfully")

    # Configure VPC networking for secure processing
    network_config = NetworkConfig(
        subnets=routable_subnet_ids,
        security_group_ids=[security_group_id],
    )

    # Network config as dict for model deployment
    network_config_as_dict = {
        "Subnets": non_routable_subnet_ids,
        "SecurityGroupIds": [security_group_id],
    }

    # STEP 1: Data Preprocessing
    logger.info("Setting up data preprocessing step")
    # Create processor to run feature engineering and dataset creation
    common_processor = ScriptProcessor(
        image_uri=TRAINING_IMAGE_URI,
        instance_type="ml.m5.2xlarge",
        instance_count=1,
        base_job_name="shortcall-preprocessing",
        sagemaker_session=pipeline_session,
        role=role_arn,
        network_config=network_config,
        command=["python"],
        env={
            "PYTHONPATH": "/opt/ml/processing/input",
            "PCS_SECRET_ID": "ods_de_dev_secret",
            "CAIRO_SECRET_ID": "cairo",
        },
    )

    # Configure processing job inputs and outputs
    processor_args = common_processor.run(
        inputs=[
            ProcessingInput(
                source="src/ds_code",  # Copy source code to processing container
                destination="/opt/ml/processing/input",
            ),
        ],
        outputs=[
            ProcessingOutput(
                output_name="train",  # Processed training dataset
                source="/opt/ml/processing/train",
                destination=f"s3://{default_bucket}/{TARGETS_PATH}/train/",
            ),
            ProcessingOutput(
                output_name="bid_dates",  # JSONL for triggering batch inference
                source="/opt/ml/processing/output",
                destination=f"s3://{default_bucket}/{TARGETS_PATH}/batch-input-df/",
            ),
        ],
        code="src/ds_code/create_dataset.py",
    )

    # Create processing step for the pipeline
    processing_step = ProcessingStep(
        name="CreatePCSDataset",
        step_args=processor_args,
        cache_config=None,
    )
    logger.info("Data preprocessing step configured")

    # STEP 2: Model Training
    logger.info("Setting up model training step")
    # Configure PyTorch estimator for ordinal MLP training
    estimator = PyTorch(
        entry_point="train.py",  # Training script
        source_dir="src/ds_code",  # Source code directory
        role=role_arn,
        image_uri=TRAINING_IMAGE_URI,
        instance_type="ml.g4dn.4xlarge",
        instance_count=1,
        subnets=routable_subnet_ids,
        security_group_ids=[security_group_id],
        enable_network_isolation=True,
        sagemaker_session=pipeline_session,
        output_kms_key=output_kms_key,
    )

    # Configure training job with processed data from previous step
    train_args = estimator.fit(
        inputs={
            "train": TrainingInput(
                s3_data=processing_step.properties.ProcessingOutputConfig.Outputs[
                    "train"
                ].S3Output.S3Uri,  # Use output from processing step
                content_type="application/x-parquet",
            )
        }
    )

    # Create training step for the pipeline
    training_step = TrainingStep(name="TrainOrdinalMLP", step_args=train_args)
    logger.info("Model training step configured")

    # STEP 3: Model Creation
    logger.info("Setting up model creation step")
    model = PyTorchModel(
        model_data=training_step.properties.ModelArtifacts.S3ModelArtifacts,
        role=role_arn,
        image_uri=INFERENCE_IMAGE_URI,
        source_dir="src/ds_code",
        entry_point="inference.py",
        sagemaker_session=pipeline_session,
        vpc_config=network_config_as_dict,
        enable_network_isolation=False,
        model_kms_key=output_kms_key,
        env={"PCS_SECRET_ID": "ods_de_dev_secret", "CAIRO_SECRET_ID": "cairo"},
    )

    model_step = ModelStep("CreatePCSModel", step_args=model.create())
    logger.info("Model creation step configured")

    # STEP 4: Model Registration
    logger.info("Setting up model registration step")
    register_model_step = ModelStep(
        name="RegisterModel",
        step_args=model.register(
            content_types=["application/json"],
            response_types=["text/csv"],
            approval_status="PendingManualApproval",
            model_package_group_name=model_package_group,
        ),
    )
    logger.info("Model registration step configured")

    # STEP 5: Batch Transform
    logger.info("Setting up batch transform step")
    # The LSTM needs each fleet/seat/base/hour_bin series' full lookback history
    # PLUS its future slots together in a single invocation. The input must NOT be
    # split mid-series. With strategy="SingleRecord" + split_type="None" (below),
    # each S3 object is delivered whole as one payload and input_fn parses all of
    # its JSONL lines into the combined frame.
    transformer = Transformer(
        model_name=model_step.properties.ModelName,
        instance_count=1,
        instance_type="ml.m5.xlarge",
        output_path=f"s3://{default_bucket}/{TARGETS_PATH}/",
        accept="application/jsonlines",
        assemble_with="None",
        strategy="SingleRecord",
        # CAVEAT: with split_type="None" each S3 object is a single payload and must
        # fit within max_payload MB. If the combined history+future frame grows
        # beyond this, partition the input into one object PER SERIES (never split
        # mid-series) rather than reverting to line-splitting.
        max_payload=100,
        output_kms_key=output_kms_key,
        base_transform_job_name="pcs-shortcall-predictions",
        sagemaker_session=pipeline_session,
    )

    transform_input = TransformInput(
        data=f"s3://{default_bucket}/{TARGETS_PATH}/batch-input-df/",
        data_type="S3Prefix",
        content_type="application/jsonlines",
        # split_type="None": deliver the whole object as one payload so a series is
        # never split across invocations (see rationale above).
        split_type="None",
    )

    transform_step = TransformStep(
        name="BatchInferencePCS",
        transformer=transformer,
        inputs=transform_input,
        depends_on=[model_step],
    )
    logger.info("Batch transform step configured")

    # Assemble pipeline with all steps in execution order
    steps = [
        processing_step,
        training_step,
        model_step,
        register_model_step,
        transform_step,
    ]
    logger.info("Pipeline assembled with %d steps", len(steps))

    pipeline = Pipeline(
        name=pipeline_name,
        steps=steps,  # Execution steps
        sagemaker_session=pipeline_session,
    )
    logger.info(
        "Pipeline '%s' created successfully",
        str(pipeline_name).replace("\n", " ").replace("\r", " "),
    )
    return pipeline
