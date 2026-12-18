"""Tests for the get_pipeline_session helper (now inlined in src/pipeline.py)."""

# pylint: disable=import-error
# pylint: disable=redefined-outer-name
# pylint: disable=unused-argument

import pytest

from src.pipeline import get_pipeline_session
from sagemaker.workflow.pipeline_context import PipelineSession


# pylint: disable=missing-function-docstring
# pylint: disable=missing-class-docstring


@pytest.fixture
def aws_region_useast1_fixture():
    """Fixture for single AWS region as string."""
    return "us-east-1"


@pytest.fixture
def aws_default_bucket_fixture():
    """Fixture for single delta compliant s3 bucket name as string"""
    return "dl-use1-apex-esrn-inference-pipeline-staging-bucket-DEV"


def test_get_pipeline_session(
    aws_region_useast1_fixture, aws_default_bucket_fixture
):
    pipeline_session = get_pipeline_session(
        aws_region_useast1_fixture, aws_default_bucket_fixture
    )
    assert pipeline_session is not None
    assert isinstance(pipeline_session, PipelineSession)
