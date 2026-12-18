"""Unit tests for the inference.py functionality."""
# pylint: disable=import-error
# pylint: disable=invalid-name
# pylint: disable=unused-variable
# pylint: disable=unnecessary-pass
# pylint: disable=unnecessary-pass
# pylint: disable=unused-argument
# pylint: disable=unused-import
import json
import os
from io import StringIO
from typing import Dict, List

import pandas as pd
import pytest

from src.ds_code.inference.inference_json import (
    _read_jsonlines_content_from_string_buffer,
    config,
    input_fn,
    model_fn,
    output_fn,
)


# pylint: disable=missing-function-docstring
# pylint: disable=missing-class-docstring
def test_model_fn(mocker):
    # Arrange
    MODEL_DIR = "/opt/ml/model"
    FAKE_MODEL_FILENAME = "fake_model.joblib"

    mock_model = mocker.Mock()
    mocker.patch.object(config, "MODEL_FILENAME", new=FAKE_MODEL_FILENAME)
    mock_opener = mocker.MagicMock()

    mocker.patch("builtins.open", mocker.mock_open(mock_opener))
    mocker.patch("joblib.load", return_value=mock_model)

    # Act
    model = model_fn(model_dir=MODEL_DIR)

    # Assert
    model = mock_model
    mock_opener.assert_called_once_with(
        os.path.join(MODEL_DIR, FAKE_MODEL_FILENAME), "rb"
    )


# dataframe
# def test_predict_fn(mocker):
#    """Test the `predict_fn`."""
#
#    # Arrange
#    mock_input_df = mocker.Mock()
#    mock_model = mocker.Mock()
#    mock_prediction = mocker.Mock()
#    mock_model.predict.return_value = mock_prediction
#
#    # Act
#    actual_prediction = predict_fn(input_df=mock_input_df, model=mock_model)
#
#    # Assert
#    assert mock_prediction == actual_prediction
#    mock_model.predict.assert_called_once_with(mock_input_df)
#    pass


def test_read_jsonlines_content_from_string_buffer():
    """Test the `_read_jsonlines_content_from_string_buffer` function."""

    # Arrange
    a_list_dicts: List[Dict] = [
        {"Key": "Greatest", "Value": "Ever"},
        {"Key": "Wonderful", "Value": "Life"},
    ]

    a_list_json: str = json.dumps(a_list_dicts)

    expected_df = pd.DataFrame.from_records(a_list_dicts)

    jsonlines_string_buffer = bytearray(a_list_json, "utf-8")

    # Act
    read_it_back = _read_jsonlines_content_from_string_buffer(jsonlines_string_buffer)

    stream_df = pd.read_json(
        read_it_back,
        orient="records",
    )

    # Assert
    expected_df.equals(stream_df)
    pass


def test_input_fn():
    """Test the `input_fn`."""

    # Arrange
    a_list_dicts: List[Dict] = [
        {
            "sepal length (cm)": 12.0,
            "sepal width (cm)": 11.0,
            "petal length (cm)": 10.0,
            "petal width (cm)": 9.0,
        },
        {
            "sepal length (cm)": 12.0,
            "sepal width (cm)": 11.0,
            "petal length (cm)": 10.0,
            "petal width (cm)": 9.0,
        },
    ]
    expected_df = pd.DataFrame.from_records(a_list_dicts)

    stream_res = bytes(expected_df.to_json(orient="records", lines=True), "utf-8")

    # Act
    input_data_df = input_fn(
        request_body=stream_res,
        request_content_type="application/jsonlines",
    )

    # Assert
    assert input_data_df.equals(expected_df)

    pass


def test_input_fn_request_content_type_error():
    """Test that the input function enforces the request content type arg."""

    # Arrange
    a_list_dicts: List[Dict] = [
        {"Key": "Greatest", "Value": "Ever"},
        {"Key": "Wonderful", "Value": "Life"},
    ]
    expected_df = pd.DataFrame.from_records(a_list_dicts)
    jsonlines_string_buffer = StringIO(newline="\n")
    for line in a_list_dicts:
        jsonlines_string_buffer.write(json.dumps(line) + "\n")
    # Act & Assert
    with pytest.raises(ValueError) as excinfo:
        input_data_df = input_fn(
            request_body=jsonlines_string_buffer.getvalue(),
            request_content_type="text/csv",
        )
        assert "only jsonlines is accepted-" in str(excinfo.value)
    pass


def test_output_fn():
    """Test the `output_fn` function."""

    # Arrange
    a_list_dicts: List[Dict] = [
        {"Key": "Greatest", "Value": "Ever"},
        {"Key": "Wonderful", "Value": "Life"},
    ]
    jsonlines_string_buffer = StringIO(newline="\n")
    for line in a_list_dicts:
        jsonlines_string_buffer.write(json.dumps(line) + "\n")
    # Act
    pred_df = pd.DataFrame.from_records(a_list_dicts)

    output_json_array_string = output_fn(
        predictions=pred_df, content_type="application/jsonlines"
    )
    # Assert
    assert (
        jsonlines_string_buffer.getvalue().replace(" ", "") == output_json_array_string
    )


def test_output_fn_content_type_error():
    """Test that the output function enforces the content type arg."""
    # Arrange
    a_list_dicts: List[Dict] = [
        {"Key": "Greatest", "Value": "Ever"},
        {"Key": "Wonderful", "Value": "Life"},
    ]
    jsonlines_string_buffer = StringIO(newline="\n")
    for line in a_list_dicts:
        jsonlines_string_buffer.write(json.dumps(line) + "\n")

    pred_df = pd.DataFrame.from_records(a_list_dicts)
    # Act & Assert

    with pytest.raises(ValueError) as excinfo:
        output_json_array_string = output_fn(
            predictions=pred_df, content_type="text/csv"
        )
    assert "only jsonlines is accepted-" in str(excinfo.value)
