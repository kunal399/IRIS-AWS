"""Unit tests for the inference.py functionality."""
# pylint: disable=import-error
# pylint: disable=invalid-name
# pylint: disable=unused-variable
# pylint: disable=unnecessary-pass
# pylint: disable=unnecessary-pass
# pylint: disable=unused-argument
# pylint: disable=unused-import

import os
from typing import Dict, List
from io import StringIO

import pandas as pd

from src.ds_code.inference.inference import config, input_fn, model_fn, output_fn


# pylint: disable=missing-function-docstring
# pylint: disable=missing-class-docstring
# pylint: disable=duplicate-code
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
    csv_string = "12.0,11.0,10.0,9.0\n12.0,11.0,10.0,9.0"
    # stream_res = StringIO(csv_string)

    # Act
    input_data_df = input_fn(
        request_body=csv_string,
        request_content_type="text/csv",
    )

    # Assert
    assert input_data_df.equals(expected_df)

    pass


def test_output_fn():
    """Test the `output_fn` function."""

    # Arrange
    expected_csv_output_string = "1.5\n2.5\n"
    df = pd.read_csv(StringIO(expected_csv_output_string), header=None).values
    # Act
    actual_csv_output_string = output_fn(predictions=df, content_type="text/csv")
    # Assert
    assert actual_csv_output_string == expected_csv_output_string
