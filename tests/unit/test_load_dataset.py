"""Unit tests for the load_dataset.py functionality."""
# pylint: disable=import-error
# pylint: disable=too-few-public-methods

import numpy as np
import pandas as pd

from src.ds_code.training import load_dataset


# pylint: disable=missing-function-docstring
# pylint: disable=missing-class-docstring
# Mock data for the iris dataset
class FakeIrisData2:
    data = np.array([[5.1, 3.5, 1.4, 0.2], [4.9, 3.0, 1.4, 0.2]])

    feature_names = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]

    target = np.array([0, 1])


def test_convert_sklearn_iris_into_pandas_dataframe(mocker):
    # Patch the load_iris function to return mock data

    class FakeIrisData:
        data = np.array([[5.1, 3.5, 1.4, 0.2], [4.9, 3.0, 1.4, 0.2]])

        feature_names = [
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)",
        ]

        target = np.array([0, 1])

    mock_load_iris = mocker.patch(
        "sklearn.datasets.load_iris", return_value=FakeIrisData()
    )

    # Call the function with the mocked data
    iris_df = load_dataset.convert_sklearn_iris_into_pandas_dataframe(
        mock_load_iris.return_value
    )

    # Check if the returned object is a DataFrame
    assert isinstance(iris_df, pd.DataFrame)

    # Check if the DataFrame has the correct number of rows and columns
    expected_rows, expected_columns = mock_load_iris.return_value.data.shape
    expected_columns += 1  # add in a column for the response variable
    assert iris_df.shape == (expected_rows, expected_columns)

    # Check if the DataFrame contains the correct feature names
    assert list(iris_df.columns[:-1]) == mock_load_iris.return_value.feature_names

    # Check if the DataFrame contains the response column
    assert "response" in iris_df.columns

    # Check if the response column has the correct values
    assert np.array_equal(
        iris_df["response"].values, mock_load_iris.return_value.target
    )


# def test_save_dataframe_to_disk(fs, mocker):
#
#    FAKE_FILENAME = "FAKE_IRIS"
#
#    mocker.patch(
#        "config.BASE_DIR",
#        return_value=fs.create_dir("/opt/exampleiris")
#    )
#
#    mock_load_iris = mocker.patch(
#        "sklearn.datasets.load_iris", return_value=FakeIrisData2()
#    )
#    to_parquet_method_mock = mocker.Mock()
#
#    mocker.patch(
#        "pandas.DataFrame.to_parquet",
#        side_effect=fs.create_file(f"/opt/exampleiris/{FAKE_FILENAME}.parquet"),
#        return_value=to_parquet_method_mock
#    )
#
#    # Call the function with the mocked data
#    iris_df = load_dataset.convert_sklearn_iris_into_pandas_dataframe(
#        mock_load_iris.return_value
#    )
#
#    load_dataset.save_dataframe_as_parquet_to_disk(
#        input_dataframe=iris_df,
#        filename=FAKE_FILENAME
#    )
#    breakpoint()
#    print(os.system("ls"))
#    assert fs.exists(FAKE_FILENAME)
