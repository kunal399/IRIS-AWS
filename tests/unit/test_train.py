"""Unit test the functions in the training script."""
# pylint: disable=import-error
# pylint: disable=unused-variable
# pylint: disable=protected-access

import pytest

from src.ds_code.training import train


# pylint: disable=missing-function-docstring
# pylint: disable=missing-class-docstring
def test_load_data_from_parquet_on_disk(mocker):
    fake_file_path = "/root/blah.parquet"
    mock_read_parquet_method = mocker.Mock()
    #    mocker.patch.object("pandas", "read_parquet", new=mock_read_parquet_method)
    mocker.patch("pandas.read_parquet", mock_read_parquet_method)

    df = train.load_data_from_parquet_on_disk(full_path=fake_file_path)

    mock_read_parquet_method.assert_called_once_with(fake_file_path)


@pytest.mark.parametrize(
    "train_proportion, validation_proportion, test_proportion, expected",
    [
        (0.6, 0.2, 0.2, True),
        (0.5, 0.25, 0.25, True),
        (0.5, 0.25, 0.24, False),
        (0.4, 0.25, 0.24, False),
    ],
)
def test_validate_train_val_test_spec_args(
    train_proportion, validation_proportion, test_proportion, expected
):
    actual = train._validate_train_val_test_spec_args(
        train_proportion, validation_proportion, test_proportion
    )
    assert expected == actual
