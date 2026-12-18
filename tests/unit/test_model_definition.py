"""Unit tests for the model_definition.py functionality."""
# pylint: disable=import-error
# pylint: disable=missing-function-docstring
# pylint: disable=missing-class-docstring

from src.ds_code.training import model_definition


def test_define_model():
    ml_model = model_definition.define_model()
    named_steps_found = ml_model.named_steps.keys()

    assert "std_scaler" in named_steps_found
    assert "rf_clf" in named_steps_found


def test_feature_cols_list():
    assert model_definition.feature_cols_list == [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]


def test_response_col_list():
    assert model_definition.response_col_list == [
        "response",
    ]
