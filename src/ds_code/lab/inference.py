"""SageMaker sklearn serving functions for lab batch transform."""
import io
import os

import joblib
import pandas as pd


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(request_body, content_type):
    return pd.read_csv(io.StringIO(request_body), header=None)


def predict_fn(input_data, model):
    return model.predict(input_data)


def output_fn(prediction, accept):
    return "\n".join(str(x) for x in prediction.tolist()) + "\n", "text/csv"
