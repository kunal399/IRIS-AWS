"""SageMaker training entrypoint for sklearn Iris (personal AWS lab)."""
import glob
import os
import shutil

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

INFERENCE_NAME = "inference.py"


def _load_xy():
    channel = os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")
    files = glob.glob(os.path.join(channel, "*.csv")) + glob.glob(
        os.path.join(channel, "**", "*.csv"), recursive=True
    )
    if files:
        import pandas as pd

        df = pd.read_csv(files[0])
        return df.drop(columns=["target"]), df["target"]
    X, y = load_iris(return_X_y=True)
    return X, y


def _copy_inference(model_dir):
    code_dir = os.path.join(model_dir, "code")
    os.makedirs(code_dir, exist_ok=True)
    dest = os.path.join(code_dir, INFERENCE_NAME)
    here = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "inference", "sklearn_inference.py")
    )
    if os.path.isfile(here):
        shutil.copyfile(here, dest)
        return dest
    open(dest, "w", encoding="utf-8").write(
        "import os, io, joblib, pandas as pd\n"
        "def model_fn(model_dir):\n"
        "    return joblib.load(os.path.join(model_dir, 'model.joblib'))\n"
        "def input_fn(request_body, content_type):\n"
        "    return pd.read_csv(io.StringIO(request_body), header=None)\n"
        "def predict_fn(input_data, model):\n"
        "    return model.predict(input_data)\n"
        "def output_fn(prediction, accept):\n"
        "    return chr(10).join(str(x) for x in prediction.tolist()) + chr(10), 'text/csv'\n"
    )
    return dest


def train_and_save(model_dir=None):
    model_dir = model_dir or os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    os.makedirs(model_dir, exist_ok=True)
    X, y = _load_xy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LogisticRegression(max_iter=400)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    path = os.path.join(model_dir, "model.joblib")
    joblib.dump(model, path)
    _copy_inference(model_dir)
    metrics = os.path.join(model_dir, "metrics.txt")
    with open(metrics, "w", encoding="utf-8") as handle:
        handle.write(f"accuracy={acc}\n")
    print(f"saved {path} accuracy={acc}")
    return path, acc


if __name__ == "__main__":
    train_and_save()
