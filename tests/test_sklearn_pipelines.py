import json

from src.ds_code.inference.batch_preprocess import write_batch_csv
from src.ds_code.inference.process import collect_scores
from src.ds_code.inference.publish import publish
from src.ds_code.training.iris_train import train_and_save
from src.ds_code.training.preprocess import write_iris_csvs
from src.pipeline import INFERENCE_STEPS, TRAINING_STEPS
from src.pipeline import inference_pipeline_definition, training_pipeline_definition


def test_training_pipeline_steps():
    body = training_pipeline_definition("bucket", "arn:aws:iam::837851420512:role/x", "iris")
    assert [s["Name"] for s in body["Steps"]] == TRAINING_STEPS
    assert TRAINING_STEPS == [
        "CreateIrisDataset",
        "TrainIris",
        "CreateIrisModel",
        "RegisterModel",
        "BatchInferenceIris",
    ]
    assert all("pcs" not in s["Name"].lower() for s in body["Steps"])
    assert "/iris/" in json.dumps(body)
    assert body["Steps"][3]["Arguments"]["ModelPackageGroupName"] == "iris-packages"


def test_inference_pipeline_has_no_training():
    body = inference_pipeline_definition(
        "bucket",
        "arn:aws:iam::837851420512:role/x",
        "arn:aws:sagemaker:us-east-1:837851420512:model-package/iris-packages/1",
    )
    assert [s["Name"] for s in body["Steps"]] == INFERENCE_STEPS
    assert all(s["Type"] != "Training" for s in body["Steps"])
    assert "TrainIris" not in INFERENCE_STEPS
    assert all("pcs" not in s["Name"].lower() for s in body["Steps"])
    assert TRAINING_STEPS != INFERENCE_STEPS


def test_preprocess_and_train_from_csv(tmp_path):
    train_dir = tmp_path / "train"
    out_dir = tmp_path / "out"
    train_csv, batch_csv = write_iris_csvs(str(train_dir), str(out_dir))
    assert train_dir.joinpath("train.csv").is_file()
    lines = open(train_csv, encoding="utf-8").read().splitlines()
    assert lines[0].startswith("sepal")
    assert len(lines) == 151
    import os

    os.environ["SM_CHANNEL_TRAIN"] = str(train_dir)
    path, acc = train_and_save(str(tmp_path / "model"))
    os.environ.pop("SM_CHANNEL_TRAIN", None)
    assert os.path.isfile(path)
    assert acc >= 0.8
    assert (tmp_path / "model" / "code" / "inference.py").is_file()
    assert open(batch_csv, encoding="utf-8").read().count("\n") >= 12


def test_batch_process_publish(tmp_path):
    batch = write_batch_csv(str(tmp_path / "batch"))
    assert len(open(batch, encoding="utf-8").read().splitlines()) == 12
    pred = tmp_path / "preds"
    pred.mkdir()
    (pred / "batch.csv.out").write_text("0\n0\n", encoding="utf-8")
    summary, scores = collect_scores(str(pred), str(tmp_path / "processed"))
    assert open(summary, encoding="utf-8").read().startswith("files=")
    assert open(scores, encoding="utf-8").read().startswith("0")
    pub = publish(str(tmp_path / "processed"), str(tmp_path / "published"))
    assert "published=" in open(pub, encoding="utf-8").read()
