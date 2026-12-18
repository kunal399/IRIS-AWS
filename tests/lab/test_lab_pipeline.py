from src.ds_code.lab.preprocess import write_iris_csvs
from src.ds_code.lab.train import train_and_save
from src.lab_pipeline import STEP_NAMES, pipeline_definition


def test_pipeline_has_five_live_step_names():
    body = pipeline_definition("bucket", "arn:aws:iam::837851420512:role/x", "iris")
    assert [s["Name"] for s in body["Steps"]] == STEP_NAMES
    assert body["Steps"][3]["Arguments"]["ModelPackageGroupName"] == "iris-packages"


def test_preprocess_and_train_from_csv(tmp_path):
    train_dir = tmp_path / "train"
    out_dir = tmp_path / "out"
    train_csv, batch_csv = write_iris_csvs(str(train_dir), str(out_dir))
    assert train_dir.joinpath("train.csv").is_file()
    assert out_dir.joinpath("batch.csv").is_file()
    lines = train_csv and open(train_csv, encoding="utf-8").read().splitlines()
    assert lines[0].startswith("sepal")
    assert len(lines) == 151
    import os

    os.environ["SM_CHANNEL_TRAIN"] = str(train_dir)
    model_dir = tmp_path / "model"
    path, acc = train_and_save(str(model_dir))
    os.environ.pop("SM_CHANNEL_TRAIN", None)
    assert os.path.isfile(path)
    assert acc >= 0.8
    assert (model_dir / "code" / "inference.py").is_file()
    assert open(batch_csv, encoding="utf-8").read().count("\n") >= 12
