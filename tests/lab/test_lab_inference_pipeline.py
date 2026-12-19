from src.ds_code.lab.batch_preprocess import write_batch_csv
from src.ds_code.lab.process import collect_scores
from src.ds_code.lab.publish import publish
from src.lab_inference_pipeline import STEP_NAMES, pipeline_definition
from src.lab_pipeline import STEP_NAMES as TRAIN_STEPS


def test_inference_pipeline_has_no_training():
    body = pipeline_definition(
        "bucket",
        "arn:aws:iam::837851420512:role/x",
        "arn:aws:sagemaker:us-east-1:837851420512:model-package/iris-packages/1",
    )
    assert [s["Name"] for s in body["Steps"]] == STEP_NAMES
    assert all(s["Type"] != "Training" for s in body["Steps"])
    assert "TrainOrdinalMLP" not in STEP_NAMES
    assert body["Steps"][1]["Arguments"]["PrimaryContainer"]["ModelPackageName"].endswith("iris-packages/1")


def test_training_and_inference_graphs_differ():
    assert TRAIN_STEPS != STEP_NAMES
    assert "TrainOrdinalMLP" in TRAIN_STEPS


def test_batch_process_publish(tmp_path):
    batch = write_batch_csv(str(tmp_path / "batch"))
    lines = open(batch, encoding="utf-8").read().splitlines()
    assert len(lines) == 12
    assert "," in lines[0]
    pred = tmp_path / "preds"
    pred.mkdir()
    (pred / "batch.csv.out").write_text("0\n0\n", encoding="utf-8")
    summary, scores = collect_scores(str(pred), str(tmp_path / "processed"))
    assert open(summary, encoding="utf-8").read().startswith("files=")
    assert open(scores, encoding="utf-8").read().startswith("0")
    pub = publish(str(tmp_path / "processed"), str(tmp_path / "published"))
    assert "published=" in open(pub, encoding="utf-8").read()
