import ast
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_inference_processing_scripts_parse():
    for rel in (
        "src/ds_code/inference/process.py",
        "src/ds_code/inference/publish.py",
        "src/ds_code/inference/batch_preprocess.py",
    ):
        path = os.path.join(ROOT, rel)
        source = open(path, encoding="utf-8").read()
        ast.parse(source)
