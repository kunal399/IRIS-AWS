import os
import tempfile
from src.ds_code.lab.train import train_and_save


def test_lab_train_writes_model():
    with tempfile.TemporaryDirectory() as tmp:
        path, acc = train_and_save(tmp)
        assert os.path.isfile(path)
        assert acc >= 0.8
