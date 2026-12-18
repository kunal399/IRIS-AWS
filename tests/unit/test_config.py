""" Test config Script"""

# pylint: disable=import-error
# pylint: disable=redefined-outer-name
# pylint: disable=reimported
# pylint: disable=import-outside-toplevel
# pylint: disable=unnecessary-pass
# pylint: disable=unused-argument
# pylint: disable=unused-import

import importlib
import os

import pytest

from src.ds_code.training import config


# pylint: disable=missing-function-docstring
# pylint: disable=missing-class-docstring
def test_blockcode_tag_exists():
    assert config.BLOCKCODE_TAG is not None


def test_random_seed_is_9000():
    assert config.RANDOM_SEED == 9000


def test_random_seed_is_int():
    assert isinstance(config.RANDOM_SEED, int)


class TestBaseDirConfig:
    def test_when_gitlab_ci(self, mocker, monkeypatch):
        monkeypatch.setenv("CI_PROJECT_DIR", "/deploy-dir")

        from src.ds_code.training import config

        importlib.reload(config)

        assert config.BASE_DIR == os.environ.get("CI_PROJECT_DIR")
        pass

    def test_when_local(self):
        # don't monkeypatch the env var for this test
        # it's tightly coupled against the gitlab ci environment :(
        if os.environ.get("CI_PROJECT_DIR") is None:
            import config

            importlib.reload(config)

            assert config.BASE_DIR == os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                os.path.join("src", "ds_code", "training"),
            )


class TestDataOnDiskSourceDirLocation:
    def test_on_local(self, monkeypatch):
        monkeypatch.setenv("LOCAL", "yes")
        assert config.data_on_disk_source_dir_location() == config.BASE_DIR

    def test_on_cloud(self, monkeypatch):
        monkeypatch.delenv("LOCAL", raising=False)
        assert config.data_on_disk_source_dir_location() == "/opt/ml/input/data/train"


class TestDataOnDiskSinkDirLocation:
    def test_on_local(self, monkeypatch):
        monkeypatch.setenv("LOCAL", "yes")
        assert config.data_on_disk_sink_dir_location() == config.BASE_DIR

    def test_on_cloud(self, monkeypatch):
        monkeypatch.delenv("LOCAL", raising=False)
        assert config.data_on_disk_sink_dir_location() == "/opt/ml/output/data"


class ModelDirLocation:
    def test_on_local(self, monkeypatch):
        monkeypatch.setenv("LOCAL", "yes")
        assert config.model_on_disk_dir_location() == config.BASE_DIR

    def test_on_cloud(self, monkeypatch):
        monkeypatch.delenv("LOCAL", raising=False)
        assert config.model_on_disk_dir_location() == "/opt/ml/model"


def test_data_on_disk_fullpath_location(mocker):
    mocker.patch("config.data_on_disk_source_dir_location", return_value="/root")
    mocker.patch("config.IRIS_DATA_FILENAME", "blah")
    assert (
        config.data_on_disk_fullpath_location()
        == "/opt/ml/input/data/train/iris_dataset.parquet"
    )
