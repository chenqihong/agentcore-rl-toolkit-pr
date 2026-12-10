"""examples/strands_migration_agent/train/verl/preprocess_migrationbench.py: payload parquet from the S3 data."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

SCRIPT = (
    Path(__file__).resolve().parents[1] / "examples/strands_migration_agent/train/verl/preprocess_migrationbench.py"
)


@pytest.fixture(scope="module")
def pre():
    spec = importlib.util.spec_from_file_location("preprocess_migrationbench", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeS3:
    """list_objects_v2 (with Delimiter) and get_object over a dict of key -> metadata."""

    def __init__(self, bucket, metadata):
        self.bucket, self.metadata = bucket, metadata

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return self

    def paginate(self, Bucket, Prefix, Delimiter):
        assert Bucket == self.bucket and Delimiter == "/"
        folders = sorted({k[len(Prefix) :].split("/")[0] for k in self.metadata if k.startswith(Prefix)})
        yield {"CommonPrefixes": [{"Prefix": f"{Prefix}{f}/"} for f in folders]}

    def get_object(self, Bucket, Key):
        assert Bucket == self.bucket

        class Body:
            def read(_):
                return json.dumps(self.metadata[Key]).encode()

        return {"Body": Body()}


def data(root):
    return {
        f"{root}tars/train/a__x/metadata.json": {"num_test_cases": 3},
        f"{root}tars/train/b__y/metadata.json": {"num_test_cases": 0},  # no tests: not trained on
        f"{root}tars/test/c__z/metadata.json": {"num_test_cases": 0},
    }


@pytest.mark.parametrize(
    ("s3_prefix", "expected"),
    [("", "tars/train/"), ("migrationbench", "migrationbench/tars/train/"), ("/a/b/", "a/b/tars/train/")],
)
def test_split_prefix(pre, s3_prefix, expected):
    assert pre.split_prefix(s3_prefix, "train") == expected


@pytest.mark.parametrize(("s3_prefix", "root"), [([], ""), (["--s3-prefix", "migrationbench"], "migrationbench/")])
def test_parquet_points_at_the_data(pre, monkeypatch, tmp_path, s3_prefix, root):
    monkeypatch.setattr(pre.boto3, "client", lambda name: FakeS3("bkt", data(root)))
    argv = ["x", "--s3-bucket-name", "bkt", *s3_prefix, "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    pre.main()
    train = pd.read_parquet(tmp_path / "migrationbench_agent_train.parquet")["payload"].tolist()
    test = pd.read_parquet(tmp_path / "migrationbench_agent_test.parquet")["payload"].tolist()
    assert [p["repo_uri"] for p in train] == [f"s3://bkt/{root}tars/train/a__x/a__x.tar.gz"]
    assert train[0]["metadata_uri"] == f"s3://bkt/{root}tars/train/a__x/metadata.json"
    assert [p["repo_uri"] for p in test] == [f"s3://bkt/{root}tars/test/c__z/c__z.tar.gz"]


def test_data_under_a_prefix_is_not_found_without_it(pre, monkeypatch, tmp_path):
    monkeypatch.setattr(pre.boto3, "client", lambda name: FakeS3("bkt", data("migrationbench/")))
    monkeypatch.setattr(sys, "argv", ["x", "--s3-bucket-name", "bkt", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="No usable repos under s3://bkt/tars/train/"):
        pre.main()
