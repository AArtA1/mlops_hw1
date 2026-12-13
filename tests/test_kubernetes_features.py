"""Behaviour added for homework 2: configuration, late model loading, feature store, download."""

import hashlib
import shutil
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import BUNDLED_MODEL, DatabaseSettings, Settings
from app.download import download
from app.features import FeatureStore, UnknownDistrict
from app.main import create_app

ROW = [4.445, 52, 5.5346, 1.1509, 742, 2.3333, 37.77, -122.43]
RAW_BODY = {"inputs": [{"name": "input", "shape": [1, 8], "datatype": "FP32", "data": ROW}]}
DATABASE = DatabaseSettings(host="127.0.0.1", port=1, name="features", user="user", password="hidden-value")


def ids_body(ids, **overrides):
    tensor = {"name": "district_id", "shape": [len(ids), 1], "datatype": "INT64", "data": ids} | overrides
    return {"inputs": [tensor]}


def serve(**settings):
    return TestClient(create_app(Settings(**settings)), raise_server_exceptions=False)


def test_settings_from_env():
    env = {"MODEL_NAME": "m", "MODEL_PATH": "/models/m.onnx", "APP_VERSION": "2.0.0"}
    settings = Settings.from_env(env)
    assert (settings.model_name, str(settings.model_path), settings.version) == (
        "m",
        "/models/m.onnx",
        "2.0.0",
    )
    assert settings.database is None
    assert Settings.from_env({}) == Settings()


def test_password_is_not_printed():
    env = {"DB_HOST": "db", "DB_NAME": "n", "DB_USER": "u", "DB_PASSWORD": "hidden-value"}
    assert "hidden-value" not in repr(Settings.from_env(env))


def test_model_name_and_version_reach_the_metadata():
    with serve(model_name="renamed", version="2.1.0") as client:
        metadata = client.get("/v2/models/renamed").json()
        assert metadata["name"] == "renamed"
        assert metadata["properties"]["image_version"] == "2.1.0"
        assert client.get("/v2").json()["version"] == "2.1.0"
        assert client.post("/v2/models/renamed/infer", json=RAW_BODY).json()["model_name"] == "renamed"
        assert client.get("/v2/models/california-housing").status_code == 404


def test_ready_only_after_the_model_file_appears(tmp_path):
    path = tmp_path / "model.onnx"
    with serve(model_path=path) as client:
        assert client.get("/v2/health/live").status_code == 200
        for response in (
            client.get("/v2/health/ready"),
            client.get("/v2/models/california-housing/ready"),
            client.post("/v2/models/california-housing/infer", json=RAW_BODY),
        ):
            assert response.status_code == 503
            assert list(response.json()) == ["error"]

        path.write_bytes(b"not a model")
        time.sleep(1.5)
        assert client.get("/v2/health/ready").status_code == 503

        shutil.copy(BUNDLED_MODEL, path)
        deadline = time.monotonic() + 10
        while client.get("/v2/health/ready").status_code != 200:
            assert time.monotonic() < deadline
            time.sleep(0.1)
        assert client.post("/v2/models/california-housing/infer", json=RAW_BODY).status_code == 200


def test_district_ids_are_rejected_without_a_database():
    with serve() as client:
        assert client.post("/v2/models/california-housing/infer", json=ids_body([1])).status_code == 400


@pytest.fixture
def store(monkeypatch):
    """A feature store in memory: {district_id: features}."""
    table = {1: ROW, 2: [2.0, *ROW[1:]]}

    async def fetch(_, ids):
        for district_id in ids:
            if district_id not in table:
                raise UnknownDistrict(f"unknown district_id {district_id}")
        return np.array([table[i] for i in ids], dtype=np.float32)

    monkeypatch.setattr(FeatureStore, "fetch", fetch)
    return table


def test_prediction_follows_the_stored_features(store):
    with serve(database=DATABASE) as client:
        infer = "/v2/models/california-housing/infer"

        def predict(payload):
            response = client.post(infer, json=payload)
            assert response.status_code == 200, response.text
            return response.json()["outputs"][0]["data"]

        assert predict(ids_body([1])) == predict(RAW_BODY)
        both = predict(ids_body([2, 1, 2]))
        assert both[0] == both[2] != both[1]
        assert predict(ids_body([[2], [1], [2]], shape=[3, 1])) == both
        store[1] = [8.0, *ROW[1:]]
        assert predict(ids_body([1]))[0] > both[1]


@pytest.mark.parametrize(
    "payload",
    [
        ids_body([999]),
        ids_body([]),
        ids_body([1], shape=[2, 1]),
        ids_body([1], datatype="FP32"),
        ids_body([1.5]),
        ids_body(["1"]),
        ids_body([True]),
        ids_body([2**63]),
        {"inputs": ids_body([1])["inputs"] + RAW_BODY["inputs"]},
    ],
)
def test_bad_district_requests(store, payload):
    with serve(database=DATABASE) as client:
        response = client.post("/v2/models/california-housing/infer", json=payload)
        assert response.status_code == 400, response.text
        assert list(response.json()) == ["error"]


def test_database_outage_affects_only_lookups():
    """Nothing listens on the port, so this goes through the real driver."""
    with serve(database=DATABASE) as client:
        infer = "/v2/models/california-housing/infer"
        assert client.get("/v2/health/ready").status_code == 200
        assert client.post(infer, json=RAW_BODY).status_code == 200
        response = client.post(infer, json=ids_body([1]))
        assert response.status_code == 503
        assert response.json() == {"error": "the feature store is not available"}


def test_download(tmp_path):
    source, target = tmp_path / "source", tmp_path / "volume" / "model.onnx"
    source.write_bytes(b"model")
    digest = hashlib.sha256(b"model").hexdigest()
    assert download(source.as_uri(), digest, target) is True
    assert target.read_bytes() == b"model"
    assert download("file:///nowhere", digest, target) is False  # nothing is fetched twice

    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        download(source.as_uri(), "0" * 64, target)
    assert [path.name for path in target.parent.iterdir()] == ["model.onnx"]
    assert target.read_bytes() == b"model"
