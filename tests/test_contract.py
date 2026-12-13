import json

import pytest

BASE = "/v2/models/california-housing"
INFER = f"{BASE}/infer"
ROW = [4.445, 52, 5.5346, 1.1509, 742, 2.3333, 37.77, -122.43]


def body(rows=1, **overrides):
    tensor = {"name": "input", "shape": [rows, 8], "datatype": "FP32", "data": ROW * rows} | overrides
    return {"inputs": [tensor]}


def assert_error(response, status):
    assert response.status_code == status, response.text
    payload = response.json()
    assert list(payload) == ["error"] and payload["error"]


@pytest.mark.parametrize("path", ["/v2", "/v2/"])
def test_server_metadata(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert set(response.json()) == {"name", "version", "extensions"}


@pytest.mark.parametrize("path", ["/v2/health/live", "/v2/health/ready"])
def test_health(client, path):
    response = client.get(path)
    assert (response.status_code, response.json()) == (200, {"live": True})


@pytest.mark.parametrize("base", [BASE, f"{BASE}/versions/1"])
def test_model_endpoints(client, base):
    metadata = client.get(base).json()
    assert metadata["name"] == "california-housing"
    assert metadata["versions"] == ["1"]
    assert metadata["platform"] == "onnx_onnxv1"
    assert metadata["inputs"] == [{"name": "input", "datatype": "FP32", "shape": [-1, 8]}]
    assert metadata["outputs"] == [{"name": "med_house_val", "datatype": "FP32", "shape": [-1, 1]}]
    assert client.get(f"{base}/ready").json() == {"name": "california-housing", "ready": True}

    response = client.post(f"{base}/infer", json=body() | {"id": "42"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == "42"
    assert payload["model_name"] == "california-housing"
    assert payload["model_version"] == "1"
    [output] = payload["outputs"]
    assert (output["name"], output["shape"], output["datatype"]) == ("med_house_val", [1, 1], "FP32")
    assert output["data"] == pytest.approx([3.31777], abs=1e-4)


def test_model_list(client):
    assert client.get("/v2/models").json() == {"models": ["california-housing"]}


def test_id_is_omitted_when_not_sent(client):
    assert "id" not in client.post(INFER, json=body()).json()


def test_flat_and_nested_data_are_equivalent(client):
    flat = client.post(INFER, json=body(3)).json()
    nested = client.post(INFER, json=body(3, data=[ROW] * 3)).json()
    assert flat == nested
    assert flat["outputs"][0]["shape"] == [3, 1]


@pytest.mark.parametrize("value", [3.4028235e38, -3.4028235e38, 3.4028234663852886e38, 1e-45, -0.0, 0])
def test_fp32_extremes(client, value):
    response = client.post(INFER, json=body(data=[value] * 8))
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    "content_type",
    [
        None,
        "",
        "text/plain",
        "application/x-www-form-urlencoded",
        "multipart/form-data",
        "application/json; charset=utf-8",
    ],
)
def test_content_type_does_not_matter(client, content_type):
    headers = {} if content_type is None else {"Content-Type": content_type}
    response = client.post(INFER, content=json.dumps(body()), headers=headers)
    assert response.status_code == 200, response.text
    assert_error(client.post(INFER, content="a=1", headers=headers), 400)


def test_largest_batch(client):
    response = client.post(INFER, json=body(10_000))
    assert response.status_code == 200
    assert len(response.json()["outputs"][0]["data"]) == 10_000


@pytest.mark.parametrize("outputs", [None, [], [{"name": "med_house_val"}]])
def test_requested_outputs(client, outputs):
    assert client.post(INFER, json=body() | {"outputs": outputs}).status_code == 200


@pytest.mark.parametrize(
    "payload",
    [
        {},
        [],
        None,
        {"inputs": []},
        {"inputs": body()["inputs"] * 2},
        body(name="other"),
        body(datatype="FP64"),
        body(shape=[8]),
        body(shape=[2, 4]),
        body(shape=[2, 8]),
        body(shape=[-1, 8]),
        body(shape=[0, 8], data=[]),
        body(shape=[10_001, 8]),
        body(shape=[2**70, 8]),
        body(shape=[True, 8]),
        body(shape=["1", 8]),
        body(data=[]),
        body(data=ROW[:7]),
        body(data=ROW[:7] + ["1"]),
        body(data=ROW[:7] + [True]),
        body(data=ROW[:7] + [None]),
        body(data=ROW[:7] + [1e39]),
        body(data=ROW[:7] + [10**400]),
        body(data=[ROW[:4], ROW[4:]]),
        body(data=[[ROW]]),
        body(data=[ROW, ROW[:3]]),
        body(data="abc"),
        body() | {"id": 42},
        body() | {"outputs": [{"name": "other"}]},
        body() | {"parameters": {"nested": {}}},
    ],
)
def test_bad_request(client, payload):
    assert_error(client.post(INFER, json=payload), 400)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"{",
        b"\xff\xfe",
        b"[" * 100_000,
        json.dumps(body()).replace("742", "NaN").encode(),
        json.dumps(body()).replace("742", "Infinity").encode(),
        json.dumps(body()).replace("742", "1e999").encode(),
        json.dumps(body()).replace("742", "1" * 5000).encode(),
        json.dumps(body() | {"id": "\ud800"}).encode(),
        json.dumps(body() | {"parameters": {"\ud800": []}}).encode(),
    ],
)
def test_malformed_body(client, content):
    assert_error(client.post(INFER, content=content, headers={"Content-Type": "application/json"}), 400)


@pytest.mark.parametrize("chunked", [False, True])
def test_body_too_large(client, chunked):
    content = b" " * (8 * 1024 * 1024 + 1)
    headers = {"Content-Type": "application/json"}
    assert_error(client.post(INFER, content=iter([content]) if chunked else content, headers=headers), 413)


@pytest.mark.parametrize(
    "path",
    ["/nope", "/v2/models/other", "/v2/models/other/ready", f"{BASE}/versions/2", f"{BASE}/versions/2/ready"],
)
def test_not_found(client, path):
    assert_error(client.get(path), 404)


@pytest.mark.parametrize("path", ["/v2/models/other/infer", f"{BASE}/versions/2/infer"])
def test_infer_unknown_model(client, path):
    assert_error(client.post(path, json=body()), 404)


def test_method_not_allowed(client):
    assert_error(client.get(INFER), 405)


def test_openapi_matches_metadata(client):
    """The request schema is written by hand, the metadata is read from the ONNX file."""
    tensor = client.get("/openapi.json").json()["components"]["schemas"]["RequestInput"]["properties"]
    [declared] = client.get(BASE).json()["inputs"]
    assert tensor["name"]["const"] == declared["name"]
    assert tensor["datatype"]["const"] == declared["datatype"]
    assert tensor["shape"]["prefixItems"][1]["const"] == declared["shape"][1]
