"""Fuzzing driven by the model metadata endpoint, the way an external client would do it."""

import json
import math

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

BASE = "/v2/models/california-housing"
FUZZ = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])

fp32 = st.floats(width=32, allow_nan=False, allow_infinity=False)
text = st.text(st.characters())  # unlike plain st.text(), includes lone surrogates
json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False) | text,
    lambda children: st.lists(children, max_size=9) | st.dictionaries(text, children, max_size=5),
    max_leaves=30,
)


def post(client, payload):
    # json.dumps escapes surrogates, the client's own json= argument fails on them.
    headers = {"Content-Type": "application/json"}
    return client.post(f"{BASE}/infer", content=json.dumps(payload), headers=headers)


@FUZZ
@given(data=st.data(), batch=st.integers(1, 16), nested=st.booleans(), request_id=st.none() | st.text())
def test_valid_signature_is_always_answered(client, data, batch, nested, request_id):
    [tensor] = client.get(BASE).json()["inputs"]
    shape = [batch if dim == -1 else dim for dim in tensor["shape"]]
    values = data.draw(st.lists(fp32, min_size=math.prod(shape), max_size=math.prod(shape)))
    if nested:
        values = [values[i : i + shape[1]] for i in range(0, len(values), shape[1])]
    request = {
        "inputs": [{"name": tensor["name"], "datatype": tensor["datatype"], "shape": shape, "data": values}]
    }
    if request_id is not None:
        request["id"] = request_id

    response = post(client, request)

    assert response.status_code == 200, response.text
    assert response.json().get("id") == request_id
    [output] = response.json()["outputs"]
    assert output["shape"] == [batch, 1]
    assert len(output["data"]) == batch
    assert all(math.isfinite(value) for value in output["data"])


@FUZZ
@given(field=st.sampled_from(["name", "shape", "datatype", "data", "parameters"]), value=json_values)
def test_mutated_tensor_never_breaks_the_server(client, field, value):
    tensor = {"name": "input", "datatype": "FP32", "shape": [1, 8], "data": [1.0] * 8} | {field: value}
    response = post(client, {"inputs": [tensor]})
    assert response.status_code in (200, 400), response.text


@FUZZ
@given(payload=json_values)
def test_arbitrary_json_is_rejected_cleanly(client, payload):
    response = post(client, payload)
    assert response.status_code == 400
    assert list(response.json()) == ["error"]


@FUZZ
@given(content=st.binary(max_size=2000))
def test_arbitrary_bytes_are_rejected_cleanly(client, content):
    response = client.post(f"{BASE}/infer", content=content, headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert list(response.json()) == ["error"]
