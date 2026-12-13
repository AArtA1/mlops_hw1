"""Build model/california_housing.onnx from the Hugging Face repo shalev396/california-housing.

The published MLP needs a separate StandardScaler and three derived features. This script folds both
into one ONNX graph, so the service takes the 8 raw census features and needs nothing but `onnx`:

    input [-1, 8] -> clip to dataset range -> derive 3 ratios -> standardize -> MLP -> max(0, y)

Clipping keeps every finite FP32 input away from 0/0 and overflow. It does not change predictions for
rows inside the range of the dataset.

Usage: uv run --group model scripts/build_onnx.py
"""

import hashlib
import io
import urllib.request
from pathlib import Path

import numpy as np
import onnx
from joblib.numpy_pickle import NumpyUnpickler
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from safetensors.numpy import load as load_safetensors
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

REPO = "shalev396/california-housing"
REVISION = "3b04cdba5f8f9433bb135dfc3be2ef5c64ff5179"
SHA256 = {
    "model.safetensors": "9ba86a3eca5919bd6355f6ba81ce720fe507cf48eebcd77095da4d0e37ca0938",
    "scaler.joblib": "c852a26aa5d11bd18dcdaa3c339888d409f53e9b579130764f7bbc022a02f387",
}
CARD_TEST_RMSE = 0.5186496449533434  # metrics.json -> comparison.mlp.rmse

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
LINEAR_LAYERS = (0, 3, 6, 9)  # positions of nn.Linear inside HousingMLP.net

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "california_housing.onnx"
TEST_SPLIT_PATH = ROOT / "tests" / "data" / "test_split.npz"


def download(filename: str) -> bytes:
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{filename}"
    with urllib.request.urlopen(url, timeout=60) as response:
        content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != SHA256[filename]:
        raise RuntimeError(f"{filename}: unexpected SHA256 {digest}")
    return content


class ScalerUnpickler(NumpyUnpickler):
    """A joblib file is a pickle and may run code on load, so only the classes of a plain scaler pass."""

    ALLOWED = {
        ("sklearn.preprocessing._data", "StandardScaler"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("joblib.numpy_pickle", "NumpyArrayWrapper"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise RuntimeError(f"scaler.joblib refers to unexpected {module}.{name}")
        return super().find_class(module, name)


def load_scaler(content: bytes):
    return ScalerUnpickler("scaler.joblib", io.BytesIO(content), ensure_native_byte_order=False).load()


def build_model(weights: dict, scaler, low: np.ndarray, high: np.ndarray) -> onnx.ModelProto:
    def const(name, value, dtype=np.float32):
        return numpy_helper.from_array(np.asarray(value, dtype=dtype), name)

    node = helper.make_node
    initializers = [
        const("low", low),
        const("high", high),
        const("mean", scaler.mean_),
        const("scale", scaler.scale_),
        const("zero", 0.0),
        const("i_rooms", [FEATURES.index("AveRooms")], np.int64),
        const("i_bedrooms", [FEATURES.index("AveBedrms")], np.int64),
        const("i_occupancy", [FEATURES.index("AveOccup")], np.int64),
    ]
    nodes = [
        node("Max", ["input", "low"], ["above_low"]),
        node("Min", ["above_low", "high"], ["raw"]),
        node("Gather", ["raw", "i_rooms"], ["rooms"], axis=1),
        node("Gather", ["raw", "i_bedrooms"], ["bedrooms"], axis=1),
        node("Gather", ["raw", "i_occupancy"], ["occupancy"], axis=1),
        node("Div", ["bedrooms", "rooms"], ["bedrooms_per_room"]),
        node("Concat", ["raw", "rooms", "bedrooms_per_room", "occupancy"], ["features"], axis=1),
        node("Sub", ["features", "mean"], ["centered"]),
        node("Div", ["centered", "scale"], ["scaled"]),
    ]
    previous = "scaled"
    for i in LINEAR_LAYERS:
        initializers += [const(f"w{i}", weights[f"net.{i}.weight"]), const(f"b{i}", weights[f"net.{i}.bias"])]
        nodes.append(node("Gemm", [previous, f"w{i}", f"b{i}"], [f"linear{i}"], transB=1))
        previous = f"linear{i}"
        if i != LINEAR_LAYERS[-1]:
            nodes.append(node("Relu", [previous], [f"relu{i}"]))
            previous = f"relu{i}"
    nodes.append(node("Max", [previous, "zero"], ["med_house_val"]))

    graph = helper.make_graph(
        nodes,
        "california_housing",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", len(FEATURES)])],
        [helper.make_tensor_value_info("med_house_val", TensorProto.FLOAT, ["batch", 1])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    helper.set_model_props(
        model,
        {
            "feature_names": ",".join(FEATURES),
            "output_unit": "median house value, 100k USD (1990)",
            "source": f"https://huggingface.co/{REPO}/tree/{REVISION}",
        },
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def main() -> None:
    weights = load_safetensors(download("model.safetensors"))
    scaler = load_scaler(download("scaler.joblib"))

    x, y = fetch_california_housing(return_X_y=True)
    # Same split as the model card: 80/20, seed 42.
    _, x_test, _, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    x_test, y_test = x_test.astype(np.float32), y_test.astype(np.float32)

    model = build_model(weights, scaler, x.min(axis=0), x.max(axis=0))
    predicted = ReferenceEvaluator(model).run(None, {"input": x_test})[0][:, 0]
    rmse = float(np.sqrt(np.mean((predicted - y_test) ** 2)))
    if abs(rmse - CARD_TEST_RMSE) > 1e-4:
        raise RuntimeError(f"test RMSE {rmse:.6f} differs from the model card ({CARD_TEST_RMSE:.6f})")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    onnx.save(model, MODEL_PATH)
    TEST_SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TEST_SPLIT_PATH, x=x_test, y=y_test)
    print(f"test RMSE {rmse:.6f} (card {CARD_TEST_RMSE:.6f}), saved {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
