"""ONNX model wrapper. Tensor names, types and shapes come from the model file itself."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto
from onnx.reference import ReferenceEvaluator

MODEL_NAME = "california-housing"
MODEL_VERSION = "1"
MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "california_housing.onnx"

OIP_DATATYPES = {TensorProto.FLOAT: "FP32"}


def _describe(value_info: onnx.ValueInfoProto) -> dict:
    tensor = value_info.type.tensor_type
    return {
        "name": value_info.name,
        "datatype": OIP_DATATYPES[tensor.elem_type],
        # Open Inference Protocol: variable-size dimensions are reported as -1.
        "shape": [d.dim_value if d.HasField("dim_value") else -1 for d in tensor.shape.dim],
    }


class Model:
    def __init__(self, path: Path = MODEL_PATH) -> None:
        proto = onnx.load(path)
        self.input = _describe(proto.graph.input[0])
        self.output = _describe(proto.graph.output[0])
        self.properties = {prop.key: prop.value for prop in proto.metadata_props}
        self._evaluator = ReferenceEvaluator(proto)
        self.predict(np.zeros((1, self.input["shape"][1]), dtype=np.float32))  # warm-up

    def predict(self, batch: np.ndarray) -> np.ndarray:
        return self._evaluator.run(None, {self.input["name"]: batch})[0]
