"""ONNX model wrapper. Tensor names, types and shapes come from the model file itself."""

import asyncio
import logging
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto
from onnx.reference import ReferenceEvaluator

logger = logging.getLogger("uvicorn.error")

MODEL_VERSION = "1"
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
    def __init__(self, path: Path) -> None:
        proto = onnx.load(path)
        self.input = _describe(proto.graph.input[0])
        self.output = _describe(proto.graph.output[0])
        self.properties = {prop.key: prop.value for prop in proto.metadata_props}
        self._evaluator = ReferenceEvaluator(proto)
        self.predict(np.zeros((1, self.input["shape"][1]), dtype=np.float32))  # warm-up

    def predict(self, batch: np.ndarray) -> np.ndarray:
        return self._evaluator.run(None, {self.input["name"]: batch})[0]


class ModelLoader:
    """Holds the model once it is loaded and keeps trying until then.

    In Kubernetes the server may start before the download Job has put the file on the volume. It stays
    alive but not ready in the meantime.
    """

    def __init__(self, path: Path, retry_seconds: float = 1.0) -> None:
        self.path = path
        self.retry_seconds = retry_seconds
        self.model: Model | None = None
        self._last_problem = ""

    def try_load(self) -> bool:
        try:
            self.model = Model(self.path)
        except Exception as exc:  # a missing, unreadable or broken file may still be replaced
            problem = f"{type(exc).__name__}: {exc}"
            if problem != self._last_problem:
                logger.warning("model %s is not available yet: %s", self.path, problem)
                self._last_problem = problem
            return False
        logger.info("model loaded from %s", self.path)
        return True

    async def load_until_ready(self) -> None:
        while not await asyncio.to_thread(self.try_load):
            await asyncio.sleep(self.retry_seconds)
