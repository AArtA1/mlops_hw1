"""Open Inference Protocol (V2, REST) server for a single ONNX model."""

from typing import Annotated, Any, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Path

from app.errors import register_error_handlers
from app.middleware import DeclaredBodyLimit, JsonByDefault
from app.model import MODEL_NAME, MODEL_VERSION, Model
from app.schemas import (
    N_FEATURES,
    ErrorResponse,
    InferenceRequest,
    InferenceResponse,
    ModelList,
    ModelMetadata,
    ModelReady,
    ResponseOutput,
    ServerLive,
    ServerMetadata,
)

SERVER_NAME = "california-housing-oip"
SERVER_VERSION = "1.0.0"
MAX_BODY_BYTES = 8 * 1024 * 1024

model = Model()  # loaded on import, so a worker that answers is a ready one

app = FastAPI(title=SERVER_NAME, version=SERVER_VERSION, description=__doc__)
app.add_middleware(JsonByDefault)
app.add_middleware(DeclaredBodyLimit, max_bytes=MAX_BODY_BYTES)
register_error_handlers(app)

ERRORS: dict[int | str, dict[str, Any]] = {"4XX": {"model": ErrorResponse, "description": "Client error"}}


def known_model(model_name: Annotated[Literal["california-housing"], Path()]) -> None:
    """Any other name fails validation, which errors.py turns into 404."""


def known_version(model_version: Annotated[Literal["1"], Path()]) -> None:
    """Any other version fails validation, which errors.py turns into 404."""


def model_route(method: str, suffix: str, **kwargs: Any):
    """Register a handler with and without the optional /versions/{model_version} part of the path."""
    base = "/v2/models/{model_name}"

    def register(handler):
        for path, checks, postfix in (
            (f"{base}{suffix}", [known_model], ""),
            (f"{base}/versions/{{model_version}}{suffix}", [known_model, known_version], "_version"),
        ):
            app.add_api_route(
                path,
                handler,
                methods=[method],
                dependencies=[Depends(check) for check in checks],
                responses=ERRORS,
                operation_id=f"{handler.__name__}{postfix}",
                **kwargs,
            )
        return handler

    return register


@app.get("/v2")
@app.get("/v2/", include_in_schema=False)
async def server_metadata() -> ServerMetadata:
    return ServerMetadata(name=SERVER_NAME, version=SERVER_VERSION, extensions=[])


@app.get("/v2/health/live")
async def server_live() -> ServerLive:
    return ServerLive(live=True)


@app.get("/v2/health/ready")
async def server_ready() -> ServerLive:
    # The protocol names this field "live" for the ready endpoint too.
    return ServerLive(live=True)


@app.get("/v2/models")
async def list_models() -> ModelList:
    """Not part of the protocol. KServe has it, and it lets a client discover the model name."""
    return ModelList(models=[MODEL_NAME])


@model_route("GET", "")
async def model_metadata() -> ModelMetadata:
    return ModelMetadata(
        name=MODEL_NAME,
        versions=[MODEL_VERSION],
        platform="onnx_onnxv1",
        inputs=[model.input],
        outputs=[model.output],
        properties=model.properties,
    )


@model_route("GET", "/ready")
async def model_ready() -> ModelReady:
    return ModelReady(name=MODEL_NAME, ready=True)


# Inference takes a fraction of a millisecond, so it runs in the event loop without a thread pool.
@model_route("POST", "/infer", response_model_exclude_none=True, max_body_size=MAX_BODY_BYTES)
async def infer(request: InferenceRequest) -> InferenceResponse:
    tensor = request.inputs[0]
    batch = np.asarray(tensor.data, dtype=np.float32)
    rows = tensor.shape[0]
    if batch.size != rows * N_FEATURES:
        raise HTTPException(
            400, f"data has {batch.size} values, shape {list(tensor.shape)} needs {rows * N_FEATURES}"
        )

    result = model.predict(batch.reshape(rows, N_FEATURES))
    return InferenceResponse(
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        id=request.id,
        outputs=[
            ResponseOutput(
                name=model.output["name"],
                shape=list(result.shape),
                datatype=model.output["datatype"],
                data=result.ravel().tolist(),
            )
        ],
    )
