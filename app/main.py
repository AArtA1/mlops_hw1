"""Open Inference Protocol (V2, REST) server for a single ONNX model."""

import asyncio
import contextlib
import logging
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Path

from app.config import Settings
from app.errors import register_error_handlers
from app.features import FeatureStore, FeatureStoreUnavailable, UnknownDistrict
from app.middleware import DeclaredBodyLimit, JsonByDefault
from app.model import MODEL_VERSION, Model, ModelLoader
from app.schemas import (
    DistrictInput,
    ErrorResponse,
    FeatureStoreRequest,
    InferenceRequest,
    InferenceResponse,
    ModelList,
    ModelMetadata,
    ModelReady,
    ResponseOutput,
    ServerLive,
    ServerMetadata,
)

logger = logging.getLogger("uvicorn.error")

SERVER_NAME = "california-housing-oip"
MAX_BODY_BYTES = 8 * 1024 * 1024
ERRORS: dict[int | str, dict[str, Any]] = {
    "4XX": {"model": ErrorResponse, "description": "Client error"},
    503: {"model": ErrorResponse, "description": "The model or the feature store is not available"},
}


def create_app(settings: Settings) -> FastAPI:
    loader = ModelLoader(settings.model_path)
    store = FeatureStore(settings.database) if settings.database else None

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        if store:
            await store.open()
        # A file that is already there is loaded before the port opens. Otherwise wait in the background.
        waiting = None if loader.try_load() else asyncio.create_task(loader.load_until_ready())
        yield
        if waiting:
            waiting.cancel()
        if store:
            await store.close()

    app = FastAPI(title=SERVER_NAME, version=settings.version, description=__doc__, lifespan=lifespan)
    app.add_middleware(JsonByDefault)
    app.add_middleware(DeclaredBodyLimit, max_bytes=MAX_BODY_BYTES)
    register_error_handlers(app)

    def loaded_model() -> Model:
        if loader.model is None:
            raise HTTPException(503, "the model is not loaded yet")
        return loader.model

    LoadedModel = Annotated[Model, Depends(loaded_model)]

    def known_model(model_name: Annotated[Literal[settings.model_name], Path()]) -> None:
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
        return ServerMetadata(name=SERVER_NAME, version=settings.version, extensions=[])

    @app.get("/v2/health/live")
    async def server_live() -> ServerLive:
        return ServerLive(live=True)

    @app.get("/v2/health/ready", responses={503: ERRORS[503]})
    async def server_ready(_: LoadedModel) -> ServerLive:
        # The protocol names this field "live" for the ready endpoint too.
        return ServerLive(live=True)

    @app.get("/v2/models")
    async def list_models() -> ModelList:
        """Not part of the protocol. KServe has it, and it lets a client discover the model name."""
        return ModelList(models=[settings.model_name])

    @model_route("GET", "")
    async def model_metadata(model: LoadedModel) -> ModelMetadata:
        properties = model.properties | {"image_version": settings.version}
        if store:
            properties["feature_store_input"] = "district_id INT64 [-1, 1], replaces the input tensor"
        return ModelMetadata(
            name=settings.model_name,
            versions=[MODEL_VERSION],
            platform="onnx_onnxv1",
            inputs=[model.input],
            outputs=[model.output],
            properties=properties,
        )

    @model_route("GET", "/ready")
    async def model_ready(_: LoadedModel) -> ModelReady:
        return ModelReady(name=settings.model_name, ready=True)

    async def look_up(district_ids: list[int]) -> np.ndarray:
        try:
            return await store.fetch(district_ids)
        except UnknownDistrict as exc:
            raise HTTPException(400, str(exc)) from None
        except FeatureStoreUnavailable as exc:
            logger.warning("feature store: %s", exc)  # details may name hosts and users, keep them in the log
            raise HTTPException(503, "the feature store is not available") from None

    # Without a feature store district ids are not part of the accepted body, nor of /openapi.json.
    Body = FeatureStoreRequest if store else InferenceRequest

    # Inference takes a fraction of a millisecond, so it runs in the event loop without a thread pool.
    @model_route("POST", "/infer", response_model_exclude_none=True, max_body_size=MAX_BODY_BYTES)
    async def infer(request: Body, model: LoadedModel) -> InferenceResponse:
        tensor = request.inputs[0]
        rows, width = tensor.shape
        is_lookup = isinstance(tensor, DistrictInput)
        batch = np.asarray(tensor.data, dtype=np.int64 if is_lookup else np.float32)
        if batch.size != rows * width:
            raise HTTPException(
                400, f"data has {batch.size} values, shape {[rows, width]} needs {rows * width}"
            )

        features = await look_up(batch.ravel().tolist()) if is_lookup else batch.reshape(rows, width)
        result = model.predict(features)
        return InferenceResponse(
            model_name=settings.model_name,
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

    return app


app = create_app(Settings.from_env())
