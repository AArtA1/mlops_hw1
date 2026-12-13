"""Request and response bodies of the Open Inference Protocol, narrowed to this model's signature.

Every limit is part of the types, so /openapi.json describes exactly what the service accepts. The one
rule JSON Schema cannot express is that `data` must hold as many numbers as `shape` promises.
"""

from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
)

N_FEATURES = 8
MAX_BATCH = 10_000
FP32_MAX = 3.4028235e38  # the usual decimal form of the largest FP32, still finite after conversion

Number = Annotated[StrictFloat, Field(ge=-FP32_MAX, le=FP32_MAX, allow_inf_nan=False)]
Row = Annotated[list[Number], Field(min_length=N_FEATURES, max_length=N_FEATURES)]
FlatData = Annotated[list[Number], Field(min_length=N_FEATURES, max_length=N_FEATURES * MAX_BATCH)]
NestedData = Annotated[list[Row], Field(min_length=1, max_length=MAX_BATCH)]


def _encodable(value: str) -> str:
    try:
        value.encode()
    except UnicodeEncodeError:
        raise ValueError("must be valid Unicode") from None
    return value


# The id is echoed back, and JSON may smuggle in lone surrogates that a response cannot carry.
RequestId = Annotated[StrictStr, AfterValidator(_encodable)]
Parameters = dict[str, StrictBool | StrictInt | StrictFloat | StrictStr]

EXAMPLE = {
    "id": "42",
    "inputs": [
        {
            "name": "input",
            "shape": [1, 8],
            "datatype": "FP32",
            "data": [4.445, 52, 5.5346, 1.1509, 742, 2.3333, 37.77, -122.43],
        }
    ],
}


class RequestInput(BaseModel):
    name: Literal["input"]
    shape: tuple[Annotated[StrictInt, Field(ge=1, le=MAX_BATCH)], Literal[8]]
    datatype: Literal["FP32"]
    parameters: Parameters | None = None
    data: FlatData | NestedData = Field(description="Row-major values, flat or as a list of rows.")


Int64 = Annotated[StrictInt, Field(ge=-(2**63), le=2**63 - 1)]
FlatIds = Annotated[list[Int64], Field(min_length=1, max_length=MAX_BATCH)]
NestedIds = Annotated[list[Annotated[list[Int64], Field(min_length=1, max_length=1)]], Field(min_length=1)]


class DistrictInput(BaseModel):
    """Features are looked up in the feature store by district id."""

    name: Literal["district_id"]
    shape: tuple[Annotated[StrictInt, Field(ge=1, le=MAX_BATCH)], Literal[1]]
    datatype: Literal["INT64"]
    parameters: Parameters | None = None
    data: FlatIds | NestedIds


class RequestOutput(BaseModel):
    name: Literal["med_house_val"]
    parameters: Parameters | None = None


class InferenceRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE]})

    id: RequestId | None = None
    parameters: Parameters | None = None
    inputs: list[RequestInput] = Field(min_length=1, max_length=1)
    outputs: list[RequestOutput] | None = Field(default=None, max_length=1)


class FeatureStoreRequest(InferenceRequest):
    """The request body when a feature store is configured: raw features or district ids."""

    inputs: list[Annotated[RequestInput | DistrictInput, Field(discriminator="name")]] = Field(
        min_length=1, max_length=1
    )


class ResponseOutput(BaseModel):
    name: str
    shape: list[int]
    datatype: str
    data: list[float]


class InferenceResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    id: str | None = None
    outputs: list[ResponseOutput]


class MetadataTensor(BaseModel):
    name: str
    datatype: str
    shape: list[int]


class ModelMetadata(BaseModel):
    name: str
    versions: list[str]
    platform: str
    inputs: list[MetadataTensor]
    outputs: list[MetadataTensor]
    properties: dict[str, str]


class ModelList(BaseModel):
    models: list[str]


class ModelReady(BaseModel):
    name: str
    ready: bool


class ServerLive(BaseModel):
    live: bool


class ServerMetadata(BaseModel):
    name: str
    version: str
    extensions: list[str]


class ErrorResponse(BaseModel):
    error: str
