"""Every failure leaves the service as {"error": "..."}, the error object of the protocol."""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

logger = logging.getLogger("uvicorn.error")


def error_response(status: int, message: str, headers: dict | None = None) -> JSONResponse:
    # The message may quote client input, and lone surrogates in it cannot be encoded as UTF-8.
    message = message.encode("utf-8", "replace").decode()
    return JSONResponse({"error": message}, status_code=status, headers=headers)


async def on_http_error(_: Request, exc: HTTPException) -> JSONResponse:
    return error_response(exc.status_code, str(exc.detail), exc.headers)


async def on_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    # One bad value can yield an error per array item, so only the first one is reported.
    first = exc.errors()[0]
    if first["loc"][0] == "path":
        return error_response(404, f"unknown {first['loc'][-1]}")
    location = ".".join(str(part) for part in first["loc"])
    return error_response(400, f"{location}: {first['msg']}")


async def on_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
    logger.error("unhandled error", exc_info=exc)
    return error_response(500, "internal server error")


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(HTTPException, on_http_error)
    app.add_exception_handler(RequestValidationError, on_validation_error)
    app.add_exception_handler(Exception, on_unexpected_error)
