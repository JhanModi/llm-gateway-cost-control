"""Consistent OpenAI-style error responses."""

from __future__ import annotations

from fastapi.responses import JSONResponse


class GatewayError(Exception):
    """An error that should be returned to the client in OpenAI error format."""

    def __init__(
        self,
        status_code: int,
        message: str,
        type_: str,
        code: str,
        param: str | None = None,
        headers: dict[str, str] | None = None,
        provider: str | None = None,
    ) -> None:
        super().__init__(message)
        # The provider that produced this response, if any (for x-gateway-provider).
        self.provider = provider
        self.status_code = status_code
        self.message = message
        self.type = type_
        self.code = code
        self.param = param
        self.headers = headers or {}


def error_body(message: str, type_: str, code: str, param: str | None = None) -> dict:
    return {"error": {"message": message, "type": type_, "param": param, "code": code}}


def error_response(err: GatewayError) -> JSONResponse:
    return JSONResponse(
        status_code=err.status_code,
        content=error_body(err.message, err.type, err.code, err.param),
        headers=err.headers,
    )


def invalid_request(message: str, code: str, param: str | None = None) -> GatewayError:
    return GatewayError(400, message, "invalid_request_error", code, param)


def internal_error() -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content=error_body(
            "The gateway encountered an internal error.", "internal_error", "internal_error"
        ),
    )
