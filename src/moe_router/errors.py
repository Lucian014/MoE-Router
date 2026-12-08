"""Errors in OpenAI's format: {"error": {"message", "type", "param", "code"}}."""
from fastapi.responses import JSONResponse


class ApiError(Exception):
    """Raised anywhere in a request; the app turns it into openai_error()."""

    def __init__(self, status: int, message: str, type_: str = "invalid_request_error", code: str | None = None,
                 headers: dict | None = None):
        super().__init__(message)
        self.status, self.message, self.type, self.code, self.headers = status, message, type_, code, headers

    def response(self) -> JSONResponse:
        return openai_error(self.status, self.message, self.type, self.code, self.headers)


def openai_error(status: int, message: str, type_: str = "invalid_request_error", code: str | None = None,
                 headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": type_, "param": None, "code": code}},
                        status_code=status, headers=headers)
