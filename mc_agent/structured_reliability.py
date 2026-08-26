"""Bounded diagnostics for structured-generation attempts."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

from pydantic import ValidationError

from mc_agent.structured_actions import ActionCommand, StructuredDecision


EXCEPTION_MESSAGE_LIMIT = 1024
CONTENT_PREVIEW_LIMIT = 2048
ERROR_BODY_PREVIEW_LIMIT = 2048
VALIDATION_ERROR_LIMIT = 20


@dataclass(frozen=True)
class StructuredParseFailure(Exception):
    stage: str
    kind: str
    original: BaseException

    def __str__(self) -> str:
        return str(self.original)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def schema_sha256(response_format: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        response_format,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256_text(encoded)


def sanitize_endpoint(endpoint: str | None) -> str | None:
    if not endpoint:
        return None
    parsed = urlsplit(endpoint)
    hostname = parsed.hostname or ""
    if parsed.port is not None:
        hostname = f"{hostname}:{parsed.port}"
    return urlunsplit((parsed.scheme, hostname, parsed.path, "", ""))


_DATA_IMAGE = re.compile(
    r"data:image/[a-zA-Z0-9.+-]+;base64,[a-zA-Z0-9+/=_-]+",
    flags=re.IGNORECASE,
)
_BEARER = re.compile(r"\bBearer\s+[^\s,;]+", flags=re.IGNORECASE)
_OPENAI_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_URL = re.compile(r"https?://[^\s\]\[(){}<>\"']+", flags=re.IGNORECASE)


def bounded_sanitized_text(value: Any, limit: int) -> str:
    text = str(value)
    text = _DATA_IMAGE.sub("<redacted-data-image>", text)
    text = _BEARER.sub("Bearer <redacted>", text)
    text = _OPENAI_KEY.sub("<redacted-api-key>", text)
    text = _URL.sub(lambda match: sanitize_endpoint(match.group(0)) or "", text)
    return text[:limit]


def serialize_response_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content)


def parse_structured_response(
    response: Any,
) -> tuple[StructuredDecision, ActionCommand, str]:
    """Run the baseline parser/validator/converter with observable stages."""

    serialized = serialize_response_content(response)
    if isinstance(response, str):
        try:
            json.loads(response)
        except json.JSONDecodeError as error:
            raise StructuredParseFailure(
                stage="json_parse",
                kind="json_parse_error",
                original=error,
            ) from error
        try:
            # Keep model_validate_json so strict Pydantic JSON semantics remain
            # identical to the production baseline.
            decision = StructuredDecision.model_validate_json(response)
        except ValidationError as error:
            raise StructuredParseFailure(
                stage="schema_validation",
                kind="schema_validation_error",
                original=error,
            ) from error
    else:
        try:
            decision = StructuredDecision.model_validate(response)
        except ValidationError as error:
            raise StructuredParseFailure(
                stage="schema_validation",
                kind="schema_validation_error",
                original=error,
            ) from error

    try:
        command = ActionCommand.from_decision(decision)
    except Exception as error:
        raise StructuredParseFailure(
            stage="command_conversion",
            kind="command_conversion_error",
            original=error,
        ) from error
    return decision, command, serialized


def _exception_status(error: BaseException) -> int | None:
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _exception_request_id(error: BaseException) -> str | None:
    request_id = getattr(error, "request_id", None)
    return str(request_id) if request_id else None


def _error_body(error: BaseException) -> str | None:
    body = getattr(error, "body", None)
    if body is not None:
        if isinstance(body, str):
            return body
        try:
            return json.dumps(body, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(body)
    response = getattr(error, "response", None)
    text = getattr(response, "text", None)
    return str(text) if text else None


def classify_provider_exception(error: BaseException) -> str:
    name = error.__class__.__name__
    if isinstance(error, TimeoutError) or name in {
        "APITimeoutError",
        "ReadTimeout",
        "ConnectTimeout",
    }:
        return "provider_timeout"
    if isinstance(error, ConnectionError) or name in {
        "APIConnectionError",
        "ConnectError",
        "ConnectionError",
    }:
        return "provider_connection_error"

    status = _exception_status(error)
    body = (_error_body(error) or str(error)).lower()
    if status in {400, 422} and any(
        marker in body for marker in ("json_schema", "response_format", "schema")
    ):
        return "provider_schema_error"
    if status is not None and 400 <= status < 500:
        return "provider_http_4xx"
    if status is not None and 500 <= status < 600:
        return "provider_http_5xx"
    return "unknown_structured_error"


def validation_error_records(error: BaseException) -> list[dict[str, Any]]:
    if not isinstance(error, ValidationError):
        return []
    records = []
    for item in error.errors(include_url=False)[:VALIDATION_ERROR_LIMIT]:
        records.append(
            {
                "loc": [str(part) for part in item.get("loc", ())],
                "type": str(item.get("type", "")),
                "msg": bounded_sanitized_text(item.get("msg", ""), 512),
            }
        )
    return records


def attempt_record(
    *,
    attempt_index: int,
    outcome: str,
    model: str | None,
    endpoint: str | None,
    schema_hash: str,
    latency_seconds: float | None,
    provider_response: Any = None,
    error: BaseException | None = None,
    failure_stage: str | None = None,
    failure_kind: str | None = None,
    underlying_failure_kind: str | None = None,
) -> dict[str, Any]:
    content = getattr(provider_response, "content", None)
    body = _error_body(error) if error is not None else None
    diagnostic_error = (
        error.original if isinstance(error, StructuredParseFailure) else error
    )
    if isinstance(diagnostic_error, ValidationError):
        exception_message = "Structured response failed schema validation"
    elif diagnostic_error is not None:
        exception_message = bounded_sanitized_text(
            diagnostic_error, EXCEPTION_MESSAGE_LIMIT
        )
    else:
        exception_message = None
    record: dict[str, Any] = {
        "attempt_index": attempt_index,
        "outcome": outcome,
        "failure_stage": failure_stage,
        "failure_kind": failure_kind,
        "exception_class": (
            diagnostic_error.__class__.__name__
            if diagnostic_error is not None
            else None
        ),
        "exception_message": exception_message,
        "http_status": _exception_status(error) if error is not None else None,
        "request_id": (
            getattr(provider_response, "request_id", None)
            if provider_response is not None
            else _exception_request_id(error)
            if error is not None
            else None
        ),
        "response_id": (
            getattr(provider_response, "response_id", None)
            if provider_response is not None
            else None
        ),
        "finish_reason": (
            getattr(provider_response, "finish_reason", None)
            if provider_response is not None
            else None
        ),
        "latency_seconds": latency_seconds,
        "usage": (
            getattr(provider_response, "usage", None)
            if provider_response is not None
            else None
        ),
        "response_model": (
            getattr(provider_response, "model", None)
            if provider_response is not None
            else None
        ),
        "raw_content_preview": (
            bounded_sanitized_text(content, CONTENT_PREVIEW_LIMIT)
            if content is not None
            else None
        ),
        "raw_content_sha256": (
            sha256_text(serialize_response_content(content))
            if content is not None
            else None
        ),
        "provider_error_body_preview": (
            bounded_sanitized_text(body, ERROR_BODY_PREVIEW_LIMIT)
            if body is not None
            else None
        ),
        "provider_error_body_sha256": sha256_text(body) if body is not None else None,
        "validation_errors": (
            validation_error_records(diagnostic_error)
            if diagnostic_error is not None
            else []
        ),
        "model": model,
        "endpoint": sanitize_endpoint(endpoint),
        "schema_sha256": schema_hash,
    }
    if underlying_failure_kind is not None:
        record["underlying_failure_kind"] = underlying_failure_kind
    return record
