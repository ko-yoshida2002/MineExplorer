from __future__ import annotations

import unittest

from pydantic import ValidationError

from mc_agent.structured_reliability import (
    attempt_record,
    bounded_sanitized_text,
    classify_provider_exception,
    parse_structured_response,
    sanitize_endpoint,
)


class _StatusError(Exception):
    def __init__(self, status_code, body, request_id="req-error"):
        super().__init__(f"status={status_code} body={body}")
        self.status_code = status_code
        self.body = body
        self.request_id = request_id


class APIConnectionError(Exception):
    pass


class APITimeoutError(Exception):
    pass


class StructuredReliabilityTests(unittest.TestCase):
    def test_provider_failure_taxonomy(self):
        cases = (
            (APIConnectionError("down"), "provider_connection_error"),
            (APITimeoutError("slow"), "provider_timeout"),
            (_StatusError(400, "bad input"), "provider_http_4xx"),
            (_StatusError(422, "invalid json_schema"), "provider_schema_error"),
            (_StatusError(429, "rate limited"), "provider_http_4xx"),
            (_StatusError(503, "unavailable"), "provider_http_5xx"),
            (RuntimeError("other"), "unknown_structured_error"),
        )
        for error, expected in cases:
            with self.subTest(error=error):
                self.assertEqual(classify_provider_exception(error), expected)

    def test_parser_separates_json_and_schema_validation(self):
        with self.assertRaises(Exception) as malformed:
            parse_structured_response("not-json")
        self.assertEqual(malformed.exception.stage, "json_parse")
        self.assertEqual(malformed.exception.kind, "json_parse_error")

        with self.assertRaises(Exception) as invalid:
            parse_structured_response("{}")
        self.assertEqual(invalid.exception.stage, "schema_validation")
        self.assertEqual(invalid.exception.kind, "schema_validation_error")
        self.assertIsInstance(invalid.exception.original, ValidationError)

    def test_preview_and_endpoint_are_bounded_and_sanitized(self):
        secret = "sk-abcdefghijklmnop"
        image = "data:image/png;base64," + "A" * 5000
        preview = bounded_sanitized_text(
            f"Authorization: Bearer token123 {secret} {image}", 200
        )

        self.assertLessEqual(len(preview), 200)
        self.assertNotIn("token123", preview)
        self.assertNotIn(secret, preview)
        self.assertNotIn("AAAA", preview)
        self.assertEqual(
            sanitize_endpoint("http://user:pass@host:8000/v1?token=secret#fragment"),
            "http://host:8000/v1",
        )

    def test_attempt_record_bounds_error_body_and_validation_details(self):
        error = _StatusError(
            422,
            "data:image/png;base64," + "A" * 5000,
        )
        record = attempt_record(
            attempt_index=1,
            outcome="failure",
            model="model",
            endpoint="http://user:password@host/v1?key=secret",
            schema_hash="a" * 64,
            latency_seconds=1.5,
            error=error,
            failure_stage="provider_request",
            failure_kind="provider_schema_error",
        )

        self.assertEqual(record["http_status"], 422)
        self.assertEqual(record["request_id"], "req-error")
        self.assertEqual(record["endpoint"], "http://host/v1")
        self.assertLessEqual(len(record["provider_error_body_preview"]), 2048)
        self.assertNotIn("AAAA", record["provider_error_body_preview"])
        self.assertEqual(len(record["provider_error_body_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
