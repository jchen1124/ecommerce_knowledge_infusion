"""Parse and validate model outputs for attribute extraction."""

import json
from dataclasses import asdict, dataclass


SIMPLE_FIELDS = ("attribute", "value", "source")
SEMI_DEEP_FIELDS = (
    "attribute",
    "expected_type",
    "evidence",
    "raw_value",
    "normalization_rule",
    "value",
    "source",
)


class OutputParseError(ValueError):
    """Raised when a model response is not valid experiment output."""


@dataclass(frozen=True)
class ParseResult:
    valid: bool
    prediction: dict | None
    error: str | None

    def to_dict(self):
        return asdict(self)


def strip_code_fence(text):
    """Allow a single JSON Markdown fence while rejecting other commentary."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()
    if lines and lines[0].strip().lower() in {"```", "```json"}:
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def decode_first_json_value(text):
    """Decode one JSON value and require it to consume the full response."""
    cleaned = strip_code_fence(text)
    decoder = json.JSONDecoder()

    try:
        value, end = decoder.raw_decode(cleaned)
    except json.JSONDecodeError as error:
        raise OutputParseError(f"Invalid JSON: {error.msg}") from error

    trailing = cleaned[end:].strip()

    # Extra prose is a format failure even when a valid object appears first.
    if trailing:
        raise OutputParseError("Response contains text after the JSON object")
    return value


def normalize_scalar(value):
    """Convert JSON scalar fields to the string format used by evaluation."""
    if value is None:
        return "None"
    if isinstance(value, (str, int, float, bool)):
        return str(value).strip()
    raise OutputParseError("Output fields must contain scalar values")


def parse_prediction(text, condition="baseline"):
    """Validate the response against the schema for its experiment condition."""
    value = decode_first_json_value(text)
    if not isinstance(value, dict):
        raise OutputParseError("Top-level output must be one JSON object")

    # The semi-deep condition must actually expose its intermediate structure;
    # otherwise it has collapsed into the shallow condition.
    required_fields = SEMI_DEEP_FIELDS if condition == "semi_deep" else SIMPLE_FIELDS
    missing_fields = [field for field in required_fields if field not in value]
    if missing_fields:
        raise OutputParseError(f"Missing required fields: {missing_fields}")

    prediction = {
        field: normalize_scalar(value[field]) for field in required_fields
    }
    if not prediction["attribute"]:
        raise OutputParseError("The attribute field cannot be empty")
    if not prediction["value"]:
        prediction["value"] = "None"
    if not prediction["source"]:
        prediction["source"] = "None"
    return prediction


def safe_parse_prediction(text, condition="baseline"):
    """Return a serializable result instead of stopping an inference run."""
    try:
        prediction = parse_prediction(text, condition=condition)
        return ParseResult(valid=True, prediction=prediction, error=None)
    except (OutputParseError, TypeError) as error:
        return ParseResult(valid=False, prediction=None, error=str(error))
