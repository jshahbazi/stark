"""Validation and normalization for the small OpenAI-compatible API."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .api_tools import normalize_calls, normalize_tool_options, validate_history
from .local_api import APIError
from .media import MediaError, parse_image_url
from .resource_budget import INPUT_BYTES

_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_FIELDS = {
    "model",
    "messages",
    "stream",
    "stream_options",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "stop",
    "n",
    "presence_penalty",
    "frequency_penalty",
    "logprobs",
    "top_logprobs",
    "response_format",
    "user",
    "metadata",
    "mtp",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "store",
    "thinking",
    "reasoning_effort",
}


def _bad(message: str, code: str = "invalid_request") -> APIError:
    return APIError(400, message, code)


def _finite_number(value: Any, message: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _bad(message)
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise _bad(message) from None
    if not math.isfinite(number):
        raise _bad(message)
    return number


def _text(value: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise _bad("Message content must contain valid Unicode.") from None
    return value


def _content(value: Any, images: list | None = None, *, preserve_text_parts: bool = False) -> str | list[dict]:
    if isinstance(value, str):
        return _text(value)
    if not isinstance(value, list):
        raise _bad("Message content must be text or supported content parts.")
    pieces = []
    image_parts = False
    for part in value:
        if not isinstance(part, dict):
            raise _bad("Message content parts must be supported objects.")
        if part.get("type") == "text" and set(part) == {"type", "text"} and isinstance(part["text"], str):
            pieces.append({"type": "text", "text": _text(part["text"])})
        elif part.get("type") == "image_url" and set(part) == {"type", "image_url"}:
            if images is None:
                raise _bad("The loaded model does not support image requests.", "images_unsupported")
            if images:
                raise _bad("Only one image per request is supported.", "too_many_images")
            try:
                image = parse_image_url(part["image_url"])
            except MediaError as error:
                raise APIError(error.status, str(error), error.code) from None
            images.append(image)
            pieces.append({"type": "image"})
            image_parts = True
        else:
            raise _bad("Unsupported message content part.", "unsupported_parameter")
    return pieces if image_parts or preserve_text_parts else "".join(part["text"] for part in pieces)


def _messages(value: Any, images: list | None = None, *, preserve_text_parts: bool = False) -> list[dict]:
    if not isinstance(value, list) or not value:
        raise _bad("messages must be a non-empty array.")
    result = []
    for message in value:
        if not isinstance(message, dict) or "role" not in message:
            raise _bad("Each message requires a role.")
        if set(message) - {"role", "content", "name", "reasoning_content", "tool_calls", "tool_call_id"}:
            raise _bad("Unsupported message fields.", "unsupported_parameter")
        role = message["role"]
        if role == "developer":
            role = "system"
        if not isinstance(role, str) or role not in {"system", "user", "assistant", "tool"}:
            raise _bad("Unsupported message role.", "unsupported_parameter")
        if "name" in message and (
            not isinstance(message["name"], str) or len(message["name"]) > 64 or not _NAME.fullmatch(message["name"])
        ):
            raise _bad("Message name must be an ASCII identifier of at most 64 characters.")
        calls = None
        if "tool_calls" in message:
            if role != "assistant":
                raise _bad("tool_calls is supported only on assistant messages.")
            calls = normalize_calls(message["tool_calls"])
        content = message.get("content")
        if content is None and calls:
            content = None
        elif "content" not in message:
            raise _bad("Messages require content unless an assistant supplies tool_calls.")
        else:
            content = _content(content, images if role == "user" else None, preserve_text_parts=preserve_text_parts)
        normalized = {"role": role, "content": content}
        if calls:
            normalized["tool_calls"] = calls
        if role == "tool":
            identifier = message.get("tool_call_id")
            if not isinstance(identifier, str) or not 1 <= len(identifier) <= 128:
                raise _bad("Tool results require a bounded tool_call_id.")
            normalized["tool_call_id"] = identifier
        elif "tool_call_id" in message:
            raise _bad("tool_call_id is supported only on tool-result messages.")
        if "reasoning_content" in message:
            reasoning = message["reasoning_content"]
            if role != "assistant" or not isinstance(reasoning, str):
                raise _bad("reasoning_content must be text on an assistant message.", "unsupported_parameter")
            # Some clients replay this text field even when empty. Preserve it
            # for templates that consume assistant reasoning in the history.
            normalized["reasoning_content"] = _content(reasoning)
        result.append(normalized)
    return result


def parse_chat_request(
    payload: Any,
    max_output: int,
    vocab_size: int,
    *,
    clamp_output_limit: bool = False,
    allow_images: bool = False,
    allow_tools: bool = False,
    preserve_text_parts: bool = False,
) -> dict[str, Any]:
    """Normalize content without exposing image bytes to templates or worker JSON."""
    if not isinstance(payload, dict):
        raise _bad("Request body must be an object.")
    unknown = set(payload) - _FIELDS
    if unknown:
        raise _bad("Unsupported request fields.", "unsupported_parameter")
    if payload.get("store") is not None and payload["store"] is not False:
        raise _bad("Stark does not store completions. Use store=false or omit it.", "unsupported_parameter")
    model = payload.get("model")
    if model is not None and (not isinstance(model, str) or not model):
        raise _bad("model must be a non-empty string.")
    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise _bad("stream must be a boolean.")
    if "mtp" in payload and type(payload["mtp"]) is not bool:
        raise _bad("mtp must be a boolean.")
    if "thinking" in payload and type(payload["thinking"]) is not bool:
        raise _bad("thinking must be a boolean.")
    if "reasoning_effort" in payload and (
        not isinstance(payload["reasoning_effort"], str) or payload["reasoning_effort"] not in {"low", "high", "max"}
    ):
        raise _bad("reasoning_effort must be low, high or max.")
    options = payload.get("stream_options")
    if options is not None and (
        not stream
        or not isinstance(options, dict)
        or set(options) - {"include_usage"}
        or not isinstance(options.get("include_usage", False), bool)
    ):
        raise _bad("stream_options supports only include_usage for streaming requests.")
    n = payload.get("n", 1)
    if n is not None and (not isinstance(n, int) or isinstance(n, bool) or n != 1):
        raise _bad("Only n=1 is supported.", "unsupported_parameter")
    aliases = [payload.get("max_tokens"), payload.get("max_completion_tokens")]
    if aliases[0] is not None and aliases[1] is not None:
        raise _bad("Choose one output token limit.")
    maximum = next((x for x in aliases if x is not None), None)
    if maximum is not None:
        if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 1:
            raise _bad("Output token limit is outside the loaded model limit.")
        if maximum > max_output:
            if (
                clamp_output_limit
                and maximum <= 0xFFFFFFFF
                and type(max_output) is int
                and 1 <= max_output <= 0xFFFFFFFF
            ):
                maximum = max_output
            else:
                raise _bad("Output token limit is outside the loaded model limit.")
    temperature = payload.get("temperature", 0)
    if temperature is None:
        temperature = 0
    temperature = _finite_number(temperature, "temperature must be finite.")
    if not 0 <= temperature <= 2:
        raise _bad("temperature must be between 0 and 2.")
    top_p = payload.get("top_p")
    if top_p is not None:
        top_p = _finite_number(top_p, "top_p must be finite.")
        if not 0 < top_p <= 1:
            raise _bad("top_p must be greater than 0 and at most 1.")
    seed = payload.get("seed", 0)
    top_k = payload.get("top_k")
    if top_k is not None and (type(top_k) is not int or top_k < 1 or (vocab_size > 0 and top_k > vocab_size)):
        raise _bad("top_k must be a positive vocabulary-bounded integer.")
    min_p = payload.get("min_p")
    if min_p is not None:
        min_p = _finite_number(min_p, "min_p must be finite.")
        if not 0 <= min_p <= 1:
            raise _bad("min_p must be between 0 and 1.")
    if seed is None:
        seed = 0
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**64 - 1:
        raise _bad("seed must be an unsigned 64-bit integer.")
    for key in ("presence_penalty", "frequency_penalty"):
        value = payload.get(key, 0)
        if value is not None and _finite_number(value, f"{key} must be zero.") != 0:
            raise _bad(f"{key} must be zero.", "unsupported_parameter")
    if payload.get("logprobs") not in (None, False):
        raise _bad("logprobs is not supported.", "unsupported_parameter")
    if payload.get("top_logprobs") not in (None, 0):
        raise _bad("top_logprobs is not supported.", "unsupported_parameter")
    response_format = payload.get("response_format")
    if response_format is not None and response_format != {"type": "text"}:
        raise _bad("Only response_format type text is supported.", "unsupported_parameter")
    user = payload.get("user")
    if user is not None and (not isinstance(user, str) or len(user) > 256):
        raise _bad("user must be a string of at most 256 characters.")
    metadata = payload.get("metadata")
    if metadata is not None:
        try:
            valid = (
                isinstance(metadata, dict)
                and len(metadata) <= 64
                and len(json.dumps(metadata, ensure_ascii=False, allow_nan=False)) <= 16384
            )
        except (TypeError, ValueError, RecursionError):
            valid = False
        if not valid:
            raise _bad("metadata must be a bounded object.")
    stop = payload.get("stop", [])
    if stop is None:
        stop = []
    if isinstance(stop, str):
        stop = [stop]
    if (
        not isinstance(stop, list)
        or len(stop) > 4
        or any(not isinstance(item, str) or not item or len(item) > 1024 for item in stop)
    ):
        raise _bad("stop must contain at most four non-empty strings of at most 1024 characters.")
    images = [] if allow_images else None
    messages = _messages(payload.get("messages"), images, preserve_text_parts=preserve_text_parts)
    tool_options = normalize_tool_options(payload)
    has_tool_history = validate_history(messages)
    if not allow_tools and (tool_options["tools"] or has_tool_history):
        raise _bad("The loaded model and chat template are not qualified for tool use.", "tools_unsupported")
    if images and (tool_options["tools"] or has_tool_history):
        raise _bad("Image input and tool use cannot be combined.", "unsupported_parameter")
    text_bytes = sum(
        len(message["content"].encode("utf-8"))
        if isinstance(message["content"], str)
        else sum(len(part.get("text", "").encode("utf-8")) for part in (message["content"] or []))
        for message in messages
    ) + sum(len(message.get("reasoning_content", "").encode("utf-8")) for message in messages)
    if text_bytes > INPUT_BYTES:
        raise APIError(413, "Message text exceeds the request limit.", "text_too_large")
    for item in stop:
        _content(item)
    sampling = {"mode": "greedy"}
    if temperature > 0:
        sampling = {"mode": "stochastic", "temperature": temperature}
        if top_p is not None:
            sampling["top_p"] = top_p
        if top_k is not None:
            sampling["top_k"] = top_k
        if min_p is not None:
            sampling["min_p"] = min_p
    return {
        "model": model,
        "messages": messages,
        "maximum": maximum,
        "sampling": sampling,
        "seed": seed,
        "stop": stop,
        "image": images[0] if images else None,
        "mtp": payload.get("mtp"),
        "thinking": payload.get("thinking", False),
        "reasoning_effort": payload.get("reasoning_effort"),
        "has_tool_history": has_tool_history,
        **tool_options,
    }
