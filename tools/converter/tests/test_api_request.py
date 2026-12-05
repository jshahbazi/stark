import pytest

from stark_convert.api_request import parse_chat_request
from stark_convert.local_api import APIError


def parse(**kwargs):
    payload = {"messages": [{"role": "user", "content": "hi"}]}
    payload.update(kwargs)
    return parse_chat_request(payload, 512, 32000)


def test_normalizes_messages_and_defaults():
    result = parse(
        messages=[
            {"role": "developer", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "assistant", "content": ""},
        ]
    )
    assert result["messages"] == [{"role": "system", "content": "ab"}, {"role": "assistant", "content": ""}]
    assert result["sampling"] == {"mode": "greedy"}
    assert result["mtp"] is None
    assert result["maximum"] is None


@pytest.mark.parametrize("enabled", [True, False])
def test_mtp_boolean_override_is_preserved(enabled):
    assert parse(mtp=enabled)["mtp"] is enabled


@pytest.mark.parametrize("enabled", [True, False])
def test_thinking_boolean_is_preserved(enabled):
    assert parse(thinking=enabled)["thinking"] is enabled


@pytest.mark.parametrize("value", [None, 0, 1, "true", [], {}])
def test_thinking_requires_an_explicit_boolean(value):
    with pytest.raises(APIError):
        parse(thinking=value)


@pytest.mark.parametrize("value", ["low", "high", "max"])
def test_reasoning_effort_is_preserved(value):
    assert parse(reasoning_effort=value)["reasoning_effort"] == value


@pytest.mark.parametrize("value", [None, 0, 1, True, "medium", "none", [], {}])
def test_reasoning_effort_rejects_unknown_or_nontext_values(value):
    with pytest.raises(APIError):
        parse(reasoning_effort=value)


@pytest.mark.parametrize("value", [None, 0, 1, "true", [], {}])
def test_mtp_override_requires_an_explicit_boolean(value):
    with pytest.raises(APIError) as error:
        parse(mtp=value)
    assert error.value.status == 400
    assert error.value.code == "invalid_request"


@pytest.mark.parametrize("reasoning", ["", "synthetic reasoning"])
def test_assistant_reasoning_content_in_multiturn_history(reasoning):
    messages = [
        {"role": "user", "content": "first synthetic turn"},
        {"role": "assistant", "content": "synthetic reply", "reasoning_content": reasoning},
        {"role": "user", "content": "second synthetic turn"},
    ]
    assert parse(messages=messages)["messages"] == messages


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "content": "x", "reasoning_content": ""},
        {"role": "system", "content": "x", "reasoning_content": ""},
        {"role": "developer", "content": "x", "reasoning_content": ""},
        {"role": "assistant", "content": "x", "reasoning_content": None},
        {"role": "assistant", "content": "x", "reasoning_content": []},
        {"role": "assistant", "content": "x", "reasoning_content": {}},
        {"role": "assistant", "content": "x", "reasoning_content": 1},
        {"role": "assistant", "content": "x", "reasoning_content": "\ud800"},
        {"role": "assistant", "content": "x", "reasoning_details": []},
        {"role": "assistant", "content": "x", "reasoning": ""},
        {"role": "assistant", "content": "x", "tool_calls": []},
        {"role": "assistant", "content": "x", "function_call": None},
        {"role": "tool", "content": "x", "tool_call_id": "synthetic"},
    ],
)
def test_reasoning_compatibility_preserves_unsupported_message_rejections(message):
    with pytest.raises(APIError) as error:
        parse(messages=[message])
    assert error.value.status == 400


def test_stochastic_and_aliases():
    result = parse(max_completion_tokens=12, temperature=0.7, top_p=0.8, seed=4, stop=["END"])
    assert result["maximum"] == 12
    assert result["sampling"] == {"mode": "stochastic", "temperature": 0.7, "top_p": 0.8}
    assert result["seed"] == 4 and result["stop"] == ["END"]


def test_managed_output_clamp_is_opt_in_and_uses_the_advertised_limit():
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32000}
    with pytest.raises(APIError):
        parse_chat_request(payload, 512, 32000)
    managed = parse_chat_request(payload, 512, 32000, clamp_output_limit=True)
    assert managed["maximum"] == 512


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "32000", 0x100000000])
def test_managed_output_clamp_preserves_invalid_limit_rejection(value):
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": value}
    with pytest.raises(APIError):
        parse_chat_request(payload, 512, 32000, clamp_output_limit=True)


def test_managed_output_clamp_preserves_alias_conflict():
    payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 32000,
        "max_completion_tokens": 64,
    }
    with pytest.raises(APIError):
        parse_chat_request(payload, 512, 32000, clamp_output_limit=True)


@pytest.mark.parametrize(
    "payload",
    [
        {"messages": [{"role": "user", "content": "x"}], "n": 2},
        {"messages": [{"role": "user", "content": "x"}], "temperature": 3},
        {"messages": [{"role": "user", "content": "x"}], "max_tokens": 2, "max_completion_tokens": 2},
        {"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "json_object"}},
    ],
)
def test_rejects_unsupported_values(payload):
    with pytest.raises(APIError) as error:
        parse_chat_request(payload, 512, 32000)
    assert error.value.status == 400


def test_accepts_neutral_compatibility_flags():
    result = parse(
        logprobs=False,
        top_logprobs=0,
        presence_penalty=0,
        frequency_penalty=None,
        user="u",
        metadata={"x": 1},
    )
    assert result["maximum"] is None


@pytest.mark.parametrize("store", [False, None])
def test_nonstoring_clients_have_identical_request_semantics(store):
    assert parse(store=store) == parse()


@pytest.mark.parametrize("store", [True, 0, "false", [], {}])
def test_storage_requests_or_non_boolean_flags_are_rejected(store):
    with pytest.raises(APIError) as error:
        parse(store=store)
    assert error.value.status == 400 and error.value.code == "unsupported_parameter"
    assert "does not store completions" in error.value.message


@pytest.mark.parametrize(
    "extra",
    [
        {"messages": [{"role": [], "content": "x"}]},
        {"temperature": 10**500},
        {"top_p": float("nan")},
        {"min_p": -0.1},
        {"top_k": 0},
        {"top_k": 50000},
        {"stop": [""]},
        {"stream_options": {"include_usage": True}},
        {"metadata": {"invalid": float("inf")}},
    ],
)
def test_malformed_fields_are_precise_client_errors(extra):
    with pytest.raises(APIError) as error:
        parse(**extra)
    assert error.value.status == 400


def test_native_sampling_extensions_and_full_reply_limit():
    request = parse_chat_request(
        {
            "messages": [{"role": "user", "content": "x"}],
            "temperature": 1,
            "top_k": 20,
            "min_p": 0.05,
            "max_tokens": 2048,
        },
        4096,
        32000,
    )
    assert request["maximum"] == 2048
    assert request["sampling"] == {"mode": "stochastic", "temperature": 1, "top_k": 20, "min_p": 0.05}


def test_invalid_unicode_is_rejected_before_worker_dispatch():
    with pytest.raises(APIError):
        parse(messages=[{"role": "user", "content": "\ud800"}])
    with pytest.raises(APIError):
        parse(stop="\ud800")
