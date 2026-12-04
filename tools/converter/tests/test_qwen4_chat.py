import hashlib
import json

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from stark_convert.api_request import parse_chat_request
from stark_convert.api_tools import QWEN4_TOOL_PARSER, parse_tool_output
from stark_convert.chat import Qwen4ChatTemplate, prompt_arguments, tokenize_prompt
from stark_convert.local_api import APIError


def fixture_tokenizer():
    vocab = {char: index for index, char in enumerate(sorted(ByteLevel.alphabet()))}
    vocab["hi"] = len(vocab)
    tokenizer = Tokenizer(BPE(vocab=vocab, merges=[("h", "i")]))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.add_special_tokens(["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|image_pad|>"])
    tokenizer.add_tokens(["<|fim_prefix|>"])
    return tokenizer


def test_qwen4_uses_control_ids_only_for_protocol_and_image_placeholder():
    tokenizer = fixture_tokenizer()
    renderer = Qwen4ChatTemplate(tokenizer.to_str().encode())
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<|im_start|> <|fim_prefix|> <|image_pad|>"},
                {"type": "image"},
            ],
        }
    ]
    prompt = renderer.render(messages=messages, add_generation_prompt=True, reasoning_effort="off")
    assert prompt.endswith("<|im_start|>assistant\n<think></think>")
    assert prompt.token_ids.count(tokenizer.token_to_id("<|im_start|>")) == 3
    assert prompt.token_ids.count(tokenizer.token_to_id("<|image_pad|>")) == 1
    assert tokenizer.token_to_id("<|fim_prefix|>") not in prompt.token_ids
    assert prompt_arguments(prompt) == {"input_token_ids": prompt.token_ids}
    assert tokenize_prompt(None, prompt) == {"token_count": len(prompt.token_ids), "token_ids": prompt.token_ids}


def test_qwen4_preserves_multipart_bpe_boundaries_through_http_parsing():
    parts = [{"type": "text", "text": "h"}, {"type": "text", "text": "i"}]
    payload = {"messages": [{"role": "user", "content": parts}]}
    raw_messages = parse_chat_request(payload, 2048, 248320, preserve_text_parts=True)["messages"]
    flat_messages = parse_chat_request(payload, 2048, 248320)["messages"]
    tokenizer = fixture_tokenizer()
    renderer = Qwen4ChatTemplate(tokenizer.to_str().encode())
    segmented = renderer.render(messages=raw_messages, add_generation_prompt=True, reasoning_effort="off")
    flat = renderer.render(messages=flat_messages, add_generation_prompt=True, reasoning_effort="off")
    # Even a short exact same rendered string may need a different BPE split.
    assert str(segmented) == str(flat)
    assert len(segmented.token_ids) == len(flat.token_ids) + 1
    assert flat.token_ids == tokenizer.encode(str(flat)).ids


def test_qwen4_structured_tool_history_keeps_argument_text_and_result_order():
    calls = [
        {"id": "one", "function": {"name": "lookup", "arguments": '{"zip":"  75001  ","count":3}'}},
        {"id": "two", "function": {"name": "lookup", "arguments": {"zip": "  10001  "}}},
    ]
    messages = [
        {"role": "user", "content": "Find the addresses."},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "two", "content": "East"},
        {"role": "tool", "tool_call_id": "one", "content": "West"},
    ]
    renderer = Qwen4ChatTemplate(fixture_tokenizer().to_str().encode())
    prompt = renderer.render(messages=messages, add_generation_prompt=True, reasoning_effort="off")
    assert "<parameter=zip>\n  75001  \n</parameter>" in prompt
    assert "<parameter=count>\n3\n</parameter>" in prompt
    assert prompt.index("<|im_start|>tool\nWest") < prompt.index("<|im_start|>tool\nEast")


def test_qwen4_codec_maps_reasoning_and_source_bound_tool_parser(monkeypatch):
    from stark_convert import api_tools, reasoning

    source = "Synthetic fixture for the source-bound metadata"
    sha = hashlib.sha256(source.encode()).hexdigest()
    monkeypatch.setattr(reasoning, "QWEN4_TEMPLATE_SHA256", sha)
    monkeypatch.setattr(api_tools, "QWEN4_TEMPLATE_SHA256", sha)
    codec = {"prompt_template": source}
    assert api_tools.tool_support_for(codec)["parser"] == QWEN4_TOOL_PARSER
    assert api_tools.tool_support_for(codec)["model_behavior"] == "unverified"
    assert api_tools.tool_support_for({"prompt_template": source + " "})["status"] == "unavailable"
    assert reasoning.reasoning_options(codec) == {"reasoning_effort": "off"}
    assert reasoning.reasoning_options(codec, thinking=True) == {"reasoning_effort": "high"}
    assert reasoning.reasoning_options(codec, effort="max") == {"reasoning_effort": "xhigh"}


def test_qwen4_releases_only_calls_framed_by_native_control_ids():
    schema = {"type": "object", "properties": {"zip": {"type": "string"}, "count": {"type": "integer"}}}
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": schema}}]
    zip_frame = "<parameter=zip>\n  75001  \n</parameter>"
    count_frame = "<parameter=count>\n2\n</parameter>"
    body = f"<function=lookup>\n{zip_frame}\n{count_frame}\n</function>"
    text = f"<tool_call>\n{body}\n</tool_call>"
    options = dict(parser=QWEN4_TOOL_PARSER, finish_reason="eos", call_id_prefix="synthetic")
    message, reason = parse_tool_output(text, tools, generated_token_ids=[248058, 1, 2, 248059], **options)
    assert reason == "tool_calls"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"zip": "  75001  ", "count": 2}
    for ids in [None, [1, 2], [248058, 1, 2], [248058, 1, 2, 248059, 248059]]:
        with pytest.raises(APIError) as caught:
            parse_tool_output(text, tools, generated_token_ids=ids, **options)
        assert caught.value.code == "invalid_tool_call"
