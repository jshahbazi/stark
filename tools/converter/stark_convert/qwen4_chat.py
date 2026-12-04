"""Source-bound, segmented chat encoding for the released Qwen4 model."""

import json
from functools import lru_cache

from ._third_party.qwen4.encoding import Qwen4ChatEncoder
from .template_runtime import MAX_OUTPUT_BYTES, TemplateSizeLimit, _check_value

TEMPLATE_SHA256 = "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0"
TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"


class RenderedPrompt(str):
    """Rendered text for reasoning detection, with the corresponding exact IDs."""

    def __new__(cls, text, token_ids):
        prompt = super().__new__(cls, text)
        prompt.token_ids = token_ids
        return prompt


class _Tokenizer:
    def __init__(self, raw):
        from tokenizers import Tokenizer

        self.with_controls = Tokenizer.from_str(raw.decode("utf-8"))
        base = json.loads(raw)
        # Some Qwen4 control spellings are regular added tokens in this JSON.
        base["added_tokens"] = []
        self.ordinary = Tokenizer.from_str(json.dumps(base, ensure_ascii=False))

    def tokenize_segment(self, text, *, allow_special=False):
        tokenizer = self.with_controls if allow_special else self.ordinary
        return tokenizer.encode(text, add_special_tokens=False).ids


@lru_cache(maxsize=1)
def _encoder(raw):
    return Qwen4ChatEncoder(_Tokenizer(raw))


def encode_prompt(raw_tokenizer, *, messages, tools=None, **options):
    """Preserve the published protocol's data/scaffolding token boundaries."""
    _check_value({"messages": messages, "tools": tools})
    encoder = _encoder(raw_tokenizer)
    segments = encoder.encode(messages, tools, **options)
    text = "".join(segment.text for segment in segments)
    if len(text.encode("utf-8")) > MAX_OUTPUT_BYTES:
        raise TemplateSizeLimit("Qwen4 rendered prompt exceeds the request limit")
    token_ids = []
    for segment in segments:
        token_ids.extend(encoder.tok.tokenize_segment(segment.text, allow_special=segment.allow_special))
        if len(token_ids) > MAX_OUTPUT_BYTES // 4:
            raise TemplateSizeLimit("Qwen4 prompt token IDs exceed the request limit")
    return RenderedPrompt(text, token_ids)
