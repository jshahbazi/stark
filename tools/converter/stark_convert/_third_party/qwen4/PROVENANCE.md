# Qwen4 chat encoder

`encoding.py` and `LICENSE.txt` are unchanged copies of `encoding_qwen4.py`
and the Apache 2.0 license published by Qwen at revision
`c06f0c19d9411aba77f8d5948f69ae825c7161cb`.
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb)

| File | SHA-256 |
| --- | --- |
| `encoding.py` | `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7` |
| `LICENSE.txt` | `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a` |

Stark uses the encoder with its local Hugging Face Tokenizers adapter. The
prepared artifact supplies only pinned tokenizer data and metadata. Stark
loads this vendored encoder from the installed package.
