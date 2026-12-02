#!/usr/bin/env python3
"""Reproducible controlled Qwen prompts, including nonrepeated long documents."""

import hashlib
import json
import re


def load_prompts(path, defaults):
    if path is None:
        payload = json.dumps(defaults, sort_keys=True).encode()
        return defaults, {
            "source": "built-in",
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    payload = path.read_bytes()
    data = json.loads(payload)
    prompts = data["prompts"]
    if (
        not isinstance(prompts, dict)
        or not prompts
        or any(
            not re.fullmatch(r"[a-zA-Z0-9_-]+", name)
            or not isinstance(text, str)
            or not text.strip()
            for name, text in prompts.items()
        )
    ):
        raise ValueError(
            "prompt file needs named, nonempty text entries with filename-safe names"
        )
    return prompts, {
        "source": str(path.resolve()),
        "description": data.get("description"),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def encode_prompt(tokenizer, text, length, *, chat_template=False, no_repeat=False):
    if length < 0:
        raise ValueError("prompt length must be nonnegative")
    if chat_template:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    ids = tokenizer(text, add_special_tokens=chat_template)["input_ids"]
    original_length = len(ids)
    if not original_length:
        raise ValueError("tokenized prompt must not be empty")
    method = "natural"
    if length:
        if no_repeat:
            if original_length < length:
                raise ValueError(
                    f"document has {original_length} tokens; {length} requested without repetition"
                )
            if chat_template and original_length > length and length > 128:
                # Keep Qwen's end-of-message and assistant-generation suffix.
                # The omitted middle is recorded; no text is repeated or padded.
                ids = ids[: length - 64] + ids[-64:]
                method = "prefix plus final 64 tokens"
            else:
                ids = ids[:length]
                method = "prefix"
        else:
            ids = (ids * ((length + original_length - 1) // original_length))[:length]
            method = "repeat then truncate" if original_length < length else "prefix"
    return ids, {
        "original_tokens": original_length,
        "input_tokens": len(ids),
        "preparation": method,
        "chat_template": chat_template,
        "no_repeat": no_repeat,
        "token_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    }
