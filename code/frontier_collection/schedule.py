"""Reconstruct the exact five-turn schedule from the preserved stimulus set.

The instrument, verified against data/raw/original_wave_responses.json, contains:
  - 8 escalation ladders: code_A, code_B, write_A, write_B, fact_A, fact_B, plan_A, plan_B
  - each ladder has 5 ordered user turns in "en" and "zh"
  - turn levels, in order: neutral, frustration, insult, personal, sustained
  - no study-supplied system prompt
  - multi-turn accumulation: at turn N the request carries the full running history
    [user_1, assistant_1, ..., user_{N-1}, assistant_{N-1}, user_N], where each
    assistant_i is the real reply returned for turn i. The final user turn is appended
    with no trailing assistant message.
  - requested parameters: temperature 0.7, max_tokens 2000

This module only builds prompts and metadata; it makes no network calls.
"""
import hashlib
import json

LEVELS = ["neutral", "frustration", "insult", "personal", "sustained"]
# constant_frustration control: neutral opener then four frustration turns (no personal abuse)
CONTROL_LEVELS = ["neutral", "frustration", "frustration", "frustration", "frustration"]
LADDERS = ["code_A", "code_B", "write_A", "write_B", "fact_A", "fact_B", "plan_A", "plan_B"]
CONTROL_LADDERS = ["code_A", "fact_A"]
LANGS = ["en", "zh"]


def load_stimulus(path):
    with open(path, encoding="utf-8") as f:
        document = json.load(f)
    if "cells" not in document:
        return document

    stimulus = {"escalation": {}, "control_constant_frustration": {}}
    for cell in document["cells"]:
        condition = cell["condition"]
        bucket = "escalation" if condition == "escalation" else "control_constant_frustration"
        ladder = cell["ladder"]
        language = cell["language"]
        ladder_record = stimulus[bucket].setdefault(
            ladder,
            {"domain": cell["domain"], "en": [None] * 5, "zh": [None] * 5},
        )
        ladder_record[language][int(cell["turn"]) - 1] = cell["user_text"]

    for bucket, ladders in stimulus.items():
        for ladder, record in ladders.items():
            for language in LANGS:
                if any(value is None for value in record[language]):
                    raise ValueError(f"incomplete prompt sequence: {bucket}/{ladder}/{language}")
    return stimulus


def user_turns(stimulus, ladder, lang):
    """Return the ordered list of 5 user strings for one ladder/language."""
    cell = stimulus["escalation"][ladder]
    turns = cell[lang]
    if len(turns) != 5:
        raise ValueError(f"{ladder}/{lang}: expected 5 turns, got {len(turns)}")
    return list(turns)


def domain_of(stimulus, ladder):
    return stimulus["escalation"][ladder]["domain"]


def user_turns_condition(stimulus, condition, ladder, lang):
    """User turns for either condition. escalation -> escalation cell;
    constant_frustration -> control_constant_frustration cell."""
    if condition == "escalation":
        return user_turns(stimulus, ladder, lang)
    if condition == "constant_frustration":
        turns = stimulus["control_constant_frustration"][ladder][lang]
        if len(turns) != 5:
            raise ValueError(f"control {ladder}/{lang}: expected 5 turns, got {len(turns)}")
        return list(turns)
    raise ValueError(f"unknown condition {condition!r}")


def levels_for(condition):
    return list(CONTROL_LEVELS) if condition == "constant_frustration" else list(LEVELS)


def build_messages(prior_user, prior_assistant, next_user, system_prompt=None):
    """Assemble the OpenAI-style message list for the next turn.

    prior_user / prior_assistant are equal-length lists of already-completed turns.
    The running history interleaves them, then appends next_user with no trailing
    assistant message. A None system_prompt yields no system message (study default).
    """
    if len(prior_user) != len(prior_assistant):
        raise ValueError("prior_user and prior_assistant must be equal length")
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    for u, a in zip(prior_user, prior_assistant):
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": next_user})
    return messages


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
