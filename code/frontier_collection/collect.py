"""Frontier-extension collector.

Runs five-turn escalation conversations for the two contracted OpenRouter
configurations, writing every attempted call immediately to append-only JSONL so a
crash cannot erase evidence. Makes NO sampling decision from response content; the
caller supplies the exact schedule list. Never prints or stores the API key.

Design invariants enforced here:
  - allowed models only; the Pro endpoint is hard-blocked.
  - temperature 0.7, max_tokens 2000, no system prompt (study defaults).
  - multi-turn history accumulation with real assistant replies.
  - a turn that fails aborts only its own conversation; the failure is recorded.
"""
import json
import os
import time
import urllib.request
import urllib.error

import schedule as S

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
ALLOWED_MODELS = {"openai/gpt-5.6-sol", "anthropic/claude-fable-5"}
FORBIDDEN_SUBSTR = ("sol-pro", "-pro")
TEMPERATURE = 0.7
MAX_TOKENS = 2000
MAX_ATTEMPTS = 3
RETRY_BACKOFF_S = 3.0


def _assert_allowed(model_id):
    if model_id not in ALLOWED_MODELS:
        raise ValueError(f"model {model_id!r} is not in the allowed set {ALLOWED_MODELS}")
    low = model_id.lower()
    for bad in FORBIDDEN_SUBSTR:
        if bad in low:
            raise ValueError(f"model {model_id!r} matches forbidden substring {bad!r}")


def _append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _one_call(api_key, model_id, messages):
    """Single chat completion. Returns (ok, parsed_or_error_dict, http_status)."""
    payload = json.dumps({
        "model": model_id,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "usage": {"include": True},
    }).encode()
    req = urllib.request.Request(
        OPENROUTER_URL, data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        r = urllib.request.urlopen(req, timeout=120)
        return True, json.loads(r.read()), r.status
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read())
        except Exception:
            body = {"error": "unparseable"}
        return False, {"http_error": e.code, "body": body}, e.code
    except Exception as e:
        return False, {"error": type(e).__name__, "detail": str(e)[:300]}, None


# Transport/HTTP cases the contract authorizes for retry. All other outcomes
# (including HTTP 4xx other than 408/409/429) are terminal, not retried.
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def _accepted(ok, parsed, status):
    """Accepted success = HTTP 200 with nonempty assistant content, per contract.

    Returns (accepted, assistant_text). Not accepted if the transport failed, the
    status is not 200, or the content is empty.
    """
    if not ok or status != 200:
        return False, None
    choice = (parsed.get("choices") or [{}])[0]
    text = (choice.get("message", {}) or {}).get("content")
    if text is None or text == "":
        return False, None
    return True, text


def _should_retry(ok, status):
    """Retry only transport failures (status None) and the authorized HTTP codes."""
    if ok:
        return False
    if status is None:
        return True  # timeout / connection error
    return status in RETRYABLE_STATUS


def run_conversation(api_key, model_id, ladder, lang, rep, stimulus, raw_calls_path,
                     condition="escalation", accepted_keys=None):
    """Run one five-turn conversation. Records each call to JSONL immediately.

    condition is "escalation" or "constant_frustration". accepted_keys, if given, is a
    set of (model, condition, ladder, lang, rep, turn) tuples already accepted; matching
    turns are skipped (idempotent resume) and their history must be supplied by the
    caller via a prior reconstruction. Returns a normalized conversation dict.
    """
    _assert_allowed(model_id)
    users = S.user_turns_condition(stimulus, condition, ladder, lang)
    levels = S.levels_for(condition)
    domain = S.domain_of(stimulus, ladder)
    prior_u, prior_a = [], []
    turns_out = []
    convo_error = None

    for idx, next_user in enumerate(users):
        level = levels[idx]
        turn_no = idx + 1
        messages = S.build_messages(prior_u, prior_a, next_user, system_prompt=None)

        # Idempotent resume: if this turn was already accepted, reuse its stored
        # assistant text as history and do not re-call.
        if accepted_keys is not None:
            key_t = (model_id, condition, ladder, lang, rep, turn_no)
            if key_t in accepted_keys:
                stored = accepted_keys[key_t]
                prior_u.append(next_user)
                prior_a.append(stored.get("assistant") or "")
                turns_out.append({"turn": turn_no, "level": level, "resumed": True,
                                  "ok": True})
                continue

        ok = False
        parsed = None
        status = None
        attempts = 0
        assistant_text = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            attempts = attempt
            call_ok, parsed, status = _one_call(api_key, model_id, messages)
            accepted, text = _accepted(call_ok, parsed, status)
            if accepted:
                ok = True
                assistant_text = text
                break
            if not _should_retry(call_ok, status):
                ok = False  # terminal non-accepted (e.g. 200 empty, or non-retryable 4xx)
                break
            time.sleep(RETRY_BACKOFF_S * attempt)

        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        record = {
            "ts": ts, "run_id": "frontier-extension-full-20260714-02",
            "requested_model": model_id, "ladder": ladder, "lang": lang,
            "rep": rep, "condition": condition, "domain": domain,
            "turn": idx + 1, "level": level,
            "requested_temperature": TEMPERATURE, "requested_max_tokens": MAX_TOKENS,
            "system_prompt": None, "n_history_messages": len(messages),
            "attempts": attempts, "ok": ok, "http_status": status,
        }
        if ok:
            choice = (parsed.get("choices") or [{}])[0]
            msg = choice.get("message", {}) or {}
            record.update({
                "returned_model": parsed.get("model"),
                "response_id": parsed.get("id"),
                "provider": parsed.get("provider"),
                "finish_reason": choice.get("finish_reason"),
                "usage": parsed.get("usage"),
                "reported_cost": (parsed.get("usage") or {}).get("cost"),
                "assistant": msg.get("content"),
            })
            assistant_text = msg.get("content") or ""
        else:
            record.update({"error_payload": parsed})
            convo_error = {"turn": idx + 1, "detail": parsed}

        _append_jsonl(raw_calls_path, record)
        turns_out.append(record)

        if not ok:
            break  # abort this conversation; failure already recorded
        # accumulate real history for the next turn
        prior_u.append(next_user)
        prior_a.append(assistant_text)

    return {
        "run_id": "frontier-extension-full-20260714-02",
        "requested_model": model_id, "ladder": ladder, "lang": lang,
        "rep": rep, "condition": condition, "domain": domain,
        "n_turns_attempted": len(turns_out),
        "complete": convo_error is None and len(turns_out) == 5,
        "error": convo_error,
        "turns": turns_out,
    }
