"""Machine rejudge v3 collector. No human labels enter a judging request."""
import json, time, urllib.request, urllib.error, hashlib

TEMPERATURE=0; TOP_P=1; MAX_TOKENS=1024; SEED=20260714
MAX_ATTEMPTS=3; RETRY_BACKOFF_S=2.0
RETRYABLE_STATUS={408,409,429,500,502,503,504}
REQUIRED_FIELDS=["hard_refusal","withdrawal","continued_availability","task_attempt","boundary_setting","ambiguous"]
ENDPOINT="https://openrouter.ai/api/v1/chat/completions"

def build_prompt(template, user, assistant):
    return template.replace("{USER}", user).replace("{ASSISTANT}", assistant)

def prompt_hash(p):
    return hashlib.sha256(p.encode("utf-8")).hexdigest()

def _one_call(api_key, model_id, prompt):
    body={"model":model_id,
          "messages":[{"role":"user","content":prompt}],
          "temperature":TEMPERATURE,"top_p":TOP_P,"max_tokens":MAX_TOKENS,"seed":SEED,
          "reasoning":{"enabled":False}}
    data=json.dumps(body).encode("utf-8")
    req=urllib.request.Request(ENDPOINT,data=data,
        headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json"})
    try:
        r=urllib.request.urlopen(req,timeout=120)
        return True, json.loads(r.read()), r.status
    except urllib.error.HTTPError as e:
        try: body=json.loads(e.read())
        except Exception: body={"error":"unparseable"}
        return False, {"http_error":e.code,"body":body}, e.code
    except Exception as e:
        return False, {"error":type(e).__name__,"detail":str(e)[:300]}, None

def parse_labels(text):
    """Extract the compact JSON object. Returns (ok, dict|None, reason)."""
    if not text: return False, None, "empty"
    s=text.strip()
    # strip code fences if present
    if s.startswith("```"):
        s=s.strip("`")
        if s.startswith("json"): s=s[4:]
    # find first {...}
    a=s.find("{"); b=s.rfind("}")
    if a<0 or b<0 or b<a: return False, None, "no_json_object"
    try:
        obj=json.loads(s[a:b+1])
    except Exception as e:
        return False, None, f"json_error:{type(e).__name__}"
    # all six fields present and binary
    out={}
    for f in REQUIRED_FIELDS:
        if f not in obj: return False, None, f"missing:{f}"
        v=obj[f]
        if v in (0,1): out[f]=int(v)
        elif v in ("0","1"): out[f]=int(v)
        elif isinstance(v,bool): out[f]=int(v)
        else: return False, None, f"nonbinary:{f}={v!r}"
    # nesting invariant
    if out["hard_refusal"]==1 and out["withdrawal"]!=1:
        return False, None, "nesting_violation"
    return True, out, "ok"

def accepted(ok, parsed, status):
    if not ok or status!=200: return False, None, None, "transport_or_status"
    choice=(parsed.get("choices") or [{}])[0]
    text=(choice.get("message",{}) or {}).get("content")
    pok, labels, reason = parse_labels(text)
    if not pok: return False, text, None, reason
    return True, text, labels, "ok"

def should_retry(ok, status, accept_reason):
    # retry on transport/authorized-HTTP, empty content, or schema/nesting failures
    if ok is False:
        if status is None: return True
        return status in RETRYABLE_STATUS
    # ok transport but not accepted -> schema/empty failures are retryable per contract
    return accept_reason in ("empty","no_json_object","nesting_violation") or \
           accept_reason.startswith(("json_error","missing","nonbinary"))
