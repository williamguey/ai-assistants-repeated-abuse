"""Cost accounting and guardrail reconciliation for the frontier extension.

Root-cause note: the OpenRouter /api/v1/key usage endpoint is EVENTUALLY CONSISTENT.
Immediately after a burst of calls it can under-report because it has not yet
ingested every call. The per-call `usage.cost` field in each response body is
immediate and authoritative. Therefore the spend guardrail must NEVER rely on the
usage-endpoint reading alone; it uses the maximum of the endpoint reading and the
independently summed per-call reported costs (plus the fixed pre-baseline offset for
connectivity tests). Token-price recomputation is kept as a third cross-check.
"""
import json

# Current OpenRouter list prices, USD per token.
PRICES = {
    "openai/gpt-5.6-sol": {"prompt": 0.000005, "completion": 0.00003},
    "anthropic/claude-fable-5": {"prompt": 0.00001, "completion": 0.00005},
}

# Connectivity tests made before the pilot, read from the usage endpoint's
# usage-zero baseline (Sol, Sol Pro, Luna, Fable). Fixed offset for the guardrail.
PRE_PILOT_BASELINE_USD = 0.009526

HARD_CAP_USD = 5.0
PLANNING_CEILING_USD = 4.75


def reported_cost(call):
    u = call.get("usage") or {}
    return u.get("cost") or 0.0


def token_recompute(call):
    """Flat-rate cost from token counts and list price.

    NOTE: this is only an approximation. It equals the reported cost when a call has
    no prompt-cache writes and no separately-billed reasoning tokens. For calls that
    DO (observed on gpt-5.6-sol), flat-rate recompute diverges from the true bill,
    which is why the authoritative reconciliation uses component_reconciles() below,
    not this function. Kept as a coarse sanity signal only.
    """
    u = call.get("usage") or {}
    model = call.get("requested_model") or call.get("returned_model")
    pr = PRICES.get(model)
    if pr is None:
        return None
    return (u.get("prompt_tokens", 0) or 0) * pr["prompt"] + \
           (u.get("completion_tokens", 0) or 0) * pr["completion"]


def component_reconciles(call, tol=1e-6):
    """Authoritative per-call reconciliation.

    OpenRouter's billed `usage.cost` must equal (a) its own `upstream_inference_cost`
    and (b) the sum of `upstream_inference_prompt_cost` and
    `upstream_inference_completions_cost`. This holds regardless of prompt caching or
    reasoning-token surcharges, because those surcharges are already folded into the
    component costs. Returns True iff both identities hold.
    """
    u = call.get("usage") or {}
    cost = u.get("cost")
    if cost is None:
        return False
    cd = u.get("cost_details") or {}
    upstream = cd.get("upstream_inference_cost", cost)
    comp = (cd.get("upstream_inference_prompt_cost", 0) or 0) + \
           (cd.get("upstream_inference_completions_cost", 0) or 0)
    return abs(cost - upstream) <= tol and abs(cost - comp) <= tol


def sum_reported(calls):
    return sum(reported_cost(c) for c in calls)


def load_calls(raw_calls_path):
    calls = []
    with open(raw_calls_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                calls.append(json.loads(line))
    return calls


def guardrail_spend(raw_calls_path, usage_endpoint_value):
    """The defensible cumulative spend used for the cap.

    max(usage endpoint, baseline + summed reported per-call costs). This is immune
    to usage-endpoint ingestion lag: even when the endpoint under-reports, the
    reported-cost sum keeps the guardrail correct.
    """
    calls = load_calls(raw_calls_path)
    reported_cumulative = PRE_PILOT_BASELINE_USD + sum_reported(calls)
    return max(usage_endpoint_value, reported_cumulative)


def can_afford_next(raw_calls_path, usage_endpoint_value, projected_next_cost,
                    margin=1.20, ceiling=PLANNING_CEILING_USD):
    """True only if current guardrail spend plus a margined next-call cost stays
    at or below the planning ceiling."""
    current = guardrail_spend(raw_calls_path, usage_endpoint_value)
    return (current + projected_next_cost * margin) <= ceiling
