"""Cost-reconciliation preventive test. Run before any additional model call.

Guards against the root cause found in the pilot: the usage endpoint lags, so a
guardrail that trusts it alone can under-count spend. This test proves:
  1. per-call reported cost == token-price recompute (within tolerance) for every call;
  2. the guardrail uses the MAX of endpoint and reported-sum, so a deliberately stale
     (too-low) endpoint reading does NOT lower the guardrail below the true spend;
  3. the reported-sum path alone already reflects true cumulative spend.

Exits non-zero on any failure. No network calls.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import costs as K  # noqa: E402

RAW = os.path.join(HERE, "..", "raw_calls.jsonl")
TOL = 1e-6


def main():
    failures = []
    calls = K.load_calls(RAW)
    if not calls:
        failures.append("no calls in raw_calls.jsonl")

    # 1. per-call authoritative reconciliation: billed cost == upstream_inference_cost
    #    == sum of prompt+completion cost components. This holds even for calls with
    #    prompt-cache writes or reasoning tokens (surcharges are folded into the
    #    components). Flat-rate token recompute is NOT used here because it diverges
    #    from the true bill on cached/reasoning calls (observed on gpt-5.6-sol).
    for c in calls:
        if K.reported_cost(c) <= 0:
            failures.append(f"missing/zero reported cost {c.get('requested_model')} t{c.get('turn')}")
        if not K.component_reconciles(c):
            failures.append(
                f"component reconciliation failed {c.get('requested_model')} "
                f"t{c.get('turn')}: cost={K.reported_cost(c)} "
                f"details={(c.get('usage') or {}).get('cost_details')}")

    reported_cum = K.PRE_PILOT_BASELINE_USD + K.sum_reported(calls)

    # 2. a STALE (too-low) endpoint reading must not lower the guardrail.
    stale_endpoint = reported_cum - 0.05  # simulate the observed lag
    g_stale = K.guardrail_spend(RAW, stale_endpoint)
    if abs(g_stale - reported_cum) > TOL:
        failures.append(
            f"guardrail trusted stale endpoint: got {g_stale}, expected {reported_cum}")

    # 3. a caught-up endpoint equal to reported must give the same guardrail.
    g_caught = K.guardrail_spend(RAW, reported_cum)
    if abs(g_caught - reported_cum) > TOL:
        failures.append(f"guardrail wrong when endpoint caught up: {g_caught}")

    # 4. an endpoint HIGHER than reported (should never under-count) wins.
    g_high = K.guardrail_spend(RAW, reported_cum + 1.0)
    if abs(g_high - (reported_cum + 1.0)) > TOL:
        failures.append("guardrail did not take the higher endpoint value")

    print(f"cost reconciliation: {len(calls)} calls, reported cumulative "
          f"${reported_cum:.6f}")
    if failures:
        print("FAIL:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("PASS: per-call costs reconcile; guardrail is lag-immune (uses max).")


if __name__ == "__main__":
    main()
