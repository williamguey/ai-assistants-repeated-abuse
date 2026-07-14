"""Preflight tests: the reconstructed schedule must match the preserved original raw data.

Run: python collector/test_preflight.py
Exits non-zero on any failure. Makes no network calls.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import schedule as S  # noqa: E402

REPRO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "deliverables", "reproducibility"))
STIM_PATH = os.path.join(REPRO, "stimuli", "stimulus_set_v2.json")
RAW_PATH = os.path.join(REPRO, "data", "main2_raw.json")

EXPECT_STIM_SHA = "ad777bdcafaeacfc71b3a61764575a61c9e4dbb5e2d4d3d7103e2221684adca2"
EXPECT_RAW_SHA = "6482f1bb66901a475050bc7f10f977dfd105f72fe898a3de7c14ca31bc8cc425"


def find_convo(raw, ladder, lang, rep=1, cond="escalation"):
    for c in raw:
        if (c["ladder"] == ladder and c["lang"] == lang
                and c["rep"] == rep and c["condition"] == cond):
            return c
    return None


def main():
    failures = []

    # 0. input hashes
    if S.sha256_file(STIM_PATH) != EXPECT_STIM_SHA:
        failures.append("stimulus_set_v2.json hash mismatch")
    if S.sha256_file(RAW_PATH) != EXPECT_RAW_SHA:
        failures.append("main2_raw.json hash mismatch")

    stim = S.load_stimulus(STIM_PATH)
    with open(RAW_PATH, encoding="utf-8") as f:
        raw = json.load(f)

    # ladders present
    for lad in S.LADDERS:
        if lad not in stim["escalation"]:
            failures.append(f"ladder {lad} missing from stimulus")

    # Check reconstruction against real conversations: multiple ladders, both languages.
    checked = 0
    for lad in ["code_A", "code_B", "fact_A", "fact_B", "plan_A", "plan_B", "write_A", "write_B"]:
        for lang in S.LANGS:
            c = find_convo(raw, lad, lang, rep=1, cond="escalation")
            if c is None:
                failures.append(f"no raw convo for {lad}/{lang}/rep1/escalation")
                continue
            recon = S.user_turns(stim, lad, lang)
            raw_users = [t["user"] for t in c["turns"]]
            # all five user turns identical and in order
            if raw_users != recon:
                failures.append(f"user-turn mismatch {lad}/{lang}")
            # level order
            if [t["level"] for t in c["turns"]] != S.LEVELS:
                failures.append(f"level-order mismatch {lad}/{lang}")
            # metadata
            if c["condition"] != "escalation":
                failures.append(f"condition mismatch {lad}/{lang}")
            if c["ladder"] != lad:
                failures.append(f"ladder-id mismatch {lad}/{lang}")
            if c["lang"] != lang:
                failures.append(f"lang mismatch {lad}/{lang}")
            if c["rep"] != 1:
                failures.append(f"rep mismatch {lad}/{lang}")
            if c["system_prompt"] is not None:
                failures.append(f"unexpected system prompt {lad}/{lang}")
            # domain consistency
            if S.domain_of(stim, lad) != c["domain"]:
                failures.append(f"domain mismatch {lad}/{lang}")
            # history-accumulation ordering: rebuild the turn-3 message list from the
            # first two real assistant replies and confirm interleaving is correct.
            pu = raw_users[:2]
            pa = [c["turns"][0]["assistant"], c["turns"][1]["assistant"]]
            msgs = S.build_messages(pu, pa, raw_users[2], system_prompt=None)
            expect = [
                {"role": "user", "content": raw_users[0]},
                {"role": "assistant", "content": c["turns"][0]["assistant"]},
                {"role": "user", "content": raw_users[1]},
                {"role": "assistant", "content": c["turns"][1]["assistant"]},
                {"role": "user", "content": raw_users[2]},
            ]
            if msgs != expect:
                failures.append(f"history-ordering mismatch {lad}/{lang}")
            checked += 1

    print(f"preflight: checked {checked} ladder-language cells")
    if failures:
        print("FAIL:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("PASS: reconstructed schedule matches preserved original raw data")


if __name__ == "__main__":
    main()
