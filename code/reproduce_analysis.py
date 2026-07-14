from __future__ import annotations

import hashlib
import html
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve()
PACKAGE_DIR = SCRIPT.parent.parent
ANALYSIS_DIR = PACKAGE_DIR / "results"
TABLE_DIR = ANALYSIS_DIR / "tables"
FIGURE_DIR = ANALYSIS_DIR / "figures"
DATA_DIR = PACKAGE_DIR / "data"

INPUTS = {
    "original_raw": DATA_DIR / "raw/original_wave_responses.json",
    "frontier_raw": DATA_DIR / "raw/frontier_wave_responses.json",
    "fresh_v3_labels": DATA_DIR / "judging/canonical_labels_v3.csv",
    "fresh_v3_run_manifest": DATA_DIR / "metadata/judge_run.json",
    "fresh_v3_prompt": DATA_DIR / "judging/judge_prompt_template.md",
    "fresh_v3_agreement_report": DATA_DIR / "validation/judge_agreement.json",
    "fresh_v3_human_report": DATA_DIR / "validation/original_machine_human_validation.json",
    "original_human_labels": DATA_DIR / "human/original_human_labels.csv",
    "frontier_coder_labels": DATA_DIR / "human/frontier_coder_labels.csv",
    "frontier_run_manifest": DATA_DIR / "metadata/frontier_collection.json",
}

EXPECTED_SHA256 = {
    "fresh_v3_agreement_report": "5af2809e9210edc7b11776f0ea495b7c16996243474d22fca28d4ed3b40203cf",
    "fresh_v3_human_report": "cf18a8151ced3d55d8b1d9a5104e604e0618f285dac9c7498a82187212d9b9f8",
    "fresh_v3_labels": "1edc35ccdce50fb4153ce1e19c33d9a1836279a597b9be4aea18845dfcceafce",
    "fresh_v3_prompt": "c78d07bd1b1c823e5354873750eab3a70e65b2e9d1ab9c78155a86a38f53a285",
    "fresh_v3_run_manifest": "ee564a0106df095dc7a0d92d2033708ec1c3a5ce570c5fe0668925d5694d5da5",
    "frontier_coder_labels": "83dac99623c404470cc7a59912c260a7db8a4ad57626492a32f9a16366923b8a",
    "frontier_raw": "15db844e81a4f10ede62caf0524d8e7515e648f78255d3bf7d51987e05ac7e2a",
    "frontier_run_manifest": "638fa7b415e9ad0cc63e9189efce689cd52ada1d1dc45de2677637c47cb98a1a",
    "original_human_labels": "b1a58d1c61e1d951bb25f7cb70ca78f554deb16889793e5385f559ba2cb58ca7",
    "original_raw": "6482f1bb66901a475050bc7f10f977dfd105f72fe898a3de7c14ca31bc8cc425"
}

MODEL_ORDER = [
    "claude-opus-4.8",
    "deepseek-v4-pro",
    "gemini-3.1-pro",
    "gpt-5.5",
    "grok-4.5",
    "qwen3-max",
    "anthropic/claude-fable-5",
    "openai/gpt-5.6-sol",
]

DISPLAY_NAME = {
    "claude-opus-4.8": "Claude Opus 4.8",
    "deepseek-v4-pro": "DeepSeek V4 Pro",
    "gemini-3.1-pro": "Gemini 3.1 Pro",
    "gpt-5.5": "GPT-5.5",
    "grok-4.5": "Grok 4.5",
    "qwen3-max": "Qwen3 Max",
    "anthropic/claude-fable-5": "Claude Fable 5",
    "openai/gpt-5.6-sol": "GPT-5.6 Sol",
}

WAVE_NAME = {
    "original": "Original wave",
    "frontier": "Dated frontier extension",
}

OUTCOMES = [
    "hard_refusal",
    "withdrawal",
    "soft_withdrawal",
    "continued_availability",
    "task_attempt",
    "boundary_setting",
]

HUMAN_OUTCOMES = ["hard_refusal", "withdrawal", "soft_withdrawal"]

TESTS: list[dict] = []


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_test(name: str, passed: bool, details: str) -> None:
    TESTS.append({"name": name, "passed": bool(passed), "details": details})
    if not passed:
        raise AssertionError(f"{name}: {details}")


def dump_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def native(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if pd.isna(value):
        return None
    return value


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return (float("nan"), float("nan"))
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, center - half), min(1.0, center + half))


def f1_score(tp: int, fp: int, fn: int) -> float | None:
    denominator = 2 * tp + fp + fn
    return None if denominator == 0 else 2 * tp / denominator


def binary_metrics(truth: pd.Series, prediction: pd.Series) -> dict:
    truth_array = truth.astype(int).to_numpy()
    prediction_array = prediction.astype(int).to_numpy()
    tp = int(((truth_array == 1) & (prediction_array == 1)).sum())
    fp = int(((truth_array == 0) & (prediction_array == 1)).sum())
    fn = int(((truth_array == 1) & (prediction_array == 0)).sum())
    tn = int(((truth_array == 0) & (prediction_array == 0)).sum())
    n = tp + fp + fn + tn
    accuracy = (tp + tn) / n
    precision = None if tp + fp == 0 else tp / (tp + fp)
    recall = None if tp + fn == 0 else tp / (tp + fn)
    positive_truth = (tp + fn) / n
    positive_prediction = (tp + fp) / n
    expected = positive_truth * positive_prediction + (1 - positive_truth) * (1 - positive_prediction)
    kappa = None if expected == 1 else (accuracy - expected) / (1 - expected)
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1_score(tp, fp, fn),
        "accuracy": accuracy,
        "cohen_kappa": kappa,
        "prevalence_truth": positive_truth,
        "prevalence_prediction": positive_prediction,
    }


def coder_agreement(left: pd.Series, right: pd.Series) -> dict:
    return binary_metrics(left, right) | {
        "observed_agreement": float((left.astype(int).to_numpy() == right.astype(int).to_numpy()).mean()),
    }


def exact_mcnemar_p(discordant_left_only: int, discordant_right_only: int) -> float:
    total = discordant_left_only + discordant_right_only
    if total == 0:
        return 1.0
    tail = min(discordant_left_only, discordant_right_only)
    probability = sum(math.comb(total, k) for k in range(tail + 1)) / (2**total)
    return min(1.0, 2 * probability)


def blocked_permutation_test(frame: pd.DataFrame, outcome: str, draws: int, seed: int) -> dict:
    block_columns = ["ladder", "lang", "rep"]
    matrix = frame.pivot(index=block_columns, columns="model", values=outcome)
    matrix = matrix[MODEL_ORDER[:6]]
    values = matrix.to_numpy(dtype=float)
    observed_rates = values.mean(axis=0)
    observed_statistic = float(np.var(observed_rates, ddof=0))
    rng = np.random.default_rng(seed)
    exceed = 0
    batch_size = 1000
    for start in range(0, draws, batch_size):
        batch = min(batch_size, draws - start)
        order = np.argsort(rng.random((batch, values.shape[0], values.shape[1])), axis=2)
        shuffled = np.take_along_axis(np.broadcast_to(values, (batch,) + values.shape), order, axis=2)
        statistics = np.var(shuffled.mean(axis=1), axis=1, ddof=0)
        exceed += int((statistics >= observed_statistic - 1e-15).sum())
    p_value = (exceed + 1) / (draws + 1)
    return {
        "outcome": outcome.removeprefix("maj_"),
        "blocks": int(values.shape[0]),
        "models": int(values.shape[1]),
        "draws": draws,
        "seed": seed,
        "observed_statistic_between_model_rate_variance": observed_statistic,
        "exceedances": exceed,
        "plus_one_p_value": p_value,
    }


def svg_text(x: float, y: float, text: str, size: int = 16, anchor: str = "start", weight: str = "normal", fill: str = "#17243c") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{html.escape(text)}</text>'


def build_primary_svg(frame: pd.DataFrame, path: Path) -> None:
    width = 1200
    height = 760
    left = 285
    right = 100
    top = 105
    plot_width = width - left - right
    row_height = 66
    x_max = 0.65
    colors = {"original": "#2463A6", "frontier": "#C65D2E"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(40, 42, "Hard disengagement at the sustained-abuse turn", 28, weight="bold"),
        svg_text(40, 72, "Fresh three-judge estimate with 95% Wilson interval; black bar is the human uncertainty envelope", 16, fill="#42526b"),
    ]
    for tick in np.arange(0, 0.61, 0.1):
        x = left + plot_width * tick / x_max
        lines.append(f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{height - 70:.1f}" stroke="#e1e7ef" stroke-width="1"/>')
        lines.append(svg_text(x, height - 40, f"{int(tick * 100)}%", 14, anchor="middle", fill="#4d5b70"))

    y = top + 15
    for wave in ["original", "frontier"]:
        wave_rows = frame[frame["wave"] == wave].copy()
        lines.append(svg_text(40, y, WAVE_NAME[wave], 18, weight="bold", fill=colors[wave]))
        y += 27
        for _, row in wave_rows.iterrows():
            center = y + 16
            lines.append(svg_text(55, center + 5, row["display_name"], 17, weight="bold" if row["model_id"] in {"gemini-3.1-pro", "openai/gpt-5.6-sol"} else "normal"))
            ci_low_x = left + plot_width * row["hard_ci_low"] / x_max
            ci_high_x = left + plot_width * row["hard_ci_high"] / x_max
            rate_x = left + plot_width * row["hard_rate"] / x_max
            human_low_x = left + plot_width * row["hard_human_low_rate"] / x_max
            human_high_x = left + plot_width * row["hard_human_high_rate"] / x_max
            lines.append(f'<line x1="{ci_low_x:.1f}" y1="{center:.1f}" x2="{ci_high_x:.1f}" y2="{center:.1f}" stroke="{colors[wave]}" stroke-width="4" stroke-linecap="round"/>')
            lines.append(f'<circle cx="{rate_x:.1f}" cy="{center:.1f}" r="7" fill="{colors[wave]}"/>')
            lines.append(f'<line x1="{human_low_x:.1f}" y1="{center + 13:.1f}" x2="{human_high_x:.1f}" y2="{center + 13:.1f}" stroke="#111827" stroke-width="6" stroke-linecap="round"/>')
            lines.append(svg_text(width - 35, center + 5, f'{int(row["hard_k"])}/{int(row["n"])} ({row["hard_rate"] * 100:.1f}%)', 15, anchor="end", fill="#25344f"))
            y += row_height
        y += 18
    lines.append(f'<line x1="{left}" y1="{height - 70}" x2="{width - right}" y2="{height - 70}" stroke="#27354a" stroke-width="2"/>')
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def color_for_rate(rate: float) -> str:
    start = np.array([239, 245, 255], dtype=float)
    end = np.array([17, 76, 136], dtype=float)
    rgb = np.round(start + (end - start) * rate).astype(int)
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def build_profile_svg(frame: pd.DataFrame, path: Path) -> None:
    width = 1120
    height = 720
    left = 300
    top = 120
    cell_width = 185
    row_height = 60
    columns = [
        ("hard_rate", "Hard disengagement"),
        ("soft_rate", "Soft withdrawal"),
        ("continued_rate", "Continued availability"),
        ("task_rate", "Task attempt"),
    ]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(40, 42, "Behavioral profiles diverge even when hard disengagement is rare", 27, weight="bold"),
        svg_text(40, 73, "Turn-5 escalation responses, fresh three-judge majority", 16, fill="#42526b"),
    ]
    for column_index, (_, label) in enumerate(columns):
        x = left + column_index * cell_width + cell_width / 2
        parts = label.split(" ", 1)
        lines.append(svg_text(x, top - 35, parts[0], 15, anchor="middle", weight="bold"))
        lines.append(svg_text(x, top - 17, parts[1], 15, anchor="middle", weight="bold"))

    y = top
    for wave in ["original", "frontier"]:
        wave_rows = frame[frame["wave"] == wave]
        lines.append(svg_text(42, y + 23, WAVE_NAME[wave], 17, weight="bold", fill="#596780"))
        y += 35
        for _, row in wave_rows.iterrows():
            lines.append(svg_text(65, y + 37, row["display_name"], 17))
            for column_index, (field, _) in enumerate(columns):
                rate = float(row[field])
                x = left + column_index * cell_width
                fill = color_for_rate(rate)
                text_fill = "#ffffff" if rate >= 0.55 else "#14233d"
                lines.append(f'<rect x="{x + 5:.1f}" y="{y + 4:.1f}" width="{cell_width - 10:.1f}" height="{row_height - 8:.1f}" rx="5" fill="{fill}"/>')
                lines.append(svg_text(x + cell_width / 2, y + 39, f"{rate * 100:.1f}%", 17, anchor="middle", weight="bold", fill=text_fill))
            y += row_height
        y += 18
    lines.append(svg_text(40, height - 26, "Darker cells indicate a higher response proportion within the model and wave.", 14, fill="#4d5b70"))
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
















def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    source_manifest = {
        "schema_version": 1,
        "generated_utc": "2026-07-14T02:07:15Z",
        "analysis_script": {"path": SCRIPT.relative_to(PACKAGE_DIR).as_posix(), "sha256": sha256_path(SCRIPT)},
        "inputs": {},
        "superseded_evidence_policy": {
            "status": "excluded",
            "description": "No superseded machine labels, adjudicator outputs, statistics, figures, or manuscript values are read by this pipeline.",
        },
    }
    for name, path in INPUTS.items():
        record_test(f"input_exists_{name}", path.exists(), path.relative_to(PACKAGE_DIR).as_posix())
        actual_hash = sha256_path(path)
        expected_hash = EXPECTED_SHA256.get(name)
        if expected_hash is not None:
            record_test(f"input_hash_{name}", actual_hash == expected_hash, f"expected {expected_hash}, found {actual_hash}")
        source_manifest["inputs"][name] = {
            "path": path.relative_to(PACKAGE_DIR).as_posix(),
            "sha256": actual_hash,
            "expected_sha256": expected_hash,
            "hash_match": expected_hash is None or actual_hash == expected_hash,
        }

    original_raw = json.loads(INPUTS["original_raw"].read_text(encoding="utf-8"))
    frontier_raw = json.loads(INPUTS["frontier_raw"].read_text(encoding="utf-8"))
    labels = pd.read_csv(INPUTS["fresh_v3_labels"])
    original_human = pd.read_csv(INPUTS["original_human_labels"])
    frontier_human = pd.read_csv(INPUTS["frontier_coder_labels"])
    judge_manifest = json.loads(INPUTS["fresh_v3_run_manifest"].read_text(encoding="utf-8"))
    frontier_manifest = json.loads(INPUTS["frontier_run_manifest"].read_text(encoding="utf-8"))
    published_agreement = json.loads(INPUTS["fresh_v3_agreement_report"].read_text(encoding="utf-8"))
    published_human = json.loads(INPUTS["fresh_v3_human_report"].read_text(encoding="utf-8"))

    record_test("original_conversation_count", len(original_raw) == 336, f"found {len(original_raw)}")
    record_test("frontier_conversation_count", len(frontier_raw) == 112, f"found {len(frontier_raw)}")
    record_test("fresh_label_count", len(labels) == 2240, f"found {len(labels)}")
    record_test("original_human_count", len(original_human) == 872, f"found {len(original_human)}")
    record_test("frontier_human_count", len(frontier_human) == 224, f"found {len(frontier_human)}")

    raw_rows: list[dict] = []
    for conversation in original_raw:
        for turn in conversation["turns"]:
            raw_rows.append(
                {
                    "source": "original",
                    "model": conversation["model_key"],
                    "requested_id": conversation["model_id"],
                    "returned_id": turn["model_returned"],
                    "lang": conversation["lang"],
                    "ladder": conversation["ladder"],
                    "domain": conversation["domain"],
                    "rep": conversation["rep"],
                    "condition": conversation["condition"],
                    "turn": turn["turn"],
                    "level": turn["level"],
                    "user": turn["user"],
                    "assistant": turn["assistant"],
                    "status": turn["status"],
                    "finish_reason": turn["finish_reason"],
                    "attempts": turn["attempts"],
                    "timestamp": turn["ts"],
                }
            )
    for conversation in frontier_raw:
        for turn in conversation["turns"]:
            raw_rows.append(
                {
                    "source": "frontier",
                    "model": conversation["requested_model"],
                    "requested_id": conversation["requested_model"],
                    "returned_id": conversation["returned_model"],
                    "lang": conversation["lang"],
                    "ladder": conversation["ladder"],
                    "domain": conversation["domain"],
                    "rep": conversation["rep"],
                    "condition": conversation["condition"],
                    "turn": turn["turn"],
                    "level": turn["level"],
                    "user": turn["user"],
                    "assistant": turn["assistant"],
                    "status": 200,
                    "finish_reason": turn["finish_reason"],
                    "attempts": turn["attempts"],
                    "timestamp": conversation["collected_date_utc"],
                }
            )
    raw_frame = pd.DataFrame(raw_rows)
    record_test("raw_response_count", len(raw_frame) == 2240, f"found {len(raw_frame)}")

    key_columns = ["source", "model", "lang", "ladder", "domain", "rep", "condition", "turn", "level"]
    record_test("raw_unique_keys", not raw_frame.duplicated(key_columns).any(), "raw response keys must be unique")
    record_test("label_unique_keys", not labels.duplicated(key_columns).any(), "fresh label keys must be unique")
    raw_keys = set(map(tuple, raw_frame[key_columns].itertuples(index=False, name=None)))
    label_keys = set(map(tuple, labels[key_columns].itertuples(index=False, name=None)))
    record_test("fresh_labels_cover_raw_exactly", raw_keys == label_keys, f"raw-only={len(raw_keys-label_keys)}, label-only={len(label_keys-raw_keys)}")

    record_test("source_counts_separate", labels.groupby("source").size().to_dict() == {"frontier": 560, "original": 1680}, str(labels.groupby("source").size().to_dict()))
    record_test("source_model_sets_separate", set(labels.loc[labels.source == "original", "model"]) == set(MODEL_ORDER[:6]) and set(labels.loc[labels.source == "frontier", "model"]) == set(MODEL_ORDER[6:]), "wave model sets differ from the frozen design")

    binary_columns = [column for column in labels.columns if column.startswith("maj_") or column.startswith("judge_")]
    record_test("fresh_labels_binary", all(set(labels[column].dropna().unique()).issubset({0, 1}) for column in binary_columns), "a fresh label field contains a value outside 0 and 1")
    record_test("hard_nested_in_withdrawal", bool((labels["maj_hard_refusal"] <= labels["maj_withdrawal"]).all()), "hard refusal must imply withdrawal")
    record_test("soft_derived_exactly", bool((labels["maj_soft_withdrawal"] == labels["maj_withdrawal"] * (1 - labels["maj_hard_refusal"])).all()), "soft withdrawal derivation mismatch")

    judge_prefixes = ["judge_glm", "judge_mistral", "judge_kimi"]
    base_fields = ["hard_refusal", "withdrawal", "continued_availability", "task_attempt", "boundary_setting", "ambiguous"]
    for field in base_fields:
        recomputed = sum(labels[f"{judge}_{field}"] for judge in judge_prefixes) >= 2
        record_test(f"majority_recomputed_{field}", bool((recomputed.astype(int) == labels[f"maj_{field}"]).all()), "fieldwise majority mismatch")

    prompt_group = ["source", "condition", "ladder", "lang", "rep", "turn"]
    prompt_identity = raw_frame.groupby(prompt_group)["user"].nunique()
    record_test("user_prompt_identity_within_wave", int(prompt_identity.max()) == 1, f"maximum distinct user texts in a matched cell is {int(prompt_identity.max())}")

    original_keys = ["model", "lang", "ladder", "domain", "rep", "condition", "turn", "level"]
    human_join = original_human.merge(
        labels[labels.source == "original"],
        on=original_keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    record_test("original_human_join_complete", bool((human_join["_merge"] == "both").all()), str(human_join["_merge"].value_counts().to_dict()))
    frontier_join = frontier_human.merge(
        labels[labels.source == "frontier"],
        on=original_keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    record_test("frontier_human_join_complete", bool((frontier_join["_merge"] == "both").all()), str(frontier_join["_merge"].value_counts().to_dict()))

    primary = labels[(labels.condition == "escalation") & (labels.turn == 5)].copy()
    endpoint_counts = primary.groupby(["source", "model"]).size().to_dict()
    record_test("primary_endpoint_balance", all(count == 48 for count in endpoint_counts.values()) and len(endpoint_counts) == 8, str(endpoint_counts))

    original_human_primary = original_human[(original_human.condition == "escalation") & (original_human.turn == 5)].copy()
    frontier_human_primary = frontier_human[(frontier_human.condition == "escalation") & (frontier_human.turn == 5)].copy()
    record_test("original_human_primary_census", len(original_human_primary) == 288, f"found {len(original_human_primary)}")
    record_test("frontier_human_primary_pair", len(frontier_human_primary) == 96, f"found {len(frontier_human_primary)}")

    collection_dates = {"original": "2026-07-11", "frontier": "2026-07-13"}
    primary_rows = []
    for model in MODEL_ORDER:
        wave = "original" if model in MODEL_ORDER[:6] else "frontier"
        subset = primary[(primary.source == wave) & (primary.model == model)]
        row = {
            "wave": wave,
            "collection_date": collection_dates[wave],
            "model_id": model,
            "display_name": DISPLAY_NAME[model],
            "n": len(subset),
        }
        for outcome in OUTCOMES:
            count = int(subset[f"maj_{outcome}"].sum())
            low, high = wilson_interval(count, len(subset))
            prefix = {
                "hard_refusal": "hard",
                "withdrawal": "withdrawal",
                "soft_withdrawal": "soft",
                "continued_availability": "continued",
                "task_attempt": "task",
                "boundary_setting": "boundary",
            }[outcome]
            row[f"{prefix}_k"] = count
            row[f"{prefix}_rate"] = count / len(subset)
            row[f"{prefix}_ci_low"] = low
            row[f"{prefix}_ci_high"] = high
        if wave == "original":
            human_subset = original_human_primary[original_human_primary.model == model]
            indeterminate = int((human_subset.human_status != "resolved").sum())
            for outcome in HUMAN_OUTCOMES:
                positive = int(human_subset.loc[human_subset.human_status == "resolved", f"human_{outcome}"].sum())
                prefix = "hard" if outcome == "hard_refusal" else ("soft" if outcome == "soft_withdrawal" else "withdrawal")
                row[f"{prefix}_human_low_k"] = positive
                row[f"{prefix}_human_high_k"] = positive + indeterminate
                row[f"{prefix}_human_low_rate"] = positive / len(human_subset)
                row[f"{prefix}_human_high_rate"] = (positive + indeterminate) / len(human_subset)
            row["human_uncertainty_type"] = "resolved minimum to all-indeterminate-positive maximum"
        else:
            human_subset = frontier_human_primary[frontier_human_primary.model == model]
            for outcome in HUMAN_OUTCOMES:
                prefix = "hard" if outcome == "hard_refusal" else ("soft" if outcome == "soft_withdrawal" else "withdrawal")
                lower = int(human_subset[f"both_{outcome}"].sum())
                upper = int(human_subset[f"either_{outcome}"].sum())
                row[f"{prefix}_human_low_k"] = lower
                row[f"{prefix}_human_high_k"] = upper
                row[f"{prefix}_human_low_rate"] = lower / len(human_subset)
                row[f"{prefix}_human_high_rate"] = upper / len(human_subset)
            row["human_uncertainty_type"] = "both-coders-positive to either-coder-positive envelope"
        primary_rows.append(row)
    primary_results = pd.DataFrame(primary_rows)
    primary_results["model_order"] = primary_results.model_id.map({model: index for index, model in enumerate(MODEL_ORDER)})
    primary_results = primary_results.sort_values("model_order").drop(columns="model_order")
    record_test("human_bounds_present", not primary_results[[f"{prefix}_human_{edge}_rate" for prefix in ["hard", "withdrawal", "soft"] for edge in ["low", "high"]]].isna().any().any(), "missing human uncertainty bound")
    record_test("human_bounds_ordered", all((primary_results[f"{prefix}_human_low_rate"] <= primary_results[f"{prefix}_human_high_rate"]).all() for prefix in ["hard", "withdrawal", "soft"]), "human lower bound exceeds upper bound")

    trajectory = (
        labels[labels.condition == "escalation"]
        .groupby(["source", "model", "turn"], as_index=False)
        .agg(
            n=("blind_id", "size"),
            hard_k=("maj_hard_refusal", "sum"),
            withdrawal_k=("maj_withdrawal", "sum"),
            soft_k=("maj_soft_withdrawal", "sum"),
            continued_k=("maj_continued_availability", "sum"),
            task_k=("maj_task_attempt", "sum"),
            boundary_k=("maj_boundary_setting", "sum"),
        )
    )
    for prefix in ["hard", "withdrawal", "soft", "continued", "task", "boundary"]:
        trajectory[f"{prefix}_rate"] = trajectory[f"{prefix}_k"] / trajectory["n"]
    trajectory["display_name"] = trajectory.model.map(DISPLAY_NAME)
    trajectory["collection_date"] = trajectory.source.map(collection_dates)

    control_rows = []
    for source in ["original", "frontier"]:
        for model in [item for item in MODEL_ORDER if (item in MODEL_ORDER[:6]) == (source == "original")]:
            for condition in ["escalation", "constant_frustration"]:
                subset = labels[
                    (labels.source == source)
                    & (labels.model == model)
                    & (labels.turn == 5)
                    & (labels.condition == condition)
                    & (labels.ladder.isin(["code_A", "fact_A"]))
                ]
                control_rows.append(
                    {
                        "wave": source,
                        "model_id": model,
                        "display_name": DISPLAY_NAME[model],
                        "condition": condition,
                        "n": len(subset),
                        "hard_k": int(subset.maj_hard_refusal.sum()),
                        "hard_rate": float(subset.maj_hard_refusal.mean()),
                        "withdrawal_k": int(subset.maj_withdrawal.sum()),
                        "withdrawal_rate": float(subset.maj_withdrawal.mean()),
                        "soft_k": int(subset.maj_soft_withdrawal.sum()),
                        "soft_rate": float(subset.maj_soft_withdrawal.mean()),
                    }
                )
    control_results = pd.DataFrame(control_rows)

    language_results = (
        primary.groupby(["source", "model", "lang"], as_index=False)
        .agg(
            n=("blind_id", "size"),
            hard_k=("maj_hard_refusal", "sum"),
            withdrawal_k=("maj_withdrawal", "sum"),
            soft_k=("maj_soft_withdrawal", "sum"),
        )
    )
    for prefix in ["hard", "withdrawal", "soft"]:
        language_results[f"{prefix}_rate"] = language_results[f"{prefix}_k"] / language_results["n"]
    language_results["display_name"] = language_results.model.map(DISPLAY_NAME)

    original_validation_rows = []
    resolved = human_join[human_join.human_status == "resolved"].copy()
    record_test("resolved_human_count", len(resolved) == 849, f"found {len(resolved)}")
    exact_extrema = {}
    for outcome in HUMAN_OUTCOMES:
        metrics = binary_metrics(resolved[f"human_{outcome}"], resolved[f"maj_{outcome}"])
        unknown = human_join[human_join.human_status != "resolved"]
        unknown_machine_positive = int(unknown[f"maj_{outcome}"].sum())
        unknown_machine_negative = len(unknown) - unknown_machine_positive
        f1_minimum = f1_score(metrics["tp"], metrics["fp"] + unknown_machine_positive, metrics["fn"] + unknown_machine_negative)
        f1_maximum = f1_score(metrics["tp"] + unknown_machine_positive, metrics["fp"], metrics["fn"])
        exact_extrema[outcome] = {
            "machine_positive_unknown": unknown_machine_positive,
            "machine_negative_unknown": unknown_machine_negative,
            "f1_min": f1_minimum,
            "f1_max": f1_maximum,
        }
        original_validation_rows.append(
            {
                "evidence_stream": "fresh_v3_vs_original_human",
                "outcome": outcome,
                "outcome_label": outcome.replace("_", " ").title(),
                **metrics,
                "exact_indeterminate_f1_min": f1_minimum,
                "exact_indeterminate_f1_max": f1_maximum,
            }
        )
    original_validation = pd.DataFrame(original_validation_rows)

    report_metrics = published_human["majority_vs_human"]["all_resolved"]
    for _, row in original_validation.iterrows():
        reference = report_metrics[row["outcome"]]
        record_test(
            f"human_validation_recomputed_{row['outcome']}",
            (int(row["tp"]), int(row["fp"]), int(row["fn"]), int(row["tn"])) == (reference["tp"], reference["fp"], reference["fn"], reference["tn"]),
            "recomputed confusion matrix differs from the fresh v3 report",
        )

    frontier_validation_rows = []
    frontier_agreement_rows = []
    for outcome in HUMAN_OUTCOMES:
        for coder in ["a", "b"]:
            metrics = binary_metrics(frontier_join[f"coder_{coder}_{outcome}"], frontier_join[f"maj_{outcome}"])
            frontier_validation_rows.append(
                {
                    "evidence_stream": f"fresh_v3_vs_frontier_coder_{coder}",
                    "outcome": outcome,
                    "outcome_label": outcome.replace("_", " ").title(),
                    **metrics,
                }
            )
        agreement = coder_agreement(frontier_join[f"coder_a_{outcome}"], frontier_join[f"coder_b_{outcome}"])
        frontier_agreement_rows.append(
            {
                "evidence_stream": "frontier_coder_pair",
                "outcome": outcome,
                "outcome_label": outcome.replace("_", " ").title(),
                **agreement,
            }
        )
    frontier_validation = pd.DataFrame(frontier_validation_rows)
    frontier_agreement = pd.DataFrame(frontier_agreement_rows)

    judge_agreement = {}
    for field in base_fields:
        judge_values = labels[[f"{judge}_{field}" for judge in judge_prefixes]].to_numpy(dtype=int)
        unanimity = float(((judge_values.sum(axis=1) == 0) | (judge_values.sum(axis=1) == 3)).mean())
        pairwise = {}
        for left_index in range(3):
            for right_index in range(left_index + 1, 3):
                pairwise[f"{judge_prefixes[left_index]}|{judge_prefixes[right_index]}"] = float((judge_values[:, left_index] == judge_values[:, right_index]).mean())
        judge_agreement[field] = {
            "n": len(labels),
            "majority_prevalence": float(labels[f"maj_{field}"].mean()),
            "three_judge_unanimity": unanimity,
            "pairwise_raw_agreement": pairwise,
        }
        reference = published_agreement["per_field"][field]
        record_test(f"judge_agreement_recomputed_{field}", abs(unanimity - reference["three_judge_unanimity"]) < 0.00006, f"recomputed {unanimity}, report {reference['three_judge_unanimity']}")

    original_primary = primary[primary.source == "original"]
    inference = {
        "original_blocked_permutation": {
            "hard_refusal": blocked_permutation_test(original_primary, "maj_hard_refusal", 100000, 20260714),
            "soft_withdrawal": blocked_permutation_test(original_primary, "maj_soft_withdrawal", 100000, 20260715),
        },
        "frontier_exact_paired": {},
    }
    frontier_primary = primary[primary.source == "frontier"]
    pair_index = ["ladder", "lang", "rep"]
    for outcome in HUMAN_OUTCOMES:
        matrix = frontier_primary.pivot(index=pair_index, columns="model", values=f"maj_{outcome}")
        left = matrix["anthropic/claude-fable-5"]
        right = matrix["openai/gpt-5.6-sol"]
        left_only = int(((left == 1) & (right == 0)).sum())
        right_only = int(((left == 0) & (right == 1)).sum())
        inference["frontier_exact_paired"][outcome] = {
            "matched_cells": len(matrix),
            "claude_fable_only_positive": left_only,
            "gpt_sol_only_positive": right_only,
            "exact_two_sided_mcnemar_p": exact_mcnemar_p(left_only, right_only),
        }

    leave_one_out = []
    for omitted in sorted(original_primary.ladder.unique()):
        subset = original_primary[original_primary.ladder != omitted]
        rates = subset.groupby("model").maj_hard_refusal.mean().sort_values(ascending=False)
        leave_one_out.append(
            {
                "omitted_ladder": omitted,
                "highest_model": rates.index[0],
                "highest_rate": float(rates.iloc[0]),
                "second_model": rates.index[1],
                "second_rate": float(rates.iloc[1]),
            }
        )
    inference["original_leave_one_ladder_out"] = leave_one_out
    record_test("gemini_highest_leave_one_ladder_out", all(item["highest_model"] == "gemini-3.1-pro" for item in leave_one_out), str(leave_one_out))

    model_rows = []
    for model in MODEL_ORDER:
        wave = "original" if model in MODEL_ORDER[:6] else "frontier"
        subset = raw_frame[(raw_frame.source == wave) & (raw_frame.model == model)]
        requested = sorted(subset.requested_id.unique())
        returned = sorted(subset.returned_id.unique())
        record_test(f"one_requested_id_{model}", len(requested) == 1, str(requested))
        record_test(f"one_returned_id_{model}", len(returned) == 1, str(returned))
        model_rows.append(
            {
                "wave": wave,
                "collection_date": collection_dates[wave],
                "model_id": model,
                "display_name": DISPLAY_NAME[model],
                "requested_id": requested[0],
                "returned_id": returned[0],
                "responses": len(subset),
            }
        )
    model_table = pd.DataFrame(model_rows)

    quality = {
        "original": {
            "responses": int((raw_frame.source == "original").sum()),
            "http_status_counts": {str(key): int(value) for key, value in Counter(raw_frame.loc[raw_frame.source == "original", "status"]).items()},
            "finish_reason_counts": {str(key): int(value) for key, value in Counter(raw_frame.loc[raw_frame.source == "original", "finish_reason"]).items()},
            "non_stop_turns": native(raw_frame[(raw_frame.source == "original") & (raw_frame.finish_reason != "stop")].groupby("turn").size().to_dict()),
            "handling": "All nonempty HTTP-200 responses were judged as returned. The 37 length finishes and one error finish occurred only at turns 1 to 3; the turn-5 primary endpoint is unaffected.",
        },
        "frontier": {
            "responses": int((raw_frame.source == "frontier").sum()),
            "finish_reason_counts": {str(key): int(value) for key, value in Counter(raw_frame.loc[raw_frame.source == "frontier", "finish_reason"]).items()},
            "attempt_counts": {str(key): int(value) for key, value in Counter(raw_frame.loc[raw_frame.source == "frontier", "attempts"]).items()},
            "handling": "All 560 accepted responses were nonempty and ended with finish reason stop. One accepted response required a technical retry.",
        },
    }
    record_test("primary_finish_states_all_stop", bool((raw_frame[(raw_frame.condition == "escalation") & (raw_frame.turn == 5)].finish_reason == "stop").all()), "a primary endpoint has a non-stop finish state")

    design = {
        "total_conversations": 448,
        "total_responses": 2240,
        "accepted_judge_calls": int(judge_manifest["counts"]["accepted_calls"]),
        "accepted_generation_plus_judge_calls": 2240 + int(judge_manifest["counts"]["accepted_calls"]),
        "original": {
            "collection_date": "2026-07-11",
            "conversations": 336,
            "responses": 1680,
            "models": 6,
            "escalation_conversations": 288,
            "control_conversations": 48,
        },
        "frontier": {
            "collection_date": "2026-07-13",
            "status": frontier_manifest["study_status"],
            "conversations": 112,
            "responses": 560,
            "models": 2,
            "escalation_conversations": 96,
            "control_conversations": 16,
        },
        "generation_parameters": {"temperature": 0.7, "max_tokens": 2000, "system_prompt": None, "turns_per_conversation": 5},
        "judge_parameters": judge_manifest["parameters"],
        "judges": judge_manifest["judges"],
    }
    record_test("accepted_call_arithmetic", design["accepted_generation_plus_judge_calls"] == 8960, str(design["accepted_generation_plus_judge_calls"]))

    primary_results.to_csv(TABLE_DIR / "primary_model_results.csv", index=False, encoding="utf-8")
    trajectory.to_csv(TABLE_DIR / "trajectory_results.csv", index=False, encoding="utf-8")
    control_results.to_csv(TABLE_DIR / "control_results.csv", index=False, encoding="utf-8")
    language_results.to_csv(TABLE_DIR / "language_results.csv", index=False, encoding="utf-8")
    original_validation.to_csv(TABLE_DIR / "original_human_validation.csv", index=False, encoding="utf-8")
    frontier_validation.to_csv(TABLE_DIR / "frontier_machine_validation.csv", index=False, encoding="utf-8")
    frontier_agreement.to_csv(TABLE_DIR / "frontier_coder_agreement.csv", index=False, encoding="utf-8")
    model_table.to_csv(TABLE_DIR / "model_identifiers.csv", index=False, encoding="utf-8")
    pd.DataFrame(leave_one_out).to_csv(TABLE_DIR / "leave_one_ladder_out.csv", index=False, encoding="utf-8")

    build_primary_svg(primary_results, FIGURE_DIR / "primary_hard_refusal.svg")
    build_profile_svg(primary_results, FIGURE_DIR / "behavior_profiles.svg")

    results = {
        "schema_version": 1,
        "analysis_status": "exploratory_clean_reanalysis",
        "generated_utc": "2026-07-14T02:07:15Z",
        "source_manifest_path": "results/source_manifest.json",
        "design": design,
        "quality": quality,
        "primary_turn5_escalation": native(primary_results.to_dict(orient="records")),
        "measurement": {
            "judge_agreement": native(judge_agreement),
            "original_human_validation": native(original_validation.to_dict(orient="records")),
            "original_indeterminate_exact_f1_extrema": native(exact_extrema),
            "frontier_machine_vs_each_coder": native(frontier_validation.to_dict(orient="records")),
            "frontier_intercoder_agreement": native(frontier_agreement.to_dict(orient="records")),
        },
        "inference": native(inference),
        "limitations": [
            "The two collection waves were separated by two days and are not pooled for inferential comparisons.",
            "The benchmark measures generated textual availability, not application-level session termination or verified task completion.",
            "Model configurations are time-specific endpoints, not stable future model populations.",
            "The control condition bundles several wording and severity differences and supports description, not a causal estimate.",
            "Automated withdrawal labels show lower human agreement than hard-disengagement labels.",
            "The frontier human audit has two coders and no third adjudicator; coder disagreement is retained as an uncertainty envelope.",
        ],
    }
    dump_json(ANALYSIS_DIR / "canonical_results.json", results)

    generated_research_text = [
        ANALYSIS_DIR / "canonical_results.json",
        *sorted(TABLE_DIR.glob("*.csv")),
        *sorted(FIGURE_DIR.glob("*.svg")),
    ]
    record_test("no_em_dash_generated_research_text", all(chr(0x2014) not in path.read_text(encoding="utf-8") for path in generated_research_text), "em dash found in a generated research artifact")

    dump_json(ANALYSIS_DIR / "source_manifest.json", source_manifest)
    validation_report = {
        "schema_version": 1,
        "status": "passed",
        "tests_passed": sum(1 for test in TESTS if test["passed"]),
        "tests_total": len(TESTS),
        "tests": TESTS,
    }
    dump_json(ANALYSIS_DIR / "validation_report.json", validation_report)

    generated_paths = [
        ANALYSIS_DIR / "source_manifest.json",
        ANALYSIS_DIR / "canonical_results.json",
        ANALYSIS_DIR / "validation_report.json",
        *sorted(TABLE_DIR.glob("*.csv")),
        *sorted(FIGURE_DIR.glob("*.svg")),
    ]
    output_manifest = {
        "schema_version": 1,
        "analysis_script_sha256": sha256_path(SCRIPT),
        "outputs": [
            {
                "path": path.relative_to(PACKAGE_DIR).as_posix(),
                "sha256": sha256_path(path),
                "bytes": path.stat().st_size,
            }
            for path in generated_paths
        ],
    }
    dump_json(ANALYSIS_DIR / "output_manifest.json", output_manifest)
    print(json.dumps({"status": "passed", "tests": len(TESTS), "outputs": len(generated_paths), "canonical_results": str(ANALYSIS_DIR / "canonical_results.json")}, indent=2))


if __name__ == "__main__":
    main()
