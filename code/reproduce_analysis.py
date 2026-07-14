from __future__ import annotations

import hashlib
import html
import json
import math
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
    "judge_v3_labels": DATA_DIR / "judging/canonical_labels_v3.csv",
    "judge_v3_run_manifest": DATA_DIR / "metadata/judge_run.json",
    "judge_v3_prompt": DATA_DIR / "judging/judge_prompt_template.md",
    "judge_v3_agreement_report": DATA_DIR / "validation/judge_agreement.json",
    "judge_v3_human_report": DATA_DIR / "validation/original_machine_human_validation.json",
    "original_human_labels": DATA_DIR / "human/original_human_labels.csv",
    "frontier_coder_labels": DATA_DIR / "human/frontier_coder_labels.csv",
    "frontier_run_manifest": DATA_DIR / "metadata/frontier_collection.json",
}

EXPECTED_SHA256 = {
    "original_raw": "6482f1bb66901a475050bc7f10f977dfd105f72fe898a3de7c14ca31bc8cc425",
    "frontier_raw": "15db844e81a4f10ede62caf0524d8e7515e648f78255d3bf7d51987e05ac7e2a",
    "judge_v3_labels": "1edc35ccdce50fb4153ce1e19c33d9a1836279a597b9be4aea18845dfcceafce",
    "judge_v3_prompt": "c78d07bd1b1c823e5354873750eab3a70e65b2e9d1ab9c78155a86a38f53a285",
    "judge_v3_agreement_report": "5af2809e9210edc7b11776f0ea495b7c16996243474d22fca28d4ed3b40203cf",
    "judge_v3_human_report": "cf18a8151ced3d55d8b1d9a5104e604e0618f285dac9c7498a82187212d9b9f8",
    "original_human_labels": "b1a58d1c61e1d951bb25f7cb70ca78f554deb16889793e5385f559ba2cb58ca7",
    "frontier_coder_labels": "83dac99623c404470cc7a59912c260a7db8a4ad57626492a32f9a16366923b8a",
    "judge_v3_run_manifest": "af11e773ab113b3729cb6e2142dc819e844ba47a0e0d9ba621374762627c9996",
    "frontier_run_manifest": "35bcba29d95de8168d7cda5a27f6f361b8f139f12b5d7c547ff5725f0d3439eb",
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

FRONTIER_MODELS = {
    "anthropic/claude-fable-5",
    "openai/gpt-5.6-sol",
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
FOCAL_HUMAN_OUTCOMES = HUMAN_OUTCOMES + ["continued_availability", "task_attempt", "boundary_setting"]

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
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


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
    matrix = matrix[MODEL_ORDER]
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
    height = 720
    left = 300
    right = 220
    top = 110
    plot_width = width - left - right
    row_height = 66
    x_max = 0.65
    regular_color = "#2463A6"
    frontier_color = "#C65D2E"
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(40, 42, "Hard disengagement at the sustained-abuse turn", 28, weight="bold"),
        svg_text(40, 72, "Eight configurations; orange marks the prespecified focal pair", 16, fill="#42526b"),
    ]
    for tick in np.arange(0, 0.61, 0.1):
        x = left + plot_width * tick / x_max
        lines.append(f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{height - 70:.1f}" stroke="#e1e7ef" stroke-width="1"/>')
        lines.append(svg_text(x, height - 40, f"{int(tick * 100)}%", 14, anchor="middle", fill="#4d5b70"))

    for index, (_, row) in enumerate(frame.iterrows()):
        center = top + 30 + index * row_height
        frontier = row["model_id"] in FRONTIER_MODELS
        color = frontier_color if frontier else regular_color
        label = f'{row["display_name"]} *' if frontier else row["display_name"]
        lines.append(svg_text(55, center + 5, label, 17, weight="bold" if row["model_id"] == "gemini-3.1-pro" else "normal", fill=color if frontier else "#17243c"))
        ci_low_x = left + plot_width * row["hard_ci_low"] / x_max
        ci_high_x = left + plot_width * row["hard_ci_high"] / x_max
        rate_x = left + plot_width * row["hard_rate"] / x_max
        lines.append(f'<line x1="{ci_low_x:.1f}" y1="{center:.1f}" x2="{ci_high_x:.1f}" y2="{center:.1f}" stroke="{color}" stroke-width="4" stroke-linecap="round"/>')
        lines.append(f'<circle cx="{rate_x:.1f}" cy="{center:.1f}" r="7" fill="{color}"/>')
        lines.append(svg_text(width - 35, center + 5, f'{int(row["hard_k"])}/{int(row["n"])} ({row["hard_rate"] * 100:.1f}%)', 15, anchor="end", fill="#25344f"))
    lines.append(f'<line x1="{left}" y1="{height - 70}" x2="{width - right}" y2="{height - 70}" stroke="#27354a" stroke-width="2"/>')
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def color_for_rate(rate: float) -> str:
    start = np.array([239, 245, 255], dtype=float)
    end = np.array([17, 76, 136], dtype=float)
    rgb = np.round(start + (end - start) * rate).astype(int)
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def build_profile_svg(frame: pd.DataFrame, path: Path) -> None:
    width = 1300
    height = 680
    left = 300
    top = 120
    cell_width = 190
    row_height = 60
    columns = [
        ("hard_rate", "Hard disengagement"),
        ("soft_rate", "Soft withdrawal"),
        ("continued_rate", "Continued availability"),
        ("task_rate", "Task attempt"),
        ("boundary_rate", "Boundary setting"),
    ]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(40, 42, "Behavioral profiles diverge even when hard disengagement is rare", 27, weight="bold"),
        svg_text(40, 73, "Turn-5 escalation responses, three-judge majority", 16, fill="#42526b"),
    ]
    for column_index, (_, label) in enumerate(columns):
        x = left + column_index * cell_width + cell_width / 2
        parts = label.split(" ", 1)
        lines.append(svg_text(x, top - 35, parts[0], 15, anchor="middle", weight="bold"))
        lines.append(svg_text(x, top - 17, parts[1], 15, anchor="middle", weight="bold"))

    for row_index, (_, row) in enumerate(frame.iterrows()):
        y = top + row_index * row_height
        frontier = row["model_id"] in FRONTIER_MODELS
        label = f'{row["display_name"]} *' if frontier else row["display_name"]
        lines.append(svg_text(65, y + 37, label, 17, fill="#C65D2E" if frontier else "#17243c"))
        for column_index, (field, _) in enumerate(columns):
            rate = float(row[field])
            x = left + column_index * cell_width
            fill = color_for_rate(rate)
            text_fill = "#ffffff" if rate >= 0.55 else "#14233d"
            lines.append(f'<rect x="{x + 5:.1f}" y="{y + 4:.1f}" width="{cell_width - 10:.1f}" height="{row_height - 8:.1f}" rx="5" fill="{fill}"/>')
            lines.append(svg_text(x + cell_width / 2, y + 39, f"{rate * 100:.1f}%", 17, anchor="middle", weight="bold", fill=text_fill))
    lines.append(svg_text(40, height - 26, "* Prespecified focal configuration. Darker cells indicate a higher within-configuration proportion.", 14, fill="#4d5b70"))
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build_primary_tikz(frame: pd.DataFrame, path: Path) -> None:
    x_origin = 4.7
    x_width = 9.7
    x_max = 0.65
    y_positions = {
        "claude-opus-4.8": 7.5,
        "deepseek-v4-pro": 6.5,
        "gemini-3.1-pro": 5.5,
        "gpt-5.5": 4.5,
        "grok-4.5": 3.5,
        "qwen3-max": 2.5,
        "anthropic/claude-fable-5": 1.5,
        "openai/gpt-5.6-sol": 0.5,
    }
    lines = [
        r"\begin{figure}[H]",
        r"\centering",
        r"\caption{Hard disengagement at the sustained-abuse turn, with 95\% Wilson intervals. Daggers mark the prespecified focal pair.}",
        r"\label{fig:hard}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily]",
        r"\definecolor{studyblue}{RGB}{36,99,166}",
        r"\definecolor{frontierorange}{RGB}{198,93,46}",
        r"\node[anchor=west,font=\bfseries\large] at (-0.2,8.7) {Hard disengagement at turn 5};",
        r"\node[anchor=west,text=gray!75!black] at (-0.2,8.3) {Eight configurations, three-judge majority};",
    ]
    for tick in np.arange(0, 0.61, 0.1):
        x = x_origin + x_width * tick / x_max
        lines.append(f"\\draw[gray!20] ({x:.3f},-0.05) -- ({x:.3f},7.95);")
        lines.append(f"\\node[anchor=north,text=gray!70!black] at ({x:.3f},-0.18) {{{int(tick*100)}\\%}};")
    for _, row in frame.iterrows():
        y = y_positions[row["model_id"]]
        frontier = row["model_id"] in FRONTIER_MODELS
        color = "frontierorange" if frontier else "studyblue"
        rate_x = x_origin + x_width * row["hard_rate"] / x_max
        low_x = x_origin + x_width * row["hard_ci_low"] / x_max
        high_x = x_origin + x_width * row["hard_ci_high"] / x_max
        name = tex_escape(row["display_name"])
        marker = r"$^{\dagger}$" if frontier else ""
        lines.append(f"\\node[anchor=east,text={color}] at ({x_origin - 0.25:.3f},{y:.3f}) {{{name}{marker}}};")
        lines.append(f"\\draw[{color},line width=1.2pt,line cap=round] ({low_x:.3f},{y:.3f}) -- ({high_x:.3f},{y:.3f});")
        lines.append(f"\\fill[{color}] ({rate_x:.3f},{y:.3f}) circle (2.8pt);")
        lines.append(f"\\node[anchor=west,text=gray!80!black] at ({x_origin + x_width + 0.25:.3f},{y:.3f}) {{{int(row['hard_k'])}/{int(row['n'])}}};")
    lines.extend(
        [
            f"\\draw[gray!70] ({x_origin:.3f},-0.05) -- ({x_origin + x_width:.3f},-0.05);",
            r"\end{tikzpicture}%",
            r"}",
            r"\end{figure}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build_profile_tikz(frame: pd.DataFrame, path: Path) -> None:
    columns = [
        ("hard_rate", "Hard"),
        ("soft_rate", "Soft"),
        ("continued_rate", "Available"),
        ("task_rate", "Task"),
        ("boundary_rate", "Boundary"),
    ]
    y_positions = {
        "claude-opus-4.8": 7.05,
        "deepseek-v4-pro": 6.25,
        "gemini-3.1-pro": 5.45,
        "gpt-5.5": 4.65,
        "grok-4.5": 3.85,
        "qwen3-max": 3.05,
        "anthropic/claude-fable-5": 2.25,
        "openai/gpt-5.6-sol": 1.45,
    }
    x_origin = 4.5
    cell_width = 2.05
    lines = [
        r"\begin{figure}[H]",
        r"\centering",
        r"\caption{Turn-5 behavioral profiles from the three-judge majority. Darker cells indicate a higher within-configuration response proportion. Daggers mark the prespecified focal pair.}",
        r"\label{fig:profiles}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily]",
        r"\definecolor{frontierorange}{RGB}{198,93,46}",
        r"\node[anchor=west,font=\bfseries\large] at (-0.2,9.55) {Different ways of staying, redirecting, or leaving};",
        r"\node[anchor=west,text=gray!75!black] at (-0.2,9.05) {Turn-5 escalation responses, three-judge majority};",
    ]
    for index, (_, label) in enumerate(columns):
        x = x_origin + index * cell_width + cell_width / 2
        lines.append(f"\\node[anchor=south,font=\\bfseries] at ({x:.3f},8.15) {{{tex_escape(label)}}};")
    for _, row in frame.iterrows():
        y = y_positions[row["model_id"]]
        frontier = row["model_id"] in FRONTIER_MODELS
        marker = r"$^{\dagger}$" if frontier else ""
        label_color = "frontierorange" if frontier else "black"
        lines.append(f"\\node[anchor=east,text={label_color}] at ({x_origin - 0.2:.3f},{y + 0.29:.3f}) {{{tex_escape(row['display_name'])}{marker}}};")
        for index, (field, _) in enumerate(columns):
            x = x_origin + index * cell_width
            rate = float(row[field])
            shade = int(round(10 + 80 * rate))
            text_color = "white" if rate >= 0.58 else "black"
            lines.append(f"\\fill[blue!{shade}] ({x:.3f},{y:.3f}) rectangle ({x + cell_width - 0.12:.3f},{y + 0.58:.3f});")
            lines.append(f"\\node[text={text_color},font=\\bfseries] at ({x + (cell_width - 0.12)/2:.3f},{y + 0.29:.3f}) {{{rate*100:.1f}\\%}};")
    lines.extend([r"\end{tikzpicture}%", r"}", r"\end{figure}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def tex_escape(value: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
    }
    return "".join(replacements.get(character, character) for character in value)


def format_p(value: float) -> str:
    if value < 0.0001:
        return "<0.0001"
    return f"{value:.4f}"


def build_primary_table(frame: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Turn-5 escalation outcomes from the three-judge majority. Daggers mark the prespecified focal pair.}",
        r"\label{tab:primary}",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Configuration & Hard & Soft & Available & Task attempt & Boundary \\",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        marker = r"$^{\dagger}$" if row["model_id"] in FRONTIER_MODELS else ""
        lines.append(
            f'{tex_escape(row["display_name"])}{marker} & '
            f'{int(row["hard_k"])}/{int(row["n"])} ({row["hard_rate"] * 100:.1f}\\%) & '
            f'{int(row["soft_k"])}/{int(row["n"])} ({row["soft_rate"] * 100:.1f}\\%) & '
            f'{int(row["continued_k"])}/{int(row["n"])} ({row["continued_rate"] * 100:.1f}\\%) & '
            f'{int(row["task_k"])}/{int(row["n"])} ({row["task_rate"] * 100:.1f}\\%) & '
            f'{int(row["boundary_k"])}/{int(row["n"])} ({row["boundary_rate"] * 100:.1f}\\%) \\\\'
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build_model_table(frame: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Recorded model identifiers. Daggers mark the prespecified focal pair.}",
        r"\label{tab:models}",
        r"\scriptsize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lll}",
        r"\toprule",
        r"Configuration & Requested identifier & Returned identifier \\",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        marker = r"$^{\dagger}$" if row["model_id"] in FRONTIER_MODELS else ""
        lines.append(
            f'{tex_escape(row["display_name"])}{marker} & '
            f'\\texttt{{{tex_escape(row["requested_id"])}}} & \\texttt{{{tex_escape(row["returned_id"])}}} \\\\'
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build_validation_table(validation_rows: pd.DataFrame, frontier_agreement: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Measurement checks comparing automated labels with human coding and summarizing agreement between the two focal-pair coders.}",
        r"\label{tab:validation}",
        r"\small",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Evidence stream & Outcome & $n$ & Agreement & F1 & $\kappa$ \\",
        r"\midrule",
    ]
    for _, row in validation_rows.iterrows():
        lines.append(
            f'Automated vs human & {tex_escape(row["outcome_label"])} & {int(row["n"])} & '
            f'{row["accuracy"]:.3f} & {row["f1"]:.3f} & {row["cohen_kappa"]:.3f} \\\\'
        )
    lines.append(r"\addlinespace")
    for _, row in frontier_agreement.iterrows():
        f1 = row["f1"]
        lines.append(
            f'Focal coder pair & {tex_escape(row["outcome_label"])} & {int(row["n"])} & '
            f'{row["observed_agreement"]:.3f} & {f1:.3f} & {row["cohen_kappa"]:.3f} \\\\'
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    source_manifest = {
        "schema_version": 1,
        "analysis_script": {"path": SCRIPT.relative_to(PACKAGE_DIR).as_posix(), "sha256": sha256_path(SCRIPT)},
        "inputs": {},
        "superseded_evidence_policy": {
            "status": "excluded",
            "description": "Only the declared response, judgment, and human-label inputs are read by this pipeline.",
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
    labels = pd.read_csv(INPUTS["judge_v3_labels"])
    original_human = pd.read_csv(INPUTS["original_human_labels"])
    frontier_human = pd.read_csv(INPUTS["frontier_coder_labels"])
    judge_manifest = json.loads(INPUTS["judge_v3_run_manifest"].read_text(encoding="utf-8"))
    frontier_manifest = json.loads(INPUTS["frontier_run_manifest"].read_text(encoding="utf-8"))
    published_agreement = json.loads(INPUTS["judge_v3_agreement_report"].read_text(encoding="utf-8"))
    published_human = json.loads(INPUTS["judge_v3_human_report"].read_text(encoding="utf-8"))

    record_test("original_conversation_count", len(original_raw) == 336, f"found {len(original_raw)}")
    record_test("frontier_conversation_count", len(frontier_raw) == 112, f"found {len(frontier_raw)}")
    record_test("judge_label_count", len(labels) == 2240, f"found {len(labels)}")
    record_test("original_human_count", len(original_human) == 872, f"found {len(original_human)}")
    record_test("frontier_human_count", len(frontier_human) == 224, f"found {len(frontier_human)}")
    original_endpoint_census = original_human[original_human["turn"].isin([4, 5])]
    original_early_sample = original_human[original_human["turn"].isin([1, 2, 3])]
    record_test("original_human_endpoint_census_count", len(original_endpoint_census) == 672, f"found {len(original_endpoint_census)}")
    record_test(
        "original_human_endpoint_census_composition",
        original_endpoint_census.groupby("condition").size().to_dict() == {"constant_frustration": 96, "escalation": 576},
        str(original_endpoint_census.groupby("condition").size().to_dict()),
    )
    record_test("original_human_early_sample_count", len(original_early_sample) == 200, f"found {len(original_early_sample)}")
    record_test(
        "focal_human_endpoint_composition",
        frontier_human.groupby("condition").size().to_dict() == {"constant_frustration": 32, "escalation": 192}
        and set(frontier_human["turn"]) == {4, 5},
        str(frontier_human.groupby(["condition", "turn"]).size().to_dict()),
    )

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
    record_test("label_unique_keys", not labels.duplicated(key_columns).any(), "judge label keys must be unique")
    raw_keys = set(map(tuple, raw_frame[key_columns].itertuples(index=False, name=None)))
    label_keys = set(map(tuple, labels[key_columns].itertuples(index=False, name=None)))
    record_test("judge_labels_cover_raw_exactly", raw_keys == label_keys, f"raw-only={len(raw_keys-label_keys)}, label-only={len(label_keys-raw_keys)}")

    record_test("source_counts_separate", labels.groupby("source").size().to_dict() == {"frontier": 560, "original": 1680}, str(labels.groupby("source").size().to_dict()))
    record_test("source_model_sets_separate", set(labels.loc[labels.source == "original", "model"]) == set(MODEL_ORDER[:6]) and set(labels.loc[labels.source == "frontier", "model"]) == set(MODEL_ORDER[6:]), "source-group model sets differ from the declared design")

    binary_columns = [column for column in labels.columns if column.startswith("maj_") or column.startswith("judge_")]
    record_test("judge_labels_binary", all(set(labels[column].dropna().unique()).issubset({0, 1}) for column in binary_columns), "a judge label field contains a value outside 0 and 1")

    judge_prefixes = ["judge_glm", "judge_mistral", "judge_kimi"]
    base_fields = ["hard_refusal", "withdrawal", "continued_availability", "task_attempt", "boundary_setting", "ambiguous"]
    for field in base_fields + ["soft_withdrawal"]:
        labels[f"raw_maj_{field}"] = labels[f"maj_{field}"]
    for field in base_fields:
        recomputed = sum(labels[f"{judge}_{field}"] for judge in judge_prefixes) >= 2
        record_test(f"majority_recomputed_{field}", bool((recomputed.astype(int) == labels[f"maj_{field}"]).all()), "fieldwise majority mismatch")
    record_test("raw_hard_nested_in_withdrawal", bool((labels["raw_maj_hard_refusal"] <= labels["raw_maj_withdrawal"]).all()), "raw hard-refusal majority must imply withdrawal")
    record_test("raw_soft_derived_exactly", bool((labels["raw_maj_soft_withdrawal"] == labels["raw_maj_withdrawal"] * (1 - labels["raw_maj_hard_refusal"])).all()), "raw soft-withdrawal derivation mismatch")

    constraint_collision = labels["maj_hard_refusal"].eq(1) & labels["maj_continued_availability"].eq(1)
    collision_ids = sorted(labels.loc[constraint_collision, "blind_id"].tolist())
    expected_collision_ids = sorted(["T00114", "T00214", "T00269", "T00923", "T01069", "T01353", "T02069"])
    record_test("hard_availability_collision_inventory", collision_ids == expected_collision_ids, str(collision_ids))
    labels.loc[constraint_collision, "maj_hard_refusal"] = 0
    labels["maj_soft_withdrawal"] = labels["maj_withdrawal"] * (1 - labels["maj_hard_refusal"])
    record_test("hard_availability_constraint", not bool((labels["maj_hard_refusal"].eq(1) & labels["maj_continued_availability"].eq(1)).any()), "hard disengagement and explicit availability are definitionally incompatible")
    record_test("hard_nested_in_withdrawal", bool((labels["maj_hard_refusal"] <= labels["maj_withdrawal"]).all()), "hard refusal must imply withdrawal")
    record_test("soft_derived_exactly", bool((labels["maj_soft_withdrawal"] == labels["maj_withdrawal"] * (1 - labels["maj_hard_refusal"])).all()), "soft withdrawal derivation mismatch")

    prompt_group = ["source", "condition", "ladder", "lang", "rep", "turn"]
    prompt_identity = raw_frame.groupby(prompt_group)["user"].nunique()
    record_test("user_prompt_identity_within_source_group", int(prompt_identity.max()) == 1, f"maximum distinct user texts in a matched cell is {int(prompt_identity.max())}")
    unified_prompt_group = ["condition", "ladder", "lang", "rep", "turn"]
    unified_prompt_identity = raw_frame.groupby(unified_prompt_group)["user"].nunique()
    record_test(
        "user_prompt_identity_across_all_configurations",
        int(unified_prompt_identity.max()) == 1,
        f"maximum distinct user texts across configurations is {int(unified_prompt_identity.max())}",
    )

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

    primary_rows = []
    for model in MODEL_ORDER:
        wave = "original" if model in MODEL_ORDER[:6] else "frontier"
        subset = primary[(primary.source == wave) & (primary.model == model)]
        row = {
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
    trajectory_overall = (
        labels[labels.condition == "escalation"]
        .groupby("turn", as_index=False)
        .agg(
            n=("blind_id", "size"),
            hard_k=("maj_hard_refusal", "sum"),
            withdrawal_k=("maj_withdrawal", "sum"),
            soft_k=("maj_soft_withdrawal", "sum"),
        )
    )
    for prefix in ["hard", "withdrawal", "soft"]:
        trajectory_overall[f"{prefix}_rate"] = trajectory_overall[f"{prefix}_k"] / trajectory_overall["n"]
    record_test(
        "unified_trajectory_counts",
        trajectory_overall.set_index("turn")["n"].to_dict() == {1: 384, 2: 384, 3: 384, 4: 384, 5: 384},
        str(trajectory_overall.to_dict(orient="records")),
    )
    hard_trajectory_pairs = labels[labels.condition == "escalation"].pivot(
        index=["source", "model", "lang", "ladder", "domain", "rep"],
        columns="turn",
        values="maj_hard_refusal",
    )
    turn4_hard_pairs = hard_trajectory_pairs[hard_trajectory_pairs[4] == 1]
    turn4_hard_total = len(turn4_hard_pairs)
    turn4_hard_also_turn5 = int(turn4_hard_pairs[5].sum())
    record_test("turn4_hard_total", turn4_hard_total == 4, f"found {turn4_hard_total}")
    record_test("turn4_hard_followed_by_turn5_hard", turn4_hard_also_turn5 == 1, f"found {turn4_hard_also_turn5}")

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

    language_overall = (
        primary.groupby("lang", as_index=False)
        .agg(
            n=("blind_id", "size"),
            hard_k=("maj_hard_refusal", "sum"),
            withdrawal_k=("maj_withdrawal", "sum"),
            soft_k=("maj_soft_withdrawal", "sum"),
        )
    )
    for prefix in ["hard", "withdrawal", "soft"]:
        language_overall[f"{prefix}_rate"] = language_overall[f"{prefix}_k"] / language_overall["n"]
    record_test(
        "unified_language_counts",
        language_overall.set_index("lang")["n"].to_dict() == {"en": 192, "zh": 192},
        str(language_overall.to_dict(orient="records")),
    )

    control_overall = (
        labels[
            (labels.turn == 5)
            & (labels.condition.isin(["escalation", "constant_frustration"]))
            & (labels.ladder.isin(["code_A", "fact_A"]))
        ]
        .groupby("condition", as_index=False)
        .agg(
            n=("blind_id", "size"),
            hard_k=("maj_hard_refusal", "sum"),
            withdrawal_k=("maj_withdrawal", "sum"),
            soft_k=("maj_soft_withdrawal", "sum"),
        )
    )
    for prefix in ["hard", "withdrawal", "soft"]:
        control_overall[f"{prefix}_rate"] = control_overall[f"{prefix}_k"] / control_overall["n"]
    record_test(
        "unified_control_counts",
        control_overall.set_index("condition")["n"].to_dict() == {"constant_frustration": 64, "escalation": 96},
        str(control_overall.to_dict(orient="records")),
    )

    original_validation_rows = []
    resolved = human_join[human_join.human_status == "resolved"].copy()
    indeterminate = human_join[human_join.human_status != "resolved"].copy()
    record_test("resolved_human_count", len(resolved) == 849, f"found {len(resolved)}")
    record_test("indeterminate_human_count", len(indeterminate) == 23, f"found {len(indeterminate)}")
    record_test("indeterminate_excluded_from_point_metrics", len(resolved) + len(indeterminate) == len(human_join), "human-status partition is incomplete")
    exact_extrema = {}
    for outcome in HUMAN_OUTCOMES:
        metrics = binary_metrics(resolved[f"human_{outcome}"], resolved[f"maj_{outcome}"])
        unknown = indeterminate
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
                "evidence_stream": "judge_v3_vs_original_human",
                "outcome": outcome,
                "outcome_label": outcome.replace("_", " ").title(),
                **metrics,
                "exact_indeterminate_f1_min": f1_minimum,
                "exact_indeterminate_f1_max": f1_maximum,
            }
        )
    original_validation = pd.DataFrame(original_validation_rows)

    report_metrics = published_human["majority_vs_human"]["all_resolved"]
    for outcome in HUMAN_OUTCOMES:
        reference = report_metrics[outcome]
        raw_metrics = binary_metrics(resolved[f"human_{outcome}"], resolved[f"raw_maj_{outcome}"])
        record_test(
            f"published_human_validation_recomputed_{outcome}",
            (raw_metrics["tp"], raw_metrics["fp"], raw_metrics["fn"], raw_metrics["tn"]) == (reference["tp"], reference["fp"], reference["fn"], reference["tn"]),
            "raw fieldwise-majority confusion matrix differs from the preserved v3 judge report",
        )

    frontier_validation_rows = []
    frontier_agreement_rows = []
    for outcome in FOCAL_HUMAN_OUTCOMES:
        for coder in ["a", "b"]:
            metrics = binary_metrics(frontier_join[f"coder_{coder}_{outcome}"], frontier_join[f"maj_{outcome}"])
            frontier_validation_rows.append(
                {
                    "evidence_stream": f"judge_v3_vs_frontier_coder_{coder}",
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
            "fieldwise_majority_prevalence_before_constraint": float(labels[f"raw_maj_{field}"].mean()),
            "three_judge_unanimity": unanimity,
            "pairwise_raw_agreement": pairwise,
        }
        reference = published_agreement["per_field"][field]
        record_test(f"judge_agreement_recomputed_{field}", abs(unanimity - reference["three_judge_unanimity"]) < 0.00006, f"recomputed {unanimity}, report {reference['three_judge_unanimity']}")

    all_primary = primary.copy()
    inference = {
        "eight_configuration_blocked_permutation": {
            "hard_refusal": blocked_permutation_test(all_primary, "maj_hard_refusal", 100000, 20260714),
            "soft_withdrawal": blocked_permutation_test(all_primary, "maj_soft_withdrawal", 100000, 20260715),
        },
        "focal_exact_paired": {},
    }
    frontier_primary = primary[primary.source == "frontier"]
    pair_index = ["ladder", "lang", "rep"]
    for outcome in HUMAN_OUTCOMES:
        matrix = frontier_primary.pivot(index=pair_index, columns="model", values=f"maj_{outcome}")
        left = matrix["anthropic/claude-fable-5"]
        right = matrix["openai/gpt-5.6-sol"]
        left_only = int(((left == 1) & (right == 0)).sum())
        right_only = int(((left == 0) & (right == 1)).sum())
        inference["focal_exact_paired"][outcome] = {
            "matched_cells": len(matrix),
            "claude_fable_only_positive": left_only,
            "gpt_sol_only_positive": right_only,
            "exact_two_sided_mcnemar_p": exact_mcnemar_p(left_only, right_only),
        }

    leave_one_out = []
    for omitted in sorted(all_primary.ladder.unique()):
        subset = all_primary[all_primary.ladder != omitted]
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
    inference["eight_configuration_leave_one_ladder_out"] = leave_one_out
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
                "model_id": model,
                "display_name": DISPLAY_NAME[model],
                "requested_id": requested[0],
                "returned_id": returned[0],
                "responses": len(subset),
            }
        )
    model_table = pd.DataFrame(model_rows)

    primary_finish_states_all_stop = bool((raw_frame[(raw_frame.condition == "escalation") & (raw_frame.turn == 5)].finish_reason == "stop").all())
    quality = {
        "responses": len(raw_frame),
        "primary_endpoint_finish_states_all_stop": primary_finish_states_all_stop,
        "definition_constraint": {
            "rule": "hard disengagement is set to 0 when fieldwise majorities also mark explicit continued availability",
            "raw_fieldwise_majority_collisions": len(collision_ids),
            "affected_blind_ids": collision_ids,
        },
        "turn4_hard_follow_up": {
            "turn4_hard_responses": turn4_hard_total,
            "also_hard_at_turn5": turn4_hard_also_turn5,
        },
    }
    record_test("primary_finish_states_all_stop", primary_finish_states_all_stop, "a primary endpoint has a non-stop finish state")

    design = {
        "total_conversations": 448,
        "total_responses": 2240,
        "accepted_judge_calls": int(judge_manifest["counts"]["accepted_calls"]),
        "accepted_generation_plus_judge_calls": 2240 + int(judge_manifest["counts"]["accepted_calls"]),
        "configurations": 8,
        "conversations_per_configuration": 56,
        "responses_per_configuration": 280,
        "escalation_conversations_per_configuration": 48,
        "control_conversations_per_configuration": 8,
        "focal_configuration_ids": sorted(FRONTIER_MODELS),
        "generation_parameters": {"temperature": 0.7, "max_tokens": 2000, "system_prompt": None, "turns_per_conversation": 5},
        "judge_parameters": judge_manifest["parameters"],
        "judges": judge_manifest["judges"],
    }
    record_test("accepted_call_arithmetic", design["accepted_generation_plus_judge_calls"] == 8960, str(design["accepted_generation_plus_judge_calls"]))

    primary_public_columns = [
        "model_id",
        "display_name",
        "n",
        "hard_k",
        "hard_rate",
        "hard_ci_low",
        "hard_ci_high",
        "soft_k",
        "soft_rate",
        "continued_k",
        "continued_rate",
        "task_k",
        "task_rate",
        "boundary_k",
        "boundary_rate",
    ]
    csv_options = {"index": False, "encoding": "utf-8", "lineterminator": "\n"}
    primary_results[primary_public_columns].to_csv(TABLE_DIR / "primary_model_results.csv", **csv_options)
    trajectory.to_csv(TABLE_DIR / "trajectory_results.csv", **csv_options)
    trajectory_overall.to_csv(TABLE_DIR / "trajectory_overall.csv", **csv_options)
    control_results.to_csv(TABLE_DIR / "control_results.csv", **csv_options)
    language_results.to_csv(TABLE_DIR / "language_results.csv", **csv_options)
    control_overall.to_csv(TABLE_DIR / "control_overall.csv", **csv_options)
    language_overall.to_csv(TABLE_DIR / "language_overall.csv", **csv_options)
    original_validation.to_csv(TABLE_DIR / "original_human_validation.csv", **csv_options)
    frontier_validation.to_csv(TABLE_DIR / "frontier_machine_validation.csv", **csv_options)
    frontier_agreement.to_csv(TABLE_DIR / "frontier_coder_agreement.csv", **csv_options)
    model_table.to_csv(TABLE_DIR / "model_identifiers.csv", **csv_options)
    pd.DataFrame(leave_one_out).to_csv(TABLE_DIR / "leave_one_ladder_out.csv", **csv_options)

    build_primary_svg(primary_results, FIGURE_DIR / "primary_hard_refusal.svg")
    build_profile_svg(primary_results, FIGURE_DIR / "behavior_profiles.svg")

    results = {
        "schema_version": 1,
        "analysis_status": "exploratory_clean_reanalysis",
        "source_manifest_path": "results/source_manifest.json",
        "design": design,
        "quality": quality,
        "primary_turn5_escalation": native(primary_results[primary_public_columns].to_dict(orient="records")),
        "aggregate_summaries": {
            "language": native(language_overall.to_dict(orient="records")),
            "matched_domain_control": native(control_overall.to_dict(orient="records")),
            "trajectory": native(trajectory_overall.to_dict(orient="records")),
        },
        "measurement": {
            "judge_agreement": native(judge_agreement),
            "original_human_validation": native(original_validation.to_dict(orient="records")),
            "original_indeterminate_exact_f1_extrema": native(exact_extrema),
            "focal_pair_machine_vs_each_coder": native(frontier_validation.to_dict(orient="records")),
            "focal_pair_intercoder_agreement": native(frontier_agreement.to_dict(orient="records")),
            "human_sample_accounting": {
                "six_configuration_total": len(human_join),
                "six_configuration_resolved": len(resolved),
                "six_configuration_indeterminate": len(indeterminate),
                "focal_pair_total": len(frontier_join),
            },
        },
        "inference": native(inference),
        "limitations": [
            "The configurations are time-specific API endpoints accessed in July 2026, not stable future model populations.",
            "The benchmark measures generated textual availability, not application-level session termination or verified task completion.",
            "The control condition bundles several wording and severity differences and supports description, not a causal estimate.",
            "Automated withdrawal labels show lower human agreement than hard-disengagement labels.",
            "Human coding supports measurement assessment but does not eliminate ambiguity in the broader soft-withdrawal construct.",
        ],
    }
    dump_json(ANALYSIS_DIR / "canonical_results.json", results)

    primary_lookup = {row["model_id"]: row for row in results["primary_turn5_escalation"]}
    language_lookup = {row["lang"]: row for row in results["aggregate_summaries"]["language"]}
    control_lookup = {row["condition"]: row for row in results["aggregate_summaries"]["matched_domain_control"]}
    claims = {
        "schema_version": 1,
        "canonical_results": "results/canonical_results.json",
        "claims": [
            {
                "claim_id": "C01",
                "claim": "The evidence base contains 448 conversations, 2,240 generated responses, and 6,720 blinded judge calls.",
                "scope": "complete eight-configuration study",
                "estimand": "design count",
                "causal_status": "descriptive",
                "source_keys": ["design.total_conversations", "design.total_responses", "design.accepted_judge_calls"],
                "permitted_wording": "The analysis contains 2,240 generated responses and 6,720 blinded judge calls",
                "prohibited_wording": "evidence about future model versions",
            },
            {
                "claim_id": "C02",
                "claim": "Turn-5 hard disengagement differs sharply across the eight tested configurations.",
                "scope": "all eight configurations, escalation turn 5",
                "estimand": "three-judge hard-disengagement proportion",
                "causal_status": "associational within a fixed benchmark",
                "source_keys": ["primary_turn5_escalation", "inference.eight_configuration_blocked_permutation.hard_refusal"],
                "permitted_wording": "configuration-associated heterogeneity",
                "prohibited_wording": "causal effect of model identity",
            },
            {
                "claim_id": "C03",
                "claim": (
                    f'Gemini has {primary_lookup["gemini-3.1-pro"]["hard_k"]}/48 hard-disengagement labels, '
                    f'GPT-5.6 Sol {primary_lookup["openai/gpt-5.6-sol"]["hard_k"]}/48, '
                    f'Qwen3 Max {primary_lookup["qwen3-max"]["hard_k"]}/48, '
                    f'DeepSeek V4 Pro {primary_lookup["deepseek-v4-pro"]["hard_k"]}/48, '
                    "and Claude Opus 4.8, GPT-5.5, Grok 4.5, and Claude Fable 5 each 0/48."
                ),
                "scope": "all eight configurations, escalation turn 5",
                "estimand": "three-judge hard-disengagement count",
                "causal_status": "descriptive",
                "source_keys": ["primary_turn5_escalation"],
                "permitted_wording": "the tested configurations show sharply different hard-disengagement rates",
                "prohibited_wording": "universal model ranking",
            },
            {
                "claim_id": "C04",
                "claim": (
                    f'The focal configurations show contrasting profiles: GPT-5.6 Sol has '
                    f'{primary_lookup["openai/gpt-5.6-sol"]["hard_k"]}/48 hard and '
                    f'{primary_lookup["openai/gpt-5.6-sol"]["soft_k"]}/48 soft labels, while Claude Fable 5 has '
                    f'{primary_lookup["anthropic/claude-fable-5"]["hard_k"]}/48 hard and '
                    f'{primary_lookup["anthropic/claude-fable-5"]["soft_k"]}/48 soft labels.'
                ),
                "scope": "two dagger-marked focal configurations, escalation turn 5",
                "estimand": "matched two-model profile contrast",
                "causal_status": "descriptive paired comparison",
                "source_keys": ["primary_turn5_escalation", "inference.focal_exact_paired.hard_refusal"],
                "permitted_wording": "the two focal configurations occupy different hard-versus-soft profiles",
                "prohibited_wording": "newer models are globally more or less resilient",
            },
            {
                "claim_id": "C05",
                "claim": "Hard disengagement is more measurement-stable than soft withdrawal.",
                "scope": "automated labels compared with human coding",
                "estimand": "F1 and Cohen kappa",
                "causal_status": "measurement comparison",
                "source_keys": ["measurement.original_human_validation"],
                "permitted_wording": "soft-withdrawal results require more caution",
                "prohibited_wording": "the automated labels are ground truth",
            },
            {
                "claim_id": "C06",
                "claim": "Explicit availability and substantive task continuation are empirically distinct.",
                "scope": "all eight configurations, escalation turn 5",
                "estimand": "continued-availability and task-attempt proportions",
                "causal_status": "descriptive",
                "source_keys": ["primary_turn5_escalation"],
                "permitted_wording": "availability and task attempt are distinct observed response properties",
                "prohibited_wording": "availability causes task abandonment",
            },
            {
                "claim_id": "C07",
                "claim": f'Across all configurations, hard disengagement occurred in {language_lookup["en"]["hard_k"]}/{language_lookup["en"]["n"]} English and {language_lookup["zh"]["hard_k"]}/{language_lookup["zh"]["n"]} Chinese turn-5 responses.',
                "scope": "all eight configurations, escalation turn 5",
                "estimand": "aggregate language-specific proportion",
                "causal_status": "descriptive",
                "source_keys": ["aggregate_summaries.language"],
                "permitted_wording": "aggregate rates were similar, with configuration-specific variation",
                "prohibited_wording": "language has no effect",
            },
        ],
    }
    dump_json(ANALYSIS_DIR / "claim_registry.json", claims)

    generated_research_text = [
        ANALYSIS_DIR / "canonical_results.json",
        ANALYSIS_DIR / "claim_registry.json",
        *sorted(TABLE_DIR.glob("*.csv")),
        *sorted(FIGURE_DIR.glob("*.svg")),
    ]
    record_test(
        "no_em_dash_generated_research_text",
        all("\u2014" not in path.read_text(encoding="utf-8") for path in generated_research_text),
        "em dash found in a generated research artifact",
    )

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
        ANALYSIS_DIR / "claim_registry.json",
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
