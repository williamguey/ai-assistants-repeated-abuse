# How AI Assistants Respond to Repeated Abuse: reproducibility package

This repository contains the preserved data and executable analysis for the study.

## Contents

- data/raw: response corpora for all eight configurations and accepted generation metadata.
- data/stimuli: benchmark prompts extracted from the preserved corpora.
- data/judging: the three-judge prompt, blinded targets, call records, parsed labels, and canonical labels.
- data/human: human coding used to assess measurement quality.
- data/metadata: model identifiers, design parameters, collection records, and judge configuration.
- data/validation: source validation and measurement reports.
- code: collection, judging, and analysis programs.
- results: canonical results, machine-readable tables, SVG figures, and validation manifests.

## Reproduce the analysis

Python 3.12 was used for the accepted run.

    python -m venv .venv
    python -m pip install -r requirements.txt
    python code/reproduce_analysis.py
    python verify_package.py

The analysis verifies input hashes, row counts, field constraints, response-label coverage, model identifiers, prompt identity, human-label joins, the complete eight-configuration matched design, and generated results.

## Scope

The analysis is exploratory and describes eight recorded API configurations accessed in July 2026 on a fixed bilingual benchmark. The primary comparison uses 48 matched escalation endpoints per configuration.
