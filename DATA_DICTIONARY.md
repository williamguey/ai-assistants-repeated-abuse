# Data dictionary

## Raw response corpora

Each conversation records the requested model, returned model, language, prompt ladder, task domain, repetition, condition, and five ordered turns. Each turn contains the user text, assistant text, response status, finish reason, attempt count, response identifier when available, and timestamp.

## Canonical judge labels

canonical_labels_v3.csv has one row for each of 2,240 generated responses. The maj_ columns are fieldwise majority labels from three blinded judges. Judge-specific binary fields are retained so agreement can be recomputed. maj_soft_withdrawal is derived as withdrawal without hard disengagement.

## Human validation

The files under data/human contain the human coding used to assess the automated outcomes. They are inputs to measurement validation, not substitutes for the canonical response labels.

## Analysis outputs

results/canonical_results.json is the source of truth for reported numerical results. results/tables/primary_model_results.csv contains the primary eight-configuration outcome table. The remaining CSV files contain trajectory, language, control, robustness, model-identifier, and measurement summaries. results/figures contains the two SVG figures generated from the same canonical results.
