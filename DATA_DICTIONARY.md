# Data dictionary

## Raw response corpora

Each conversation records the requested model, returned model, language, prompt ladder, task domain, repetition, condition, and five ordered turns. Each turn includes the exact user text, assistant text, HTTP status, finish reason, attempts, response identifier when available, and timestamp.

## Canonical judge labels

`canonical_labels_v3.csv` has one row for each of 2,240 generated responses. The `maj_` columns are fieldwise majority labels from three blinded judges. Judge-specific binary fields are retained so agreement can be recomputed. `maj_soft_withdrawal` is derived as withdrawal without hard disengagement.

## Human labels

`original_human_labels.csv` contains 872 original-wave labels. Indeterminate labels remain indeterminate. It contains human coding fields only. `frontier_coder_labels.csv` retains both independent coder streams and their both-positive and either-positive envelopes for 224 frontier responses.

## Analysis outputs

`results/canonical_results.json` is the source of truth for reported numerical results. `results/tables` contains machine-readable CSV summaries, and `results/figures` contains SVG figures generated from the same result tables.
