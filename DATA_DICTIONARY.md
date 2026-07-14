# Data dictionary

## Raw response corpora

Each conversation records the requested model, returned model, language, prompt ladder, task domain, repetition, condition, and five ordered turns. Each turn contains the user text, assistant text, response status, finish reason, attempt count, response identifier when available, and timestamp.

## Canonical judge labels

canonical_labels_v3.csv has one row for each of 2,240 generated responses. The maj_ columns preserve fieldwise majority labels from three blinded judges, and judge-specific binary fields are retained so agreement can be recomputed. The analysis applies one definitional consistency rule: if the fieldwise majority marks both hard disengagement and explicit continued availability, hard disengagement is set to 0 because the response states a route to resume. Soft withdrawal is then derived as withdrawal without hard disengagement. The untouched fieldwise and judge-specific labels remain in the input file.

## Human validation

The files under data/human contain the human coding used to assess the automated outcomes. The six-configuration file contains 872 responses: all 672 turn-4 and turn-5 responses from both conditions plus 200 sampled earlier responses. Point metrics use 849 resolved labels; 23 indeterminate labels are excluded from point estimates and retained for exact sensitivity bounds. The focal-pair file contains all 224 turn-4 and turn-5 responses from both conditions for the two dagger-marked configurations.

## Analysis outputs

results/canonical_results.json is the source of truth for reported numerical results. results/tables/primary_model_results.csv contains the primary eight-configuration outcome table. The remaining CSV files contain trajectory, language, control, robustness, model-identifier, and measurement summaries. results/figures contains the two SVG figures generated from the same canonical results.
