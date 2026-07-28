# NNT Estimation

Public code and aggregate results for the study of large language model estimates of
relative risk, absolute risk reduction, and number needed to treat.

This repository is the public companion to the manuscript submission. It provides the
analysis workflow, frozen prompts, protocol metadata, non-patient-level result summaries,
and selected figures needed to inspect the reported findings. It does not provide clinical
recommendations or a decision-support tool.

## What this release supports

The study evaluates whether large language models can estimate quantitative treatment effects
from model knowledge alone. The current-generation replication runs three models on a locked
165-pair validation cohort, without retuning the prompts. The central reproducible outputs are
the aggregate accuracy, coverage, and paired strategy-comparison summaries in
[`results/current_model_update/`](results/current_model_update/).

## Data-access boundary

This is intentionally not a redistribution of every input used in the study.

- MIMIC-IV and any patient-level or row-level derived artifacts are not included. MIMIC-IV is
  available to credentialed users through https://physionet.org/content/mimiciv/ under its
  data-use agreement.
- Scraped source corpora and raw abstracts are not redistributed. The study’s public source
  families are TheNNT.com (https://www.thennt.com), the Cochrane Library
  (https://www.cochranelibrary.com), and ClinicalTrials.gov (https://clinicaltrials.gov).
- Raw API responses, run logs, and local credentials are not included. The repository instead
  provides frozen prompts, protocol hashes, and aggregate results.

See [`docs/DATA_ACCESS.md`](docs/DATA_ACCESS.md) and
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the exact scope.

## Repository layout

- `scripts/` — source-data processing, model evaluation, statistical analysis, and figure code.
- `autoresearch/` — current-model evaluation code, frozen prompts, and protocol metadata.
- `results/` — aggregate, non-patient-level result tables and analysis summaries.
- `figures/` — selected nonrestricted manuscript figures.

## Reproducibility

Install the documented Python dependencies, obtain source data through the original providers,
and set provider credentials only in your local environment. Do not commit credentials or
controlled data. Detailed guidance is in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Version

Public release version: `0.1.0`.
