# Public Repository Release Plan

## Objective

Publish a transparent, reviewer- and reader-facing repository for the NNT-estimation
study without distributing controlled-access MIMIC-IV material, scraped source corpora, or
raw model-call records.

## Public Scope

- analysis and data-processing code;
- frozen prompts and current-model protocol metadata;
- aggregate, non-patient-level result tables and selected figures;
- documentation describing reproducibility and data-access boundaries.

## Explicit Exclusions

- MIMIC-IV source data and derived row-level artifacts;
- credentialed-access database files;
- scraped source corpora and raw abstracts;
- raw API responses, run logs, and local credentials.

## Acceptance Criteria

- The GitHub repository is public and contains no controlled data or credentials.
- The README clearly distinguishes public aggregate results from source data that require
  separate access.
- The public materials point readers to the private submission repository only where
  appropriate and do not promise data that are not distributed.
- A tagged semantic release records the exact public snapshot.
