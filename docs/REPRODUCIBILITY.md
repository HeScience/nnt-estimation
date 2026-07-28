# Reproducibility Guide

## Environment

Use Python 3.13 or later and install dependencies with:

```bash
python -m pip install -r requirements.txt
```

The current-model manifest records the runtime and client-library versions used for the locked
replication in `autoresearch/current_model_update/manifest.json`.

## Workflow

1. Obtain permitted source data directly from the original providers.
2. For the MIMIC-IV component, complete PhysioNet credentialing and configure a local
   read-only MIMIC-IV database path; do not upload that database or derived row-level files.
3. Review the frozen prompt configuration before running a model evaluation.
4. Set API credentials in local environment variables only.
5. Run the relevant processing and analysis scripts in `scripts/` or the current-model tools in
   `autoresearch/`.

The aggregate outputs included in `results/` are the public verification target for this
release. Re-running source acquisition can change provider availability or source content, so
reproduction should preserve the documented cohort and protocol decisions.

## Scope limitation

This repository publishes research materials, not a clinical decision-support system. Any
quantitative treatment-effect estimate should be retrieved from context-matched evidence and
verified before clinical use.
