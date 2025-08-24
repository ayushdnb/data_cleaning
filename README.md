# Text-Curation Pipeline (Windows-friendly)

Stages:
1. Normalize → `01_normalize_unicode.py`
2. Language filter → `03_language_filter.py`
3. Safety skim (PII/secrets) → `04_safety_skim.py`
4. Quality gate → `05_quality_metrics.py`
5. Orchestrator → `pipeline_run.py`

## Quickstart (PowerShell)
```pwsh
python pipeline_run.py --raw_glob "C:\Kishan\Data refining\gutenberg\**\*.txt" --workdir "C:\Kishan\Data refining"
