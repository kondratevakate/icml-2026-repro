# Data

No research data is stored in this repository. Data lives under `C:\Projects\data` (synced between the owner's two laptops)
and, for some datasets, in a cold cloud bucket or on a backup drive. The full map of where each dataset lives and
which repos read it is `C:\Projects\data\_registry\WHERE.md` (regenerate with
`python -I C:\Projects\data\_registry\tools\where.py`); the source of truth is the registry
`C:\Projects\data\_registry\datasets.json`. Rules for using data: `C:\Projects\data\AGENTS.md`.

## What this code mentions (code grep, 2026-12-17)

A mention is not proof of use; edit this list by hand when you know better.

| dataset or folder | kind | GB | tiers | flags |
|---|---|---:|---|---|
| diabetes-safety | project-output | 0.00 | laptop | only-copy |
| mimic-iv-ext-cdm-1.1 | registered | 0.02 | laptop | only-copy DUA |
| ml-venue-fulltext-2025-2026-v1 | registered | 6.61 | laptop + upstream |  |
| ml-venue-listings-2024-2026-v1 | registered | 0.54 | laptop + upstream |  |
| sleep-edf | registered |  | gcs |  |
| support2 | registered | <0.01 | laptop | only-copy |

Tiers: laptop = `C:\Projects\data`; gcs = cloud bucket; backup drive = verified copy on an external drive;
upstream = re-downloadable from the source. Flags: only-copy = laptop is the only copy; DUA = credentialed or
restricted data (do not copy outside the owner's machines without the owner's OK).
