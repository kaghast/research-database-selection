#!/usr/bin/env bash
# Reproduces all analyses from the merged export. Run from the repository root.
set -euo pipefail
RAW=data/raw/merged_exports.csv
mkdir -p data/derived outputs/tables
python -I scripts/01_prepare.py "$RAW" data/derived/records.pkl
python -I scripts/02_stage2_statistics.py data/derived/records.pkl outputs config
python -I scripts/03_stage1_density_and_checks.py outputs/records_topics.pkl config outputs
python -I scripts/04_export_shareable_dataset.py outputs/records_topics.pkl data/derived/records_shareable.csv
