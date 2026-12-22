# Manual coding of research methodology

`sample_300_ids.csv` lists the stratified sample of 300 unique records (seed 42) drawn by
`scripts/05_draw_manual_coding_sample.py`. The coding sheet with abstracts is generated locally and is not committed.

Add after coding:

- `coding_scheme.md`: category definitions and decision rules given to coders
- `coded_sample.csv`: `unique_record_id` and the three coders' labels
- `agreement.md`: Fleiss' kappa among coders and agreement between coders and each model

If the sample used in the article was drawn differently, replace `sample_300_ids.csv` with that sample.
