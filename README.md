# Database selection and the representation of AI-related architectural research

Code, configuration and derived data for the article:

> [Authors] ([Year]). Database selection and the representation of AI-related architectural research: a comparative bibliometric study of Web of Science, Scopus, the Avery Index and TR Dizin. *Design Studies*, [volume], [article number]. [DOI]

The study compares how four bibliographic databases represent artificial intelligence (AI) research in architecture. It combines science mapping (Stage 1, VOSviewer) with categorical statistical tests (Stage 2, Python) to ask whether the topics, terminology and research types visible in the literature depend on the database from which it is compiled.

## Repository structure

```
.
├── README.md
├── LICENSE                     MIT licence (code)
├── LICENSE-DATA                CC BY 4.0 (derived data and configuration)
├── CITATION.cff
├── requirements.txt
├── run_all.sh                  reproduces every Stage 2 result from the merged export
├── config/
│   ├── keyword_dictionary.csv        rules that merge keyword variants (Section 4.1)
│   ├── methodology_crosswalk.csv     GPT and Gemini labels mapped to nine families (Section 4.3)
│   ├── topic_labels.csv              labels and top terms of the ten topic clusters (Appendix A)
│   └── vosviewer_network_summary.csv network sizes from VOSviewer (Tables 5 and 6)
├── scripts/
│   ├── 01_prepare.py                 deduplication and mutually exclusive groups
│   ├── 02_stage2_statistics.py       H1–H3 tests, RQ2a sensitivity, RQ3a concentration, RQ3b agreement
│   ├── 03_stage1_density_and_checks.py  network density (RQ3a), robustness and corpus checks
│   ├── 04_export_shareable_dataset.py   record-level dataset without abstracts
│   └── 05_draw_manual_coding_sample.py  stratified sample for manual coding
├── data/
│   ├── raw/                    merged database exports (not distributed, see below)
│   └── derived/
│       └── records_shareable.csv     identifiers, database membership and all derived labels
├── outputs/
│   ├── stage2.json             all Stage 2 statistics
│   ├── stage1_checks.json      robustness and corpus checks
│   └── tables/                 contingency tables, shares and residuals
├── search/                     search strings and retrieval dates
├── prompts/                    LLM prompts used for methodology labels
├── vosviewer/                  VOSviewer map and network files, thesaurus files
└── manual_coding/              manual coding sample and coder agreement
```

## Data

The analysis starts from one semicolon-separated file that merges the exports of the four databases (7,814 records):

| Database | Records exported | Unique records |
| --- | --- | --- |
| Scopus | 5,878 | 5,834 |
| Web of Science Core Collection | 1,757 | 1,752 |
| Avery Index to Architectural Periodicals | 119 | 118 |
| TR Dizin | 60 | 54 |

After deduplication by DOI and normalised title, 6,196 unique records remain. Each is assigned to one of five mutually exclusive groups: Scopus only (4,285), Scopus and WoS (1,529), WoS only (211), Avery Index (118) and TR Dizin only (53).

The merged file contains abstracts and keywords supplied under the terms of use of the database providers, so it is not distributed here. `data/derived/records_shareable.csv` contains, for every exported record, its identifiers (DOI, title, year, source, document type), its database, its unique-record and group assignment, both methodology labels and its topic cluster. With access to the databases, the raw file can be rebuilt from the search strings in `search/`.

Columns expected in `data/raw/merged_exports.csv`:

`Source; Authors; Title; Year; Source title; Cited by; DOI; Abstract; Author Keywords; Index Keywords; Publisher; ISSN; Document Type; Methodology - GPT; GEMINI`

`Source` takes the values `Scopus`, `WOS`, `Avery Index to Architectural Periodicals` and `TR Dizin`. `Methodology - GPT` and `GEMINI` hold the methodology labels assigned by the two language models (prompts in `prompts/`).

## Reproducing the results

Requires Python 3.13. Install the pinned packages and run the pipeline from the repository root:

```bash
pip install -r requirements.txt
./run_all.sh
```

The full run takes about one minute. All random steps use seed 42 (K-means, permutations, silhouette sample), so results are identical across runs with the pinned versions.

| Script | Produces | Article |
| --- | --- | --- |
| `01_prepare.py` | `data/derived/records.pkl` | Section 4.1 |
| `02_stage2_statistics.py` | `outputs/stage2.json`, `outputs/tables/H*.csv`, `full_*_shares.csv` | Tables 7–12, Section 4.3 |
| `03_stage1_density_and_checks.py` | `outputs/tables/stage1_network_density.csv`, `outputs/stage1_checks.json` | Table 7, Sections 2.3 and 5.5 |
| `04_export_shareable_dataset.py` | `data/derived/records_shareable.csv` | Data availability |
| `05_draw_manual_coding_sample.py` | `manual_coding/sample_300_ids.csv` | Section 4.3 |

Stage 1 (science mapping) was carried out in VOSviewer 1.6.21 and cannot be scripted. The settings are given in Section 4.2 of the article, and the map and network files are in `vosviewer/`.

## Main results

| Hypothesis | χ² | df | Cramér's V | Effect |
| --- | --- | --- | --- | --- |
| H1 Methodology (GPT labels) | 397.73 | 56 | 0.127 | Small |
| H2 Topic cluster | 1,084.19 | 36 | 0.209 | Medium |
| H3 Author keyword | 399.70 | 40 | 0.086 | Small |

All tests p < .001 (asymptotic and permutation). See `outputs/stage2.json` for residuals, robustness checks and the RQ3b agreement measures.

## Citation

Please cite the article above. Citation metadata for this repository is in `CITATION.cff`.

## Licence

Code: MIT (`LICENSE`). Derived data and configuration files: CC BY 4.0 (`LICENSE-DATA`).

## Contact

[Corresponding author, affiliation, e-mail]
