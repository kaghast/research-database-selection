# VOSviewer files (Stage 1)

Add the files used to build the co-occurrence networks (VOSviewer 1.6.21):

- `<database>_abstract_map.txt` and `<database>_abstract_network.txt` (Map > Save)
- `<database>_keyword_map.txt` and `<database>_keyword_network.txt`
- `thesaurus_terms.txt` and `thesaurus_keywords.txt`, if a thesaurus file was used
- the input file for each database (for example, the Scopus CSV or WoS tab-delimited export), if its terms of use allow

Settings: binary counting, association strength normalisation, resolution 1.00, minimum cluster size 1.
Minimum occurrences: abstract-based WoS 10, Scopus 20, Avery 10, TR Dizin 3; keyword-based WoS 10, Scopus 20, Avery 10, TR Dizin 2.
Network sizes are summarised in `config/vosviewer_network_summary.csv`.
