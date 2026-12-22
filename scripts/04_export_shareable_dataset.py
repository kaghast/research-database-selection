"""Export a record-level dataset that can be shared publicly: bibliographic identifiers,
database membership and all derived labels, without abstracts or keywords.

Usage: python -I scripts/04_export_shareable_dataset.py outputs/records_topics.pkl data/derived/records_shareable.csv
"""
import sys
import pandas as pd

df = pd.read_pickle(sys.argv[1])
cols = {'rid': 'record_id', 'db': 'database', 'cluster': 'unique_record_id', 'group': 'exclusive_group',
        'is_rep': 'is_representative', 'DOI': 'doi', 'Title': 'title', 'year': 'year',
        'Source title': 'source_title', 'Document Type': 'document_type',
        'Methodology - GPT': 'methodology_gpt', 'GEMINI': 'methodology_gemini', 'topic': 'topic_cluster'}
out = df[list(cols)].rename(columns=cols)
out['topic_cluster'] = 'T' + (out['topic_cluster'] + 1).astype(str)
out.to_csv(sys.argv[2], index=False)
print(out.shape)
