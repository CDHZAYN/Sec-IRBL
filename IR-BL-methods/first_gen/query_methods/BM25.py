from .base import BaseQuery
# MODIFIED 2025.08.26: use rank_bm25 to match milvus implementation of Robertson OKAPI version of BM25.
from rank_bm25 import BM25Okapi

class BM25Query(BaseQuery):
    def __init__(self, corpus):
        super().__init__(corpus)

    def query(self, report_tokens, file_tokens_dict):
        tokenized_corpus = file_tokens_dict.values()

        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = report_tokens
        doc_scores = bm25.get_scores(tokenized_query)
        similarities = dict(zip(file_tokens_dict.keys(), doc_scores))

        sorted_files = dict(sorted(similarities.items(), key=lambda x: x[1], reverse=True))
        return sorted_files