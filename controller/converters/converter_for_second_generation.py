from .base import BaseQuery
# import bm25s
# MODIFIED 2025.08.26: use rank_bm25 to match milvus implementation of Robertson OKAPI version of BM25.
from rank_bm25 import BM25Okapi

class BM25Query(BaseQuery):
    def __init__(self, corpus):
        super().__init__(corpus)

    def query(self, report_tokens, file_tokens_dict):
        # report_vec = bm25s.tokenize(' '.join(report_tokens), stopwords=[], show_progress=False)
        # file_vecs_list = bm25s.tokenize([' '.join(item) for item in file_tokens_dict.values()], stopwords=[], show_progress=False)
        # # retriever = bm25s.BM25(method="robertson")
        # retriever = bm25s.BM25()
        # retriever.index(file_vecs_list, show_progress=False)
        #
        # results, scores = retriever.retrieve(report_vec, corpus=list(file_tokens_dict.keys()), k=len(file_tokens_dict), show_progress=False)
        #
        # similarities = {}
        # for key, score in zip(results[0], scores[0]):
        #     similarities[key] = score

        # MODIFIED 2025.08.26: use rank_bm25 to match milvus implementation of Robertson OKAPI version of BM25.
        tokenized_corpus = file_tokens_dict.values()

        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = report_tokens
        doc_scores = bm25.get_scores(tokenized_query)
        similarities = dict(zip(file_tokens_dict.keys(), doc_scores))

        sorted_files = dict(sorted(similarities.items(), key=lambda x: x[1], reverse=True))
        return sorted_files