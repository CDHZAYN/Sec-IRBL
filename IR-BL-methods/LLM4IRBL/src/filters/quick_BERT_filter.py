import os
import pickle
import torch

from corpus import Corpus
from .base_filter import BaseFilter
from tqdm import tqdm


class BERTFilter(BaseFilter):
    def __init__(self, corpus: Corpus, encoder, need_truncate=True):
        super().__init__(corpus)
        self.save_filepath = os.path.join(self.save_dir, f'{encoder.model_name}_truncated.pkl')
        self.model = encoder
        self.need_truncate = need_truncate
        if os.path.exists(self.save_filepath):
            with open(self.save_filepath, 'rb') as f:
                self.filtered_filename_dict = pickle.load(f)

    def filter(self, issue_item) -> dict[str, list[str]]:
        filepath_to_score_knn_dict = {}
        filepath_to_score_dict = {}
        issue_id = issue_item.issue_id
        issue_content = issue_item.report_content
        fixed_commit_hash = issue_item.commit_hash

        issue_content_embedding = self.model.embed(issue_content, truncate=self.need_truncate)
        corpus_dict = self.corpus.get_corpus_dict(fixed_commit_hash)
        filename_to_simi_score_dict = {}
        for filename, file_content in corpus_dict.items():
            file_content_embedding = self.model.embed(file_content, truncate=True)
            simi_score = torch.sum(torch.max(issue_content_embedding @ file_content_embedding.T, dim=1).values).item()
            filename_to_simi_score_dict[filename] = simi_score
        filename_to_simi_score_dict = dict(sorted(filename_to_simi_score_dict.items(), key=lambda x: x[1], reverse=True))
        self.filtered_filename_dict[issue_id] = filename_to_simi_score_dict

