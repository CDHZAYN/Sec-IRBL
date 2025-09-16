import os.path
import pickle

from util import util
from corpus import Corpus


class BaseFilter:
    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.save_dir = os.path.join(util.data_dir, 'filter')
        self.filtered_filename_dict = {} # issue ids as keys, and ranked unified filename lists as values.

        self.ratio = 0.1 # only keep top 10% of all files in the corpus at specific commit.

        if not os.path.exists(self.save_dir):
            os.mkdir(self.save_dir)
        self.save_filepath = os.path.join(self.save_dir, 'base.pkl')

    def save(self):
        with open(self.save_filepath, 'wb') as f:
            pickle.dump(self.filtered_filename_dict, f)

    def filter(self, queries: dict[str, str], fixed_commit_hash_list: list[str]) -> dict[str, list[str]]:
        """
        pre-filtering for LLM Reranker(s).
        :param queries: a dict with issue ids as keys, and summary+descriptions as values.
        :param fixed_commit_hash_list: a list of fixed commit hashes referring to queries. Notice that the length of queries must be the same with that of fixed_commit_hash_list.
        :return: a dict with issue id as keys, and ranked unified filename as values.
        """
        assert len(queries) == len(fixed_commit_hash_list)
        return {}