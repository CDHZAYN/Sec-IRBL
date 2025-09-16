import os.path
import pickle
import os
from glob import glob
import csv

from util import util
from corpus import Corpus
from evaluate import evaluate


class PrefilterLoader:
    def __init__(self, corpus):
        self.corpus = corpus
        project = util.args.project
        category = util.args.category
        prefilter = 'BLIA'

        input_filepath = os.path.join(util.data_dir, 'input.csv')
        prefilter_rank_filepath = os.path.join(util.data_dir, 'filter', f'{prefilter}.pkl')

        with open(input_filepath, 'r') as f:
            reader = csv.DictReader(f)
            gt_dict = {}
            for row in reader:
                issue_id = row['issue_id']
                gt_list = row['files'].split('\n')
                gt_list = list(set(map(lambda x: x.split('@')[1], gt_list)))
                gt_dict[issue_id] = gt_list

        with open(prefilter_rank_filepath, 'rb') as f:
            prefilter_result_list = pickle.load(f)

        self.filtered_file_dict = {}

        for (issue_id, bug_category, path_score_dict, modified_files) in prefilter_result_list:
            if issue_id not in gt_dict:
                continue
            issue_item = corpus.get_issue_item(issue_id)
            source_file_list = corpus.get_corpus_dict(issue_item.commit_hash)
            source_file_num = len(source_file_list)
            filtered_source_file_num = int(source_file_num * 0.1)
            # print(f'filter {filtered_source_file_num} out of {source_file_num}')
            path_score_dict = {k: float(v) for k, v in path_score_dict.items()}
            top_k_score_dict = dict(list(sorted(path_score_dict.items(), key=lambda x: x[1], reverse=True)))
            rank_path_list = list(top_k_score_dict.keys())
            self.filtered_file_dict[issue_id] = [util.unify_path(item) for item in
                                                 rank_path_list[:filtered_source_file_num]]

    def get_prefilter_dict(self, issue_item):
        corpus_dict = self.corpus.get_corpus_dict(issue_item.commit_hash)
        filtered_corpus_dict = {filename: content for filename, content in corpus_dict.items()
                              if util.unify_path(filename) in self.filtered_file_dict[issue_item.issue_id]}
        return filtered_corpus_dict
