from util import util
from tqdm import tqdm
import pickle
import os
import json
import time


class SimpleInvoker:
    def __init__(self, corpus, decoder, system_prompt_idx=0):
        self.corpus = corpus
        self.decoder = decoder
        self.system_prompt_idx = system_prompt_idx
        self.system_prompt = {"role": "system", "content": util.system_prompt_list[system_prompt_idx]}
        self.issue_id_to_score_dict = {}
        self.issue_id_to_score_knn_dict = {}
        self.OOM_dict = {}
        self.time_dict = {}
        self.has_filtered = False

    def save(self, process_time=''):
        
        if not os.path.exists(os.path.join(util.data_dir, 'rerank')):
            os.makedirs(os.path.join(util.data_dir, 'rerank'))
        if not os.path.exists(os.path.join(util.data_dir, 'rerank_knn')):
            os.makedirs(os.path.join(util.data_dir, 'rerank_knn'))
        if not os.path.exists(os.path.join(util.data_dir, 'temp')):
            os.makedirs(os.path.join(util.data_dir, 'temp'))
        if not os.path.exists(os.path.join(util.data_dir, 'time')):
            os.makedirs(os.path.join(util.data_dir, 'time'))
        
        has_filtered_suffix = '_filtered' if self.has_filtered else ''
        decoder_model_name = self.decoder.model_name.replace('-', '_')
        pickle.dump(self.issue_id_to_score_dict,
                    open(os.path.join(util.data_dir, 'rerank',
                                      f"simple_{self.system_prompt_idx}_{decoder_model_name}{has_filtered_suffix}.pkl"), "wb"))
        pickle.dump(self.issue_id_to_score_knn_dict,
                    open(os.path.join(util.data_dir, 'rerank_knn',
                                      f"simple_{self.system_prompt_idx}_{decoder_model_name}{has_filtered_suffix}.pkl"), "wb"))
        OOM_dict_str = json.dumps(self.OOM_dict, indent=4)
        open(os.path.join(util.data_dir, 'temp',
                           f"simple_{self.system_prompt_idx}_{decoder_model_name}{has_filtered_suffix}_oom.json"), "w").write(OOM_dict_str)

        self.time_dict['avg'] = sum(self.time_dict.values()) / len(self.time_dict)
        time_dict_str = json.dumps(self.time_dict, indent=4)
        with open(os.path.join(util.data_dir, 'time', f"simple_{self.system_prompt_idx}_{decoder_model_name}{has_filtered_suffix}.json"), 'w') as f:
            f.write(time_dict_str)

    def invoke(self, issue_item, prefilter=None):
        start_time = time.time()
        if prefilter is None:
            corpus_dict = self.corpus.get_corpus_dict(issue_item.commit_hash)
        else:
            self.has_filtered = True
            corpus_dict = prefilter.get_prefilter_dict(issue_item)
        
        filepath_to_score_knn_dict = {}
        filepath_to_score_dict = {}
        for filepath, file_content in tqdm(corpus_dict.items(), mininterval=30):
            # for filepath, file_content in corpus_dict.items():
            # print(issue_item.issue_id, filepath)

            user_prompt = {"role": "user",
                           "content": util.user_content_template.format(issue_item.report_content, filepath, file_content)}
            messages = [self.system_prompt, user_prompt]
            score, score_knn = self.decoder.binary_classify(messages)
            if score == 0:
                self.OOM_dict.setdefault(issue_item.issue_id, [])
                self.OOM_dict[issue_item.issue_id].append(filepath)
            filepath_to_score_knn_dict[filepath] = score_knn
            filepath_to_score_dict[filepath] = score

        filepath_to_score_dict = dict(sorted(filepath_to_score_dict.items(), key=lambda x: x[1], reverse=True))
        filepath_to_score_knn_dict = dict(sorted(filepath_to_score_knn_dict.items(), key=lambda x: x[1], reverse=True))
        self.issue_id_to_score_dict[issue_item.issue_id] = filepath_to_score_dict
        self.issue_id_to_score_knn_dict[issue_item.issue_id] = filepath_to_score_knn_dict
        end_time = time.time()
        self.time_dict[issue_item.issue_id] = end_time - start_time
        return filepath_to_score_dict
