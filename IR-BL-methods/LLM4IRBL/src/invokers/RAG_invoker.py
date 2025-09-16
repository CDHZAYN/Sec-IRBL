from util import util
from tqdm import tqdm
import pickle
import os
import json
import torch
import torch.nn.functional as F
import time


class RAGInvoker:
    def __init__(self, corpus, decoder, n_shot, emb_entity='report', fusion_type='list', system_prompt_idx=0):
        """

        :param corpus:
        :param decoder:
        :param n_shot:
        :param emb_entity: either 'report', 'code' or 'pair'
        :param fusion_type: either 'list' (vanilla in-context learning paradigm), 'ensemble' (paradigm of REPLUG) or
                            'separate' (paradigm of kNN-Prompt)
        """
        self.corpus = corpus
        self.decoder = decoder
        self.n_shot = n_shot
        if self.n_shot <= 0:
            raise ValueError("n_shot should be greater than 0!")
        self.emb_entity = emb_entity
        self.fusion_type = fusion_type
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

        encoder_model_name = self.corpus.database.encoder.model_name.replace('-', '_')
        decoder_model_name = self.decoder.model_name.replace('-', '_')
        emb_type = self.corpus.database.emb_type
        has_filtered_suffix = '_filtered' if self.has_filtered else ''
        result_file_name = f"RAG_{self.n_shot}_{self.emb_entity}_{encoder_model_name}_{decoder_model_name}_{emb_type}_{self.fusion_type}_{self.system_prompt_idx}{has_filtered_suffix}.pkl"
        with open(os.path.join(util.data_dir, 'rerank', result_file_name), "wb") as f:
            pickle.dump(self.issue_id_to_score_dict, f)
        with open(os.path.join(util.data_dir, 'rerank_knn', result_file_name), "wb") as f:
            pickle.dump(self.issue_id_to_score_knn_dict, f)
        OOM_dict_str = json.dumps(self.OOM_dict, indent=4)
        oom_file_name = f"RAG_{self.n_shot}_{self.emb_entity}_{encoder_model_name}_{decoder_model_name}_{emb_type}_{self.fusion_type}_{self.system_prompt_idx}{has_filtered_suffix}_oom.json"
        with open(os.path.join(util.data_dir, 'temp', oom_file_name), "w") as f:
            f.write(OOM_dict_str)
        
        self.time_dict['avg'] = sum(self.time_dict.values()) / len(self.time_dict)
        time_dict_str = json.dumps(self.time_dict, indent=4)
        with open(os.path.join(util.data_dir, 'time', f"RAG_{self.n_shot}_{self.emb_entity}_{encoder_model_name}_{decoder_model_name}_{emb_type}_{self.fusion_type}_{self.system_prompt_idx}{has_filtered_suffix}.json"), 'w') as f:
            f.write(time_dict_str)

    def invoke(self, issue_item, prefilter=None):
        
        start_time = time.time()
        if prefilter is None:
            corpus_dict = self.corpus.get_corpus_dict(issue_item.commit_hash)
        else:
            self.has_filtered = True
            corpus_dict = prefilter.get_prefilter_dict(issue_item)

        filepath_to_score_dict = {}
        filepath_to_score_knn_dict = {}
        icl_example_list = []
        if self.emb_entity == 'report':
            icl_example_list = self.corpus.get_similar_pair_by_report(issue_item.report_content, self.n_shot)

        issue_id_to_score_dict_for_separate = None
        simple_rank_path, simple_rank_knn_path = util.has_simple_rank()
        # if simple_rank_path is not None and util.args.fusion_type == 'separate':
        #     print('Accelerating separate fusion strategy with existing score dicts!')
        #     with open(simple_rank_path, 'rb') as f:
        #         issue_id_to_score_dict_for_separate = pickle.load(f)
        #     with open(simple_rank_knn_path, 'rb') as f:
        #         issue_id_to_score_knn_dict_for_separate = pickle.load(f)

        for filepath, file_content in tqdm(corpus_dict.items(), mininterval=30):

            if self.emb_entity == 'code':
                icl_example_list = self.corpus.get_similar_pair_by_code(filepath, file_content, self.n_shot)
            elif self.emb_entity == 'pair':
                icl_example_list = self.corpus.get_similar_pair_by_pair(issue_item.report_content, filepath, file_content, self.n_shot)
            elif self.emb_entity == 'report':
                icl_example_list = self.corpus.get_similar_pair_by_report(issue_item.report_content, self.n_shot)

            query = util.user_content_template.format(
                issue_item.report_content, filepath, file_content)
            user_prompt = {"role": "user",
                           "content": query}

            if self.fusion_type == 'list':
                formatted_icl_example_list = []
                for retrieved_item in icl_example_list:
                    report_content = retrieved_item.report_content
                    hunk_filepath = retrieved_item.filepath
                    hunk_content = retrieved_item.hunk_content
                    is_hunk_fixed = retrieved_item.is_fixed
                    is_matched = "Yes" if not is_hunk_fixed else "No"
                    formatted_icl_example_list.append({"role": "user",
                                                       "content": util.user_content_template.format(
                                                           report_content,
                                                           hunk_filepath,
                                                           hunk_content)})
                    formatted_icl_example_list.append({"role": "assistant", "content": is_matched})
                messages = [self.system_prompt] + formatted_icl_example_list + [user_prompt]
                # util.print_prompt(messages, pause=True)
                score, score_knn = self.decoder.binary_classify(messages)
                # print('final score: ', score)
                # input()
                if score == 0:
                    self.OOM_dict.setdefault(issue_item.issue_id, [])
                    self.OOM_dict[issue_item.issue_id].append(filepath)
                filepath_to_score_dict[filepath] = score
                filepath_to_score_knn_dict[filepath] = score_knn
            elif self.fusion_type == 'ensemble':
                score_list = []
                score_knn_list = []
                distance_list = []
                for retrieved_item in icl_example_list:
                    report_content = retrieved_item.report_content
                    hunk_filepath = retrieved_item.filepath
                    hunk_content = retrieved_item.hunk_content
                    is_hunk_fixed = retrieved_item.is_fixed
                    distance = retrieved_item.distance
                    is_matched = "Yes" if not is_hunk_fixed else "No"
                    formatted_icl_example = [{"role": "user",
                                              "content": util.user_content_template.format(
                                                  report_content, hunk_filepath, hunk_content)},
                                             {"role": "assistant", "content": is_matched}]

                    messages = [self.system_prompt] + formatted_icl_example + [user_prompt]
                    score, score_knn = self.decoder.binary_classify(messages)
                    if score == 0:
                        self.OOM_dict.setdefault(issue_item.issue_id, [])
                        if filepath not in self.OOM_dict[issue_item.issue_id]:
                            self.OOM_dict[issue_item.issue_id].append(filepath)
                    score_list.append(score)
                    score_knn_list.append(score_knn)
                    distance_list.append(distance)

                # distance range from -1 to 1, 1 means identical, see Milvus Doc for more details
                normed_similarity_list = F.softmax(torch.Tensor(distance_list), dim=-1)
                fused_score = sum([score * normed_distance
                                   for score, normed_distance in zip(score_list, normed_similarity_list)])
                fused_score_knn = sum([score_knn * normed_distance
                                   for score_knn, normed_distance in zip(score_knn_list, normed_similarity_list)])
                if type(fused_score) == torch.Tensor:
                    fused_score = fused_score.item()
                    fused_score_knn = fused_score_knn.item()
                filepath_to_score_dict[filepath] = fused_score
                filepath_to_score_knn_dict[filepath] = fused_score_knn
            # elif self.fusion_type == 'separate':
            else:

                score = 0
                score_knn = 0
                if issue_id_to_score_dict_for_separate is None:
                    messages = [self.system_prompt, user_prompt]
                    score, score_knn = self.decoder.binary_classify(messages)
                    if score == 0:
                        self.OOM_dict.setdefault(issue_item.issue_id, [])
                        if filepath not in self.OOM_dict[issue_item.issue_id]:
                            self.OOM_dict[issue_item.issue_id].append(filepath)
                else:
                    score = issue_id_to_score_dict_for_separate[issue_item.issue_id][filepath]
                    score_knn = issue_id_to_score_knn_dict_for_separate[issue_item.issue_id][filepath]
                similarity_list = []
                is_buggy_list = []
                for retrieved_item in icl_example_list:
                    is_hunk_fixed = retrieved_item.is_fixed
                    similarity = retrieved_item.distance
                    similarity_list.append(similarity)
                    is_buggy_list.append(1. if not is_hunk_fixed else 0.)

                # distance range from 0 to 1 for hybrid search, 1 means the most important (relative)
                # see Milvus Doc (https://milvus.io/docs/zh/multi-vector-search.md) for more details
                normed_similarity_list = F.softmax(torch.Tensor(similarity_list), dim=-1)
                yes_prob_from_examples = torch.matmul(normed_similarity_list, torch.Tensor(is_buggy_list)).item()
                # change to 0.65 for "domain adaptation": the results apparently worse
                weight_for_examples = 0.25
                fused_score = weight_for_examples * yes_prob_from_examples + (1 - weight_for_examples) * score
                fused_score_knn = weight_for_examples * yes_prob_from_examples + (1 - weight_for_examples) * score_knn

                if type(fused_score) == torch.Tensor:
                    fused_score = fused_score.item()
                    fused_score_knn = fused_score_knn.item()
                filepath_to_score_dict[filepath] = fused_score
                filepath_to_score_knn_dict[filepath] = fused_score_knn
        filepath_to_score_dict = dict(sorted(filepath_to_score_dict.items(), key=lambda x: x[1], reverse=True))
        filepath_to_score_knn_dict = dict(sorted(filepath_to_score_knn_dict.items(), key=lambda x: x[1], reverse=True))
        self.issue_id_to_score_dict[issue_item.issue_id] = filepath_to_score_dict
        self.issue_id_to_score_knn_dict[issue_item.issue_id] = filepath_to_score_knn_dict

        end_time = time.time()
        self.time_dict[issue_item.issue_id] = end_time - start_time
        return filepath_to_score_dict