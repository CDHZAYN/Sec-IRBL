import csv
import os
import sys
import pickle
import numpy as np
from glob import glob
import json

from util import util

csv.field_size_limit(int(sys.maxsize / 1000000000000))

corpus_size_dict = {}

def cal_hit_k(rank_and_gts, K=10):
    at_k = [0] * K
    num_report = len(rank_and_gts)
    count = 0
    for (issue_id, rank, buggy_code_paths) in rank_and_gts:
        count += 1
        valid_ranks_list = [rank.get(path) for path in buggy_code_paths if rank.get(path) is not None]
        # print('*'*5, valid_ranks_list)
        if len(valid_ranks_list) == 0:
            continue
        top_rank = min(valid_ranks_list)
        # print(valid_ranks_list)
        if top_rank <= K:
            at_k[top_rank - 1] += 1
    hit_k_num = [sum(at_k[:i + 1]) for i in range(K)]
    hit_k = [sum(at_k[:i + 1]) / num_report for i in range(K)]
    return hit_k, hit_k_num


def cal_map(rank_and_gts):
    """Mean Average Precision"""
    avg_p = []
    for (issue_id, rank, buggy_code_paths) in rank_and_gts:
        valid_ranks_list = [rank.get(path) for path in buggy_code_paths if rank.get(path) is not None]
        valid_ranks_list += [corpus_size_dict[issue_id] + 1]*(len(buggy_code_paths) - len(valid_ranks_list))
        if len(valid_ranks_list) == 0:
            avg_p.append(0)
        else:
            buggy_code_ranks = list(sorted(valid_ranks_list))
            precision_k = [(i + 1) / rank for i, rank in enumerate(buggy_code_ranks)]
            avg_p.append(sum(precision_k) / len(buggy_code_ranks))
    mean_avg_p = sum(avg_p) / len(rank_and_gts)
    return mean_avg_p


def cal_mrr(rank_and_gts):
    """Mean Reciprocal Rank"""
    reciprocal_rank = []
    for (issue_id, rank, buggy_code_paths) in rank_and_gts:
        valid_ranks_list = [rank.get(path) for path in buggy_code_paths if rank.get(path) is not None]
        if len(valid_ranks_list) == 0:
            reciprocal_rank.append(0)
        else:
            top_rank = min(valid_ranks_list)
            reciprocal_rank.append(1 / top_rank)
    mrr = sum(reciprocal_rank) / len(rank_and_gts)
    return mrr


def filename_list_to_rank(filename_list):
    return dict(zip(filename_list, range(1, len(filename_list) + 1)))


def write_by_bug_category(gt_files_dict, predict_files_dict, suffix, send_email=True):
    results = {}
    for method in predict_files_dict.keys():
        # for issue_id, predict_files in predict_files_dict[method].items():
        #     print(issue_id, list(filename_list_to_rank(predict_files))[:20], gt_files_dict[issue_id])
        #     print('-'*10)
        rank_and_gts_per_method = [(issue_id, filename_list_to_rank(predict_files), gt_files_dict[issue_id])
                                   for issue_id, predict_files in predict_files_dict[method].items()]
        accuracy_at_x, accuracy_at_x_num = cal_hit_k(rank_and_gts_per_method, 10)
        # accuracy_1 = '%.3f' % accuracy_at_x[0]
        # accuracy_3 = '%.3f' % accuracy_at_x[2]
        # accuracy_5 = '%.3f' % accuracy_at_x[4]
        # accuracy_10 = '%.3f' % accuracy_at_x[9]
        accuracy_1 = accuracy_at_x_num[0]
        accuracy_3 = accuracy_at_x_num[2]
        accuracy_5 = accuracy_at_x_num[4]
        accuracy_10 = accuracy_at_x_num[9]
        map_score = '%.5f' % cal_map(rank_and_gts_per_method)
        mrr_score = '%.5f' % cal_mrr(rank_and_gts_per_method)
        results[method] = {'acc_1': accuracy_1, 'acc_3': accuracy_3, 'acc_5': accuracy_5, 'acc_10': accuracy_10,
                           'map': map_score, 'mrr': mrr_score}

    with open(os.path.join(util.data_dir, f'results{suffix}.csv'), 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'acc_1', 'acc_3', 'acc_5', 'acc_10', 'map', 'mrr'])
        for method in results:
            row_info = results[method]
            writer.writerow([method, row_info['acc_1'], row_info['acc_3'], row_info['acc_5'], row_info['acc_10'],
                             row_info['map'], row_info['mrr']])

    if send_email:
        results_str = json.dumps(results, indent=4, ensure_ascii=False)
        results_str = '</p><p>'.join(results_str.split('\n')).replace(' ', '&nbsp;')
        util.send_email(util.args.email_address, f'Done for {util.args.project}', results_str)


def evaluate(suffix=''):
    gt_files_dict = {}
    corpus_path = os.path.join(util.data_dir, 'corpus')
    with open(os.path.join(util.data_dir, 'input.csv'), 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['dataset_split_type'] != 'test':
                continue
            gt_files = row['MD_EC_files'].split('\n')
            gt_files = list(set([file.split('@')[1] for file in gt_files]))
            gt_files_dict[row['issue_id']] = util.unify_paths(gt_files)
            earliest_commit = row['earliest_commit']
            os.system(f"cd {corpus_path} && git checkout -f {earliest_commit}~1 --quiet")
            code_paths = glob(os.path.join(corpus_path, '**', '*.java'), recursive=True)
            corpus_size_dict[row['issue_id']] = len(code_paths)

    rerank_dir = os.path.join(util.data_dir, 'rerank')
    rerank_files = glob(os.path.join(rerank_dir, '**'))
    # rerank_files = [os.path.join(rerank_dir, 'prompt_dense_file_gran.pkl')]
    predict_files_dict = {}
    for rerank_file in rerank_files:
        if suffix != '' and not rerank_file.split('.')[-2].endswith(suffix):
            continue

        rerank_method = rerank_file[rerank_file.rfind('/') + 1:rerank_file.rfind('.')]
        with open(rerank_file, 'rb') as f:
            data = pickle.load(f)

        predict_files_dict.setdefault(rerank_method, {})
        for issue_id, predict_filename_list in data.items():
            if type(predict_filename_list) is dict:
                predict_filename_list = list(sorted(predict_filename_list.items(), key=lambda x: x[1], reverse=True))
            if type(predict_filename_list[0]) is not str:
                predict_filename_list = sorted(predict_filename_list, key=lambda x: x[1], reverse=True)
                predict_filename_list = [item[0] for item in predict_filename_list]
            predict_files_dict[rerank_method][issue_id] = util.unify_paths(predict_filename_list)

    write_by_bug_category(gt_files_dict, predict_files_dict, suffix)


if __name__ == '__main__':
    evaluate()