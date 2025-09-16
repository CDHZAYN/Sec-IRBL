import csv
import os
import sys
import pickle
import numpy as np
import datetime
import pytz
from glob import glob

csv.field_size_limit(int(sys.maxsize / 1000000000000))

corpus_size_dict = {}


def cal_acc_and_hit_k(rank_and_gts, K=10):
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
        valid_ranks_list += [corpus_size_dict[issue_id] + 1] * (len(buggy_code_paths) - len(valid_ranks_list))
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


def unify_paths(paths_list):
    if type(paths_list) == 'str':
        paths_list = paths_list.split('\n')
    new_paths_list = []
    for path in paths_list:
        path = path.lower()
        if path.find('org.') != -1 or path.find('com.') != -1:
            new_paths_list.append(path)
        elif path.find('org/') != -1:
            new_paths_list.append(path[path.find('org/'):].replace('/', '.'))
        elif path.find('com/') != -1:
            new_paths_list.append(path[path.find('com/'):].replace('/', '.'))
        elif path.rfind(project.lower() + '/') != -1:
            new_paths_list.append(path[path.rfind(project.lower() + '/'):].replace('/', '.'))
        elif path.rfind(project.lower() + '.') != -1:
            new_paths_list.append(path[path.rfind(project.lower() + '.'):])
        else:
            path = path.replace('/', '.')
            while str(path).count('.') > 1:
                path = path[path.find('.') + 1:]
            new_paths_list.append(path)
    return new_paths_list


def normalize(score_dict):
    # 获取字典中所有值的数组
    # values = np.array(list(score_dict.values()))

    if len(score_dict) == 0:
        return score_dict

    values = list(score_dict.values())
    values = [float(item) for item in values]
    # 计算最小值和最大值
    min_val = min(values)
    max_val = max(values)

    # 归一化值
    if len(values) >= 2:
        normalized_values = [(item - min_val) / (max_val - min_val) for item in values]
    else:
        normalized_values = [1]

    normalized_values = [item for item in normalized_values if item != 0]
    if len(normalized_values) == 0:
        print('after filtering out files with score 0, no file left!!!')

    # 创建一个新的字典，其中包含归一化后的值
    normalized_dict = dict(zip(unify_paths(score_dict.keys()), normalized_values))
    normalized_dict = dict(sorted(normalized_dict.items(), key=lambda x: x[1], reverse=True))

    return normalized_dict


def score2rank(score_dict):
    return dict(zip(list(score_dict.keys()), range(1, len(score_dict) + 1)))


def write_metrics(score_dicts_and_gts, methods, category, bug_type):
    now = datetime.datetime.now(pytz.timezone('Asia/Shanghai'))
    timestamp_str = now.strftime("%Y%m%d%H%M")
    metric_saving_dir = os.path.join('../../metrics', project, category, bug_type)
    if not os.path.exists(metric_saving_dir):
        os.mkdir(metric_saving_dir)

    results = {}
    for method in methods:
        if score_dicts_and_gts[0][1].get(method) is None:
            continue
        rank_and_gts_per_method = [(issue_id, score2rank(score_dicts[method]), gt)
                                   for (issue_id, score_dicts, gt) in score_dicts_and_gts]

        accuracy_at_x, accuracy_at_x_num = cal_acc_and_hit_k(rank_and_gts_per_method, 10)

        hit_1 = accuracy_at_x_num[0]
        hit_3 = accuracy_at_x_num[2]
        hit_5 = accuracy_at_x_num[4]
        hit_10 = accuracy_at_x_num[9]

        accuracy_1 = '%.3f' % accuracy_at_x[0]
        accuracy_3 = '%.3f' % accuracy_at_x[2]
        accuracy_5 = '%.3f' % accuracy_at_x[4]
        accuracy_10 = '%.3f' % accuracy_at_x[9]

        map_score = '%.3f' % cal_map(rank_and_gts_per_method)
        mrr_score = '%.3f' % cal_mrr(rank_and_gts_per_method)

        results[method] = {'Hit@1': hit_1, 'Hit@3': hit_3, 'Hit@5': hit_5, 'Hit@10': hit_10,
                               'Acc@1': accuracy_1, 'Acc@3': accuracy_3, 'Acc@5': accuracy_5, 'Acc@10': accuracy_10,
                               'MAP': map_score, 'MRR': mrr_score}

    with open(os.path.join(metric_saving_dir, f'Hit_{timestamp_str}.csv'), 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'Hit@1', 'Hit@3', 'Hit@5', 'Hit@10', 'MAP', 'MRR'])
        for method in results:
            row_info = results[method]
            writer.writerow([method, row_info['Hit@1'], row_info['Hit@3'], row_info['Hit@5'], row_info['Hit@10'],
                             row_info['MAP'], row_info['MRR']])

    with open(os.path.join(metric_saving_dir, f'Acc_{timestamp_str}.csv'), 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'Acc@1', 'Acc@3', 'Acc@5', 'Acc@10', 'MAP', 'MRR'])
        for method in results:
            row_info = results[method]
            writer.writerow([method, row_info['Acc@1'], row_info['Acc@3'], row_info['Acc@5'], row_info['Acc@10'],
                             row_info['MAP'], row_info['MRR']])


# 评估结果
def evaluate_main(methods, category, only_test=True):
    data_by_bug_type_and_issue_id_dict = {}
    only_test_methods = ['dream_loc', 'FBL-BERT']

    gt_dict = {}

    with open(f'../../original_data/{category}/report-commit-map_{project}.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if only_test and row['dataset_split_type'] != 'test':
                continue
            data_by_bug_type_and_issue_id_dict.setdefault(row['type'], {})
            data_by_bug_type_and_issue_id_dict[row['type']].setdefault(row['issue_id'], {})
            gt_files = row['MD_EC_files'].split('\n')
            gt_files = list(set([file.split('@')[1] for file in gt_files]))
            gt_dict[row['issue_id']] = gt_files
            earliest_commit = row['earliest_commit']
            project_name = row['issue_id'].split('-')[0].lower()
            original_project_git_dir = f'../../../IR-BL-methods/projects/{project_name}'
            os.system(f"cd {original_project_git_dir} && git checkout -f {earliest_commit}~1 --quiet")
            code_paths = glob(os.path.join(original_project_git_dir, '**', '*.java'), recursive=True)
            corpus_size_dict[row['issue_id']] = len(code_paths)

    for method in methods:
        if not only_test and method in only_test_methods:
            continue
        # if only_test:
        #     print(project, method)
        with open(f'../{project}/{category}/{method}_{"NotAll" if only_test else "All"}.pkl', 'rb') as f:
            data = pickle.load(f)
            for (issue_id, bug_type, score, modified_files) in data:
                if data_by_bug_type_and_issue_id_dict.get(bug_type) is not None and \
                    data_by_bug_type_and_issue_id_dict[bug_type].get(issue_id) is not None:
                    if type(modified_files) == str:
                        modified_files = modified_files.split('\n')
                    data_by_bug_type_and_issue_id_dict[bug_type][issue_id]['gt'] = list(set(unify_paths(gt_dict[issue_id])))
                    data_by_bug_type_and_issue_id_dict[bug_type][issue_id].setdefault('score_dicts', {})
                    data_by_bug_type_and_issue_id_dict[bug_type][issue_id]['score_dicts'][method] = normalize(score)

    all_score_dicts_and_gts = []
    for bug_type, issue_list in data_by_bug_type_and_issue_id_dict.items():
        score_dicts_and_gts = [(issue_id, value['score_dicts'], value['gt'])
                                  for issue_id, value in issue_list.items()]
        all_score_dicts_and_gts += score_dicts_and_gts
        write_metrics(score_dicts_and_gts, methods, category, f"{'NotAll' if only_test else 'All'}")
    if len(data_by_bug_type_and_issue_id_dict) > 1:
        write_metrics(all_score_dicts_and_gts, methods, category, 'AllType')


def main(methods, category):
    # for only_test in [True, False]:
    #     evaluate_main(methods, category, only_test)
    evaluate_main(methods, category)


if __name__ == '__main__':
    project = sys.argv[2]
    main(sys.argv[1].split(' '), sys.argv[3])
