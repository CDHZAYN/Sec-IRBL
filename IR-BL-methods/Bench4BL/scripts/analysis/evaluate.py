import csv
import os
import sys

csv.field_size_limit(int(sys.maxsize / 1000000000000))


def cal_hit_k(rank_and_gts, K=10):
    # print(rank_and_gts)
    at_k = [0] * K
    num_report = len(rank_and_gts)
    count = 0
    for (rank, buggy_code_paths) in rank_and_gts:
        # print(rank)
        count += 1
        # print('now handling: ', count)
        top_rank = min([rank.get(path, 9999) for path in buggy_code_paths])
        if top_rank <= K:
            at_k[top_rank - 1] += 1

    hit_k = [sum(at_k[:i + 1]) / num_report for i in range(K)]
    return hit_k


def cal_map(rank_and_gts):
    """Mean Average Precision"""
    avg_p = []
    for (rank, buggy_code_paths) in rank_and_gts:
        buggy_code_ranks = list(sorted([rank.get(path, 9999) for path in buggy_code_paths]))
        precision_k = [(i + 1) / rank for i, rank in enumerate(buggy_code_ranks)]
        avg_p.append(sum(precision_k) / len(buggy_code_ranks))
    mean_avg_p = sum(avg_p) / len(rank_and_gts)
    return mean_avg_p


def cal_mrr(rank_and_gts):
    """Mean Reciprocal Rank"""
    reciprocal_rank = []
    for (rank, buggy_code_paths) in rank_and_gts:
        top_rank = min([rank.get(path, 9999) for path in buggy_code_paths])
        reciprocal_rank.append(1 / top_rank)
    mrr = sum(reciprocal_rank) / len(rank_and_gts)
    return mrr


# 评估结果
def evaluate_main():
    test_issue_gt_dict = {}
    with open('../../../../jira/fetch_and_parse/report-commit-map.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)  # 创建一个CSV读取器
        for row in reader:
            if row['dataset_split_type'] == 'test':
                test_issue_gt_dict[row['issue_id']] = ([str(item)[str(item).index('org/'):].replace('/', '.') for item in
                                                       row['files'].split('\n') if
                                                       str(item).startswith(row['earliest_commit'])], row['type'])

    results_to_file_paths = {}
    results_folder_path = '../../expresults/BugLocator/Apache/CASSANDRA/'
    contents = os.listdir(results_folder_path)
    # 遍历内容，并使用os.path.isdir检查是否为文件夹
    sub_folders = [item for item in contents if os.path.isdir(os.path.join(results_folder_path, item))]
    for sub_folder in sub_folders:
        result_files_with_ids = os.listdir(os.path.join(results_folder_path, sub_folder, 'recommended'))
        for result_file in result_files_with_ids:
            results_to_file_paths['CASSANDRA-' + result_file.split('.')[0]] = os.path.join(results_folder_path,
                                                                                           sub_folder, 'recommended',
                                                                                           result_file)

    rank_and_gts = {}
    for key in test_issue_gt_dict:
        (gt_list, bug_type) = test_issue_gt_dict[key]
        rank_files_list = []
        with open(results_to_file_paths[key], 'r', encoding='utf-8') as f:
            for line in f.readlines():  # 依次读取每行
                rank_files_list.append(line.strip().split('\t')[2])
        rank_files_dict = dict(zip(rank_files_list, range(1, len(rank_files_list) + 1)))
        rank_and_gts[key] = [rank_files_dict, gt_list, bug_type]

    # print(rank_and_gts['CASSANDRA-19250'])

    grouped_rank_and_gts = {k: [(item[0], item[1]) for key, item in rank_and_gts.items() if item[2] == k] for k in
                            set(item[2] for key, item in rank_and_gts.items())}
    grouped_rank_and_gts['all'] = [(item[0], item[1]) for key, item in rank_and_gts.items()]

    results = {}

    for key in grouped_rank_and_gts:
        rank_and_gts_per_type = grouped_rank_and_gts[key]
        accuracy_at_x = cal_hit_k(rank_and_gts_per_type, 10)
        accuracy_1 = accuracy_at_x[0]
        accuracy_3 = accuracy_at_x[2]
        accuracy_5 = accuracy_at_x[4]
        accuracy_10 = accuracy_at_x[9]
        map_score = cal_map(rank_and_gts_per_type)
        mrr_score = cal_mrr(rank_and_gts_per_type)
        results[key] = {'acc_1': accuracy_1, 'acc_3': accuracy_3, 'acc_5': accuracy_5, 'acc_10': accuracy_10,
                        'map': map_score, 'mrr': mrr_score}

    with open('results.csv', 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['type', 'acc_1', 'acc_3', 'acc_5', 'acc_10', 'map', 'mrr'])
        for key in results:
            row_info = results[key]
            writer.writerow([key, row_info['acc_1'], row_info['acc_3'], row_info['acc_5'], row_info['acc_10'],
                             row_info['map'], row_info['mrr']])


if __name__ == '__main__':
    evaluate_main()
