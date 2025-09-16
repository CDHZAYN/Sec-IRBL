import pickle
import csv
import sys

csv.field_size_limit(int(sys.maxsize / 1000000000000))


def save_rank(report_index_list, formatted_predict):

    with open('rank_info', 'r') as f:
        project, report_commit_map_path, ranks_pkl_path = f.read().strip().split(' ')

    with open(f'../data/{project}/vocabulary/report_bugid2idx.pkl', 'rb') as f:
        report_bugid2idx = pickle.load(f)


    report_id2type = {}
    with open(report_commit_map_path) as f:
        reader = csv.DictReader(f)
        for line in reader:
            report_id2type[line['issue_id']] = line['type']

    report_index2id = {value: key for key, value in report_bugid2idx.items()}

    report_id_list = [str(report_index2id[item.item()]) for item in report_index_list]

    report_type_list = []
    for report_id in report_id_list:
        report_type_list.append(report_id2type[report_id])
    pred = [each.pred for each in formatted_predict]
    pred_results = []
    for scores_dict in pred:
        new_score_dict = {}
        for path, score in scores_dict:
            new_score_dict[path] = score[0]
        pred_results.append(new_score_dict)
    buggy_code_paths = ['\n'.join(each.buggy_code_paths) for each in formatted_predict]

    # ranked_result = []
    # for each_report_pred_result in pred_results:
    #     each_ranked_result = list(sorted(each_report_pred_result, key=lambda x: x[1], reverse=True))
    #     ranked_result.append(each_ranked_result)

    result = zip(report_id_list, report_type_list, pred_results, buggy_code_paths)

    with open(ranks_pkl_path, 'wb') as f:
        pickle.dump(result, f)
