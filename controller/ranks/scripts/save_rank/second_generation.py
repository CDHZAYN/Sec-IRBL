import csv
import os
import sys
import pickle

csv.field_size_limit(int(sys.maxsize / 1000000000000))


def save_rank(tech, project, category, suffix, bench4bl_dir):
    issue_gt_dict = {}
    test_issue_id_list = []
    counter_to_id_dict = {}
    with open(f'../../../original_data/{category}/report-commit-map_{project}.csv', 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # MODIFIED 2025.5.13: change files to MD_EC_files
            issue_gt_dict[row['issue_id']] = (
                list(set([str(item).split('@')[1] for item in
                          row['MD_EC_files'].split('\n')])), row['type'])
            counter_to_id_dict[int(row['counter'])] = row['issue_id']
            if row['dataset_split_type'] == 'test':
                test_issue_id_list.append(row['issue_id'])


    issue_id_to_file_paths = {}
    results_folder_path = f'{bench4bl_dir}/results_temp/{tech}'
    result_files_with_ids = os.listdir(results_folder_path)
    for result_file in result_files_with_ids:
        if counter_to_id_dict.get(int(result_file.split('.')[0])) is not None:
            issue_id_to_file_paths[counter_to_id_dict[int(result_file.split('.')[0])]] = os.path.join(
                results_folder_path,
                result_file)

    rank_and_gts = []
    for key in issue_gt_dict:
        if issue_id_to_file_paths.get(key):
            (gt_list, bug_type) = issue_gt_dict[key]
            scores_dict = {}
            with open(issue_id_to_file_paths[key], 'r') as f:
                for line in f.readlines():
                    path = line.strip().split('\t')[2]
                    score = line.strip().split('\t')[1]
                    if float(score) != 0 and path not in scores_dict:
                        scores_dict[path] = score
            rank_and_gts.append([key, bug_type, scores_dict, gt_list])

    if len(rank_and_gts) == len(test_issue_id_list):
        per_type_rank_and_gts = [(key, bug_type, scores_dict, gt_list) for (key, bug_type, scores_dict, gt_list) in rank_and_gts if key in test_issue_id_list]
        with open(f"../../{project}/{category}/{tech}_NotAll_test_only.pkl", 'wb') as f:
            pickle.dump(per_type_rank_and_gts, f)
    else:
        with open(f"../../{project}/{category}/{tech}_NotAll.pkl", 'wb') as f:
            pickle.dump(rank_and_gts, f)
        per_type_rank_and_gts = [(key, bug_type, scores_dict, gt_list) for (key, bug_type, scores_dict, gt_list) in rank_and_gts if key in test_issue_id_list]
        with open(f"../../{project}/{category}/{tech}_NotAll_test_only.pkl", 'wb') as f:
            pickle.dump(per_type_rank_and_gts, f)

if __name__ == '__main__':
    for tech in ['BugLocator', 'BLIA']:
    # for tech in ['BugLocator']:
        save_rank(tech, sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
