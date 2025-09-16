import csv
import os
import sys
import pickle

csv.field_size_limit(int(sys.maxsize / 1000000000000))


def save_rank(tech):
    test_issue_gt_dict = {}
    with open('../../../../jira/fetch_and_parse/report-commit-map.csv', 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['dataset_split_type'] == 'test':
                test_issue_gt_dict[row['issue_id']] = (
                [str(item)[str(item).index('org/'):].replace('/', '.') for item in
                 row['files'].split('\n') if
                 str(item).startswith(row['earliest_commit'])], row['type'])

    issue_id_to_file_paths = {}
    results_folder_path = f'../../expresults/{tech}/Apache/CASSANDRA/'
    contents = os.listdir(results_folder_path)
    sub_folders = [item for item in contents if os.path.isdir(os.path.join(results_folder_path, item))]
    for sub_folder in sub_folders:
        result_files_with_ids = os.listdir(os.path.join(results_folder_path, sub_folder, 'recommended'))
        for result_file in result_files_with_ids:
            issue_id_to_file_paths['CASSANDRA-' + result_file.split('.')[0]] = os.path.join(results_folder_path,
                                                                                            sub_folder, 'recommended',
                                                                                            result_file)

    rank_and_gts = []
    for key in test_issue_gt_dict:
        if issue_id_to_file_paths.get(key):
            (gt_list, bug_type) = test_issue_gt_dict[key]
            scores_dict = {}
            with open(issue_id_to_file_paths[key], 'r') as f:
                for line in f.readlines():
                    path = line.strip().split('\t')[2]
                    score = line.strip().split('\t')[1]
                    scores_dict[path] = score
            rank_and_gts.append([key, bug_type, scores_dict, gt_list])

    with open(f'/home/gjc/jira/ranks/{tech}.pkl', 'wb') as f:
        pickle.dump(rank_and_gts, f)


if __name__ == '__main__':
    for tech in ['BugLocator', 'BRTracer', 'BLIA']:
        save_rank(tech)
