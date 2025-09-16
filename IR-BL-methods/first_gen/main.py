import csv
import sys

from tqdm import tqdm
import time

from fetch_source_files import fetch_source_files
from preprocess import preprocess_code_main, preprocess_report_main
from save_rank import save_rank

from query_methods import TFIDFQuery, BM25Query
query_methods_dict = {'TF-IDF': TFIDFQuery, 'BM25': BM25Query}

csv.field_size_limit(500 * 1024 * 1024)


def main(method_name):
    data_path = 'input/data_for_first_generation.csv'
    repo_path = 'corpus'
    rank_and_gts = []

    data = []

    with open(data_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)  # 创建一个CSV读取器
        for row in reader:
            data.append(row)

    issue_id_to_time_dict = {}
    for row in tqdm(data, desc='calculating rank', total=len(data), file=sys.stdout, ncols=80):
        issue_id = row['issue_id']
        report_text = row['bug_report']
        commit_hash = row['commit_hash']
        modified_files = row['modified_files']
        bug_category = row['type']
        dataset_split_type = row['dataset_split_type']
        modified_files = modified_files.split('\n')
        if len(modified_files) == 0:
            continue
        # modified_files = [item.replace('/', '\\') for item in modified_files]

        # print(commit_hash, modified_files)

        start_time = time.time()
        source_files_dict = fetch_source_files(repo_path, commit_hash + '~1')
        # print(source_files_dict.keys())
        tokens_in_files_list = preprocess_code_main(list(source_files_dict.values()))
        file_tokens_dict = dict(zip(list(source_files_dict.keys()), tokens_in_files_list))
        corpus = []
        for tokens_in_file in tokens_in_files_list:
            corpus += tokens_in_file

        bug_report_tokens = preprocess_report_main(report_text)
        # print(bug_report_tokens)

        query_method = query_methods_dict[method_name](corpus)
        rank = query_method.query(bug_report_tokens, file_tokens_dict)
        # print([(key, rank[key]) for key in rank if rank[key] <= 10])

        # print(list(rank)[:10], modified_files)

        rank_and_gts.append((issue_id, bug_category, rank, modified_files, dataset_split_type))
        end_time = time.time()
        issue_id_to_time_dict[issue_id] = end_time - start_time

    save_rank(rank_and_gts, issue_id_to_time_dict, method_name)


if __name__ == '__main__':
    main(sys.argv[1])
