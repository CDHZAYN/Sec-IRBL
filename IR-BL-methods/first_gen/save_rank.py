import pickle
import json

def save_rank(rank_and_gts, issue_id_to_time_dict, method_name):
    all_rank_and_gts = []
    not_all_rank_and_gts = []

    for (issue_id, bug_category, rank, modified_files, dataset_split_type) in rank_and_gts:
        if dataset_split_type == 'test':
            not_all_rank_and_gts.append((issue_id, bug_category, rank, modified_files))
        all_rank_and_gts.append((issue_id, bug_category, rank, modified_files))

    with open(f'outputs/{method_name}_time.json', 'w') as f:
        json.dump(issue_id_to_time_dict, f)

    with open(f'outputs/{method_name}_All.pkl', 'wb') as f:
        pickle.dump(all_rank_and_gts, f)

    with open(f'outputs/{method_name}_NotAll.pkl', 'wb') as f:
        pickle.dump(not_all_rank_and_gts, f)
