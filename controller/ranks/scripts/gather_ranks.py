import os
import sys
import pickle
import numpy as np
from shutil import copyfile


def gather_main(gather_result_methods, results_folder_path):
    for method in gather_result_methods.split(' '):
        method_total_ranks = []
        rank_dir_for_method = os.path.join(results_folder_path, method)
        if not os.path.exists(rank_dir_for_method):
            continue
        contents = os.listdir(rank_dir_for_method)
        not_all_files = [item for item in contents if item.find('All') == -1]
        # print(f'gathering per type results for {method}:', not_all_files)
        # for file in not_all_files:
        #     with open(os.path.join(results_folder_path, method, file), 'rb') as f:
        #         data = pickle.load(f)
        #         method_total_ranks += data
        # with open(os.path.join(results_folder_path, f'{method}_NotAll.pkl'), 'wb') as f:
        #     pickle.dump(method_total_ranks, f)
        if len(not_all_files) == 1:
            copyfile(os.path.join(results_folder_path, method, not_all_files[0]), 
                     os.path.join(results_folder_path, f'{method}_NotAll.pkl'))

        all_type_file_path = os.path.join(results_folder_path, method, f'{method}_All.pkl')
        if os.path.exists(all_type_file_path):
            copyfile(all_type_file_path, os.path.join(results_folder_path, f'{method}_All.pkl'))


if __name__ == '__main__':
    gather_main(sys.argv[1], sys.argv[2])
