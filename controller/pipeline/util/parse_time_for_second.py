import json
import pandas as pd
import sys
import os

def main(time_dir, input_filepath, project):
    df = pd.read_csv(input_filepath)
    filtered_df = df[['issue_id', 'dataset_split_type']]
    test_issue_id_list = list(filtered_df[filtered_df['dataset_split_type'] == 'test']['issue_id'])

    time_dict = {}
    with open(os.path.join(time_dir, f'BLIA_{project}.txt')) as f:
        time = f.read()
        time_list = time.split(' ')
        time_list = [float(item) / 1000 for item in time_list]
        avg_time = sum(time_list) / len(time_list)
        time_dict = dict(zip(test_issue_id_list, time_list))
        time_dict['avg'] = avg_time

    with open(os.path.join(time_dir, f'BLIA_{project}.json'), 'w') as f:
        json.dump(time_dict, f, indent=4)

    with open(os.path.join(time_dir, f'BugLocator_{project}.txt')) as f:
        time = f.read()
        time_list = time.split(' ')
        time_list = [float(item) / 1000 for item in time_list]
        avg_time = sum(time_list) / len(time_list)
        time_dict = dict(zip(test_issue_id_list, time_list))
        time_dict['avg'] = avg_time

    with open(os.path.join(time_dir, f'BugLocator_{project}.json'), 'w') as f:
        json.dump(time_dict, f, indent=4)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])