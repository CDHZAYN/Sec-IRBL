import os.path
import re
import csv
import string
from datetime import datetime
import time
import pytz
import re
import git
import numpy as np
from tqdm import tqdm

import sys

import pandas as pd

csv.field_size_limit(int(sys.maxsize / 1000000000000))

repo = None


def match_issue_and_commit(project, issue_ids):
    """
    对比项目的 git commit message 和 report id 间的对应关系，其中剔除了非本仓库相关的 commit 和 report
    命令行输出的对应信息已保存在 report-commit-map.csv 中
    """

    issue_commit_mapping = {}

    if os.path.exists(f'commit-issue-mapping-{project}.csv'):
        with open(f'commit-issue-mapping-{project}.csv', 'r', encoding='utf-8') as f:
            rows = csv.DictReader(f)
            for row in rows:
                issue_commit_mapping[row['issue']] = row['commits'].split()
        return issue_commit_mapping

    # 遍历项目的每一次 commit
    branches = repo.branches
    for branch in branches:
        commits = repo.iter_commits(rev=branch)

        for commit in commits:
            message = commit.message

            # 使用正则表达式检查 commit 信息是否包含 issue 的 ID
            for issue_id in issue_ids:
                if re.search(r'\b' + issue_id + r'\b', message):
                    if issue_id not in issue_commit_mapping:
                        issue_commit_mapping[issue_id] = set()
                    issue_commit_mapping[issue_id].add(commit.hexsha)

    with open(f'commit-issue-mapping-{project}.csv', 'w', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['issue', 'commits'])
        for key in issue_commit_mapping:
            writer.writerow([key, ' '.join(issue_commit_mapping[key])])
    return issue_commit_mapping


def unify_time(time_str):
    time_str = time_str.split('.')[0].replace('T', ' ').replace('Z', '').replace('/', '-')
    if time_str.rfind(':') == len(time_str) - 2:
        time_str = time_str[:-1] + '0' + time_str[-1]

    timezone = None
    if time_str.rfind('+') != -1:
        timezone = int(time_str[time_str.rfind('+') + 1:-2].strip())
        time_str = time_str[:time_str.rfind('+')].strip()
    return time_str, timezone


def time_to_timestamp(time_str):
    time_str, timezone = unify_time(time_str)
    datetime_1 = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
    if timezone is not None:
        datetime_1 = datetime_1.replace(tzinfo=pytz.FixedOffset(timezone * 60))
    datetime_1 = datetime_1.astimezone(pytz.utc)
    return int(datetime_1.timestamp())


def inflate_info(basic_info, issue_commit_mapping):
    # 存储所有 issue 对应的 .java 文件名
    issue_to_java_files = {}

    # 每个issue一对一地对应一个尽可能最早的commit hash
    earliest_commit_set = set()

    # 遍历每个 issue 和对应的 commit
    for issue_id, commit_hashes in tqdm(issue_commit_mapping.items(), desc='inflating info...'):
        # print(issue_id)
        java_files = set()  # 用于存储该 issue 对应的所有 .java 文件名

        valid_commit_hashes = []
        issue_to_valid_commits = {}

        # 遍历每个 commit
        for commit_hash in commit_hashes:

            # 获取两个commit之间的差异
            commit = repo.commit(commit_hash)
            parent_commit = commit.parents[0]
            commit = repo.commit(parent_commit)
            diffs = commit.diff(commit_hash)

            for M_file in diffs.iter_change_type('M'):
                if M_file.a_blob and M_file.a_blob.path and M_file.a_blob.path.endswith(
                        '.java') and M_file.change_type == 'M':
                    java_files.add('M)' + commit_hash + '@' + M_file.a_blob.path)  # 添加修改过的 .java 文件名
            for D_file in diffs.iter_change_type('D'):
                if D_file.a_blob and D_file.a_blob.path and D_file.a_blob.path.endswith(
                        '.java') and D_file.change_type == 'D':
                    java_files.add('D)' + commit_hash + '@' + D_file.a_blob.path)  # 添加修改过的 .java 文件名

            # 将该 issue 对应的 .java 文件名存储到结果字典中
            if len([item for item in java_files if commit_hash in item]) != 0:
                valid_commit_hashes.append(commit_hash)
                if issue_to_valid_commits.get(issue_id) is None:
                    issue_to_valid_commits[issue_id] = []
                issue_to_valid_commits[issue_id].append(commit_hash)

        if len(java_files) != 0:
            issue_to_java_files[issue_id] = java_files

        earliest_commit = None
        earliest_timestamp = None
        if len(valid_commit_hashes) != 0:
            earliest_commit = valid_commit_hashes[0]
            earliest_timestamp = repo.commit(valid_commit_hashes[0]).committed_datetime
            for valid_commit_hash in valid_commit_hashes:
                commit = repo.commit(valid_commit_hash)
                commit_timestamp = commit.committed_datetime
                if commit_timestamp <= earliest_timestamp:
                    earliest_commit = valid_commit_hash
                    earliest_timestamp = commit_timestamp
            if earliest_commit not in earliest_commit_set:
                earliest_commit_set.add(earliest_commit)
                basic_info[issue_id]['earliest_commit'] = earliest_commit
                basic_info[issue_id]['earliest_commit_time'] = str(earliest_timestamp)[:-6]
                basic_info[issue_id]['earliest_commit_timestamp'] = int(earliest_timestamp.timestamp())

    return basic_info, issue_commit_mapping, issue_to_java_files


def integrate_and_split_data(basic_info, issue_commit_mapping, issue_to_java_files, project):
    rows_by_bug_category = {}
    for issue_id in issue_commit_mapping:
        type_per_issue = basic_info[issue_id]['type']
        if rows_by_bug_category.get(type_per_issue) is None:
            rows_by_bug_category[type_per_issue] = []
        if issue_to_java_files.get(issue_id) and basic_info[issue_id].get('earliest_commit'):
            summary = basic_info[issue_id]['summary']
            summary = ''.join(filter(lambda x: x in string.printable, summary))
            description = basic_info[issue_id]['description']
            if description is None:
                description = ''
            description = ''.join(filter(lambda x: x in string.printable, description))

            issue_open_time = basic_info[issue_id]['issue_open_time']
            issue_open_timestamp = time_to_timestamp(issue_open_time)

            # MODIFIED 2025.05.13: filter out first-A-then-M/D files.
            check_parent_commit = repo.commit(basic_info[issue_id]['earliest_commit']).parents[0]
            parent_tree = check_parent_commit.tree
            file_list = []
            for blob in parent_tree.traverse():
                if blob.type == 'blob':  # 筛选出文件（非目录）
                    file_list.append(blob.path)
            MD_EC_files = []
            for java_file in issue_to_java_files[issue_id]:
                java_filepath = java_file.split('@')[1]
                if java_filepath in file_list:
                    MD_EC_files.append(java_file)


            rows_by_bug_category[type_per_issue].append({"issue_id": issue_id,
                                                         'summary': summary,
                                                         'description': description,
                                                         "commits": '\n'.join(list(issue_commit_mapping[issue_id])),
                                                         "files": '\n'.join(list(issue_to_java_files[issue_id])),
                                                         "MD_EC_files": '\n'.join(MD_EC_files),
                                                         'issue_open_time': issue_open_time,
                                                         'issue_open_timestamp': issue_open_timestamp,
                                                         'earliest_commit': basic_info[issue_id][
                                                             'earliest_commit'],
                                                         'earliest_commit_time': basic_info[issue_id][
                                                             'earliest_commit_time'],
                                                         'earliest_commit_timestamp': basic_info[issue_id][
                                                             'earliest_commit_timestamp'],
                                                         # 'tagged_commit': tagged_commit,
                                                         'type': type_per_issue.replace(' ', '_')
                                                         })

    combined_df = pd.DataFrame()
    for bug_category, rows in rows_by_bug_category.items():

        print('-' * 10, bug_category, '-' * 10)

        df = pd.DataFrame(rows).sort_values(by='earliest_commit_timestamp')

        # 计算该类型缺陷报告的个数
        total_length = len(df)

        # 按照8:1:1的比例划分数据集
        part1_end = int(0.8 * total_length)
        part2_end = int(0.9 * total_length)

        # 划分数据集，并添加标识列
        train_data = df.iloc[:part1_end].assign(dataset_split_type='train')
        validate_data = df.iloc[part1_end:part2_end].assign(dataset_split_type='validate')
        test_data = df.iloc[part2_end:].assign(dataset_split_type='test')

        categories_first_part = len(train_data)
        categories_second_part = len(validate_data)
        categories_third_part = len(test_data)

        print("Train counts:", categories_first_part)
        print("Validate counts:", categories_second_part)
        print("Test counts:", categories_third_part)
        print("total counts: ", categories_first_part + categories_second_part + categories_third_part)

        df_by_bug_category = pd.concat([train_data, validate_data, test_data], ignore_index=True)
        combined_df = pd.concat([combined_df, df_by_bug_category], ignore_index=True)

    if len(combined_df) == 0:
        print('no component that large enough!')
        return

    combined_df = pd.DataFrame(combined_df).sort_values(by='earliest_commit_timestamp')
    combined_df['counter'] = np.arange(1, len(combined_df) + 1)

    print('-' * 10, 'All', '-' * 10)
    print('\n'.join(str(combined_df['dataset_split_type'].value_counts()).split('\n')[1:-1]))
    print('total counts: ', len(combined_df))

    pd.set_option('display.max_rows', None)
    combined_df.to_csv(f'report-commit-map_{project}.csv', index=False)


def fetch_data(project):
    """
    :param project: project name
    :return:
    basic_info: issue_id / summary / description / issue_open_timestamp / type(component) <br/>
    issue_commit_mapping <br/>
    commit_time_dict <br/>
    issue_tag_mapping
    """

    basic_info = {}
    with open(f'{project}.csv', 'r', encoding='utf-8') as f:
        rows = csv.DictReader(f)
        for row in rows:
            if str(row['security']) == '1' and (row['type'] is None or row['type'] == 'Bug'):
                issue_id = project.upper() + '-' + row['id']
                basic_info[issue_id] = {}
                if row.get('title') is not None:
                    summary = row['title']
                else:
                    summary = row['summary']
                basic_info[issue_id]['summary'] = summary
                basic_info[issue_id]['description'] = row['description']
                basic_info[issue_id]['issue_open_time'], _ = unify_time(row['created'])
                basic_info[issue_id]['type'] = 'security'

    issue_commit_mapping = match_issue_and_commit(project, list(basic_info.keys()))

    return basic_info, issue_commit_mapping


def main():
    global repo
    # projects = ['ambari', 'camel', 'chromium', 'derby', 'openstack', 'wicket']
    projects = ['ambari', 'camel', 'derby', 'wicket']
    repo_map_dict = {'ambari': 'apache/ambari', 'camel': 'apache/camel', 'chromium': 'chromium/chromium',
                     'derby': 'apache/ambari', 'openstack': 'openstack/openstack', 'wicket': 'apache/wicket'}

    for project in projects:

        project_path = f"../../../IR-BL-methods/projects/{repo_map_dict[project].split('/')[1]}"
        project_path_cp = f"../../../IR-BL-methods/projects/{project}"
        if not os.path.exists(project_path) and not os.path.exists(project_path_cp):
            os.system(
                f"cd ../../../IR-BL-methods/projects && git clone https://mirror.ghproxy.com/https://github.com/{repo_map_dict[project]} && mv {repo_map_dict[project].split('/')[1]} {project}")
        repo = git.Repo(project_path_cp)

        basic_info, issue_commit_mapping = fetch_data(project)
        basic_info, issue_commit_mapping, issue_to_java_files = inflate_info(basic_info, issue_commit_mapping)

        integrate_and_split_data(basic_info, issue_commit_mapping, issue_to_java_files, project)
        print('-' * 10, f'project {project} done.', '-' * 10)


if __name__ == '__main__':
    main()
