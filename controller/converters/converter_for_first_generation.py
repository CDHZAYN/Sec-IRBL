import csv
import os.path
import sys
import git
import re
import time

csv.field_size_limit(int(sys.maxsize / 1000000000000))


def cmp_version_by_timestamp(repo, hash1, hash2):

    if hash1 is None:
        return -1
    if hash2 is None:
        return 1

    return int(time.mktime(repo.commit(hash1).committed_datetime.timetuple())) -\
           int(time.mktime(repo.commit(hash2).committed_datetime.timetuple()))


def init(project, original_data_dir, repo):

    info_list = []

    all_commit_files = []
    latest_commit = None

    with open(f'{original_data_dir}/report-commit-map_{project}.csv', 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)  # 创建一个CSV读取器
        for row in reader:
            issue_id = row['issue_id']
            query = row['summary'] + ' ' + row['description']
            query = query.encode('ascii', 'ignore').decode('utf-8')
            query = re.sub(r'u[0-9a-fA-F]{4}', '', query)
            bug_category = row['type']
            commit = row['earliest_commit']
            # MODIFIED 2025.5.13: change files to MD_EC_files
            all_files = row['MD_EC_files'].split('\n')
            # files_per_commit = [item.split('@')[1] for item in all_files if str(item).startswith(row['earliest_commit'])]
            files_per_commit = list(set([item.split('@')[1] for item in all_files]))
            dataset_split_type = row['dataset_split_type']
            if len(files_per_commit) != 0:
                info_list.append([issue_id, query, commit, '\n'.join(files_per_commit), bug_category, dataset_split_type])

            for commit_hash in row['commits'].split('\n'):
                # print(commit_hash)
                if cmp_version_by_timestamp(repo, commit_hash, latest_commit) > 0:
                    latest_commit = commit_hash
            all_commit_files += [item.split(')')[1] for item in all_files]

    return info_list, all_commit_files, latest_commit


def generate_corpus(repo, data_temp_dir, project_path, all_commit_files, latest_commit):
    corpus_path = f'{data_temp_dir}/corpus_for_first'
    os.system(f"cd {project_path} && git checkout {latest_commit} --quiet && rsync -a --include='*/' --include='*.java' --exclude='*' {project_path} {corpus_path} && rm -r {corpus_path}/.git")
    for hash_and_file in all_commit_files:
        commit_hash = hash_and_file.split('@')[0]
        file_path = hash_and_file.split('@')[1]
        if not os.path.exists(os.path.join(corpus_path, file_path)):
            parent_commit = repo.commit(commit_hash).parents[0]
            file_dir = file_path[:file_path.rfind('/')]
            os.system(f'cd {project_path} && git checkout {parent_commit} --quiet && mkdir -p {corpus_path}/{file_dir} && cp --parent {project_path}/{file_path} {corpus_path}/{file_dir}')


def generate_fomalized_data(data_temp_dir, info_list):
    with open(f"{data_temp_dir}/data_for_first_generation.csv", "w", encoding='utf-8', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['issue_id', 'bug_report', 'commit_hash', 'modified_files', 'type', 'dataset_split_type'])
        writer.writerows(info_list)


def main(project, original_data_dir, data_temp_dir, projects_dir):
    project_path = projects_dir + '/' + project
    repo = git.Repo(project_path)
    info_list, all_commit_files, latest_commit = init(project, original_data_dir, repo)
    # generate_corpus(repo, data_temp_dir, project_path, all_commit_files, latest_commit)
    generate_fomalized_data(data_temp_dir, info_list)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
