from attr import dataclass
from sklearn.utils import deprecated

from util import util, unparse
import os
from glob import glob
import javalang
import csv
import pickle
import git
import re


@dataclass
class HunkItem:
    commit_hash: str
    filepath: str
    hunk_content: str
    is_fixed: bool


@dataclass
class IssueItem:
    issue_id: str
    report_content: str
    commit_hash: str
    hunk_list: list[HunkItem]
    commit_timestamp: int
    dataset_split_type: str


class Corpus:
    def __init__(self):
        """
        :param project_path:
        """
        self.project_path = util.original_project_git_dir
        self.parsed_corpus_dir = os.path.join(util.data_dir, 'parsed_corpus')
        self.corpus_path = os.path.join(util.data_dir, 'corpus')
        self.issue_info_path = os.path.join(util.data_dir, 'input.csv')
        if not os.path.exists(self.corpus_path):
            os.system(f"ln -ns {self.project_path} {self.corpus_path}")
        if not os.path.exists(self.parsed_corpus_dir):
            os.mkdir(self.parsed_corpus_dir)

        self.issue_info_dict = {}

        # for extract change hunk
        repo = git.Repo(self.corpus_path)

        # If not built, build corpus from scratch.
        reader = csv.DictReader(open(self.issue_info_path, 'r', encoding='utf-8'))
        for row in reader:
            issue_id = row['issue_id']
            report = (row['summary'] + '\n' + row['description']).encode('utf-8', 'replace').decode('utf-8')
            commit_hash = row['earliest_commit']
            commit_timestamp = int(row['earliest_commit_timestamp'])
            dataset_split_type = row['dataset_split_type'] if row['dataset_split_type'] != 'validate' else 'train'

            # Extract change hunks from files and reports.
            hunk_list = []
            for hunk_commit_hash_and_filepath in [item.split(')')[1] for item in row['MD_EC_files'].split('\n')]:
                commit_hash, filepath = hunk_commit_hash_and_filepath.split('@')
                commit1 = repo.commit(commit_hash)
                commit2 = repo.commit(commit_hash + '~1')
                diff_patch = commit2.diff(commit1, filepath, create_patch=True)[0]
                not_buggy_diff_hunk = []
                buggy_diff_hunk = []
                for line in str(diff_patch).split('\n')[4:-1]:
                    line = re.sub(r'(---)?@@(.*?)@@', '', line)
                    line_type = 0
                    if line.startswith('+'):
                        line = line[1:]
                        line_type = 1
                    if line.startswith('-'):
                        line = line[1:]
                        line_type = 2
                    while line.startswith('+') or line.startswith('-'):
                        line = line[1:]
                    if len(line) > 0 and line_type != 2:
                        not_buggy_diff_hunk.append(line)
                    if len(line) > 0 and line_type != 1:
                        buggy_diff_hunk.append(line)
                if len(not_buggy_diff_hunk) > 0:
                    not_buggy_diff_hunk = '\n'.join(not_buggy_diff_hunk)
                    hunk_list.append(HunkItem(commit_hash, filepath, not_buggy_diff_hunk, True))
                if len(buggy_diff_hunk) > 0:
                    buggy_diff_hunk = '\n'.join(buggy_diff_hunk)
                    hunk_list.append(HunkItem(commit_hash, filepath, buggy_diff_hunk, False))
            issue_item = IssueItem(issue_id, report, commit_hash, hunk_list, commit_timestamp, dataset_split_type)
            self.issue_info_dict[issue_id] = issue_item

        with open(os.path.join(self.parsed_corpus_dir, 'rag_corpus.pkl'), 'wb') as f:
            pickle.dump(self.issue_info_dict, f)

    def get_issue_item(self, issue_id):
        return self.issue_info_dict[issue_id]

    def get_issue_item_by_commit_hash(self, commit_hash):
        if commit_hash in self.issue_info_dict:
            return self.issue_info_dict[commit_hash]
        for full_commit_hash in self.issue_info_dict.keys():
            if commit_hash in full_commit_hash:
                return self.issue_info_dict[full_commit_hash]
        return None

    def get_issue_item_list(self, dataset_split_type=None):
        if dataset_split_type is None:
            return list(self.issue_info_dict.values())
        else:
            return_namedtuple_list = []
            for item in self.issue_info_dict.values():
                if item.dataset_split_type == dataset_split_type:
                    return_namedtuple_list.append(item)
            return return_namedtuple_list

    def checkout(self, commit_hash: str):
        os.system(f"cd {self.corpus_path} && git checkout -f {commit_hash} --quiet")

    def checkout_parent(self, fixed_commit_hash: str):
        self.checkout(fixed_commit_hash + '~1')

    @deprecated
    def remove_lisense_comment(self, file_content):
        file_content = file_content.split('\n')
        real_content_start_index = -1
        for index, row in enumerate(file_content):
            row = row.strip()
            if len(row) == 0:
                continue
            if row.startswith('*/'):
                real_content_start_index = index
                break
            if not row.startswith('/*') and not row.startswith('*') and row.startswith('package'):
                real_content_start_index = index
                break
        if real_content_start_index != -1:
            file_content = file_content[real_content_start_index + 1:]
        file_content = '\n'.join(file_content)
        return file_content

    def get_corpus_dict(self, fixed_commit_hash) -> dict[str, str]:
        corpus_dict = {}
        self.checkout_parent(fixed_commit_hash)
        code_paths = glob(os.path.join(self.corpus_path, '**', '*.java'), recursive=True)
        for file_path in code_paths:
            # unified_file_path = util.unify_path(file_path)
            unified_file_path = os.path.relpath(file_path, self.corpus_path)
            with open(file_path, 'r', errors='replace') as f:
                file_content_raw = f.read()
                # try:
                # file_content = unparse.unparse(javalang.parse.parse(file_content_raw))
                # except (javalang.parser.JavaSyntaxError, javalang.tokenizer.LexerError, AttributeError):
                #    print('Exception happened when parsing', fixed_commit_hash, file_path, '. Using raw content.')
                # file_content = self.remove_lisense_comment(file_content_raw)
                file_content = file_content_raw
            corpus_dict[unified_file_path] = file_content.encode('utf-8', 'replace').decode('utf-8')
        return corpus_dict

    @deprecated
    def get_issue_item_list_before_commit_hash(self, commit_hash):
        issue_item_list = []
        for issue_item in self.issue_info_dict.values():
            if issue_item.commit_hash < commit_hash:
                issue_item_list.append(issue_item)
        return issue_item_list

    @deprecated
    def get_issue_item_list_after_commit_hash(self, commit_hash):
        issue_item_list = []
        for issue_item in self.issue_info_dict.values():
            if issue_item.commit_hash > commit_hash:
                issue_item_list.append(issue_item)
        return issue_item_list

    @deprecated
    def get_issue_item_list_before_issue(self, issue_id):
        anchor = self.issue_info_dict[issue_id]
        issue_item_list = []
        for issue_id, issue_item in self.issue_info_dict.items():
            if anchor.commit_timestamp > issue_item.commit_timestamp:
                issue_item_list.append(issue_item)
        return issue_item_list
