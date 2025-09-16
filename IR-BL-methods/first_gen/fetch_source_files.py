import xml.etree.cElementTree as ET
import git
import tqdm
import os
from glob import glob


def collect_codes(code_dir, paths):
    codes = {}
    for p in paths:
        with open(p, 'r', errors='ignore') as f:
            content = f.read()
            codes[os.path.relpath(p, start=code_dir)] = content
    return codes


def fetch_source_files(code_dir, commit_hash):
    """
    获取指定仓库指定版本的源代码dict。commit_hash可以为xxxx~1
    """
    repo = git.Repo(code_dir)
    repo = repo.git

    repo.checkout(commit_hash, '-f')
    code_paths = glob(f'{code_dir}/**/*.java', recursive=True)

    codes = collect_codes(code_dir, code_paths)
    return codes
