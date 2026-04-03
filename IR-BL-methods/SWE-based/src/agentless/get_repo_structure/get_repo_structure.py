import argparse
import ast
import json
import os
import subprocess
import uuid
import shutil
import re
import tarfile
import traceback

import pandas as pd
from tqdm import tqdm
import git
from .parse_languages import parse_file_by_extension, java_suffix

repo_to_top_folder = {
    "django/django": "django",
    "sphinx-doc/sphinx": "sphinx",
    "scikit-learn/scikit-learn": "scikit-learn",
    "sympy/sympy": "sympy",
    "pytest-dev/pytest": "pytest",
    "matplotlib/matplotlib": "matplotlib",
    "astropy/astropy": "astropy",
    "pydata/xarray": "xarray",
    "mwaskom/seaborn": "seaborn",
    "psf/requests": "requests",
    "pylint-dev/pylint": "pylint",
    "pallets/flask": "flask",
}

def to_posix_path(path: str) -> str:
    """Normalize path separators to '/' for cross-platform consistency."""
    return path.replace("\\", "/")


def to_fs_path(path: str) -> str:
    """
    Normalize for filesystem operations.
    On Windows, add long-path prefix for absolute paths to avoid MAX_PATH failures.
    """
    normalized = os.path.normpath(path)
    if os.name != "nt":
        return normalized

    abs_path = os.path.abspath(normalized)
    if abs_path.startswith("\\\\?\\"):
        return abs_path
    if abs_path.startswith("\\\\"):
        # UNC path
        return "\\\\?\\UNC\\" + abs_path[2:]
    return "\\\\?\\" + abs_path


def checkout_commit(repo_path, commit_id):
    """Checkout the specified commit in the given local git repository.
    :param repo_path: Path to the local git repository
    :param commit_id: Commit ID to checkout
    :return: None
    """
    try:
        # Change directory to the provided repository path and checkout the specified commit
        print(f"Checking out commit {commit_id} in repository at {repo_path}...")
        subprocess.run(["git", "-C", repo_path, "checkout", commit_id], check=True)
        print("Commit checked out successfully.")
    except subprocess.CalledProcessError as e:
        print(f"An error occurred while running git command: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


def clone_repo(repo_name, repo_playground):
    try:

        print(
            f"Cloning repository from https://github.com/{repo_name}.git to {repo_playground}/{repo_to_top_folder[repo_name]}..."
        )
        subprocess.run(
            [
                "git",
                "clone",
                f"https://github.com/{repo_name}.git",
                f"{repo_playground}/{repo_to_top_folder[repo_name]}",
            ],
            check=True,
        )
        print("Repository cloned successfully.")
    except subprocess.CalledProcessError as e:
        print(f"An error occurred while running git command: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


def extract_from_mirror_repo(mirror_repo_path, target_path, commit_id, keep_only_needed_files=False):
    """Extract files from a specific commit in a mirror repository to a target path.
    
    Args:
        mirror_repo_path: Path to the mirror git repository
        target_path: Path where the files will be extracted
        commit_id: Commit ID to extract
        
    Returns:
        None
    """
    # Create target directory if it doesn't exist
    os.makedirs(target_path, exist_ok=True)

    # Open the repository
    repo = git.Repo(mirror_repo_path)

    try:
        extract_by_gitpython(repo, target_path, commit_id)
    except Exception as e:
        print(f"extract_file_dict_by_gitpython failed, try extract_file_dict_by_tarball...")
        traceback.print_exc()
        extract_by_tarball(repo, target_path, commit_id)

    # Remove unneeded files (if specified)
    if keep_only_needed_files:
        for root, dirs, files in os.walk(target_path):
            for file in files:
                if any(file.endswith(suffix) for suffix in java_suffix):
                    continue
                file_path = os.path.join(root, file)
                try:
                    os.remove(to_fs_path(file_path))
                except FileNotFoundError:
                    # Concurrent walk/delete or Windows path normalization edge case.
                    continue

def extract_by_gitpython(repo, target_path, commit_id):
    commit = repo.commit(commit_id)
    for blob in commit.tree.traverse():
        if blob.type == "blob":
            # Use OS-native separators to avoid mixed-path edge cases on Windows.
            output_path = os.path.join(target_path, *blob.path.split("/"))
            fs_output_path = to_fs_path(output_path)
            fs_output_dir = to_fs_path(os.path.dirname(output_path))
            os.makedirs(fs_output_dir, exist_ok=True)

            # 读取文件内容并写出
            content = blob.data_stream.read()
            with open(fs_output_path, "wb") as f:
                f.write(content)

def extract_by_tarball(repo, target_path, commit_id):
    try:
        # Create a temporary directory for the archive
        temp_dir = os.path.join(os.path.dirname(target_path), f"temp_{uuid.uuid4()}")
        os.makedirs(temp_dir, exist_ok=True)

        # Create an archive of the specified commit
        archive_path = os.path.join(temp_dir, "archive.tar")
        repo.git.archive(commit_id, format="tar", output=archive_path)

        # Extract the archive to the target path (cross-platform, no external tar dependency).
        with tarfile.open(archive_path, "r") as tar:
            tar.extractall(path=target_path)

        # Clean up the temporary directory
        shutil.rmtree(temp_dir)



        # print(f"Successfully extracted commit {commit_id} to {target_path}")
    except git.GitCommandError as e:
        print(f"Git command error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


def get_project_structure_from_scratch(
        repo_name, commit_id, instance_id, repo_playground
):
    # MODIFIED 2025.10.04: directly use a local repo extracted from the local repo mirror.
    # # Generate a temperary folder and add uuid to avoid collision
    # repo_playground = os.path.join(repo_playground, str(uuid.uuid4()))
    #
    # # assert playground doesn't exist
    # assert not os.path.exists(repo_playground), f"{repo_playground} already exists"
    #
    # # create playground
    # os.makedirs(repo_playground)
    #
    # clone_repo(repo_name, repo_playground)
    # checkout_commit(f"{repo_playground}/{repo_to_top_folder[repo_name]}", commit_id)
    # structure = create_structure(f"{repo_playground}/{repo_to_top_folder[repo_name]}")
    # # clean up
    # subprocess.run(
    #     ["rm", "-rf", f"{repo_playground}/{repo_to_top_folder[repo_name]}"], check=True
    # )

    # MODIFIED 2025.10.05: we assume repo_name is the mirror repo path (TODO)
    repo_real_name = re.split(r"[\\/]+", repo_name.rstrip("/\\"))[-1]
    extract_from_mirror_repo(repo_name, repo_playground, commit_id + '~1')
    # MODIFIED 2025.10.31: fix: formatted structure displays the temporary dir name.
    # structure = create_structure(repo_playground)
    structure = create_structure(repo_playground, repo_real_name)

    # clean up
    shutil.rmtree(repo_playground, ignore_errors=True)

    d = {
        "repo": repo_name,
        "base_commit": commit_id,
        "structure": structure,
        "instance_id": instance_id,
    }
    return d


def create_structure(directory_path, repo_real_name):
    """Create the structure of the repository directory by parsing Java files.
    :param directory_path: Path to the repository directory.
    :return: A dictionary representing the structure.
    """
    structure = {}

    for root, _, files in os.walk(directory_path):
        repo_name = os.path.basename(directory_path)
        relative_root = to_posix_path(os.path.relpath(root, directory_path))
        if relative_root == ".":
            # MODIFIED 2025.10.31: fix: formatted structure displays the temporary dir name.
            # relative_root = repo_name
            relative_root = 'root_of_' + repo_real_name
        curr_struct = structure
        for part in relative_root.split("/"):
            if part not in curr_struct:
                curr_struct[part] = {}
            curr_struct = curr_struct[part]
        for file_name in files:
            if any(file_name.endswith(suffix) for suffix in java_suffix):
                file_path = os.path.join(root, file_name)
                class_info, function_names, file_lines = parse_file_by_extension(file_path)
                curr_struct[file_name] = {
                    "classes": class_info,
                    "functions": function_names,
                    "text": file_lines,
                }
            # else:
            #     curr_struct[file_name] = {}

    return structure
