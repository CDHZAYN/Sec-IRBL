import os

current_path = os.path.realpath(__file__)
directory_path = os.path.dirname(current_path)
project_base_dir = os.path.join(directory_path, "..", "..")
data_dir = os.path.join(project_base_dir, "data")

mirror_repo_dir_dir = os.path.join(data_dir, "projects")
