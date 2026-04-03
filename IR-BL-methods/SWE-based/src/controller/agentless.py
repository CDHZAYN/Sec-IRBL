import traceback

from agentless.fl.localize import main as localize_main
import os
import json
from util.path import data_dir, mirror_repo_dir_dir
from agentless.fl.retrieve import main as retrieve_main
from agentless.fl.combine import main as combine_main


def sanitize_issue_id(issue_id: str) -> str:
    return issue_id.replace("/", "_").replace("\\", "_")


def retrieve_and_combine_fix_write_compete(project, issue_base_dir, input_json_path, depth=0):
    if depth == 3:
        raise Exception('reached max depth, give up')
    print('RUNNING RETRIEVE')
    retrieve_args = {
        "index_type": "simple",
        "filter_type": "given_files",
        "filter_file": os.path.join(issue_base_dir, "file_level_irrelevant", 'loc_outputs.jsonl'),
        "output_folder": os.path.join(issue_base_dir, "retrieval_embedding"),
        "persist_dir": os.path.join(issue_base_dir, "embedding_persist"),
        "playground_dir": os.path.join(issue_base_dir, "playground"),
        "num_threads": 1,
        "input_json_path": input_json_path,
        "mirror_repo_dir": os.path.join(mirror_repo_dir_dir, project)
    }
    retrieve_main(retrieve_args)
    try:
        print('RUNNING COMBINE')
        combine_args = {
            "retrieval_loc_file": os.path.join(issue_base_dir, "retrieval_embedding",
                                               'retrieve_locs.jsonl'),
            "model_loc_file": os.path.join(issue_base_dir, "file_level", 'loc_outputs.jsonl'),
            "top_n": 3,
            "output_folder": os.path.join(issue_base_dir, "file_level_combined"),
        }
        combine_main(combine_args)
    except Exception as e:
        traceback.format_exc()
        print('an exception occurred, likely due to write competition, try to re-retrieve...')
        retrieve_and_combine_fix_write_compete(project, issue_base_dir, input_json_path, depth=depth+1)

def run_agentless_for_issue(project, issue, project_base_dir):
    issue_id = sanitize_issue_id(issue["issue_id"])
    issue_base_dir = os.path.join(project_base_dir, issue_id)
    os.makedirs(issue_base_dir, exist_ok=True)

    issue_input_json_path = os.path.join(issue_base_dir, "input.json")
    with open(issue_input_json_path, "w", encoding="utf-8") as f:
        json.dump([issue], f, ensure_ascii=False, indent=2)

    print('RUNNING LOCALIZE')
    localize_args = {
        "file_level": True,
        "output_folder": os.path.join(issue_base_dir, "file_level"),
        "playground_dir": os.path.join(issue_base_dir, "playground"),
        "num_threads": 1,
        "skip_existing": True,
        "input_json_path": issue_input_json_path,
        "mirror_repo_dir": os.path.join(mirror_repo_dir_dir, project)
    }
    localize_main(localize_args)
    print('RUNNING LOCALIZE_IRRELEVANT')
    localize_irrelevant_args = {
        "file_level": True,
        "irrelevant": True,
        "output_folder": os.path.join(issue_base_dir, "file_level_irrelevant"),
        "playground_dir": os.path.join(issue_base_dir, "playground"),
        "num_threads": 1,
        "skip_existing": True,
        "input_json_path": issue_input_json_path,
        "mirror_repo_dir": os.path.join(mirror_repo_dir_dir, project)
    }
    localize_main(localize_irrelevant_args)

    retrieve_and_combine_fix_write_compete(project, issue_base_dir, issue_input_json_path)


def run_agentless(input_json_path):
    project = '.'.join(os.path.basename(input_json_path).split('.')[:-1])
    project_base_dir = os.path.join(data_dir, "agentless", project)
    os.makedirs(project_base_dir, exist_ok=True)

    with open(input_json_path, "r", encoding="utf-8") as f:
        issues = json.load(f)

    for issue in issues:
        run_agentless_for_issue(project, issue, project_base_dir)


def main(project_filename=None):
    input_json_dir = os.path.join(data_dir, "input_jsons")
    if project_filename is None:
        input_json_filename_list = os.listdir(input_json_dir)
        for input_json_filename in input_json_filename_list:
            run_agentless(os.path.join(input_json_dir, input_json_filename))
    else:
        input_json_path = os.path.join(input_json_dir, project_filename)
        run_agentless(input_json_path)



if __name__ == '__main__':
    main()
