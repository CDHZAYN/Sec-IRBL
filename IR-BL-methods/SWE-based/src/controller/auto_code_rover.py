import logging

from loguru import logger
import os
import json
from glob import glob
from tqdm import tqdm
import shutil

from util.path import data_dir, mirror_repo_dir_dir
from auto_code_rover.app.main import main as acl_main


def run_auto_code_rover(input_json_path):
    project = '.'.join(os.path.basename(input_json_path).split('.')[:-1])
    output_dir = os.path.join(data_dir, "auto_code_rover", project)
    os.makedirs(output_dir, exist_ok=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logger.remove()
    print('processing', project)
    with open(input_json_path, 'r', encoding='utf-8') as f:
        input_json = json.load(f)
    for entry in tqdm(input_json, mininterval=60):
        issue_id = entry['issue_id']
        possible_output_dir_list = glob(os.path.join(output_dir, issue_id + '*'))
        possible_output_dir_list = [d for d in possible_output_dir_list if os.path.isdir(d)]
        if possible_output_dir_list:
            possible_output_dir = possible_output_dir_list[0]
            if os.path.exists(os.path.join(possible_output_dir, 'output_0', 'search', 'bug_locations_final.json')):
                continue
            else:
                print('found failed output for', issue_id, 'clearing...')
                shutil.rmtree(possible_output_dir)
        earliest_commit_hash = entry['earliest_commit_hash']
        report_content = entry['summary'] + '\n\n' + entry['desc']
        report_filepath = os.path.join(output_dir, issue_id + '.txt')
        with open(report_filepath, 'w', encoding='utf-8') as f:
            f.write(report_content)
        acl_main([
            'local-issue',
            '--output-dir', output_dir,
            '--model', 'gpt-4o-2024-05-13',
            '--task-id', issue_id,
            '--local-mirror-repo', os.path.join(mirror_repo_dir_dir, project),
            '--issue-file', report_filepath,
            '--commit', earliest_commit_hash
        ])
        if os.path.exists(report_filepath):
            os.remove(report_filepath)


def main(project_filename=None):
    input_json_dir = os.path.join(data_dir, "input_jsons")
    if project_filename is None:
        input_json_filename_list = os.listdir(input_json_dir)
        for input_json_filename in input_json_filename_list:
            run_auto_code_rover(os.path.join(input_json_dir, input_json_filename))
    else:
        input_json_path = os.path.join(input_json_dir, project_filename)
        run_auto_code_rover(input_json_path)
