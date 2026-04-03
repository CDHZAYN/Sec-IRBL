"""
The main driver.
"""

import json
import logging
import platform
import shutil
import subprocess
import traceback
from argparse import ArgumentParser
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from glob import glob
from itertools import chain, repeat
from multiprocessing import set_start_method
import os
from os import PathLike
from os.path import abspath
from os.path import join as pjoin
from pathlib import Path

from loguru import logger

from . import config, inference, log, result_analysis, task_counter
import auto_code_rover.app.utils as apputils
from auto_code_rover.app.manage import ProjectApiManager
from auto_code_rover.app.model import common
from auto_code_rover.app.model.register import register_all_models
from auto_code_rover.app.post_process import (
    extract_organize_and_form_input,
    get_final_patch_path,
    organize_and_form_input,
    reextract_organize_and_form_inputs,
)
from auto_code_rover.app.raw_tasks import RawGithubTask, RawLocalTask, RawSweTask, RawTask
from auto_code_rover.app.task import SweTask, Task

from agentless.get_repo_structure.get_repo_structure import extract_from_mirror_repo


def build_runtime_settings() -> dict:
    """Capture process-local runtime settings for child processes."""
    return {
        "output_dir": config.output_dir,
        "models": list(config.models),
        "conv_round_limit": config.conv_round_limit,
        "enable_sbfl": config.enable_sbfl,
        "enable_validation": config.enable_validation,
        "enable_angelic": config.enable_angelic,
        "enable_perfect_angelic": config.enable_perfect_angelic,
        "only_save_sbfl_result": config.only_save_sbfl_result,
        "only_reproduce": config.only_reproduce,
        "only_eval_reproducer": config.only_eval_reproducer,
        "reproduce_and_review": config.reproduce_and_review,
        "print_stdout": log.print_stdout,
        "model_temperature": common.MODEL_TEMP,
    }


def apply_runtime_settings(settings: Mapping) -> None:
    """Restore runtime settings inside child processes (Windows spawn-safe)."""
    # Windows spawn starts a fresh interpreter; ensure models are registered.
    if not common.MODEL_HUB:
        register_all_models()

    config.output_dir = settings.get("output_dir", config.output_dir)
    config.models = list(settings.get("models", config.models))
    config.conv_round_limit = settings.get("conv_round_limit", config.conv_round_limit)
    config.enable_sbfl = settings.get("enable_sbfl", config.enable_sbfl)
    config.enable_validation = settings.get("enable_validation", config.enable_validation)
    config.enable_angelic = settings.get("enable_angelic", config.enable_angelic)
    config.enable_perfect_angelic = settings.get(
        "enable_perfect_angelic", config.enable_perfect_angelic
    )
    config.only_save_sbfl_result = settings.get(
        "only_save_sbfl_result", config.only_save_sbfl_result
    )
    config.only_reproduce = settings.get("only_reproduce", config.only_reproduce)
    config.only_eval_reproducer = settings.get(
        "only_eval_reproducer", config.only_eval_reproducer
    )
    config.reproduce_and_review = settings.get(
        "reproduce_and_review", config.reproduce_and_review
    )
    log.print_stdout = settings.get("print_stdout", log.print_stdout)
    common.MODEL_TEMP = settings.get("model_temperature", common.MODEL_TEMP)

    if config.models:
        common.set_model(config.models[0])


# MODIFIED 2025.06.16: add support for multi command execution from ACR.py
def main(raw_args: list[str]=None):
    register_all_models()
    parser = ArgumentParser()

    subparser_dest_attr_name = "command"
    subparsers = parser.add_subparsers(dest=subparser_dest_attr_name)

    swe_parser = subparsers.add_parser(
        "swe-bench", help="Run one or multiple swe-bench tasks"
    )
    set_swe_parser_args(swe_parser)

    github_parser = subparsers.add_parser(
        "github-issue",
        help="Run an online github issue",
    )
    set_github_parser_args(github_parser)

    local_parser = subparsers.add_parser("local-issue", help="Run a local issue.")
    set_local_parser_args(local_parser)

    extract_patches_parser = subparsers.add_parser(
        "extract-patches", help="Only extract patches from the raw results dir"
    )
    extract_patches_parser.add_argument("experiment_dir", type=str)
    add_task_related_args(extract_patches_parser)

    re_extract_patches_parser = subparsers.add_parser(
        "re-extract-patches",
        help=(
            "same as extract-patches, except that individual dirs"
            " are moved out of their categories first"
        ),
    )
    re_extract_patches_parser.add_argument("experiment_dir", type=str)
    add_task_related_args(re_extract_patches_parser)

    if raw_args is not None:
        args = parser.parse_args(raw_args)
    else:
        args = parser.parse_args()

    ## common options
    config.output_dir = args.output_dir
    if config.output_dir is not None:
        config.output_dir = abspath(config.output_dir)
    num_processes: int = int(args.num_processes)
    # set whether brief or verbose log
    print_stdout: bool = not args.no_print
    log.print_stdout = print_stdout

    # model related
    config.models = list(chain.from_iterable(args.model))
    if not config.models:
        config.models.append("gpt-3.5-turbo-0125")
    common.set_model(config.models[0])

    # FIXME: make temperature part of the Model class
    common.MODEL_TEMP = args.model_temperature

    # acr related
    config.conv_round_limit = args.conv_round_limit
    config.enable_sbfl = args.enable_sbfl
    config.enable_validation = args.enable_validation
    config.enable_angelic = args.enable_angelic
    config.enable_perfect_angelic = args.enable_perfect_angelic
    config.only_save_sbfl_result = args.save_sbfl_result
    config.only_reproduce = args.reproduce

    subcommand = getattr(args, subparser_dest_attr_name)
    if subcommand == "swe-bench":
        if args.result_analysis:
            # do analysis and exit
            result_analysis.analyze(config.output_dir)
            exit(0)

        tasks = make_swe_tasks(
            args.task, args.task_list_file, args.setup_map, args.tasks_map
        )

        config.only_eval_reproducer = args.eval_reproducer

        config.reproduce_and_review = args.reproduce_and_review

        groups = group_swe_tasks_by_env(tasks)
        run_task_groups(
            groups,
            num_processes,
            organize_output=True,
            runtime_settings=build_runtime_settings(),
        )
    elif subcommand == "github-issue":
        setup_dir = args.setup_dir
        if setup_dir is not None:
            setup_dir = abspath(setup_dir)

        task = RawGithubTask(
            args.task_id,
            args.clone_link,
            args.commit_hash,
            args.issue_link,
            setup_dir,
        )
        groups = {"github": [task]}
        run_task_groups(groups, num_processes, runtime_settings=build_runtime_settings())
    elif subcommand == "local-issue":
        # MODIFIED 2025.10.05: create local repo from local mirror repo
        # local_repo = args.local_repo
        local_mirror_repo = args.local_mirror_repo
        repo_real_name =local_mirror_repo.split('/')[-1]
        local_repo = os.path.join(
            args.output_dir,
            "playground_" + args.task_id.replace('#', '').replace('-', '_')
        )
        extract_from_mirror_repo(local_mirror_repo, local_repo, args.commit + '~1', keep_only_needed_files=True)
        # if local_repo is not None:
        #     local_repo = abspath(local_repo)
        issue_file = args.issue_file
        if issue_file is not None:
            issue_file = abspath(issue_file)
        task = RawLocalTask(
            args.task_id,
            local_repo,
            issue_file,
            # MODIFIED 2025.10.05: since we have already create a snapshot repo, there is no need to pass in the commit info.
            # args.commit
        )
        groups = {"local": [task]}
        run_task_groups(groups, num_processes, runtime_settings=build_runtime_settings())
        shutil.rmtree(local_repo, ignore_errors=True)
    elif subcommand == "extract-patches":
        extract_organize_and_form_input(args.experiment_dir)
    elif subcommand == "re-extract-patches":
        reextract_organize_and_form_inputs(args.experiment_dir)


def set_swe_parser_args(parser: ArgumentParser) -> None:
    add_task_related_args(parser)

    parser.add_argument(
        "--setup-map",
        type=str,
        help="Path to json file that contains the setup information of the projects.",
    )
    parser.add_argument(
        "--tasks-map",
        type=str,
        help="Path to json file that contains the tasks information.",
    )
    parser.add_argument(
        "--task-list-file",
        type=str,
        help="Path to the file that contains all tasks ids to be run.",
    )
    parser.add_argument("--task", type=str, help="Task id to be run.")
    parser.add_argument(
        "--eval-reproducer",
        action="store_true",
        default=False,
        help="Only check if reproducer.py is a correct test",
    )
    parser.add_argument(
        "--reproduce-and-review",
        action="store_true",
        default=False,
        help="Experimental: for swe-bench tasks, reproduce and review the generated patch",
    )
    parser.add_argument(
        "--result-analysis",
        action="store_true",
        default=False,
        help="Perform some analysis on the experiment result and exit.",
    )


def set_github_parser_args(parser: ArgumentParser) -> None:
    add_task_related_args(parser)
    parser.add_argument(
        "--task-id",
        type=str,
        help="Assign an id to the current fresh issue task.",
    )
    parser.add_argument(
        "--clone-link",
        type=str,
        help="The link to the repository to clone.",
    )
    parser.add_argument("--commit-hash", type=str, help="The commit hash to checkout.")
    parser.add_argument("--issue-link", type=str, help="The link to the issue.")
    parser.add_argument(
        "--setup-dir",
        type=str,
        help="The directory where repositories should be cloned to.",
    )


def set_local_parser_args(parser: ArgumentParser) -> None:
    add_task_related_args(parser)
    parser.add_argument(
        "--task-id", type=str, help="Assign an id to the current local issue task."
    )
    # MODIFIED 2025.10.05: pass in mirror repo info
    parser.add_argument(
        "--local-mirror-repo", type=str, help="Path to a local mirror of the target repo."
    )
    parser.add_argument("--issue-file", type=str, help="Path to a local issue file.")
    # MODIFIED 2025.06.16: add commit info to support multi command execution.
    parser.add_argument("--commit", type=str, help="The fixing commit hash to be set.")


def add_task_related_args(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Path to the directory that stores the run results.",
    )
    parser.add_argument(
        "--no-print",
        action="store_true",
        default=False,
        help="Do not print most messages to stdout.",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=list(common.MODEL_HUB.keys()),
        nargs="+",
        action="append",
        help="The model to use. Currently only OpenAI models are supported.",
    )
    parser.add_argument(
        "--model-temperature",
        type=float,
        default=0.0,
        help="The model temperature to use, for OpenAI models.",
    )
    parser.add_argument(
        "--conv-round-limit",
        type=int,
        default=15,
        help="Conversation round limit for the main agent.",
    )
    parser.add_argument(
        "--enable-layered",
        action="store_true",
        default=True,
        help="Enable layered code search.",
    )
    parser.add_argument(
        "--enable-sbfl", action="store_true", default=False, help="Enable SBFL."
    )
    parser.add_argument(
        "--enable-validation",
        action="store_true",
        default=False,
        help="Enable validation in our workflow.",
    )
    parser.add_argument(
        "--enable-angelic",
        action="store_true",
        default=False,
        help="(Experimental) Enable angelic debugging",
    )
    parser.add_argument(
        "--enable-perfect-angelic",
        action="store_true",
        default=False,
        help="(Experimental) Enable perfect angelic debugging; overrides --enable-angelic",
    )
    parser.add_argument(
        "--save-sbfl-result",
        action="store_true",
        default=False,
        help="Special mode to only save SBFL results for future runs.",
    )
    parser.add_argument(
        "--reproduce",
        action="store_true",
        default=False,
        help="Special mode to only generate reproducer tests",
    )
    parser.add_argument(
        "--num-processes",
        type=str,
        default=1,
        help="Number of processes to run the tasks in parallel.",
    )


def make_swe_tasks(
    task_id: str | None,
    task_list_file: str | None,
    setup_map_file: str,
    tasks_map_file: str,
) -> list[RawSweTask]:
    if task_id is not None and task_list_file is not None:
        raise ValueError("Cannot specify both task and task-list.")

    all_task_ids = []
    if task_list_file is not None:
        all_task_ids = parse_task_list_file(task_list_file)
    if task_id is not None:
        all_task_ids = [task_id]
    if len(all_task_ids) == 0:
        raise ValueError("No task ids to run.")

    with open(setup_map_file) as f:
        setup_map = json.load(f, object_pairs_hook=OrderedDict)
    with open(tasks_map_file) as f:
        tasks_map = json.load(f, object_pairs_hook=OrderedDict)

    # Check if all task ids are in the setup and tasks map
    # This allows failing safely if some tasks are not set up properly
    missing_task_ids = [
        x for x in all_task_ids if not (x in setup_map and x in tasks_map)
    ]
    if missing_task_ids:
        # Log the tasks that are not in the setup or tasks map
        for task_id in sorted(missing_task_ids):
            log.print_with_time(
                f"Skipping task {task_id} which was not found in setup or tasks map."
            )
        # And drop them from the list of all task ids
        all_task_ids = filter(lambda x: x not in missing_task_ids, all_task_ids)

    all_task_ids = sorted(all_task_ids)

    # for each task in the list to run, create a Task instance
    all_tasks = []
    for task_id in all_task_ids:
        setup_info = setup_map[task_id]
        task_info = tasks_map[task_id]
        task = RawSweTask(task_id, setup_info, task_info)
        all_tasks.append(task)
    return all_tasks


def parse_task_list_file(task_list_file: str) -> list[str]:
    """
    Parse the task list file.
    The file should contain one task/instance id per line, without other characters.
    """
    with open(task_list_file) as f:
        task_ids = f.readlines()
    return [x.strip() for x in task_ids]


def group_swe_tasks_by_env(tasks: list[RawSweTask]) -> dict[str, list[RawSweTask]]:
    groups = {}
    for task in tasks:
        key = task.setup_info["env_name"]
        if key not in groups:
            groups[key] = []
        groups[key].append(task)
    return groups


def run_task_groups(
    task_groups: Mapping[str, Sequence[RawTask]],
    num_processes: int,
    organize_output: bool = False,
    runtime_settings: Mapping | None = None,
):
    """
    Main entry for running tasks.
    """
    all_tasks = list(chain.from_iterable(task_groups.values()))
    num_tasks = len(all_tasks)

    task_counter.init_total_num_tasks(num_tasks)

    # print some info about task
    log.print_with_time(f"Total number of tasks: {num_tasks}")
    log.print_with_time(f"Total number of processes: {num_processes}")
    log.print_with_time(f"Task group info: (number of groups: {len(task_groups)})")
    for key, tasks in task_groups.items():
        log.print_with_time(f"\t{key}: {len(tasks)} tasks")

    # single process mode
    if num_processes == 1:
        log.print_with_time("Running in single process mode.")
        run_tasks_serial(all_tasks, runtime_settings)
        log.print_with_time("Finished all tasks sequentially.")
    else:
        run_task_groups_parallel(task_groups, num_processes, runtime_settings)

    if config.only_save_sbfl_result:
        log.print_with_time("Only saving SBFL results. Exiting.")
        return

    if organize_output:
        # post-process completed experiments to get input file to SWE-bench
        log.print_with_time("Post-processing completed experiment results.")
        swe_input_file = organize_and_form_input(config.output_dir)
        log.print_with_time(f"SWE-Bench input file created: {swe_input_file}")


def run_tasks_serial(tasks: list[RawTask], runtime_settings: Mapping | None = None) -> None:
    for task in tasks:
        run_task_in_subprocess(task, runtime_settings)


def run_task_groups_parallel(
    task_groups: Mapping[str, Sequence[RawTask]],
    num_processes: int,
    runtime_settings: Mapping | None = None,
):
    num_task_groups = len(task_groups)
    task_counter.init_total_num_task_groups(num_task_groups)
    num_processes = min(num_processes, num_task_groups)

    task_group_ids_items = sorted(
        task_groups.items(),
        key=lambda x: len(x[1]),
        reverse=True,
    )
    log.print_with_time(f"Sorted task groups: {[x[0] for x in task_group_ids_items]}")
    try:
        # Use ProcessPoolExecutor instead of multiprocessing.Pool,
        # to support nested sub-processing

        group_ids, group_tasks = zip(*task_group_ids_items)
        with ProcessPoolExecutor(num_processes) as executor:
            executor.map(
                run_task_group,
                group_ids,
                group_tasks,
                repeat(runtime_settings),
            )
    finally:
        log.print_with_time("Finishing all tasks in the pool.")


def run_task_group(
    task_group_id: str,
    task_group_items: list[RawTask],
    runtime_settings: Mapping | None = None,
) -> None:
    """
    Run all tasks in a task group sequentially.
    Main entry to parallel processing.
    """
    log.print_with_time(
        f"Starting process for task group {task_group_id}. Number of tasks: {len(task_group_items)}."
    )
    for task in task_group_items:
        # within a group, the runs are always sequential
        run_task_in_subprocess(task, runtime_settings)
        log.print_with_time(task_counter.incre_task_return_msg())

    log.print_with_time(
        f"{task_counter.incre_task_group_return_msg()} Finished task group {task_group_id}."
    )


def run_task_in_subprocess(task: RawTask, runtime_settings: Mapping | None = None) -> None:
    with ProcessPoolExecutor(max_workers=1) as executor:
        executor.submit(run_raw_task, task, runtime_settings)


def run_raw_task(task: RawTask, runtime_settings: Mapping | None = None) -> bool:
    """
    High-level entry for running one task.

    Args:
        - task: The Task instance to run.

    Returns:
        Whether the task completed successfully.
    """
    if runtime_settings is not None:
        apply_runtime_settings(runtime_settings)

    if config.only_eval_reproducer:
        assert isinstance(task, RawSweTask)
        evaluate_swe_issue_reproducers(task)
        return True

    task_id = task.task_id
    # # MODIFIED 2025.06.16: add checkout.
    # project_name = task_id.split('-')[0].lower()
    # print(project_name, task.commit_hash)
    # corpus_path = f'/home/gejiachen/IR-BL-methods/projects/{project_name}'
    # os.system(f"cd {corpus_path} && git checkout -f {task.commit_hash} --quiet")

    start_time_s = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    task_output_dir = pjoin(config.output_dir, f"{task_id}_{start_time_s}")
    apputils.create_dir_if_not_exists(task_output_dir)

    task.dump_meta_data(task_output_dir)

    log.log_and_always_print(
        f"============= Running task {task_id} =============",
    )

    run_ok = False

    try:
        run_ok = do_inference(task.to_task(), task_output_dir)

        if run_ok:
            run_status_message = f"Task {task_id} completed successfully."
        else:
            run_status_message = f"Task {task_id} failed without exception."
    except Exception as e:
        logger.exception(e)
        run_status_message = f"Task {task_id} failed with exception: {e}."
        traceback.print_exception(e)

    log.log_and_always_print(run_status_message)

    final_patch_path = get_final_patch_path(task_output_dir)
    if final_patch_path is not None:
        log.log_and_always_print(
            f"Please find the generated patch at: {final_patch_path}"
        )
        if isinstance(task, RawSweTask):
            log.log_and_always_print(
                "[SWE-bench mode] Note that the patch may be move to other paths in SWE-bench mode. "
                "Please check the SWE-bench input file containing generated patches for all tasks."
            )
    else:
        log.log_and_always_print("No patch generated. You can try running ACR again.")

    return run_ok


def evaluate_swe_issue_reproducers(raw_task: RawSweTask) -> None:
    swe_task = raw_task.to_task()
    swe_task.setup_project()

    reproducer_files = glob(
        pjoin(
            config.output_dir, "**", f"*{swe_task.task_id}*", "**", "reproducer_*.py"
        ),
        recursive=True,
    )
    for reproducer_file in reproducer_files:
        evaluate_swe_issue_reproducer(swe_task, reproducer_file)


def evaluate_swe_issue_reproducer(
    task: SweTask, reproducer_file: str | PathLike
) -> None:
    reproducer_file = Path(reproducer_file)

    individual_expr_dir = reproducer_file.parent

    developer_patch_file = individual_expr_dir.joinpath("developer_patch.diff")
    if not developer_patch_file.exists():
        individual_expr_dir = individual_expr_dir.parent
        developer_patch_file = individual_expr_dir.joinpath("developer_patch.diff")
    assert developer_patch_file.exists()

    report_dir = individual_expr_dir.joinpath(
        "reproducer-eval",
        *reproducer_file.relative_to(individual_expr_dir).with_suffix("").parts,
    )

    report_dir.mkdir(parents=True, exist_ok=True)

    task.evaluate_reproducer(reproducer_file, developer_patch_file, report_dir)


def do_inference(python_task: Task, task_output_dir: str) -> bool:
    apputils.create_dir_if_not_exists(task_output_dir)

    if not common.MODEL_HUB:
        register_all_models()

    # Defensive fallback for spawned workers that did not receive runtime config.
    if not config.models:
        config.models = ["gpt-3.5-turbo-0125"]
        common.set_model(config.models[0])

    log_file_name = "info.log"

    logger.add(
        pjoin(task_output_dir, log_file_name),
        level="DEBUG",
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level>"
            " | <level>{message}</level>"
        ),
    )

    start_time = datetime.now()

    python_task.setup_project()

    try:
        if config.only_save_sbfl_result:
            api_manager = ProjectApiManager(python_task, task_output_dir)
            _, _, run_ok = api_manager.fault_localization()

        elif config.only_reproduce:
            api_manager = ProjectApiManager(python_task, task_output_dir)
            _, _, run_ok = api_manager.reproduce()

        else:
            # normal mode - actually running the task

            try:
                run_ok = inference.run_one_task(
                    python_task, task_output_dir, config.models
                )

            except common.ClaudeContentPolicyViolation:
                log.log_and_always_print(
                    "Content policy violation. Retry with backup model."
                )

                # retry with backup model
                python_task.setup_project()

                # remove everything other than the info.log file, and
                # also some meta data file dumped by RawTask
                log.log_and_always_print(
                    "Removing all files except info.log and meta files."
                )

                for f in Path(task_output_dir).iterdir():
                    if f.is_file() and f.name not in [
                        log_file_name,
                        "meta.json",
                        "problem_statement.txt",
                        "developer_patch.diff",
                    ]:
                        f.unlink()
                    if f.is_dir():
                        shutil.rmtree(str(f))

                run_ok = inference.run_one_task(
                    python_task, task_output_dir, config.backup_model
                )

            end_time = datetime.now()
            with apputils.cd(python_task.project_path):
                dump_cost(start_time, end_time, task_output_dir)
    finally:
        python_task.reset_project()

    return run_ok


def dump_cost(
    start_time: datetime,
    end_time: datetime,
    task_output_dir: str,
):
    model_stats = common.SELECTED_MODEL.get_overall_exec_stats()
    stats = {
        # MODIFIED 2025.10.15: there is no need to collect commit info.
        # "commit": apputils.get_current_commit_hash(),
        "start_epoch": start_time.timestamp(),
        "end_epoch": end_time.timestamp(),
        "elapsed_seconds": (end_time - start_time).total_seconds(),
    }
    stats.update(model_stats)

    with open(pjoin(task_output_dir, "cost.json"), "w") as f:
        json.dump(stats, f, indent=4)


if __name__ == "__main__":
    if platform.system() == "Darwin":
        # Macos specific requirement for Multi-Processing
        set_start_method("fork", force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logger.remove()
    main()
