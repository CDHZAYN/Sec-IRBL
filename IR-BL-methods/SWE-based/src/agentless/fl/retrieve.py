import argparse
import collections
import concurrent.futures
import json
import os
from threading import Lock

from tqdm import tqdm
import time

from ..fl.Index import EmbeddingIndex
from ..util.preprocess_data import (
    filter_none_python,
    filter_out_test_files,
    get_repo_structure,
)
from ..util.utils import load_json, load_jsonl, setup_logger


def get_playground_dir(args, instance_id: str) -> str:
    shared_playground = getattr(args, "playground_dir", None)
    if shared_playground:
        return shared_playground
    return os.path.join(
        args.output_folder,
        "playground_" + instance_id.replace('#', '').replace('-', '_')
    )


def retrieve_locs(bug, args, swe_bench_data, found_files, prev_o, write_lock=None):
    start_time = time.time()

    # MODIFIED 2025.10.11: use our own data
    bug['instance_id'] = bug['issue_id']
    bug["base_commit"] = bug['earliest_commit_hash']
    bug['problem_statement'] = bug['summary'] + '\n\n' + bug['desc']
    bug["repo"] = args.mirror_repo_dir

    found = False
    for o in prev_o:
        if o["instance_id"] == bug["instance_id"]:
            found = True
            break

    if found:
        print(f"skipping {bug['instance_id']} since patch already generated")
        return None

    instance_id = bug["instance_id"]

    if args.target_id is not None:
        if args.target_id != instance_id:
            return None

    log_file = os.path.join(args.output_folder, "retrieval_logs", f"{instance_id}.log")
    logger = setup_logger(log_file)
    logger.info(f"Processing bug {instance_id}")

    # MODIFIED 2025.10.12: use our own data
    # bench_data = [x for x in swe_bench_data if x["instance_id"] == instance_id][0]
    # problem_statement = bench_data["problem_statement"]
    problem_statement = bug['problem_statement']
    structure = get_repo_structure(
        instance_id, bug["repo"], bug["base_commit"],
        get_playground_dir(args, instance_id)
    )

    filter_none_python(structure)
    filter_out_test_files(structure)

    if args.filter_file:
        kwargs = {  # build retrieval kwargs
            "given_files": [x for x in found_files if x["instance_id"] == instance_id][
                0
            ]["found_files"],
            "filter_top_n": args.filter_top_n,
        }
    else:
        kwargs = {}

    # main retrieval
    retriever = EmbeddingIndex(
        instance_id,
        structure,
        problem_statement,
        persist_dir=args.persist_dir,
        filter_type=args.filter_type,
        index_type=args.index_type,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        logger=logger,
        **kwargs,
    )

    file_names, meta_infos, traj = retriever.retrieve(mock=args.mock)

    end_time = time.time()

    if write_lock is not None:
        write_lock.acquire()
    with open(args.output_file, "a") as f:
        f.write(
            json.dumps(
                {
                    "instance_id": instance_id,
                    "found_files": file_names,
                    "node_info": meta_infos,
                    "traj": traj,
                    "time": end_time - start_time
                }
            )
            + "\n"
        )
        # MODIFIED 2025.10.30: add flush to avoid write competence
        f.flush()
    if write_lock is not None:
        write_lock.release()


def retrieve(args):
    if args.filter_file:
        found_files = load_jsonl(args.filter_file)
    else:
        found_files = []

    # MODIFIED 2025.10.11: use our own data.
    # swe_bench_data = load_dataset(args.dataset, split="test")
    with open(args.input_json_path, 'r', encoding='utf-8') as f:
        swe_bench_data = json.load(f)
    prev_o = load_jsonl(args.output_file) if os.path.exists(args.output_file) else []

    if args.num_threads == 1:
        for bug in tqdm(swe_bench_data, colour="MAGENTA"):
            retrieve_locs(
                bug, args, swe_bench_data, found_files, prev_o, write_lock=None
            )
    else:
        write_lock = Lock()
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.num_threads
        ) as executor:
            futures = [
                executor.submit(
                    retrieve_locs,
                    bug,
                    args,
                    swe_bench_data,
                    found_files,
                    prev_o,
                    write_lock,
                )
                for bug in swe_bench_data
            ]
            for _ in tqdm(
                    concurrent.futures.as_completed(futures),
                    total=len(swe_bench_data),
                    colour="MAGENTA",
            ):
                pass


def main(args_dict):
    parser = argparse.ArgumentParser()

    # MODIFIED 2025.10.12: use our own data
    # parser.add_argument("--output_folder", type=str, required=True)
    parser.add_argument("--output_folder", type=str)
    parser.add_argument("--playground_dir", type=str, default=None)
    parser.add_argument("--output_file", type=str, default="retrieve_locs.jsonl")
    parser.add_argument(
        "--index_type", type=str, default="simple", choices=["simple", "complex"]
    )
    parser.add_argument(
        "--filter_type", type=str, default="none", choices=["none", "given_files"]
    )
    parser.add_argument("--filter_top_n", type=int, default=None)
    parser.add_argument("--filter_file", type=str, default="")
    parser.add_argument("--chunk_size", type=int, default=512)
    parser.add_argument("--chunk_overlap", type=int, default=0)
    parser.add_argument("--persist_dir", type=str)
    parser.add_argument("--target_id", type=str)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument(
        "--num_threads",
        type=int,
        default=1,
        help="Number of threads to use for creating API requests (WARNING, embedding token counts are only accurate when thread=1)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="princeton-nlp/SWE-bench_Lite",
        choices=["princeton-nlp/SWE-bench_Lite", "princeton-nlp/SWE-bench_Verified"],
    )

    args = parser.parse_args()
    args.__dict__.update(args_dict)

    args.output_file = os.path.join(args.output_folder, args.output_file)
    assert (
            not args.filter_type == "given_files" or args.filter_file != ""
    ), "Need to provide a filtering file"

    os.makedirs(args.output_folder, exist_ok=True)
    os.makedirs(os.path.join(args.output_folder, "retrieval_logs"), exist_ok=True)

    # dump argument
    with open(os.path.join(args.output_folder, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=4)

    retrieve(args)


if __name__ == "__main__":
    main()
