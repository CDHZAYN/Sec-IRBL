import csv
import json
import os
from glob import glob
from typing import List

from util.path import data_dir


def _normalize_row(row: dict) -> dict:
    return {
        "issue_id": row.get("issue_id", "").strip(),
        "summary": row.get("summary", "").strip(),
        "desc": row.get("description", "").strip(),
        "earliest_commit_hash": row.get("earliest_commit", "").strip(),
        "dataset_split_type": row.get("dataset_split_type", "").strip(),
    }


def run_std() -> List[str]:
    """
    Read all project CSV files under data/inputs, keep only test split rows,
    and write normalized JSON files to data/input_jsons.

    Returns:
        list[str]: JSON basenames (e.g., ["ambari.json", "camel.json"]).
    """
    inputs_dir = os.path.join(data_dir, "inputs")
    output_dir = os.path.join(data_dir, "input_jsons")
    os.makedirs(output_dir, exist_ok=True)

    output_files: List[str] = []
    for csv_path in sorted(glob(os.path.join(inputs_dir, "*.csv"))):
        project = os.path.splitext(os.path.basename(csv_path))[0]
        rows = []
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("dataset_split_type", "").strip().lower() != "test":
                    continue
                normalized = _normalize_row(row)
                if not normalized["issue_id"] or not normalized["earliest_commit_hash"]:
                    continue
                rows.append(normalized)

        output_name = f"{project}.json"
        output_path = os.path.join(output_dir, output_name)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        output_files.append(output_name)

    return output_files
