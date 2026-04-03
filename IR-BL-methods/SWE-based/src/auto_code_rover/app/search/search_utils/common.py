import glob
import os
import re
from pathlib import Path
from os.path import join as pjoin

from agentless.get_repo_structure.parse_languages import java_suffix
from .java import parse_java_file, get_java_class_signature


# MODIFIED 2025.10.06: add support for multiple langs.
def is_test_file(file_path: str) -> bool:
    """Check if a file is a test file.

    This is a simple heuristic to check if a file is a test file.
    """
    return (
            "test" in Path(file_path).parts
            or "tests" in Path(file_path).parts
            or file_path.endswith("Test.java")
            or 'test.' in file_path
            or 'Test.' in file_path
            or file_path.startswith("test_")
    )


def find_needed_files(dir_path: str) -> list[str]:
    """Get all Java files recursively from a directory.

    Skips files that are obviously not from the source code, such third-party library code.

    Args:
        dir_path (str): Path to the directory.
    Returns:
        List[str]: List of Java file paths. These paths are ABSOLUTE path!
    """

    needed_files = []
    for suffix in java_suffix:
        # Use POSIX-style recursive glob for cross-platform consistency.
        suffix_file_list = glob.glob(pjoin(dir_path, f"**/*{suffix}"), recursive=True)
        needed_files += suffix_file_list
    res = []
    # for file in py_files:
    for file in needed_files:
        rel_path = file[len(dir_path) + 1:]
        if is_test_file(rel_path):
            continue
        res.append(file)
    return list(set(res))


def get_code_region_containing_code(
        file_full_path: str, code_str: str, with_lineno=True
) -> list[tuple[int, str]]:
    """In a file, get the region of code that contains a specific string.

    Args:
        - file_full_path: Path to the file. (absolute path)
        - code_str: The string that the function should contain.
    Returns:
        - A list of tuple, each of them is a pair of (line_no, code_snippet).
        line_no is the starting line of the matched code; code snippet is the
        source code of the searched region.
    """
    with open(file_full_path) as f:
        file_content = f.read()

    context_size = 3
    # since the code_str may contain multiple lines, let's not split the source file.

    # we want a few lines before and after the matched string. Since the matched string
    # can also contain new lines, this is a bit trickier.
    pattern = re.compile(re.escape(code_str))
    # each occurrence is a tuple of (line_no, code_snippet) (1-based line number)
    occurrences: list[tuple[int, str]] = []
    for match in pattern.finditer(file_content):
        matched_start_pos = match.start()
        # first, find the line number of the matched start position (0-based)
        matched_line_no = file_content.count("\n", 0, matched_start_pos)

        file_content_lines = file_content.splitlines()

        window_start_index = max(0, matched_line_no - context_size)
        window_end_index = min(
            len(file_content_lines), matched_line_no + context_size + 1
        )

        if with_lineno:
            context = ""
            for i in range(window_start_index, window_end_index):
                context += f"{i + 1} {file_content_lines[i]}\n"
        else:
            context = "\n".join(file_content_lines[window_start_index:window_end_index])
        occurrences.append((matched_line_no, context))

    return occurrences


def get_code_snippets(
        file_full_path: str, start: int, end: int, with_lineno=True
) -> str:
    """Get the code snippet in the range in the file, w./w.o. line numbers.

    Args:
        file_path (str): Full path to the file.
        start (int): Start line number. (1-based)
        end (int): End line number. (1-based)
    """
    with open(file_full_path) as f:
        file_content = f.readlines()
    snippet = ""
    for i in range(max(start - 1, 0), min(end, len(file_content))):
        if with_lineno:
            snippet += f"{i + 1} {file_content[i]}"
        else:
            snippet += file_content[i]
    return snippet


def get_code_region_around_line(
        file_full_path: str, line_no: int, window_size: int = 10, with_lineno=True
) -> str | None:
    """Get the code region around a specific line number in a file.

    Args:
        file_full_path (str): Path to the file. (absolute path)
        line_no (int): The line number to search around. (1-based)
    Returns:
        str: The code snippet around the line number.
    """
    with open(file_full_path) as f:
        file_content = f.readlines()

    if line_no < 1 or line_no > len(file_content):
        return None

    # start and end should also be 1-based valid line numbers
    start = max(1, line_no - window_size)
    end = min(len(file_content) + 1, line_no + window_size)
    snippet = ""
    for i in range(start, end):
        if with_lineno:
            snippet += f"{i} {file_content[i - 1]}"
        else:
            snippet += file_content[i - 1]
    return snippet

def parse_file(file_full_path):
    if not os.path.isfile(file_full_path):
        return None
    if any(file_full_path.endswith(suffix) for suffix in java_suffix):
        return parse_java_file(file_full_path)
    else:
        return None

def get_class_signature(file_full_path: str, class_name: str):
    if not os.path.isfile(file_full_path):
        return None
    if any(file_full_path.endswith(suffix) for suffix in java_suffix):
        return get_java_class_signature(file_full_path, class_name)
    else:
        return None

