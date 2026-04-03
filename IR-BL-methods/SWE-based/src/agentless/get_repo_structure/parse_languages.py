"""
Java-only parser utilities for repository structure extraction.
"""

import os
import traceback
from typing import Dict, List, Optional, Tuple

from tree_sitter import Language, Parser
from tree_sitter_java import language as jl

# Keep these names for compatibility with existing imports.
c_suffix: List[str] = []
cpp_suffix: List[str] = []
python_suffix: List[str] = []
java_suffix: List[str] = [".java"]

language_name_to_ts_dict = {"java": jl}
parsers: Dict[str, Parser] = {}


def to_fs_path(path: str) -> str:
    """
    Normalize for filesystem operations.
    On Windows, add long-path prefix for absolute paths to avoid MAX_PATH failures.
    """
    cleaned = path.strip().strip('"').strip("'")
    normalized = os.path.normpath(cleaned)
    if os.name != "nt":
        return normalized

    abs_path = os.path.abspath(normalized)
    if abs_path.startswith("\\\\?\\"):
        return abs_path
    if abs_path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + abs_path[2:]
    return "\\\\?\\" + abs_path


def safe_utf8_slice(content: str, start_byte: int, end_byte: int) -> str:
    try:
        content_bytes = content.encode("utf-8")
        return content_bytes[start_byte:end_byte].decode("utf-8", errors="replace")
    except (UnicodeDecodeError, UnicodeEncodeError, IndexError):
        return ""


def initialize_parsers() -> bool:
    global parsers
    try:
        java_parser = Parser(Language(language_name_to_ts_dict["java"]()))
        parsers["java"] = java_parser
        return True
    except Exception as e:
        print(f"Error initializing Java parser: {e}")
        return False


def parse_java_file(
    file_path: str, file_content: Optional[str] = None
) -> Tuple[List[Dict], List[Dict], List[str]]:
    if "java" not in parsers and not initialize_parsers():
        return [], [], []

    if file_content is None:
        try:
            fs_file_path = to_fs_path(file_path)
            with open(fs_file_path, "r", encoding="utf-8", errors="ignore") as file:
                file_content = file.read()
        except Exception:
            print(f"Error in file {file_path}")
            print(f"Normalized path: {os.path.normpath(file_path)}")
            print(f"FS path: {to_fs_path(file_path)}")
            traceback.print_exc()
            return [], [], []

    tree = parsers["java"].parse(bytes(file_content, "utf-8"))
    content_lines = file_content.splitlines()

    class_info: List[Dict] = []
    method_info: List[Dict] = []
    class_methods = set()
    root_node = tree.root_node

    def extract_classes_from_node(node):
        for class_node in node.children:
            if class_node.type != "class_declaration":
                continue

            class_name = None
            for child in class_node.children:
                if child.type == "identifier":
                    class_name = safe_utf8_slice(
                        file_content, child.start_byte, child.end_byte
                    )
                    break
            if not class_name:
                continue

            methods = []
            class_body = None
            for child in class_node.children:
                if child.type == "class_body":
                    class_body = child
                    break

            if class_body:
                for method_node in class_body.children:
                    if method_node.type in {
                        "method_declaration",
                        "constructor_declaration",
                    }:
                        method_name = None
                        for child in method_node.children:
                            if child.type == "identifier":
                                method_name = safe_utf8_slice(
                                    file_content, child.start_byte, child.end_byte
                                )
                                break
                        if not method_name:
                            continue

                        start_line = method_node.start_point[0] + 1
                        end_line = method_node.end_point[0] + 1
                        methods.append(
                            {
                                "name": method_name,
                                "start_line": start_line,
                                "end_line": end_line,
                                "text": content_lines[start_line - 1 : end_line],
                            }
                        )
                        class_methods.add(method_name)

                extract_classes_from_node(class_body)

            class_info.append(
                {
                    "name": class_name,
                    "start_line": class_node.start_point[0] + 1,
                    "end_line": class_node.end_point[0] + 1,
                    "text": content_lines[
                        class_node.start_point[0] : class_node.end_point[0] + 1
                    ],
                    "methods": methods,
                }
            )

    extract_classes_from_node(root_node)

    for node in root_node.children:
        if node.type != "method_declaration":
            continue
        method_name = None
        for child in node.children:
            if child.type == "identifier":
                method_name = safe_utf8_slice(file_content, child.start_byte, child.end_byte)
                break
        if not method_name or method_name in class_methods:
            continue
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        method_info.append(
            {
                "name": method_name,
                "start_line": start_line,
                "end_line": end_line,
                "text": content_lines[start_line - 1 : end_line],
            }
        )

    return class_info, method_info, content_lines


def parse_file_by_extension(
    file_path: str, file_content: Optional[str] = None
) -> Tuple[List[Dict], List[Dict], List[str]]:
    _, ext = os.path.splitext(file_path)
    if ext.lower() in java_suffix:
        return parse_java_file(file_path, file_content)
    print(f"Unsupported file type: {ext}")
    return [], [], []
