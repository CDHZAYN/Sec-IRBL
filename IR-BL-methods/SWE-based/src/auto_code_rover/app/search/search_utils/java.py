from pathlib import Path
from tree_sitter_java import language as jl
from tree_sitter import Language, Parser
from .get_node_text import get_node_text

parser = Parser(Language(jl()))


def parse_java_file(
    file_full_path: str,
) -> (
    tuple[
        list[tuple[str, int, int]],
        dict[str, list[tuple[str, int, int]]],
        list[tuple[str, int, int]],
        dict[tuple[str, int, int], list[str]],
    ]
    | None
):
    """
    Main method to parse Java AST and build search index using tree-sitter.
    Handles complication where tree-sitter cannot parse a file.
    """
    try:
        file_content = Path(file_full_path).read_text(encoding='utf-8', errors="ignore")
        tree = parser.parse(bytes(file_content, "utf-8"))
    except Exception:
        # failed to read/parse one file, we should ignore it
        return None

    # (1) get all classes defined in the file
    classes: list[tuple[str, int, int]] = []
    # (2) for each class in the file, get all functions defined in the class.
    class_to_funcs: dict[str, list[tuple[str, int, int]]] = {}
    # (3) get top-level functions in the file (excludes functions defined in classes)
    top_level_funcs: list[tuple[str, int, int]] = []
    # (4) get class relations
    class_relation_map: dict[tuple[str, int, int], list[str]] = {}

    source_lines = file_content.splitlines()
    root_node = tree.root_node

    def extract_class_extends(class_node):
        """Extract superclass information from class declaration."""
        extends_list = []
        for child in class_node.children:
            if child.type == "superclass":
                # superclass node contains 'extends' keyword and the class name
                for grandchild in child.children:
                    if grandchild.type == "type_identifier":
                        extends_list.append(get_node_text(file_content, grandchild))
            elif child.type == "super_interfaces":
                # super_interfaces node contains 'implements' keyword and interface names
                for grandchild in child.children:
                    if grandchild.type == "type_list":
                        for interface_node in grandchild.children:
                            if interface_node.type == "type_identifier":
                                extends_list.append(get_node_text(file_content, interface_node))
        return extends_list

    def extract_methods_from_class(class_node):
        """Extract method information from a class node."""
        methods = []
        class_body = None
        
        # Find class body
        for child in class_node.children:
            if child.type == "class_body":
                class_body = child
                break
        
        if class_body:
            for child in class_body.children:
                if child.type == "method_declaration":
                    # # Ignore abstract methods (methods without a body)
                    # is_abstract = True
                    # for grandchild in child.children:
                    #     if grandchild.type == "block":
                    #         is_abstract = False
                    #         break
                    # if is_abstract:
                    #     continue

                    method_name = None
                    # Find method name
                    for grandchild in child.children:
                        if grandchild.type == "identifier":
                            method_name = get_node_text(file_content, grandchild)
                            break
                    
                    if method_name:
                        start_line = child.start_point[0] + 1  # tree-sitter uses 0-based indexing
                        end_line = child.end_point[0] + 1
                        if child.end_point[1] == 0:
                            end_line -= 1
                        methods.append((method_name, start_line, end_line))
                
                elif child.type == "constructor_declaration":
                    constructor_name = None
                    # Find constructor name
                    for grandchild in child.children:
                        if grandchild.type == "identifier":
                            constructor_name = get_node_text(file_content, grandchild)
                            break
                    
                    if constructor_name:
                        start_line = child.start_point[0] + 1
                        end_line = child.end_point[0] + 1
                        if child.end_point[1] == 0:
                            end_line -= 1
                        methods.append((constructor_name, start_line, end_line))
        
        return methods

    # Walk through all nodes to find classes and top-level methods
    def walk_node(node, is_top_level=True):
        if node.type == "class_declaration":
            # Extract class information
            class_name = None
            for child in node.children:
                if child.type == "identifier":
                    class_name = get_node_text(file_content, child)
                    break
            
            if class_name:
                start_line = node.start_point[0] + 1
                end_line = node.end_point[0] + 1
                if node.end_point[1] == 0:
                    end_line -= 1
                class_tuple = (class_name, start_line, end_line)
                classes.append(class_tuple)
                
                # Extract class relations (extends/implements)
                extends_list = extract_class_extends(node)
                class_relation_map[class_tuple] = extends_list
                
                # Extract methods from this class
                methods = extract_methods_from_class(node)
                class_to_funcs[class_name] = methods
        
        # elif node.type == "method_declaration" and is_top_level:
        #     # Top-level method (though rare in Java)
        #     method_name = None
        #     for child in node.children:
        #         if child.type == "identifier":
        #             method_name = get_node_text(file_content, child)
        #             break
        #
        #     if method_name:
        #         start_line = node.start_point[0] + 1
        #         end_line = node.end_point[0] + 1
        #         top_level_funcs.append((method_name, start_line, end_line))
        
        # Recursively walk children, but mark as not top-level if inside a class
        for child in node.children:
            child_is_top_level = is_top_level and node.type != "class_declaration"
            walk_node(child, child_is_top_level)

    walk_node(root_node)

    # return classes, class_to_funcs, top_level_funcs, class_relation_map
    return classes, class_to_funcs, [], class_relation_map


def extract_method_sig_from_node(method_node, file_content: str) -> list[int]:
    """Extract the method signature lines from tree-sitter node, including annotations."""
    # Check for annotations before the method
    annotation_start_line = method_node.start_point[0] + 1
    
    # Look for annotations in the parent node or preceding siblings
    parent = method_node.parent
    if parent:
        # Find all children before this method node
        method_index = -1
        for i, child in enumerate(parent.children):
            if child == method_node:
                method_index = i
                break
        
        # Look backwards for annotations
        if method_index > 0:
            for i in range(method_index - 1, -1, -1):
                sibling = parent.children[i]
                if sibling.type == "annotation":
                    annotation_start_line = sibling.start_point[0] + 1
                elif sibling.type in ["modifiers"]:
                    # Check if modifiers contain annotations
                    for modifier_child in sibling.children:
                        if modifier_child.type == "annotation":
                            annotation_start_line = min(annotation_start_line, modifier_child.start_point[0] + 1)
                else:
                    # Stop if we hit a non-annotation/modifier node
                    break
    
    start_line = annotation_start_line
    
    # Find method body to determine where signature ends
    method_body = None
    for child in method_node.children:
        if child.type == "block":
            method_body = child
            break

    if method_body:
        # Signature ends before method body starts
        body_start_line = method_body.start_point[0] + 1
        end_line = body_start_line - 1
    else:
        # Abstract method or interface method - signature is the whole declaration
        end_line = method_node.end_point[0] + 1
    
    return list(range(start_line, end_line + 1))


def extract_class_sig_from_node(class_node, file_content: str) -> list[int]:
    """Extract the class signature lines from tree-sitter node, including annotations."""
    # Check for annotations before the class
    annotation_start_line = class_node.start_point[0] + 1
    
    # Look for annotations in the parent node or preceding siblings
    parent = class_node.parent
    if parent:
        # Find all children before this class node
        class_index = -1
        for i, child in enumerate(parent.children):
            if child == class_node:
                class_index = i
                break
        
        # Look backwards for annotations
        if class_index > 0:
            for i in range(class_index - 1, -1, -1):
                sibling = parent.children[i]
                if sibling.type == "annotation":
                    annotation_start_line = sibling.start_point[0] + 1
                elif sibling.type in ["modifiers"]:
                    # Check if modifiers contain annotations
                    for modifier_child in sibling.children:
                        if modifier_child.type == "annotation":
                            annotation_start_line = min(annotation_start_line, modifier_child.start_point[0] + 1)
                else:
                    # Stop if we hit a non-annotation/modifier node
                    break
    
    # STEP (1): extract the class signature
    sig_start_line = annotation_start_line
    
    # Find class body
    class_body = None
    for child in class_node.children:
        if child.type == "class_body":
            class_body = child
            break
    
    if class_body:
        # Class signature ends before body starts
        body_start_line = class_body.start_point[0] + 1
        sig_end_line = body_start_line - 1
    else:
        # No body (shouldn't happen in Java)
        sig_end_line = class_node.end_point[0] + 1
    
    sig_lines = list(range(sig_start_line, sig_end_line + 1))
    
    # STEP (2): extract method signatures
    if class_body:
        for child in class_body.children:
            if child.type == "method_declaration":
                # # Ignore abstract methods
                # is_abstract = True
                # for grandchild in child.children:
                #     if grandchild.type == "block":
                #         is_abstract = False
                #         break
                # if not is_abstract:
                sig_lines.extend(extract_method_sig_from_node(child, file_content))
            elif child.type == "constructor_declaration":
                sig_lines.extend(extract_method_sig_from_node(child, file_content))
            elif child.type == "field_declaration":
                # Include field declarations with their annotations
                field_start_line = child.start_point[0] + 1
                
                # Check for field annotations
                field_parent = child.parent
                if field_parent:
                    field_index = -1
                    for i, sibling in enumerate(field_parent.children):
                        if sibling == child:
                            field_index = i
                            break
                    
                    # Look backwards for field annotations
                    if field_index > 0:
                        for i in range(field_index - 1, -1, -1):
                            sibling = field_parent.children[i]
                            if sibling.type == "annotation":
                                field_start_line = sibling.start_point[0] + 1
                            elif sibling.type in ["modifiers"]:
                                # Check if modifiers contain annotations
                                for modifier_child in sibling.children:
                                    if modifier_child.type == "annotation":
                                        field_start_line = min(field_start_line, modifier_child.start_point[0] + 1)
                            else:
                                break
                
                field_end = child.end_point[0] + 1
                if child.end_point[1] == 0:
                    field_end -= 1
                sig_lines.extend(list(range(field_start_line, field_end + 1)))
    
    return sig_lines


def get_java_class_signature(file_full_path: str, class_name: str) -> str:
    """
    Get the Java class signature.

    Args:
        file_full_path (str): Path to the file.
        class_name (str): Name of the class.
    """
    try:
        file_content = Path(file_full_path).read_text(encoding='utf-8', errors="ignore")
        tree = parser.parse(bytes(file_content, "utf-8"))
    except Exception:
        return ""

    root_node = tree.root_node
    relevant_lines = []

    def find_class_node(node):
        if node.type == "class_declaration":
            # Check if this is the target class
            for child in node.children:
                if child.type == "identifier":
                    node_text = get_node_text(file_content, child)
                    if node_text == class_name:
                        return node
        
        # Recursively search in children
        for child in node.children:
            result = find_class_node(child)
            if result:
                return result
        return None

    target_class_node = find_class_node(root_node)
    if target_class_node:
        relevant_lines = extract_class_sig_from_node(target_class_node, file_content)

    if not relevant_lines:
        return ""
    else:
        file_lines = file_content.splitlines()
        result = ""
        for line_num in relevant_lines:
            if line_num <= len(file_lines):
                line_content = file_lines[line_num - 1]
                # Skip pure comment lines
                if line_content.strip().startswith("//") or line_content.strip().startswith("/*"):
                    continue
                result += line_content + "\n"
        return result
