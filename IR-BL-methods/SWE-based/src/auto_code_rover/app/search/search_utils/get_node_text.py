from agentless.get_repo_structure.parse_languages import safe_utf8_slice

def get_node_text(file_content, node, start=None, end=None):
    """Get text content of a node."""
    if start and end:
        start_byte = start
        end_byte = end
    else:
        start_byte = node.start_byte
        end_byte = node.end_byte
    return safe_utf8_slice(file_content, start_byte, end_byte)