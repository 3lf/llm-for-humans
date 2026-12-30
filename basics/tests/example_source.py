"""Read the examples from the book without calls to a model."""

import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engineering/code"))

from llmeng.book import read_book

BASICS = Path(__file__).resolve().parent.parent
EXAMPLES = BASICS / "examples"


def book_text(folder=BASICS):
    return "\n".join(read_book(folder).values())


def _quote_prefix(line):
    """The line without its quote marks, and their number."""
    cursor, depth = 0, 0
    while True:
        match = re.match(r" {0,3}> ?", line[cursor:])
        if not match:
            break
        cursor += match.end()
        depth += 1
    return line[cursor:], depth


def _fenced_blocks(source):
    """Yield the language and body of each complete outer fence."""
    lines = []
    fence = None
    for line in source.splitlines():
        body, depth = _quote_prefix(line)
        if fence is None:
            opener = re.fullmatch(r"( {0,3})(`{3,}|~{3,})(.*)", body)
            if not opener:
                continue
            indentation, marker, info = opener.groups()
            if marker[0] == "`" and "`" in info:
                continue
            language = info.strip().split(maxsplit=1)
            fence = (marker[0], len(marker), depth, len(indentation), language[0] if language else "")
            lines = []
            continue
        character, length, quote_depth, indentation, language = fence
        closer = re.fullmatch(r" {0,3}(`+|~+)[ \t]*", body)
        if closer and depth == quote_depth and closer[1][0] == character and len(closer[1]) >= length:
            yield language, "\n".join(lines) + "\n"
            fence = None
            continue
        # Strip only the opener's quote prefix; a further > is code content.
        code_line = line
        for _ in range(quote_depth):
            prefix = re.match(r" {0,3}> ?", code_line)
            if not prefix:
                break
            code_line = code_line[prefix.end() :]
        remove = min(indentation, len(code_line) - len(code_line.lstrip(" ")))
        lines.append(code_line[remove:])


def _python_blocks(source):
    return [body for language, body in _fenced_blocks(source) if language == "python"]


def _locate_python(marker):
    matches = []
    for text in read_book(BASICS).values():
        blocks = list(_fenced_blocks(text))
        for i, (language, body) in enumerate(blocks):
            if language == "python" and marker in body:
                matches.append((blocks, i))
    if len(matches) != 1:
        raise ValueError(f"Expected one Python example for {marker!r}, found {len(matches)}")
    return matches[0]


def find_python_block(marker: str) -> str:
    """Return the unique outer Python fence with this marker."""
    blocks, index = _locate_python(marker)
    return blocks[index][1]


def find_python_with_output(marker: str) -> tuple[str, list[str]]:
    """Return one Python example and the text output in the next fence."""
    blocks, index = _locate_python(marker)
    if index + 1 == len(blocks) or blocks[index + 1][0] != "text":
        raise ValueError(f"Expected a text block after {marker!r}")
    return blocks[index][1], blocks[index + 1][1].splitlines()


def execute_definitions(code: str, names, namespace: dict) -> dict:
    """Execute only named top-level definitions in the supplied dependency namespace.

    Imports and sample API invocations are deliberately omitted. This is a source
    extraction helper, not a sandbox: selected definitions are trusted repo code.
    """
    requested = set(names)
    definitions = [
        node
        for node in ast.parse(code).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in requested
    ]
    found = [node.name for node in definitions]
    if set(found) != requested or len(found) != len(requested):
        raise ValueError(f"Missing or duplicate definitions: {requested!r}; found {found!r}")
    module = ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[]))
    exec(compile(module, "<example>", "exec"), namespace)
    return namespace
