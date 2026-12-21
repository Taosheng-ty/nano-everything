"""Shared helper for ``modules/NN_<track>/make_skeleton.py``: turn a reference module into a skeleton.

Every function that is not kept loses its body and becomes a *spec'd stub*:

* the signature and docstring stay (``Args`` / ``Returns`` / ``Pitfalls`` are the spec);
* the docstring's ``Steps:`` section is moved out of the docstring into a ``# TODO`` block,
  one comment line per step, so the student reads the plan where the code goes;
* the block ends with the grader command for the problem the function belongs to.

Reference docstrings of stripped functions therefore follow one layout (see ``docs/STYLE.md``,
"Code"): summary, explanation, ``Args:``, ``Returns:``, ``Steps:``, optional ``Pitfalls:``,
and the closing ``\"\"\"`` on its own line.

Usage from a module's ``make_skeleton.py``::

    import sys, pathlib
    ROOT = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "scripts"))
    from skeleton_tools import Problem, strip_bodies

    PROBLEMS = [Problem("gqa", "§1", 3, "gqa or convert", ["attention_mask", "GroupedQueryAttention.forward"]), ...]
    out, stripped = strip_bodies(src, keep, PROBLEMS, grader="ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py")
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Callable

SECTION_HEADERS = ("Args", "Arguments", "Returns", "Return", "Yields", "Raises", "Shapes", "Pitfalls",
                   "Steps", "Hints", "Notes", "Note", "Test", "Tests", "Grader", "Example", "Examples", "See")
_HEADER_RE = re.compile(r"^\s*(" + "|".join(SECTION_HEADERS) + r"):\s*$")


@dataclass
class Problem:
    """One handout problem box: its name, section label, points, ``-k`` filter and the
    qualified names (``Class.method`` or ``function``) the student implements for it."""

    name: str
    section: str
    points: int
    k_filter: str
    functions: list[str] = field(default_factory=list)


def _steps_from_doc(doc_lines: list[str]) -> tuple[list[str], list[str]]:
    """Split raw docstring source lines into (lines without the Steps section, step lines).

    ``doc_lines`` are the source lines of the docstring (indentation intact, quotes included).
    The Steps section runs from the ``Steps:`` header to the next section header or the end
    of the docstring body; blank lines inside it are dropped.
    """
    start = next((i for i, line in enumerate(doc_lines) if _HEADER_RE.match(line) and line.strip() == "Steps:"), None)
    if start is None:
        return doc_lines, []
    end = len(doc_lines) - 1                      # last line holds the closing quotes
    for j in range(start + 1, len(doc_lines) - 1):
        if _HEADER_RE.match(doc_lines[j]):
            end = j
            break
    steps = [line.strip() for line in doc_lines[start + 1:end] if line.strip()]
    kept = doc_lines[:start] + doc_lines[end:]
    # drop a trailing blank line left before the closing quotes
    while len(kept) >= 2 and kept[-2].strip() == "" and kept[-1].strip().startswith(('"""', "'''")):
        kept.pop(-2)
    return kept, steps


def strip_bodies(src: str, keep: Callable[[str], bool], problems: list[Problem], grader: str,
                 todo_marker: str = "TODO") -> tuple[str, list[str]]:
    """Return ``(skeleton_source, stripped_qualnames)``.

    ``keep(qualname)`` says which functions keep their body. ``problems`` maps functions to
    problem boxes (a function not listed in any problem gets a plain TODO with no grader
    line). ``grader`` is the test command prefix; ``-k "<filter>"`` is appended.
    """
    problem_of = {fn: p for p in problems for fn in p.functions}
    lines = src.splitlines(keepends=True)
    targets: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []

    def visit(node: ast.AST, prefix: str = "") -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, child.name + ".")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not keep(prefix + child.name):
                    targets.append((prefix + child.name, child))
            elif isinstance(child, (ast.If, ast.Try)):
                visit(child, prefix)

    visit(ast.parse(src))
    for qualname, fn in sorted(targets, key=lambda t: -t[1].lineno):
        body = fn.body
        has_doc = (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                   and isinstance(body[0].value.value, str))
        first = body[1] if has_doc and len(body) > 1 else body[0]
        indent = " " * first.col_offset
        steps: list[str] = []
        doc_src: list[str] = []
        if has_doc:
            doc_src = lines[body[0].lineno - 1:body[0].end_lineno]
            if len(doc_src) > 1 and not doc_src[-1].strip().startswith(('"""', "'''")):
                raise ValueError(f"{qualname}: closing docstring quotes must be on their own line")
            doc_src, steps = _steps_from_doc(doc_src)
        prob = problem_of.get(qualname)
        head = f"{indent}# {todo_marker}"
        if prob is not None:
            head += f" — Problem ({prob.name}), {prob.section}, {prob.points} point{'s' if prob.points != 1 else ''}."
        todo = [head + (" Steps:\n" if steps else "\n")]
        todo += [f"{indent}#   {s}\n" for s in steps]
        if prob is not None:
            todo.append(f'{indent}# Grader: {grader} -k "{prob.k_filter}"\n')
        todo.append(f"{indent}raise NotImplementedError\n")
        start = body[0].lineno - 1 if has_doc else body[0].lineno - 1
        lines[start:fn.end_lineno] = doc_src + todo
    out = "".join(lines)
    ast.parse(out)
    return out, [q for q, _ in targets]


def check_problem_coverage(problems: list[Problem], stripped: list[str]) -> list[str]:
    """Names of stripped functions that no problem claims (should be empty for a graded module)."""
    claimed = {fn for p in problems for fn in p.functions}
    return [q for q in stripped if q not in claimed]
