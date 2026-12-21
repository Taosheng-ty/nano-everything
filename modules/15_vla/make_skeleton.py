"""Regenerate nano_everything/vla/skeleton.py from vla/reference.py.

Strips the bodies of the functions in STRIP (keeping the docstring as the spec) and rewrites
the module docstring. Run:  python modules/15_vla/make_skeleton.py
"""

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2] / "nano_everything"
SRC = ROOT / "vla/reference.py"
DST = ROOT / "vla/skeleton.py"

STRIP = {
    # §1 scenes and language
    "region_of", "fill_template", "resolve_instruction", "render_scene", "render_batch", "chunk_targets",
    # §2 actions as tokens
    "VLAConfig.action_start_id", "VLAConfig.first_action_id", "VLAConfig.action_id", "VLAConfig.vocab_size",
    "build_batch", "VLA.backbone", "VLA.token_loss", "VLA.decode_actions",
    # §3 chunked execution and the protocol
    "VLAPolicy.act", "run_episodes", "summarize",
    # §4 the flow-matching action expert
    "sample_flow_time", "ExpertBlock.forward", "ActionExpert.forward", "VLA.prefix_context", "VLA.flow_loss",
    "VLA.sample_actions",
}


def main() -> None:
    src = SRC.read_text()
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    targets = []

    def visit(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, child.name + ".")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = prefix + child.name
                if q in STRIP:
                    targets.append((q, child))

    visit(tree)
    missing = STRIP - {q for q, _ in targets}
    assert not missing, f"not found in reference: {missing}"
    for _, fn in sorted(targets, key=lambda t: -t[1].lineno):
        body = fn.body
        has_doc = (isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant)
                   and isinstance(body[0].value.value, str))
        first_stmt = body[1] if has_doc and len(body) > 1 else body[0]
        indent = " " * first_stmt.col_offset
        repl = f"{indent}# TODO\n{indent}raise NotImplementedError\n"
        if has_doc:
            lines[body[0].end_lineno:fn.end_lineno] = [repl]
        else:
            lines[body[0].lineno - 1:fn.end_lineno] = [repl]
    out = "".join(lines)
    old_head = "Vision-Language-Action on BlockWorld — reference solution for ``modules/15_vla/README.md``."
    assert old_head in out
    out = out.replace(
        old_head,
        "Vision-Language-Action on BlockWorld — SKELETON for ``modules/15_vla/README.md``.\n\n"
        "Fill in every ``raise NotImplementedError``; the docstrings are the spec and\n"
        "``VLA_IMPL=skeleton python -m pytest modules/15_vla/test_vla.py`` is the grader.\n"
        "Solution: ``vla/reference.py``.",
    )
    import re
    if not re.search(r"\bre\.", out.replace("import re\n", "")):   # only resolve_instruction used the re module
        out = out.replace("import re\n", "")
    ast.parse(out)
    DST.write_text(out)
    print(f"stripped {len(targets)} functions:", ", ".join(sorted(q for q, _ in targets)))


if __name__ == "__main__":
    main()
