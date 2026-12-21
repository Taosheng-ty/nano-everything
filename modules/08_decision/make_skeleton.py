"""Regenerate nano_everything/decision/skeleton.py from decision/reference.py.

Strips the bodies of the functions in STRIP (keeping the docstring as the spec) and rewrites
the module docstring. Run:  python -m nano_everything._make_decision_skeleton
"""

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2] / "nano_everything"
SRC = ROOT / "decision/reference.py"
DST = ROOT / "decision/skeleton.py"

STRIP = {
    "distance_map", "optimal_actions", "relabel_hindsight", "evaluate_policy",
    "ImageEncoder.forward", "BCPolicyNet.forward", "bc_loss", "make_chunks",
    "DecisionTransformer.forward", "dt_loss", "DTPolicy.reset", "DTPolicy.act",
    "FlowPolicyNet.forward", "flow_loss", "flow_sample",
    "LatentDynamicsModel.encode", "LatentDynamicsModel.predict", "LatentDynamicsModel.loss",
    "cem_plan", "MPCPolicy.reset", "MPCPolicy.act",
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
    old_head = "Decision models on BlockWorld — reference solution for ``modules/08_decision/README.md``."
    assert old_head in out
    out = out.replace(
        old_head,
        "Decision models on BlockWorld — SKELETON for ``modules/08_decision/README.md``.\n\n"
        "Fill in every ``raise NotImplementedError``; the docstrings are the spec and\n"
        "``DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py`` is the grader.\n"
        "Solution: ``decision/reference.py``.",
    )
    ast.parse(out)
    DST.write_text(out)
    print(f"stripped {len(targets)} functions:", ", ".join(sorted(q for q, _ in targets)))


if __name__ == "__main__":
    main()
