"""Regenerate nano_everything/imggen/skeleton.py from imggen/reference.py.

Strips every function body (keeping the docstring) except the glue listed in KEEP, and
rewrites the module docstring. Run from the repo root:  python modules/04_imggen/make_skeleton.py
"""

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2] / "nano_everything"
SRC = ROOT / "imggen/reference.py"
DST = ROOT / "imggen/skeleton.py"

KEEP = {
    "_bcast", "_gaussian_window", "to_uint8", "save_sample_sheet",
    "TimestepEmbedder.__init__", "MultiAxisRoPE.__init__", "Attention.__init__",
    "DiTBlock.__init__", "MMDiTBlock.__init__", "FinalLayer.__init__", "InContextDiT.__init__",
    "ImgGenConfig.*", "EMA.*", "to_gray", "pixel_features",
}


def keep(q: str) -> bool:
    return q in KEEP or f"{q.split('.')[0]}.*" in KEEP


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
                if not keep(q):
                    targets.append((q, child))

    visit(tree)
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
    out = out.replace(
        "Reference solution for ``modules/04_imggen/README.md``.",
        "SKELETON for ``modules/04_imggen/README.md`` — fill in every ``raise NotImplementedError``.\n"
        "The docstrings are the spec; ``modules/04_imggen/test_imggen.py`` is the grader:\n\n"
        "    IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py -k <section>\n\n"
        "Solution: ``imggen/reference.py`` (resist peeking until a section passes).",
    )
    # imports the student will need once the bodies are filled in
    out = "# ruff: noqa: F401\n" + out
    ast.parse(out)
    DST.write_text(out)
    print(f"stripped {len(targets)} functions:", ", ".join(q for q, _ in targets))


if __name__ == "__main__":
    main()
