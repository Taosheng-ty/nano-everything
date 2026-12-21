"""Regenerate nano_everything/arimg/skeleton.py from arimg/reference.py.

Strips every function body (keeping the docstring) except the glue listed in KEEP, and
rewrites the module docstring. Run from the repo root:  python modules/14_arimg/make_skeleton.py
"""

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2] / "nano_everything"
SRC = ROOT / "arimg/reference.py"
DST = ROOT / "arimg/skeleton.py"

# Provided glue: constructors, plumbing, and the parts that are not the lesson.
KEEP = {
    "kmeans", "gn", "ResBlock.*", "Encoder.*", "Decoder.*", "TokenizerConfig.*", "VQTokenizer.__init__",
    "VectorQuantizer.__init__", "VectorQuantizer.init_from", "VectorQuantizer._inited", "VectorQuantizer.dequantize",
    "UnifiedConfig.*", "UnifiedLM.__init__", "UnifiedLM.encode_images", "UnifiedLM.gen_key_mask",
    "upsample_for_vit", "build_unified", "content_words", "main_noun", "caption_counter", "parse_template",
    "dominant_hue", "sharpness", "STOPWORDS",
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
        "Reference solution for ``modules/14_arimg/README.md``.",
        "SKELETON for ``modules/14_arimg/README.md`` — fill in every ``raise NotImplementedError``.\n"
        "The docstrings are the spec; ``modules/14_arimg/test_arimg.py`` is the grader:\n\n"
        "    ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k <section>\n\n"
        "Solution: ``arimg/reference.py`` (resist peeking until a section passes).",
    )
    out = "# ruff: noqa: F401\n" + out
    ast.parse(out)
    DST.write_text(out)
    print(f"stripped {len(targets)} functions:", ", ".join(q for q, _ in targets))


if __name__ == "__main__":
    main()
