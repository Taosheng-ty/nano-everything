"""Generate ``vlm/skeleton.py`` from ``vlm/reference.py`` by stripping function bodies.

Everything not in ``KEEP`` loses its body (docstring preserved, ``raise NotImplementedError``
inserted). Run from the repo root: ``python modules/02_vlm/make_skeleton.py``.
"""
import ast
import pathlib

PKG = pathlib.Path(__file__).resolve().parents[2] / "nano_everything"
REF = PKG / "vlm/reference.py"
OUT = PKG / "vlm/skeleton.py"
KEEP = {
    "ImageProcessor.__init__", "ImageProcessor.resize", "ImageProcessor.to_tensor",
    "VisionRotaryEmbedding2D.__init__", "VisionBlock.__init__", "VisionTransformer.__init__",
    "PatchMerger.__init__", "MRotaryEmbedding.__init__", "VLM.__init__",
    "VLMConfig.*", "VLM.merged_grid", "VLM.position_ids_for",
    "_ngrams", "simple_word_tokens", "build_vlm_from_lm",
    "unpatchify", "normalize_uint8_batch", "patchify_batch",
}
HEADER_OLD = "Reference solution for ``modules/02_vlm/README.md``. The ideas, in order of the handout:"
HEADER_NEW = (
    "SKELETON for ``modules/02_vlm/README.md`` — fill in every ``raise NotImplementedError``. The\n"
    "docstrings are the spec; ``modules/02_vlm/test_vlm.py`` is the grader:\n\n"
    "    VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -q\n\n"
    "Solution: ``vlm/reference.py``. The ideas, in order of the handout:"
)
FUTURE = "from __future__ import annotations\n"


def keep(qualname: str) -> bool:
    return qualname in KEEP or f"{qualname.split('.')[0]}.*" in KEEP


def main() -> None:
    src = REF.read_text()
    lines = src.splitlines(keepends=True)
    targets: list[tuple[str, ast.AST]] = []

    def visit(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, child.name + ".")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not keep(prefix + child.name):
                    targets.append((prefix + child.name, child))
            elif isinstance(child, (ast.If, ast.Try)):
                visit(child, prefix)

    visit(ast.parse(src))
    for _, fn in sorted(targets, key=lambda t: -t[1].lineno):
        body = fn.body
        has_doc = isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)
        first = body[1] if has_doc and len(body) > 1 else body[0]
        indent = " " * first.col_offset
        repl = f"{indent}# TODO\n{indent}raise NotImplementedError\n"
        start = body[0].end_lineno if has_doc else body[0].lineno - 1
        lines[start:fn.end_lineno] = [repl]
    out = "".join(lines)
    assert HEADER_OLD in out and FUTURE in out
    out = out.replace(HEADER_OLD, HEADER_NEW)
    # the stripped bodies used these imports; keep them for the student without lint noise
    out = out.replace(FUTURE, FUTURE + "\n# ruff: noqa: F401  (imports kept for the student)\n", 1)
    ast.parse(out)
    OUT.write_text(out)
    print(f"stripped {len(targets)}: " + ", ".join(q for q, _ in targets))


if __name__ == "__main__":
    main()
