"""Regenerate nano_everything/video/skeleton.py from video/reference.py (run from the repo root)."""
import ast
import pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
src = (ROOT / "nano_everything/video/reference.py").read_text()
lines = src.splitlines(keepends=True)
tree = ast.parse(src)
KEEP = {  # glue / boilerplate left intact in the skeleton
    "load_mnist", "Clip", "MovingMNIST.__init__", "TextCodec.*", "EvalReport",
    "VideoDiTConfig.*", "Attention.__init__", "DiTBlock.__init__", "VideoDiT.__init__",
    "modulate", "OracleModel", "evaluate", "repeat_last_frame_baseline", "make_clean_mask", "to_flow", "from_flow",
}
def keep(q):
    return q in KEEP or f"{q.split('.')[0]}.*" in KEEP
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
for q, fn in sorted(targets, key=lambda t: -t[1].lineno):
    body = fn.body
    has_doc = isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str)
    first_stmt = body[1] if has_doc and len(body) > 1 else body[0]
    indent = " " * first_stmt.col_offset
    repl = f"{indent}# TODO\n{indent}raise NotImplementedError\n"
    if has_doc:
        lines[body[0].end_lineno:fn.end_lineno] = [repl]
    else:
        lines[body[0].lineno - 1:fn.end_lineno] = [repl]
out = "".join(lines)
out = out.replace("Reference solution for ``modules/05_video/README.md``.",
    "SKELETON for ``modules/05_video/README.md`` — fill in every ``raise NotImplementedError``.\nThe docstrings are the spec; ``modules/05_video/test_video.py`` is the grader:\n\n    VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py\n\nSolution: ``video/reference.py`` (resist peeking until a section passes).")
out = out.replace("import math\n", "import math  # noqa: F401  (needed by your implementation)\n")
out = out.replace("from nano_everything.core.modules import Embedding, Linear, RMSNorm, SwiGLU, Tokenizer, silu\n", "from nano_everything.core.modules import Embedding, Linear, RMSNorm, SwiGLU, Tokenizer, silu  # noqa: F401\n")
(ROOT / "nano_everything/video/skeleton.py").write_text(out)
ast.parse(out)
print(len(targets), "stripped:", ", ".join(q for q, _ in targets))
