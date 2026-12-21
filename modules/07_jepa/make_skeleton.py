"""Generate ``jepa/skeleton.py`` from ``jepa/reference.py`` by stripping function bodies.

Everything not in ``KEEP`` loses its body (docstring preserved, ``raise NotImplementedError``
inserted). Run from the repo root: ``python modules/07_jepa/make_skeleton.py``.
"""
import ast
import pathlib

PKG = pathlib.Path(__file__).resolve().parents[2] / "nano_everything"
REF = PKG / "jepa/reference.py"
OUT = PKG / "jepa/skeleton.py"
KEEP = {
    "MultiAxisRoPE.__init__", "BiAttention.__init__", "BiBlock.__init__",
    "PixelAutoencoder.*", "ViTEncoder.__init__", "MaskSpec.*", "Predictor.__init__",
    "IJEPA.__init__", "IJEPA.representation", "VJEPA.*", "ActionPredictor.__init__",
    "PixelDynamics.*", "PositionProbe.__init__", "PositionProbe._x", "TemporalDistance.__init__",
    "WorldModelConfig.*", "WorldModel.__init__", "WorldModel.encode", "WorldModel.predict",
    "WorldModel.rollout", "oracle_world_model", "BlockCausalPredictor.__init__", "load_block_causal_predictor",
    "grid_positions", "video_positions", "_sample_block",
}
# Deliberately stripped (graded): WorldModel.save, load_world_model (§7), normalized_delta_loss (§5),
# block_causal_mask, BlockCausalPredictor.forward / .rollout (§5b, optional).
HEADER_OLD = '"""JEPA world models on BlockWorld — reference solution for ``modules/07_jepa/README.md``.'
HEADER_NEW = (
    '"""JEPA world models on BlockWorld — SKELETON for ``modules/07_jepa/README.md``.\n\n'
    "Fill in every ``raise NotImplementedError``; the docstrings are the spec and\n"
    "``JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py`` is the grader. Solution:\n"
    "``jepa/reference.py`` (resist peeking until a section passes)."
)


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
    assert HEADER_OLD in out
    out = out.replace(HEADER_OLD, HEADER_NEW)
    # the stripped bodies used these imports; keep them for the student without lint noise
    out = "\n".join(
        line + "  # noqa: F401"
        if line.startswith(("from einops import", "from nano_everything.core.modules import", "from dataclasses import"))
        else line
        for line in out.split("\n")
    )
    ast.parse(out)
    OUT.write_text(out)
    print(f"stripped {len(targets)}: " + ", ".join(q for q, _ in targets))


if __name__ == "__main__":
    main()
