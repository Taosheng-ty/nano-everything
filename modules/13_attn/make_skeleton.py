"""Generate ``attn/skeleton.py`` from ``attn/reference.py`` by stripping function bodies.

Everything not in ``KEEP`` loses its body (docstring preserved, ``raise NotImplementedError``
inserted). Run from the repo root: ``python modules/13_attn/make_skeleton.py``.
"""
import ast
import pathlib

PKG = pathlib.Path(__file__).resolve().parents[2] / "nano_everything"
REF = PKG / "attn/reference.py"
OUT = PKG / "attn/skeleton.py"
KEEP = {
    "AttnConfig.*", "ModelCache.*", "AttnLM.*", "build_model", "generate",
    "StaticKVCache.__init__", "StaticKVCache.num_bytes",
    "RollingKVCache.__init__", "RollingKVCache.num_bytes",
    "LatentKVCache.__init__", "LatentKVCache.num_bytes",
    "GroupedQueryAttention.__init__", "GroupedQueryAttention.new_cache",
    "MultiHeadLatentAttention.__init__", "MultiHeadLatentAttention.new_cache",
    "GatedDeltaNetLayer.__init__", "GatedDeltaNetLayer.new_cache", "GatedDeltaNetLayer._conv", "l2norm",
    "RecurrentState.*",
}
# Deliberately stripped (graded): attention_mask, the three cache `update`s, cache_bytes (§1/§3),
# GroupedQueryAttention.forward, convert_mha_to_gqa (§1), MultiHeadLatentAttention._latents / .forward (§2),
# delta_rule_sequential, delta_rule_step, delta_rule_chunked, GatedDeltaNetLayer.forward (§4).
HEADER_OLD = ('"""Attention variants inside the base ``TransformerLM`` — reference solution for '
              '``modules/13_attn/README.md``.')
HEADER_NEW = (
    '"""Attention variants inside the base ``TransformerLM`` — SKELETON for ``modules/13_attn/README.md``.\n\n'
    "Fill in every ``raise NotImplementedError``; the docstrings are the spec and\n"
    "``ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py`` is the grader. Solution:\n"
    "``attn/reference.py`` (resist peeking until a section passes)."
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
        if line.startswith(("from einops import", "from nano_everything.core.modules import", "import torch.nn.functional",
                            "import math"))
        else line
        for line in out.split("\n")
    )
    ast.parse(out)
    OUT.write_text(out)
    print(f"stripped {len(targets)}: " + ", ".join(q for q, _ in targets))


if __name__ == "__main__":
    main()
