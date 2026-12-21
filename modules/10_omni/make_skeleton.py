"""Generate ``omni/skeleton.py`` from ``omni/reference.py`` by stripping function bodies.

Everything not in ``KEEP`` loses its body (docstring preserved, ``raise NotImplementedError``
inserted). Run from the repo root: ``python modules/10_omni/make_skeleton.py``.
"""
import ast
import pathlib

PKG = pathlib.Path(__file__).resolve().parents[2] / "nano_everything"
REF = PKG / "omni/reference.py"
OUT = PKG / "omni/skeleton.py"
KEEP = {
    # glue the student does not write: constructors, config, dataclasses, loaders
    "AudioStem.__init__", "AudioEncoder.__init__", "AudioEncoder.ctc_log_probs", "OmniModel.__init__",
    "OmniConfig.*", "Segment.*", "InitReport.*",
    "OmniModel.set_mel_stats", "OmniModel.merged_grid", "OmniModel.position_ids_for", "OmniModel.encode_images",
    "build_omni", "log_mel_frames",
}
HEADER_OLD = "Reference solution for ``modules/10_omni/README.md``. The ideas, in order of the handout:"
HEADER_NEW = (
    "SKELETON for ``modules/10_omni/README.md`` — fill in every ``raise NotImplementedError``. The\n"
    "docstrings are the spec; ``modules/10_omni/test_omni.py`` is the grader:\n\n"
    "    OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py -q\n\n"
    "Solution: ``omni/reference.py``. The ideas, in order of the handout:"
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
