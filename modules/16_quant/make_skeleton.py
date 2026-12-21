"""Generate ``quant/skeleton.py`` from ``quant/reference.py`` by stripping function bodies.

Everything not in ``KEEP`` loses its body (docstring preserved, ``raise NotImplementedError``
inserted). Run from the repo root: ``python modules/16_quant/make_skeleton.py``.
"""
import ast
import pathlib

PKG = pathlib.Path(__file__).resolve().parents[2] / "nano_everything"
REF = PKG / "quant/reference.py"
OUT = PKG / "quant/skeleton.py"
KEEP = {
    # plumbing the student gets for free: formats, containers, the block-by-block driver, I/O, eval
    "QuantFormat.*", "parse_format", "nf4_grid", "nvfp4_tensor_scale", "_group_bounds", "_expand_cols", "QTensor.*",
    "QuantLinear.*", "QuantEmbedding.*", "model_bytes", "block_linear_bytes",
    "LinearStats.*", "Calibrator.__init__", "Calibrator.__enter__", "Calibrator.__exit__", "calibration_batches",
    "ScaleGroup.*", "scale_groups", "int8_matmul", "W8A8Linear.__init__", "W8A8Linear.weight",
    "W8A8Linear.nbytes", "W8A8Linear.extra_repr", "fp8_matmul", "FP8Linear.__init__", "FP8Linear.weight",
    "FP8Linear.nbytes", "FP8Linear.extra_repr", "e2m1_tables",
    "_set_module", "_get_module", "QuantRecipe.*", "quantize_model", "save_quantized", "apply_layout",
    "load_quantized", "dequantize_kv", "kv_fake_quant",
    "FakeQuantLinear.__init__", "FakeQuantLinear.forward", "export_qat", "prepare_qat", "add_lora",
    "LoRAQuantLinear.__init__", "LoRAQuantLinear.weight", "w4a16_linear", "weight_bytes_per_token",
    "fixed_val_loss", "loss_by_position", "greedy_generate", "agreement",
}
# Deliberately stripped (graded): quant_params / encode / decode / pack_4bit / unpack_4bit /
# quantize_tensor / fake_quant (§1), quantize_linear_rtn (§2), Calibrator._hook, gptq_quantize,
# layer_output_error (§3), fold_scales / awq_search_scale (§4), smooth_scale /
# quantize_activations_fp8 / FP8Linear.forward (§5), quantize_activations_int8 / W8A8Linear.forward (§6),
# quantize_kv / forward_with_kv_quant (§8), FakeQuantLinear.quantized_weight / export_fake_quant /
# LoRAQuantLinear.forward (§9), _w4a16_kernel / _w4a16_gemv_kernel (§10).
HEADER_OLD = '"""Quantization of the base ``TransformerLM`` — reference solution for ``modules/16_quant/README.md``.'
HEADER_NEW = (
    '"""Quantization of the base ``TransformerLM`` — SKELETON for ``modules/16_quant/README.md``.\n\n'
    "Fill in every ``raise NotImplementedError``; the docstrings are the spec and\n"
    "``QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py`` is the grader. Solution:\n"
    "``quant/reference.py`` (resist peeking until a section passes)."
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
        if line.startswith(("from einops import", "from nano_everything.core.modules import", "import torch.nn.functional"))
        else line
        for line in out.split("\n")
    )
    ast.parse(out)
    OUT.write_text(out)
    print(f"stripped {len(targets)}: " + ", ".join(q for q, _ in targets))


if __name__ == "__main__":
    main()
