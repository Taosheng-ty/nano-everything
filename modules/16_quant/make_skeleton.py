"""Generate ``nano_everything/quant/skeleton.py`` from ``quant/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/16_quant/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/quant/reference.py"
OUT = ROOT / "nano_everything/quant/skeleton.py"
GRADER = "QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py"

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

# The handout's problem boxes (modules/16_quant/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("formats", "§1", 3, "formats",
            ["quant_params", "encode", "decode", "pack_4bit", "unpack_4bit", "quantize_tensor", "fake_quant"]),
    Problem("rtn", "§2", 2, "test_rtn", ["quantize_linear_rtn"]),
    Problem("gptq", "§3", 4, "gptq or eval_calibrator", ["Calibrator._hook", "gptq_quantize", "layer_output_error"]),
    Problem("awq", "§4", 3, "awq", ["fold_scales", "awq_search_scale"]),
    Problem("fp8", "§5", 2, "fp8_w8a8", ["quantize_activations_fp8", "FP8Linear.forward"]),
    Problem("smoothquant", "§6", 3, "smoothquant", ["smooth_scale", "quantize_activations_int8", "W8A8Linear.forward"]),
    Problem("kv_cache", "§8", 2, "kv", ["quantize_kv", "forward_with_kv_quant"]),
    Problem("qat", "§9", 2, "qat", ["FakeQuantLinear.quantized_weight", "export_fake_quant", "LoRAQuantLinear.forward"]),
    Problem("kernel", "§10", 3, "kernel", ["_w4a16_kernel", "_w4a16_gemv_kernel"]),
]

HEADER_OLD = '"""Quantization of the base ``TransformerLM`` — reference solution for ``modules/16_quant/README.md``.'
HEADER_NEW = (
    '"""Quantization of the base ``TransformerLM`` — SKELETON for ``modules/16_quant/README.md``.\n\n'
    "Fill in every ``raise NotImplementedError``. Each stub's docstring is the spec (arguments,\n"
    "shapes, return value, pitfalls) and its ``# TODO`` block lists the steps the reference takes and\n"
    "the grader that scores it; ``QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py``\n"
    "runs everything. Solution: ``quant/reference.py`` (resist peeking until a section passes)."
)


def keep(qualname: str) -> bool:
    return qualname in KEEP or f"{qualname.split('.')[0]}.*" in KEEP


def main() -> None:
    src = REF.read_text()
    out, stripped = strip_bodies(src, keep, PROBLEMS, GRADER)
    unclaimed = check_problem_coverage(PROBLEMS, stripped)
    assert not unclaimed, f"stripped functions with no problem: {unclaimed}"
    assert HEADER_OLD in out
    out = out.replace(HEADER_OLD, HEADER_NEW)
    # the stripped bodies used these imports; keep them for the student without lint noise
    out = "\n".join(
        line + "  # noqa: F401"
        if line.startswith(("from einops import", "from nano_everything.core.modules import", "import torch.nn.functional"))
        else line
        for line in out.split("\n")
    )
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
