"""Generate ``nano_everything/imggen/skeleton.py`` from ``imggen/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/04_imggen/make_skeleton.py``.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/imggen/reference.py"
OUT = ROOT / "nano_everything/imggen/skeleton.py"
GRADER = "IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py"

# Glue the student gets for free: constructors, config, the EMA, I/O helpers.
KEEP = {
    "_bcast", "_gaussian_window", "to_uint8", "save_sample_sheet",
    "TimestepEmbedder.__init__", "MultiAxisRoPE.__init__", "Attention.__init__",
    "DiTBlock.__init__", "MMDiTBlock.__init__", "FinalLayer.__init__", "InContextDiT.__init__",
    "ImgGenConfig.*", "EMA.*", "to_gray", "pixel_features",
}

# The handout's problem boxes (modules/04_imggen/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("flow_matching", "§1", 3,
            "path_and_velocity or loss_and_mask or timestep_samplers or gaussian_oracle or linear_velocity",
            ["sample_timesteps", "interpolate", "velocity_target", "x0_from_velocity", "eps_from_velocity",
             "score_from_velocity", "flow_matching_loss", "optimal_gaussian_velocity", "euler_sample", "heun_sample"]),
    Problem("dit_blocks", "§2", 4,
            "patchify or multi_axis_rope or adaln or attention_key_mask or fused_attention or timestep_embedder",
            ["patchify", "unpatchify", "grid_positions", "TimestepEmbedder.features", "TimestepEmbedder.forward",
             "MultiAxisRoPE.forward", "Attention.forward", "modulate", "DiTBlock.forward", "FinalLayer.forward"]),
    Problem("in_context", "§3", 4,
            "position_ids or build_sequence or model_shapes or loss_only_depends or training_step",
            ["build_position_ids", "InContextDiT.build_sequence", "InContextDiT.forward"]),
    Problem("mmdit", "§3b", 2, "mmdit", ["MMDiTBlock.forward"]),
    Problem("cfg", "§4", 2, "cfg_scale", ["drop_conditions", "cfg_velocity", "sample"]),
    Problem("tasks", "§5", 1, "make_reference", ["random_hole_mask", "make_reference", "copy_baseline"]),
    Problem("evaluation", "§6", 2, "metrics or psnr_exact or frechet or sample_sheet or ema_warmup",
            ["psnr", "ssim", "frechet_distance"]),
]

HEADER_OLD = "Reference solution for ``modules/04_imggen/README.md``."
HEADER_NEW = (
    "SKELETON for ``modules/04_imggen/README.md``.\n\n"
    "Fill in every ``raise NotImplementedError``. Each stub's docstring is the spec (arguments,\n"
    "shapes, return value, pitfalls) and its ``# TODO`` block lists the steps the reference takes and\n"
    "the grader that scores it; ``IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py``\n"
    "runs everything. Solution: ``imggen/reference.py`` (resist peeking until a section passes)."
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
        if line.startswith(("import math", "import torch.nn.functional"))
        else line
        for line in out.split("\n")
    )
    out = out.replace(
        "from nano_everything.core.modules import (\n",
        "from nano_everything.core.modules import (  # noqa: F401\n", 1)
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
