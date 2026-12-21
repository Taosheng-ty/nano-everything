"""Generate ``nano_everything/video/skeleton.py`` from ``video/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/05_video/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/video/reference.py"
OUT = ROOT / "nano_everything/video/skeleton.py"
GRADER = "VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py"

KEEP = {  # glue / boilerplate left intact in the skeleton
    "load_mnist", "Clip", "MovingMNIST.__init__", "TextCodec.*", "EvalReport",
    "VideoDiTConfig.*", "Attention.__init__", "DiTBlock.__init__", "VideoDiT.__init__",
    "modulate", "evaluate", "repeat_last_frame_baseline", "make_clean_mask", "to_flow", "from_flow",
}

# The handout's problem boxes (modules/05_video/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("rope3d", "§1", 3, "patchify or position_ids or rope3d",
            ["patchify", "unpatchify", "video_position_ids", "mrope_position_ids", "rope_axes",
             "RoPE3D.__init__", "RoPE3D.forward"]),
    Problem("moving_mnist", "§2", 2, "generator or trajectory or description or rendered_pixels or text_codec",
            ["direction_words", "describe", "MovingMNIST.trajectory", "MovingMNIST._safe_start",
             "MovingMNIST.render", "MovingMNIST.sample"]),
    Problem("video_dit", "§3", 3,
            "adaln or bidirectional or clean_mask_channel or qk_norm or depends_on_time or timestep_embedding or key_mask",
            ["timestep_embedding", "Attention.forward", "DiTBlock.forward", "VideoDiT.forward"]),
    Problem("flow_matching", "§4", 3, "interpolate or loss_sees or logit_normal or recover_x0 or curved",
            ["sample_t_logit_normal", "interpolate", "flow_matching_loss", "sample"]),
    Problem("conditioning", "§5", 2, "sampler_keeps or condition_dropout",
            ["predict_velocity", "apply_condition_dropout"]),
    Problem("evaluation", "§6", 2, "metrics_sanity or direction_accuracy",
            ["psnr", "ssim", "centroid", "motion_direction", "direction_accuracy"]),
    Problem("ar_time", "§7", 1, "autoregressive", ["sample_autoregressive"]),
]

HEADER_OLD = "Reference solution for ``modules/05_video/README.md``."
HEADER_NEW = (
    "SKELETON for ``modules/05_video/README.md``: fill in every ``raise NotImplementedError``.\n\n"
    "Each stub's docstring is the spec (arguments, shapes, return value, pitfalls) and its ``# TODO``\n"
    "block lists the steps the reference takes and the grader that scores it;\n"
    "``VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py`` runs everything.\n"
    "Solution: ``video/reference.py`` (resist peeking until a section passes)."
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
        if line.startswith(("from nano_everything.core.modules import", "import math"))
        else line
        for line in out.split("\n")
    )
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
