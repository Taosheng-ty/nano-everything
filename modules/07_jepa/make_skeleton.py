"""Generate ``nano_everything/jepa/skeleton.py`` from ``jepa/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/07_jepa/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/jepa/reference.py"
OUT = ROOT / "nano_everything/jepa/skeleton.py"
GRADER = "JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py"

KEEP = {
    "MultiAxisRoPE.__init__", "BiAttention.__init__", "BiBlock.__init__",
    "PixelAutoencoder.*", "ViTEncoder.__init__", "MaskSpec.*", "Predictor.__init__",
    "IJEPA.__init__", "IJEPA.representation", "VJEPA.*", "ActionPredictor.__init__",
    "PixelDynamics.*", "PositionProbe.__init__", "PositionProbe._x", "TemporalDistance.__init__",
    "WorldModelConfig.*", "WorldModel.__init__", "WorldModel.encode", "WorldModel.predict",
    "WorldModel.rollout", "oracle_world_model", "BlockCausalPredictor.__init__", "load_block_causal_predictor",
    "grid_positions", "video_positions", "_sample_block",
}

# The handout's problem boxes (modules/07_jepa/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("patches", "§1", 1, "patchify", ["patchify", "unpatchify"]),
    Problem("positions", "§2a", 2, "rope or encoder",
            ["MultiAxisRoPE.forward", "BiAttention.forward", "BiBlock.forward", "ViTEncoder.forward"]),
    Problem("masks", "§2b", 1, "block_mask", ["sample_masks"]),
    Problem("predictor-loss", "§2c", 2, "predictor or ema or ijepa_loss",
            ["Predictor.forward", "ema_momentum", "ema_update", "IJEPA.loss", "IJEPA.ema_step"]),
    Problem("collapse", "§3", 2, "collapse", ["per_dim_variance", "effective_rank"]),
    Problem("vjepa", "§4", 1, "vjepa", ["tubelets", "sample_tube_masks"]),
    Problem("dynamics", "§5", 2, "dynamics or normalized_delta",
            ["ActionPredictor.forward", "ActionPredictor.rollout", "normalized_delta_loss"]),
    Problem("block_causal", "§5b (optional)", 1, "block_causal",
            ["block_causal_mask", "BlockCausalPredictor.forward", "BlockCausalPredictor.rollout"]),
    Problem("evaluation", "§6", 3, "probe or cem or temporal",
            ["PositionProbe.fit", "PositionProbe.scores", "PositionProbe.predict", "PositionProbe.accuracy",
             "TemporalDistance.logits", "TemporalDistance.loss", "TemporalDistance.distance",
             "final_l2_cost", "min_l2_cost", "temporal_distance_cost", "cem_plan"]),
    Problem("interface", "§7", 1, "save_load", ["WorldModel.save", "load_world_model"]),
]

HEADER_OLD = '"""JEPA world models on BlockWorld — reference solution for ``modules/07_jepa/README.md``.'
HEADER_NEW = (
    '"""JEPA world models on BlockWorld — SKELETON for ``modules/07_jepa/README.md``.\n\n'
    "Fill in every ``raise NotImplementedError``. Each stub's docstring is the spec (arguments,\n"
    "shapes, return value, pitfalls) and its ``# TODO`` block lists the steps the reference takes and\n"
    "the grader that scores it; ``JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py``\n"
    "runs everything. Solution: ``jepa/reference.py`` (resist peeking until a section passes)."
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
        if line.startswith(("from einops import", "from nano_everything.core.modules import", "from dataclasses import"))
        else line
        for line in out.split("\n")
    )
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
