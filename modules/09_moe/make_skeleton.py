"""Generate ``nano_everything/moe/skeleton.py`` from ``moe/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/09_moe/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/moe/reference.py"
OUT = ROOT / "nano_everything/moe/skeleton.py"
GRADER = "MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py"

KEEP = {
    "Router.__init__",
    "MoELayer.__init__", "MoELayer.expert_capacity", "MoELayer.num_active_params",
    "MoETransformerLM.__init__", "MoETransformerLM.moe_layers", "MoETransformerLM.num_active_params",
    "ExpertParallelMoELayer.__init__",
    "param_breakdown", "routing_table",
}

# The handout's problem boxes (modules/09_moe/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("router", "§1", 2, "gating or router_shapes or naive_forward or selection_bias",
            ["topk_gating", "Router.forward", "MoELayer._forward_naive", "MoELayer.forward"]),
    Problem("dispatch", "§2", 3, "sorted_dispatch or batched_input", ["MoELayer._forward_sorted"]),
    Problem("balancing", "§3", 3, "aux_loss or z_loss or capacity or dropless",
            ["switch_load_balancing_loss", "router_z_loss"]),
    Problem("deepseek", "§4", 3, "shared_experts or fine_grained or bias_controller or selection_bias",
            ["MoELayer.update_selection_bias"]),
    Problem("upcycling", "§5", 3, "moe_lm or moe_layers_subset or upcycling or routing_table",
            ["MoETransformerLM.aux_loss", "MoETransformerLM.expert_utilization", "upcycle_from_dense"]),
    Problem("expert_parallel", "§6", 3, "expert_parallel", ["ExpertParallelMoELayer.forward"]),
]

HEADER_OLD = ('"""Mixture-of-Experts on top of the base ``TransformerLM``.\n\n'
              'Reference solution for ``modules/09_moe/README.md``.')
HEADER_NEW = (
    '"""Mixture-of-Experts on top of the base ``TransformerLM`` — SKELETON for ``modules/09_moe/README.md``.\n\n'
    "Fill in every ``raise NotImplementedError``. Each stub's docstring is the spec (arguments,\n"
    "shapes, return value, pitfalls) and its ``# TODO`` block lists the steps the reference takes and\n"
    "the grader that scores it; ``MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py``\n"
    "runs everything. Solution: ``moe/reference.py`` (resist peeking until a section passes)."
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
        line + "  # noqa: F401" if line.startswith("import math") else line
        for line in out.split("\n")
    )
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
