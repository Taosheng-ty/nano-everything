"""Generate ``nano_everything/dlm/skeleton.py`` from ``dlm/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/03_dlm/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/dlm/reference.py"
OUT = ROOT / "nano_everything/dlm/skeleton.py"
GRADER = "DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py"

KEEP = {
    "MaskedDiffusionLM.__init__",
    "count_parameters",
    "_top_p_filter",
}

# The handout's problem boxes (modules/03_dlm/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("forward_process", "§1", 2, "sample_t or forward_mask", ["sample_t", "forward_mask"]),
    Problem("denoiser", "§2", 2, "denoiser", ["BidirectionalAttention.forward", "MaskedDiffusionLM.forward"]),
    Problem("elbo_loss", "§3", 4, "loss", ["diffusion_loss", "training_step_loss"]),
    Problem("sampling", "§4", 4,
            "schedule or predict_x0 or generate_fills or denoise_reveals or semi_auto or confidence or remasking or one_step_equals",
            ["predict_x0", "unmask_schedule", "denoise", "generate"]),
    Problem("conditioning", "§5", 3, "infill_only or nll_bound_conditional or cfg", ["infill", "estimate_nll_bound"]),
    Problem("infill_auto", "§5", 0, "window or infill_auto", ["window_nll_bound", "infill_auto"]),
]

HEADER_OLD = "Reference solution for ``modules/03_dlm/README.md``. Sections:"
HEADER_NEW = (
    "SKELETON for ``modules/03_dlm/README.md`` — fill in every ``raise NotImplementedError``.\n"
    "Each stub's docstring is the spec (arguments, shapes, return value, pitfalls) and its\n"
    "``# TODO`` block lists the steps the reference takes and the grader that scores it;\n"
    "``DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py`` runs everything.\n"
    "Solution: ``dlm/reference.py`` (resist peeking until a section passes). Sections:"
)
FUTURE = "from __future__ import annotations\n"


def keep(qualname: str) -> bool:
    return qualname in KEEP or f"{qualname.split('.')[0]}.*" in KEEP


def main() -> None:
    src = REF.read_text()
    out, stripped = strip_bodies(src, keep, PROBLEMS, GRADER)
    unclaimed = check_problem_coverage(PROBLEMS, stripped)
    assert not unclaimed, f"stripped functions with no problem: {unclaimed}"
    assert HEADER_OLD in out and FUTURE in out
    out = out.replace(HEADER_OLD, HEADER_NEW)
    # the stripped bodies used these imports; keep them for the student without lint noise
    out = out.replace(FUTURE, FUTURE + "\n# ruff: noqa: F401  (imports kept for the student)\n", 1)
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
