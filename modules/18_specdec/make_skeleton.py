"""Generate ``nano_everything/specdec/skeleton.py`` from ``specdec/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/18_specdec/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/specdec/reference.py"
OUT = ROOT / "nano_everything/specdec/skeleton.py"
GRADER = "SPECDEC_IMPL=skeleton python -m pytest modules/18_specdec/test_specdec.py"

# Module 1 material (the cache, the cached forward) and plumbing stay; the drafters' mechanisms are the problems.
KEEP = {
    "LayerKV.*", "KVCache.*", "attend_with_cache", "LMOutput.*", "CachedLM.*", "greedy_generate", "sample_generate",
    "FeatureBank.*", "Drafter.*", "_draw", "_sync_prefix", "SpecStats.*",
    "DraftLMDrafter.__init__", "DraftLMDrafter.reset",
    "ResBlock.*", "MedusaHeads.__init__", "MedusaDrafter.__init__", "MedusaDrafter.reset",
    "EagleDrafter.__init__", "EagleDrafter.embed", "EagleDrafter.head", "EagleDrafter.new_cache", "EagleDrafter.reset",
    "InjectedAttention.__init__", "InjectedAttention.project_context", "DFlashLayer.*",
    "DFlashDrafter.__init__", "DFlashDrafter.head", "DFlashDrafter.embed_block", "DFlashDrafter.fuse_features",
    "DFlashDrafter.reset", "DFlashDrafter._extend_context",
    "freeze", "build_drafter", "count_parameters", "speedup_model",
}

# The handout's problem boxes (modules/18_specdec/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("specsample", "§1", 5, "residual or greedy_accept or sampling_matches or expected_tau or draft_lm or invariant or sampled",
            ["residual_distribution", "speculative_accept", "greedy_accept", "expected_tau",
             "DraftLMDrafter.propose", "speculative_generate"]),
    Problem("medusa", "§2", 3, "medusa", ["MedusaHeads.forward", "medusa_loss", "MedusaDrafter.propose"]),
    Problem("eagle", "§3", 4, "eagle", ["EagleDrafter.forward", "EagleDrafter.propose", "eagle_loss"]),
    Problem("dflash", "§4", 6, "dflash or loss_weights or make_blocks",
            ["loss_weights", "make_blocks", "InjectedAttention.forward", "DFlashDrafter.forward",
             "DFlashDrafter.propose", "dflash_training_mask", "dflash_loss"]),
]

HEADER_OLD = ('"""Speculative decoding on the base ``TransformerLM`` — reference solution for '
              '``modules/18_specdec/README.md``.')
HEADER_NEW = (
    '"""Speculative decoding on the base ``TransformerLM`` — SKELETON for ``modules/18_specdec/README.md``.\n\n'
    "Fill in every ``raise NotImplementedError``. Each stub's docstring is the spec (arguments,\n"
    "shapes, return value, pitfalls) and its ``# TODO`` block lists the steps the reference takes and\n"
    "the grader that scores it; ``SPECDEC_IMPL=skeleton python -m pytest modules/18_specdec/test_specdec.py``\n"
    "runs everything. Solution: ``specdec/reference.py`` (resist peeking until a section passes)."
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
        if line.startswith(("from einops import", "import torch.nn.functional"))
        else line
        for line in out.split("\n")
    )
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
