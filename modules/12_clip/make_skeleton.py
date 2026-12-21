"""Generate ``nano_everything/clip/skeleton.py`` from ``clip/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/12_clip/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/clip/reference.py"
OUT = ROOT / "nano_everything/clip/skeleton.py"
GRADER = "CLIP_IMPL=skeleton python -m pytest modules/12_clip/test_clip.py"

KEEP = {
    "CLIPConfig.*",
    "AttentionPool.__init__", "ImageTower.__init__", "TextTower.__init__", "DualEncoder.__init__",
    "pad_captions", "recall_at_k", "retrieval_metrics",
}

# The handout's problem boxes (modules/12_clip/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("tower", "§1", 3, "tower",
            ["AttentionPool.forward", "eot_pool", "ImageTower.forward", "TextTower.load_base_lm",
             "TextTower.forward", "DualEncoder.scale", "DualEncoder.encode_image", "DualEncoder.encode_text",
             "DualEncoder.forward"]),
    Problem("clip_loss", "§2", 2, "clip_loss", ["clip_loss"]),
    Problem("siglip", "§3", 2, "siglip", ["siglip_loss", "DualEncoder.loss"]),
    Problem("eval", "§4", 3, "retrieval or zero_shot or knn",
            ["retrieval_ranks", "zero_shot_weights", "zero_shot_predict", "knn_predict", "fit_linear_probe"]),
]

HEADER_OLD = "Reference solution for ``modules/12_clip/README.md``. The ideas, in order of the handout:"
HEADER_NEW = (
    "SKELETON for ``modules/12_clip/README.md``. Fill in every ``raise NotImplementedError``.\n"
    "Each stub's docstring is the spec (arguments, shapes, return value, pitfalls) and its\n"
    "``# TODO`` block lists the steps the reference takes and the grader that scores it;\n"
    "``CLIP_IMPL=skeleton python -m pytest modules/12_clip/test_clip.py`` runs everything.\n"
    "Solution: ``clip/reference.py`` (resist peeking until a section passes). The ideas, in\n"
    "order of the handout:"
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
