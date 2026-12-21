"""Generate ``nano_everything/decision/skeleton.py`` from ``decision/reference.py``.

Every function in ``STRIP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended (see
``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code"). Everything else (the environment
glue, constructors, the oracles, the training helpers, checkpoints) keeps its body.

Run from anywhere: ``python modules/08_decision/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/decision/reference.py"
OUT = ROOT / "nano_everything/decision/skeleton.py"
GRADER = "DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py"

# The handout's problem boxes (modules/08_decision/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("data_protocol", "§1", 3, "distance_map or optimal_actions or collect or hindsight or protocol",
            ["distance_map", "optimal_actions", "relabel_hindsight", "evaluate_policy"]),
    Problem("encoder", "§2", 1, "encoder", ["ImageEncoder.forward"]),
    Problem("behaviour_cloning", "§3", 2, "encoder or bc_ or chunk",
            ["BCPolicyNet.forward", "bc_loss", "make_chunks"]),
    Problem("decision_transformer", "§4", 4, "dt_",
            ["DecisionTransformer.forward", "dt_loss", "DTPolicy.reset", "DTPolicy.act"]),
    Problem("flow_policy", "§5", 3, "flow", ["FlowPolicyNet.forward", "flow_loss", "flow_sample"]),
    Problem("planning", "§6", 4, "oracle_world or cem or mpc or latent or jepa",
            ["LatentDynamicsModel.encode", "LatentDynamicsModel.predict", "LatentDynamicsModel.loss",
             "cem_plan", "MPCPolicy.reset", "MPCPolicy.act"]),
]

# Everything the student implements; every other function keeps its body (KEEP = the complement).
STRIP = {fn for p in PROBLEMS for fn in p.functions}

HEADER_OLD = '"""Decision models on BlockWorld — reference solution for ``modules/08_decision/README.md``.'
HEADER_NEW = (
    '"""Decision models on BlockWorld — SKELETON for ``modules/08_decision/README.md``.\n\n'
    "Fill in every ``raise NotImplementedError``. Each stub's docstring is the spec (arguments,\n"
    "shapes, return value, pitfalls) and its ``# TODO`` block lists the steps the reference takes and\n"
    "the grader that scores it; ``DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py``\n"
    "runs everything. Solution: ``decision/reference.py`` (resist peeking until a section passes)."
)


def keep(qualname: str) -> bool:
    return qualname not in STRIP


def main() -> None:
    src = REF.read_text()
    out, stripped = strip_bodies(src, keep, PROBLEMS, GRADER)
    missing = STRIP - set(stripped)
    assert not missing, f"not found in reference: {missing}"
    unclaimed = check_problem_coverage(PROBLEMS, stripped)
    assert not unclaimed, f"stripped functions with no problem: {unclaimed}"
    assert HEADER_OLD in out
    out = out.replace(HEADER_OLD, HEADER_NEW)
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
