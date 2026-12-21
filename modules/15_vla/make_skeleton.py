"""Generate ``nano_everything/vla/skeleton.py`` from ``vla/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/15_vla/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/vla/reference.py"
OUT = ROOT / "nano_everything/vla/skeleton.py"
GRADER = "VLA_IMPL=skeleton python -m pytest modules/15_vla/test_vla.py"

# Given to the student: data plumbing, configs, constructors, baselines, training loop, I/O.
KEEP = {
    "Scene.*", "VLAConfig.*", "Policy.*", "RandomPolicy.*", "BFSPolicy.*", "StateBCPolicy.*", "TrainLog.*",
    "region_of", "fill_template", "heldout_pairs", "sample_scene", "make_scene_set", "walls_mask", "frames_to_patches", "expert_episode",
    "build_dataset", "load_tokenizer", "pad_instructions", "actions_to_continuous", "posemb_sincos",
    "ExpertBlock.__init__", "ActionExpert.__init__",
    "VLA.__init__", "VLA.encode_frames", "VLA.num_image_tokens", "VLA._attention", "VLA.forward", "VLA.velocity",
    "build_vla", "save_vla", "load_vla", "agent_pos_from_frame",
    "VLAPolicy.__init__", "VLAPolicy.reset", "VLAPolicy._ids",
    "make_batch", "train_vla", "describe_chunk",
}

# The handout's problem boxes (modules/15_vla/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("scenes_and_language", "§1", 3, "regions or render_scene or sampling or expert_episode",
            ["resolve_instruction", "render_scene", "render_batch", "chunk_targets"]),
    Problem("action_tokens", "§2", 4, "config or build_batch or token_loss or backbone or decode_actions",
            ["build_batch", "VLA.backbone", "VLA.token_loss", "VLA.decode_actions"]),
    Problem("chunking_protocol", "§3", 3, "policy or protocol",
            ["VLAPolicy.act", "run_episodes", "summarize"]),
    Problem("action_expert", "§4", 4, "flow or expert_block or sample_actions or save_and_load",
            ["sample_flow_time", "ExpertBlock.forward", "ActionExpert.forward",
             "VLA.prefix_context", "VLA.flow_loss", "VLA.sample_actions"]),
]

HEADER_OLD = '"""Vision-Language-Action on BlockWorld — reference solution for ``modules/15_vla/README.md``.'
HEADER_NEW = (
    '"""Vision-Language-Action on BlockWorld — SKELETON for ``modules/15_vla/README.md``.\n\n'
    "Fill in every ``raise NotImplementedError``. Each stub's docstring is the spec (arguments,\n"
    "shapes, return value, pitfalls) and its ``# TODO`` block lists the steps the reference takes and\n"
    "the grader that scores it; ``VLA_IMPL=skeleton python -m pytest modules/15_vla/test_vla.py``\n"
    "runs everything. Solution: ``vla/reference.py`` (resist peeking until a section passes)."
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
        if line.startswith(("import re", "import math", "from einops import", "import torch.nn.functional",
                            "from nano_everything.core.modules import"))
        else line
        for line in out.split("\n")
    )
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
