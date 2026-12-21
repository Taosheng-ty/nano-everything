"""Generate ``nano_everything/omni/skeleton.py`` from ``omni/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/10_omni/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/omni/reference.py"
OUT = ROOT / "nano_everything/omni/skeleton.py"
GRADER = "OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py"

KEEP = {
    # glue the student does not write: constructors, config, dataclasses, loaders
    "AudioStem.__init__", "AudioEncoder.__init__", "AudioEncoder.ctc_log_probs", "OmniModel.__init__",
    "OmniConfig.*", "Segment.*", "InitReport.*",
    "OmniModel.set_mel_stats", "OmniModel.merged_grid", "OmniModel.position_ids_for", "OmniModel.encode_images",
    "build_omni", "log_mel_frames",
}

# The handout's problem boxes (modules/10_omni/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("audio_encoder", "§1", 3, "log_mel or audio_stem or audio_encoder",
            ["audio_token_count", "AudioStem.out_length", "AudioStem._mask", "AudioStem.forward",
             "AudioEncoder.forward", "AudioEncoder.load_asr"]),
    Problem("interleave", "§2", 2, "special_ids or build_omni_example or scatter_audio",
            ["build_prefix", "build_omni_example", "scatter_audio_embeds"]),
    Problem("tmrope", "§3", 3, "tmrope or av_chunk or extend_rope",
            ["av_chunk_layout", "tmrope_position_ids", "segments_from_ids", "get_tmrope_position_ids", "extend_rope"]),
    Problem("omni_model", "§4", 3, "omni_text_only or omni_forward or loss_ignores or answer_logprobs or generate or overfit",
            ["OmniModel.encode_audio", "OmniModel._attention", "OmniModel.forward", "OmniModel.loss",
             "OmniModel.answer_logprobs", "OmniModel.generate"]),
    Problem("train_and_evaluate", "§5", 3, "match_accuracy or overfit", ["match_accuracy"]),
]

HEADER_OLD = "Reference solution for ``modules/10_omni/README.md``. The ideas, in order of the handout:"
HEADER_NEW = (
    "SKELETON for ``modules/10_omni/README.md``: fill in every ``raise NotImplementedError``. Each stub's\n"
    "docstring is the spec (arguments, shapes, return value, pitfalls) and its ``# TODO`` block lists the\n"
    "steps the reference takes and the grader that scores it;\n"
    "``OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py`` runs everything. Solution:\n"
    "``omni/reference.py`` (resist peeking until a section passes). The ideas, in order of the handout:"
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
