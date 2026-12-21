"""Generate ``nano_everything/vlm/skeleton.py`` from ``vlm/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/02_vlm/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/vlm/reference.py"
OUT = ROOT / "nano_everything/vlm/skeleton.py"
GRADER = "VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py"

KEEP = {
    "ImageProcessor.__init__", "ImageProcessor.resize", "ImageProcessor.to_tensor",
    "VisionRotaryEmbedding2D.__init__", "VisionBlock.__init__", "VisionTransformer.__init__",
    "PatchMerger.__init__", "MRotaryEmbedding.__init__", "VLM.__init__",
    "VLMConfig.*", "VLM.merged_grid", "VLM.position_ids_for",
    "_ngrams", "simple_word_tokens", "build_vlm_from_lm",
    "unpatchify", "normalize_uint8_batch", "patchify_batch",
}

# The handout's problem boxes (modules/02_vlm/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("preprocess", "§1", 2, "smart_resize or patchify or image_processor or batch_helpers",
            ["smart_resize", "patchify", "ImageProcessor.__call__", "ImageProcessor.num_image_tokens"]),
    Problem("vit_2d_rope", "§2", 3, "rope2d or rotate_interleaved or vision_block or vit_shapes",
            ["rotate_interleaved", "VisionRotaryEmbedding2D.position_ids", "VisionRotaryEmbedding2D.forward",
             "VisionBlock.attention", "VisionBlock.forward", "VisionTransformer.forward"]),
    Problem("merger", "§3", 1, "merge_groups or patch_merger", ["merge_groups", "PatchMerger.forward"]),
    Problem("interleave", "§4", 2, "extend_vocab or caption_example or scatter_image or loss_ignores",
            ["extend_vocab", "build_caption_example", "scatter_image_embeds", "VLM.loss"]),
    Problem("mrope", "§5", 3, "mrope or text_only_matches_plain_lm or vlm_forward_shapes or generate_returns",
            ["get_mrope_position_ids", "MRotaryEmbedding.forward", "VLM.encode_images", "VLM._attention",
             "VLM.forward", "VLM.generate"]),
    Problem("train_and_caption", "§7", 3, "overfit or corpus_bleu", ["corpus_bleu"]),
]

HEADER_OLD = "Reference solution for ``modules/02_vlm/README.md``. The ideas, in order of the handout:"
HEADER_NEW = (
    "SKELETON for ``modules/02_vlm/README.md``. Fill in every ``raise NotImplementedError``. Each\n"
    "stub's docstring is the spec (arguments, shapes, return value, pitfalls) and its ``# TODO``\n"
    "block lists the steps the reference takes and the grader that scores it;\n"
    "``VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py`` runs everything.\n"
    "Solution: ``vlm/reference.py`` (resist peeking until a section passes). The ideas, in order\n"
    "of the handout:"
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
