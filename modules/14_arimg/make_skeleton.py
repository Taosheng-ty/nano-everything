"""Generate ``nano_everything/arimg/skeleton.py`` from ``arimg/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/14_arimg/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/arimg/reference.py"
OUT = ROOT / "nano_everything/arimg/skeleton.py"
GRADER = "ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py"

# Provided glue: constructors, plumbing, and the parts that are not the lesson.
KEEP = {
    "kmeans", "gn", "ResBlock.*", "Encoder.*", "Decoder.*", "TokenizerConfig.*", "VQTokenizer.__init__",
    "VectorQuantizer.__init__", "VectorQuantizer.init_from", "VectorQuantizer._inited", "VectorQuantizer.dequantize",
    "UnifiedConfig.*", "UnifiedLM.__init__", "UnifiedLM.encode_images", "UnifiedLM.gen_key_mask",
    "upsample_for_vit", "build_unified", "content_words", "main_noun", "caption_counter", "parse_template",
    "dominant_hue", "sharpness", "STOPWORDS",
}

# The handout's problem boxes (modules/14_arimg/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("vq", "§1", 3, "vq or codebook_usage",
            ["VectorQuantizer.quantize", "VectorQuantizer.ema_update", "VectorQuantizer.forward", "codebook_usage"]),
    Problem("tokenizer", "§2", 2, "tokenizer",
            ["VQTokenizer.forward", "VQTokenizer.encode", "VQTokenizer.decode", "reconstruction_loss"]),
    Problem("layout", "§3", 2, "pack_and_drop or position_ids or attention_mask",
            ["pack_text", "drop_text", "gen_position_ids", "und_position_ids", "attention_mask"]),
    Problem("unified_model", "§4", 4, "gen_logits or text_path or kv_cache or understanding_path or generation_only",
            ["UnifiedLM._attention", "UnifiedLM.hidden", "UnifiedLM.gen_embeds", "UnifiedLM.gen_logits",
             "UnifiedLM.gen_loss", "UnifiedLM.und_embeds", "UnifiedLM.und_logits", "UnifiedLM.und_loss",
             "UnifiedLM.caption"]),
    Problem("sampling", "§5", 2, "cfg_logits or generate_codes",
            ["cfg_logits", "filter_logits", "sample_from_logits", "generate_codes"]),
    Problem("evaluation", "§6", 1, "bits_and_marginal or judge_scores or colour_check",
            ["bits_per_token", "marginal_nll", "judge_scores", "colour_check"]),
]

HEADER_OLD = "Reference solution for ``modules/14_arimg/README.md``."
HEADER_NEW = (
    "SKELETON for ``modules/14_arimg/README.md``.\n\n"
    "Fill in every ``raise NotImplementedError``. Each stub's docstring is the spec (arguments,\n"
    "shapes, return value, pitfalls) and its ``# TODO`` block lists the steps the reference takes and\n"
    "the grader that scores it; ``ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py``\n"
    "runs everything. Solution: ``arimg/reference.py`` (resist peeking until a section passes)."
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
    out = "# ruff: noqa: F401\n" + out
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
