"""Generate ``nano_everything/attn/skeleton.py`` from ``attn/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/13_attn/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/attn/reference.py"
OUT = ROOT / "nano_everything/attn/skeleton.py"
GRADER = "ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py"

KEEP = {
    "AttnConfig.*", "ModelCache.*", "AttnLM.*", "build_model", "generate",
    "StaticKVCache.__init__", "StaticKVCache.num_bytes",
    "RollingKVCache.__init__", "RollingKVCache.num_bytes",
    "LatentKVCache.__init__", "LatentKVCache.num_bytes",
    "GroupedQueryAttention.__init__", "GroupedQueryAttention.new_cache",
    "MultiHeadLatentAttention.__init__", "MultiHeadLatentAttention.new_cache",
    "GatedDeltaNetLayer.__init__", "GatedDeltaNetLayer.new_cache", "GatedDeltaNetLayer._conv", "l2norm",
    "RecurrentState.*",
}

# The handout's problem boxes (modules/13_attn/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("gqa", "§1", 3, "gqa or convert or mha_variant or attention_mask",
            ["attention_mask", "StaticKVCache.update", "GroupedQueryAttention.forward",
             "convert_mha_to_gqa", "cache_bytes"]),
    Problem("mla", "§2", 4, "mla",
            ["LatentKVCache.update", "MultiHeadLatentAttention._latents", "MultiHeadLatentAttention.forward"]),
    Problem("swa", "§3", 2, "swa or rolling or attention_mask", ["RollingKVCache.update"]),
    Problem("gdn", "§4", 4, "delta or l2norm or gdn",
            ["delta_rule_sequential", "delta_rule_step", "delta_rule_chunked", "GatedDeltaNetLayer.forward"]),
]

HEADER_OLD = ('"""Attention variants inside the base ``TransformerLM`` — reference solution for '
              '``modules/13_attn/README.md``.')
HEADER_NEW = (
    '"""Attention variants inside the base ``TransformerLM`` — SKELETON for ``modules/13_attn/README.md``.\n\n'
    "Fill in every ``raise NotImplementedError``. Each stub's docstring is the spec (arguments,\n"
    "shapes, return value, pitfalls) and its ``# TODO`` block lists the steps the reference takes and\n"
    "the grader that scores it; ``ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py``\n"
    "runs everything. Solution: ``attn/reference.py`` (resist peeking until a section passes)."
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
        if line.startswith(("from einops import", "from nano_everything.core.modules import", "import torch.nn.functional",
                            "import math"))
        else line
        for line in out.split("\n")
    )
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
