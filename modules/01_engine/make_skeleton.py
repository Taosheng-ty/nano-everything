"""Generate ``nano_everything/engine/skeleton.py`` from ``engine/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/01_engine/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/engine/reference.py"
OUT = ROOT / "nano_everything/engine/skeleton.py"
GRADER = "python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py"

# Functions whose bodies the student gets for free: constructors, bookkeeping, glue.
KEEP = {
    "StaticLayerKVCache.__init__",
    "StaticKVCache.__init__", "StaticKVCache.__getitem__", "StaticKVCache.seq_len",
    "KVPool.__init__", "KVPool.num_slots", "KVPool.layer_flat", "KVPool.bytes_per_token",
    "BlockManager.__init__", "BlockManager.num_free", "BlockManager.blocks_needed",
    "Sequence.*", "ScheduledBatch.*",
    "NgramProposer.__init__", "NgramProposer.propose_with_probs",
    "DraftModelProposer.__init__",
    "Scheduler.__init__", "Scheduler.add", "Scheduler.has_unfinished", "Scheduler._finish",
    "ModelRunner.__init__", "ModelRunner._max_model_len", "ModelRunner.build_decode_tensors",
    "ModelRunner.build_prefill_tensors", "ModelRunner._all_reduce", "ModelRunner.run",
    "RadixNode.*",
    "RadixCache.__init__", "RadixCache._tick", "RadixCache._leaves", "RadixCache._walk",
    "RadixCache.total_size", "RadixCache.evictable_size",
    "LLMEngine.*",
}

# The handout's problem boxes (modules/01_engine/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("static_cache", "§1", 2, "static_cache",
            ["StaticLayerKVCache.update", "StaticLayerKVCache.rollback", "StaticLayerKVCache.reset",
             "StaticKVCache.reset", "StaticKVCache.rollback"]),
    Problem("paged_kv", "§2", 3, "pool_write or block_manager_allocate or block_manager_trim",
            ["KVPool.write", "KVPool.gather", "BlockManager.can_allocate", "BlockManager._alloc_block",
             "BlockManager._free_block", "BlockManager.allocate", "BlockManager.blocks_needed_for",
             "BlockManager.can_append_slots", "BlockManager.append_slots", "BlockManager.free", "BlockManager.trim"]),
    Problem("model_runner", "§3", 3, "runner",
            ["ModelRunner.build_inputs", "ModelRunner._attn_naive", "ModelRunner._forward_flat"]),
    Problem("scheduler", "§4", 3,
            "single_request or mixed_lengths or eos_and or requests_join or max_num_seqs or token_budget or chunked",
            ["Scheduler.schedule", "Scheduler.postprocess", "Scheduler._new_tokens"]),
    Problem("sampler", "§4", 1, "sampling_with or target_probs", ["Scheduler.target_probs", "Scheduler.sample"]),
    Problem("preemption", "§5", 2, "preemption", ["Scheduler._preempt"]),
    Problem("prefix_cache", "§6", 4,
            "shared_prefix or identical_prompt or decode_outputs or chained_hash or same_block or lru_eviction or caching_disabled",
            ["compute_block_hash", "BlockManager._touch", "BlockManager.cache_full_blocks"]),
    Problem("speculative", "§7", 3, "ngram or speculative", ["NgramProposer.propose"]),
    Problem("radix_tree", "§8", 3, "radix",
            ["RadixCache._common_prefix", "RadixCache._split", "RadixCache.match_prefix", "RadixCache.insert",
             "RadixCache.inc_lock", "RadixCache.dec_lock", "RadixCache.evict"]),
    Problem("triton_kernel", "§9", 4, "triton_decode or triton_backend",
            ["_paged_decode_attn_kernel", "paged_decode_attention", "ModelRunner._attn_triton"]),
    Problem("cuda_graphs", "§10", 3, "cuda_graph", ["ModelRunner.capture_graphs", "ModelRunner._run_graph"]),
    Problem("fp8_kv", "§11", 2, "fp8", ["KVPool._quantize"]),
    Problem("tensor_parallel", "§12", 2, "tensor_parallel", ["shard_model_for_tp"]),
    Problem("flash_prefill", "§13", 4, "prefill_kernel or triton_prefill",
            ["_paged_prefill_attn_kernel", "paged_prefill_attention"]),
    Problem("rejection_sampling", "§14", 3, "rejection or draft_model or sampled_speculation",
            ["rejection_sample_verify", "DraftModelProposer.propose_with_probs"]),
]

HEADER_OLD = "Reference solution for ``modules/01_engine/README.md``. Every idea here is lifted from"
HEADER_NEW = (
    "SKELETON for ``modules/01_engine/README.md``: fill in every ``raise NotImplementedError``.\n"
    "Each stub's docstring is the spec (arguments, shapes, return value, pitfalls) and its\n"
    "``# TODO`` block lists the steps the reference takes and the grader that scores it;\n"
    "``python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py`` runs\n"
    "everything (``mine`` instead of ``reference`` swaps in your own ``modules.py`` as the model).\n"
    "Solution: ``engine/reference.py`` (resist peeking until a section passes).\n\n"
    "Every idea here is lifted from"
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
        if line.startswith(("import copy", "import heapq", "from einops import"))
        else line
        for line in out.split("\n")
    )
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
