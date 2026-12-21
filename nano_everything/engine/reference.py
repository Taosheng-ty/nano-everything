"""A minimal LLM inference engine built on top of the base ``TransformerLM`` (``nano_everything/core/modules.py``).

Reference solution for ``modules/01_engine/README.md``. Every idea here is lifted from
vLLM / SGLang, simplified to pure PyTorch (plus one optional Triton kernel) so the
*algorithms* stay visible:

  §1  StaticKVCache        pre-allocated per-layer K/V with a cursor (no torch.cat)
  §2  KVPool + BlockManager paged KV: fixed-size blocks, per-sequence block tables
  §3  ModelRunner           flattened forward over paged KV (the engine's own model code)
  §4  Scheduler             continuous batching with a per-step token budget; chunked prefill
  §5  preemption            recompute-style eviction of whole sequences under pressure
  §6  prefix caching        content-hashed full blocks, refcounts, LRU eviction
  §7  speculative decoding  n-gram drafts, greedy verification, cache rollback
  §8  RadixCache            SGLang's token-level prefix index (standalone)
  §9  Triton decode kernel  fused paged attention for the T_new == 1 path
  §10 CUDA graphs           capture the decode step at fixed batch sizes
  §11 FP8 KV                per-token-per-head e4m3 quantisation of the pool
  §12 tensor parallel       head / d_ff sharding with two all-reduces per layer
  §13 Triton prefill kernel FlashAttention-style tiled attention over paged KV (T_new > 1)
  §14 rejection sampling    speculative decoding at temperature > 0, plus a draft-model proposer

The engine never calls ``TransformerLM.forward``. It re-implements the forward over a
*flattened* token tensor using the model's sub-modules (``token_embeddings``,
``layers[i].ln1/attn/ln2/ffn``, ``ln_final``, ``lm_head``) so it works with any of the
``modules*.py`` implementations in this repo, cached or not.
"""

from __future__ import annotations

import copy
import heapq
import math
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from enum import Enum

import torch
from einops import rearrange

# --------------------------------------------------------------------------- #
# §1  Static (pre-allocated) KV cache
# --------------------------------------------------------------------------- #


class StaticLayerKVCache:
    """Pre-allocated K/V for ONE layer: ``k, v`` of shape ``(B, H, max_len, d_head)``.

    Spec:
      * ``seq_len`` is an integer cursor: positions ``[0, seq_len)`` are valid.
      * ``update(k, v)`` with ``k, v: (B, H, T_new, d)`` writes them *in place* at
        ``[seq_len, seq_len + T_new)``, advances the cursor, and returns views
        ``k[:, :, :seq_len], v[:, :, :seq_len]`` (no copy, no allocation).
      * ``rollback(n)`` moves the cursor back ``n`` positions (speculative decoding).
      * ``reset()`` sets the cursor to 0. The buffers are never freed.
      * Raises ``ValueError`` if an update would overflow ``max_len``.
    """

    def __init__(self, batch_size: int, num_heads: int, max_len: int, d_head: int,
                 device=None, dtype=None) -> None:
        self.k = torch.empty(batch_size, num_heads, max_len, d_head, device=device, dtype=dtype)
        self.v = torch.empty_like(self.k)
        self.max_len = max_len
        self.seq_len = 0

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write ``T_new`` new positions at the cursor and return views of the valid prefix.

        The buffer is allocated once in ``__init__``; ``update`` never allocates or copies the
        old prefix (unlike ``torch.cat``), which is what gives every decode step the same
        addresses (§10 relies on it).

        Args:
            k: ``(B, H, T_new, d_head)`` keys of the new positions (RoPE already applied).
            v: ``(B, H, T_new, d_head)`` values of the new positions.
        Returns:
            ``(k_view, v_view)``, each ``(B, H, seq_len, d_head)`` and a *view* of ``self.k`` /
            ``self.v`` (same ``data_ptr``), covering positions ``[0, seq_len)`` after the write.
        Steps:
            1. ``t_new = k.shape[-2]``; raise ``ValueError`` if ``seq_len + t_new > max_len``.
            2. Copy ``k`` and ``v`` into ``self.k[:, :, seq_len:seq_len + t_new]`` and the same slice of ``self.v``.
            3. Advance ``self.seq_len`` by ``t_new``.
            4. Return ``self.k[:, :, :seq_len], self.v[:, :, :seq_len]``.
        Pitfalls:
            Return slices, not clones: ``test_static_cache_cursor_rollback_and_overflow`` compares
            ``data_ptr``. Check the overflow *before* writing anything.
        """
        t_new = k.shape[-2]
        if self.seq_len + t_new > self.max_len:
            raise ValueError(f"cache overflow: {self.seq_len} + {t_new} > {self.max_len}")
        self.k[:, :, self.seq_len:self.seq_len + t_new] = k
        self.v[:, :, self.seq_len:self.seq_len + t_new] = v
        self.seq_len += t_new
        return self.k[:, :, :self.seq_len], self.v[:, :, :self.seq_len]

    def rollback(self, n: int) -> None:
        """Move the cursor back ``n`` positions (speculative rollback, §7); the data stays in place.

        Args:
            n: number of trailing positions to forget (``n > seq_len`` clamps to 0).
        Returns:
            ``None``; ``self.seq_len`` is decremented.
        Steps:
            1. ``self.seq_len = max(0, self.seq_len - n)``.
        """
        self.seq_len = max(0, self.seq_len - n)

    def reset(self) -> None:
        """Forget everything: cursor to 0, buffers untouched (they are reused by the next request).

        Args:
            none.
        Returns:
            ``None``.
        Steps:
            1. ``self.seq_len = 0``.
        """
        self.seq_len = 0


class StaticKVCache:
    """One :class:`StaticLayerKVCache` per layer; drop-in for the ``KVCache`` in modules_reference.

    ``cache[i]`` → layer ``i``; ``seq_len`` mirrors layer 0; ``reset`` / ``rollback`` apply to all.
    """

    def __init__(self, num_layers: int, batch_size: int, num_heads: int, max_len: int,
                 d_head: int, device=None, dtype=None) -> None:
        self.layers = [StaticLayerKVCache(batch_size, num_heads, max_len, d_head, device, dtype)
                       for _ in range(num_layers)]

    def __getitem__(self, i: int) -> StaticLayerKVCache:
        return self.layers[i]

    @property
    def seq_len(self) -> int:
        return self.layers[0].seq_len

    def reset(self) -> None:
        """Reset every layer's cursor to 0.

        Args:
            none.
        Returns:
            ``None``.
        Steps:
            1. Call ``reset()`` on each entry of ``self.layers``.
        """
        for layer in self.layers:
            layer.reset()

    def rollback(self, n: int) -> None:
        """Roll every layer back by ``n`` positions (all layers share one cursor value).

        Args:
            n: positions to forget.
        Returns:
            ``None``.
        Steps:
            1. Call ``rollback(n)`` on each entry of ``self.layers``.
        """
        for layer in self.layers:
            layer.rollback(n)


# --------------------------------------------------------------------------- #
# §2 (+ §6, §11)  Paged KV: physical pool + block manager
# --------------------------------------------------------------------------- #

FP8_MAX = 448.0  # largest finite value of torch.float8_e4m3fn


class KVPool:
    """Physical KV memory for ALL layers, carved into fixed-size blocks.

    Layout: ``k, v: (L, num_blocks, block_size, H, d_head)``. Flattening dims 1-2 gives
    ``(L, num_slots, H, d)`` where ``slot = block_id * block_size + offset`` — the
    address space that ``slot_mapping`` tensors index into.

    Spec:
      * ``write(layer, k, v, slots)``: ``k, v: (T, H, d)``, ``slots: (T,) long`` → store
        row ``t`` at ``slots[t]``.
      * ``gather(layer, block_table, context_len)``: return ``(k, v)`` each
        ``(context_len, H, d)`` for logical positions ``0..context_len-1`` of a sequence
        whose blocks are ``block_table`` (list of physical block ids), dequantised.
      * The last block (``scratch_block``) is reserved: padding rows in CUDA-graph
        batches write there. ``num_blocks`` reported to the BlockManager excludes it.
      * §11: if ``kv_dtype`` is ``torch.float8_e4m3fn``, store fp8 plus a per-slot,
        per-head fp32 scale ``k_scale, v_scale: (L, num_slots, H)`` with
        ``scale = amax / 448``; ``gather`` returns ``fp8.float() * scale``.
    """

    def __init__(self, num_layers: int, num_blocks: int, block_size: int, num_heads: int,
                 d_head: int, device=None, dtype=torch.float32, kv_dtype: torch.dtype | None = None) -> None:
        self.num_layers, self.block_size, self.num_heads, self.d_head = num_layers, block_size, num_heads, d_head
        self.total_blocks = num_blocks + 1  # + scratch
        self.scratch_block = num_blocks
        self.num_blocks = num_blocks
        self.device, self.dtype = device, dtype
        self.kv_dtype = kv_dtype or dtype
        self.is_fp8 = self.kv_dtype == torch.float8_e4m3fn
        shape = (num_layers, self.total_blocks, block_size, num_heads, d_head)
        self.k = torch.zeros(shape, device=device, dtype=self.kv_dtype)
        self.v = torch.zeros(shape, device=device, dtype=self.kv_dtype)
        if self.is_fp8:
            self.k_scale = torch.ones(num_layers, self.num_slots, num_heads, device=device, dtype=torch.float32)
            self.v_scale = torch.ones_like(self.k_scale)

    @property
    def num_slots(self) -> int:
        return self.total_blocks * self.block_size

    def layer_flat(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``(k, v)`` of layer ``layer`` as ``(num_slots, H, d)`` views."""
        return self.k[layer].view(self.num_slots, self.num_heads, self.d_head), \
            self.v[layer].view(self.num_slots, self.num_heads, self.d_head)

    def _quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-(token, head) dynamic FP8 quantisation: ``x ≈ fp8(x / s) * s`` with ``s = amax / 448`` (§11).

        Args:
            x: ``(T, H, d_head)`` fp32 keys or values of the tokens being written.
        Returns:
            ``(x_q, scale)``: ``x_q`` is ``(T, H, d_head)`` in ``torch.float8_e4m3fn``, ``scale`` is
            ``(T, H)`` fp32 with ``x ≈ x_q.float() * scale[..., None]``.
        Steps:
            1. ``amax = x.abs().amax(dim=-1).clamp_min(1e-12)`` so an all-zero row does not divide by 0.
            2. ``scale = amax / FP8_MAX`` (``FP8_MAX = 448``, the largest finite e4m3 value).
            3. Return ``(x / scale[..., None]).to(torch.float8_e4m3fn), scale``.
        Pitfalls:
            One scale per (token, head), not per tensor: ``test_fp8_pool_roundtrip_and_memory``
            asks for a mean relative error under 8 % on rows scaled by 3.
        """
        amax = x.abs().amax(dim=-1).clamp_min(1e-12)
        scale = amax / FP8_MAX
        return (x / scale[..., None]).to(torch.float8_e4m3fn), scale

    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor, slots: torch.Tensor) -> None:
        """Scatter the new tokens' K/V into the pool at the given slots (one row per token).

        Args:
            layer: layer index into the first axis of ``self.k`` / ``self.v``.
            k: ``(T, H, d_head)`` keys (RoPE applied) of the ``T`` scheduled tokens.
            v: ``(T, H, d_head)`` values.
            slots: ``(T,)`` long, ``slot = block_id * block_size + offset`` (the ``slot_mapping`` of §3).
        Returns:
            ``None``; rows of ``layer_flat(layer)`` at ``slots`` are overwritten.
        Steps:
            1. ``kf, vf = self.layer_flat(layer)`` (``(num_slots, H, d)`` views of the pool).
            2. If ``self.is_fp8``: ``_quantize`` ``k.float()`` and ``v.float()``, store the fp8 rows in ``kf[slots]`` / ``vf[slots]`` and the scales in ``self.k_scale[layer][slots]`` / ``self.v_scale[layer][slots]``.
            3. Otherwise ``kf[slots] = k.to(self.kv_dtype)`` and the same for ``v``.
        Pitfalls:
            Index the flat ``(num_slots, …)`` view, not the ``(blocks, block_size, …)`` tensor:
            ``test_pool_write_gather_roundtrip`` writes through a permuted block table.
        """
        kf, vf = self.layer_flat(layer)
        if self.is_fp8:
            kq, ks = self._quantize(k.float())
            vq, vs = self._quantize(v.float())
            kf[slots], vf[slots] = kq, vq
            self.k_scale[layer][slots], self.v_scale[layer][slots] = ks, vs
        else:
            kf[slots], vf[slots] = k.to(self.kv_dtype), v.to(self.kv_dtype)

    def gather(self, layer: int, block_table: list[int], context_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Read back the first ``context_len`` positions of one sequence as contiguous tensors.

        The naive attention of §3 calls this once per layer per sequence; the fused kernels of
        §9 / §13 never do (they read the blocks in place).

        Args:
            layer: layer index.
            block_table: list of physical block ids for logical blocks ``0, 1, 2, …`` of the sequence.
            context_len: number of leading positions to return.
        Returns:
            ``(k, v)``, each ``(context_len, H, d_head)`` in ``self.dtype`` (dequantised when fp8).
        Steps:
            1. ``nblk = ceil(context_len / block_size)``; ``idx`` = the first ``nblk`` table entries as a long tensor on ``self.device``.
            2. ``k = self.k[layer][idx].reshape(-1, H, d)[:context_len]`` and the same for ``v``.
            3. If ``self.is_fp8``: rebuild the slot ids ``(idx[:, None] * block_size + arange(block_size)).reshape(-1)[:context_len]``, multiply ``k.float()`` / ``v.float()`` by the matching ``k_scale`` / ``v_scale`` rows (broadcast over ``d``), cast to ``self.dtype``.
            4. Return ``(k, v)``.
        Pitfalls:
            Only index the blocks the context needs; a table longer than ``nblk`` is normal after
            ``append_slots`` has reserved room for drafts.
        """
        nblk = math.ceil(context_len / self.block_size)
        idx = torch.as_tensor(block_table[:nblk], device=self.device, dtype=torch.long)
        k = self.k[layer][idx].reshape(-1, self.num_heads, self.d_head)[:context_len]
        v = self.v[layer][idx].reshape(-1, self.num_heads, self.d_head)[:context_len]
        if self.is_fp8:
            slots = (idx[:, None] * self.block_size + torch.arange(self.block_size, device=self.device)).reshape(-1)[:context_len]
            k = k.float() * self.k_scale[layer][slots][..., None]
            v = v.float() * self.v_scale[layer][slots][..., None]
            return k.to(self.dtype), v.to(self.dtype)
        return k, v

    def bytes_per_token(self) -> int:
        per_elem = self.k.element_size()
        n = 2 * self.num_layers * self.num_heads * self.d_head * per_elem
        if self.is_fp8:
            n += 2 * self.num_layers * self.num_heads * 4
        return n


@dataclass
class Block:
    """Metadata for one physical block (the tensors live in :class:`KVPool`)."""
    block_id: int
    ref_count: int = 0
    hash: int | None = None          # set only once the block is FULL (§6)
    token_ids: list[int] = field(default_factory=list)  # the tokens stored here (for hash verification)


def compute_block_hash(parent_hash: int | None, token_ids: list[int], salt: int = 0) -> int:
    """Chained content hash of one full block: identifies the whole prefix ending at this block (§6).

    ``h_b = hash(h_{b-1}, tokens_b, salt)`` with ``h_{-1} = None``. The parent hash is what
    makes the same 16 tokens after two different prefixes two different keys (their K/V differ);
    ``salt`` stands in for everything else vLLM folds in (LoRA id, multimodal hashes, a process salt).

    Args:
        parent_hash: hash of the previous block of the same sequence, or ``None`` for block 0.
        token_ids: the ``block_size`` token ids stored in this block.
        salt: an integer mixed into every hash of this block manager.
    Returns:
        an ``int`` usable as a ``dict`` key.
    Steps:
        1. Return ``hash((parent_hash, tuple(token_ids), salt))``.
    Pitfalls:
        Lists are unhashable: convert to a tuple. ``test_chained_hash_distinguishes_same_block_after_different_prefixes``
        checks that the parent and the salt both change the value and that equal inputs agree.
    """
    return hash((parent_hash, tuple(token_ids), salt))


class BlockManager:
    """Allocates pool blocks to sequences and (optionally) shares full blocks across requests.

    Data structures (mirrors vllm/v1/core/block_pool.py):
      * ``blocks``:      list[Block], indexed by block id.
      * ``free_queue``:  OrderedDict[block_id, None] of blocks with ``ref_count == 0``,
                         ordered oldest-freed first → LRU eviction pops from the front.
                         A free block may still carry a hash (it is *cached*, reusable).
      * ``cached``:      dict[hash, block_id] over full blocks, free or in use.

    Spec:
      * ``allocate(seq)``: for a WAITING sequence with an empty block table. Walk the
        prompt's full blocks in order; for each whose chained hash is in ``cached``
        take that block (remove from ``free_queue`` if idle, ``ref_count += 1``). Stop at
        the first miss. If *every* prompt token hits, release the last hit block so at
        least one token is computed (we need its logits): do not ``_touch`` it, it stays
        idle in ``free_queue``, where ``_alloc_block`` may hand it straight back as the
        fresh block. Allocate fresh blocks for the remaining tokens. Set
        ``seq.num_cached_tokens`` and ``seq.num_computed_tokens`` to the number of hit
        tokens. Return that number.
      * ``can_allocate(seq)``: conservatively, ``blocks_needed(seq.num_tokens) <= num_free``
        (all of ``token_ids`` counts: a preempted sequence re-prefills its outputs too).
      * ``blocks_needed_for(seq, n)`` / ``can_append_slots(seq, n)`` / ``append_slots(seq, n)``:
        how many *extra* blocks the table needs so positions up to
        ``num_computed + n - 1`` are covered; whether that many are free; allocate them.
      * ``cache_full_blocks(seq)``: after a step, hash every block that is now full
        (``num_computed // block_size``) and unhashed, chained from the previous block's
        hash, store its token ids, insert into ``cached``. Partial blocks are never
        cached. Called for decode output too, so a later request that replays
        prompt + answer hits the whole thing.
      * ``free(seq)``: ``_free_block`` every block in *reverse* table order (so tail
        blocks are evicted before their prefix). Clear the table.
      * ``_free_block(blk)``: ``ref_count -= 1``; at zero push the block to the BACK of
        ``free_queue`` (most recently freed = last to be evicted). Its hash and token ids
        stay: the block is idle but still cached.
      * ``_touch(blk)``: take a cached block back into use: remove it from ``free_queue``
        if idle, ``ref_count += 1``.
      * ``_alloc_block()``: pop the LRU free block (front of ``free_queue``); raise
        ``RuntimeError`` if there is none. If it carries a hash that still maps to it,
        delete that entry and ``num_evictions += 1``: that is eviction. Reset metadata,
        ``ref_count = 1``.
      * ``trim(seq)``: drop trailing blocks past ``blocks_needed(seq.num_tokens)`` through
        ``_free_block``, tail first (the block-table half of speculative rollback, §7).
    """

    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching: bool = True, salt: int = 0) -> None:
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.salt = salt
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_queue: OrderedDict[int, None] = OrderedDict((i, None) for i in range(num_blocks))
        self.cached: dict[int, int] = {}
        # stats
        self.num_evictions = 0

    # -- capacity -------------------------------------------------------- #
    @property
    def num_free(self) -> int:
        return len(self.free_queue)

    def blocks_needed(self, num_tokens: int) -> int:
        return math.ceil(num_tokens / self.block_size)

    def can_allocate(self, seq: Sequence) -> bool:
        """Can a fresh (table-less) sequence get blocks for *all* of its tokens right now?

        Args:
            seq: a WAITING sequence; ``seq.num_tokens`` counts prompt plus any generated tokens
                (a preempted sequence re-prefills its outputs too).
        Returns:
            ``True`` iff ``blocks_needed(seq.num_tokens) <= num_free``.
        Steps:
            1. Compare ``self.blocks_needed(seq.num_tokens)`` with ``self.num_free``.
        Pitfalls:
            Conservative on purpose: prefix hits are not deducted, so admission never depends on
            the cache contents (``test_block_manager_allocate_and_free`` rejects a 7-block prompt in a 6-block pool).
        """
        return self.blocks_needed(seq.num_tokens) <= self.num_free

    # -- low level ------------------------------------------------------- #
    def _alloc_block(self) -> Block:
        """Take the least-recently-freed block out of the free queue, evicting its cached hash if any.

        Args:
            none.
        Returns:
            the :class:`Block` with ``ref_count = 1``, ``hash = None``, ``token_ids = []``.
        Steps:
            1. If ``free_queue`` is empty raise ``RuntimeError("out of KV blocks")``.
            2. ``bid, _ = self.free_queue.popitem(last=False)`` (front = oldest freed = LRU).
            3. If ``blk.hash is not None`` and ``self.cached.get(blk.hash) == bid``: delete the ``cached`` entry and ``self.num_evictions += 1``; either way clear ``blk.hash``.
            4. Clear ``blk.token_ids``, set ``blk.ref_count = 1`` and return ``blk``.
        Pitfalls:
            Only delete the ``cached`` entry when it still points at this block (a newer copy of
            the same prefix may own the key). ``test_lru_eviction_order_and_refcount_protection``
            counts ``num_evictions`` exactly and expects the error when the pool is exhausted.
        """
        if not self.free_queue:
            raise RuntimeError("out of KV blocks")
        bid, _ = self.free_queue.popitem(last=False)  # LRU = oldest freed
        blk = self.blocks[bid]
        if blk.hash is not None:
            if self.cached.get(blk.hash) == bid:
                del self.cached[blk.hash]
                self.num_evictions += 1
            blk.hash = None
        blk.token_ids = []
        blk.ref_count = 1
        return blk

    def _free_block(self, blk: Block) -> None:
        """Drop one reference; a block that reaches zero goes to the *back* of the free queue, still cached.

        Args:
            blk: a block currently referenced by a sequence.
        Returns:
            ``None``.
        Steps:
            1. ``blk.ref_count -= 1`` (assert it stays ≥ 0).
            2. If it is now 0, ``self.free_queue[blk.block_id] = None`` (most recently freed = last to be evicted); keep ``hash`` and ``token_ids``.
        Pitfalls:
            Do not clear the hash here: an idle block must still be found by ``allocate``
            (``test_lru_eviction_order_and_refcount_protection`` replays a freed prompt and expects hits).
        """
        blk.ref_count -= 1
        assert blk.ref_count >= 0
        if blk.ref_count == 0:
            self.free_queue[blk.block_id] = None  # most recently used → back of queue

    def _touch(self, blk: Block) -> None:
        """Take a cached block back into use: out of the free queue if idle, one more reference (§6).

        Args:
            blk: a block found through ``self.cached``.
        Returns:
            ``None``.
        Steps:
            1. If ``blk.ref_count == 0``: ``del self.free_queue[blk.block_id]``.
            2. ``blk.ref_count += 1``.
        """
        if blk.ref_count == 0:
            del self.free_queue[blk.block_id]
        blk.ref_count += 1

    # -- prefill --------------------------------------------------------- #
    def allocate(self, seq: Sequence) -> int:
        """Give a fresh sequence its block table, reusing cached full blocks of its prefix when enabled.

        Args:
            seq: a WAITING sequence with an empty ``block_table``.
        Returns:
            the number of prompt tokens served from the cache (a multiple of ``block_size``);
            also stored in ``seq.num_cached_tokens`` and ``seq.num_computed_tokens``.
        Steps:
            1. ``n_full = seq.num_tokens // block_size``; ``hits = []``; ``parent = None``.
            2. §6, if ``enable_prefix_caching``: for each full block ``b`` compute ``h = compute_block_hash(parent, tokens_b, self.salt)``; look it up in ``self.cached``; stop at the first miss or when the stored ``token_ids`` differ; otherwise append the block to ``hits`` and set ``parent = h``.
            3. If every token hit (``len(hits) * block_size == seq.num_tokens``) pop the last hit so at least one token is computed (its logits are needed); do not touch it, it stays idle in the free queue.
            4. ``_touch`` each hit and append its id to ``seq.block_table``.
            5. Allocate ``blocks_needed(seq.num_tokens) - len(hits)`` fresh blocks with ``_alloc_block`` and append them.
            6. Set ``seq.num_cached_tokens = seq.num_computed_tokens = len(hits) * block_size`` and return it.
        Pitfalls:
            Hits are taken before fresh blocks are allocated, so the popped last block can be handed
            straight back by ``_alloc_block`` (``test_lru_eviction_order_and_refcount_protection``
            expects the replayed prompt to get its own old blocks). ``test_shared_prefix_hits_full_blocks_only``:
            a partial block never hits.
        """
        assert not seq.block_table, "allocate() expects a fresh sequence"
        bs = self.block_size
        n_full = seq.num_tokens // bs
        hits: list[Block] = []
        parent: int | None = None
        if self.enable_prefix_caching:
            for b in range(n_full):
                toks = seq.token_ids[b * bs:(b + 1) * bs]
                h = compute_block_hash(parent, toks, self.salt)
                bid = self.cached.get(h)
                if bid is None or self.blocks[bid].token_ids != toks:
                    break
                hits.append(self.blocks[bid])
                parent = h
            if hits and len(hits) * bs == seq.num_tokens:
                hits.pop()  # need at least one token to compute → its logits
        for blk in hits:
            self._touch(blk)
            seq.block_table.append(blk.block_id)
        num_cached = len(hits) * bs
        for _ in range(self.blocks_needed(seq.num_tokens) - len(hits)):
            seq.block_table.append(self._alloc_block().block_id)
        seq.num_cached_tokens = num_cached
        seq.num_computed_tokens = num_cached
        return num_cached

    # -- decode ---------------------------------------------------------- #
    def blocks_needed_for(self, seq: Sequence, num_new_tokens: int) -> int:
        """How many *extra* blocks the table needs so positions up to ``num_computed + n - 1`` exist.

        Args:
            seq: a RUNNING sequence.
            num_new_tokens: tokens about to be computed this step (1 in decode, more for a chunk or drafts).
        Returns:
            ``max(0, blocks_needed(num_computed_tokens + num_new_tokens) - len(block_table))``.
        Steps:
            1. ``need = self.blocks_needed(seq.num_computed_tokens + num_new_tokens)``.
            2. Return ``max(0, need - len(seq.block_table))``.
        Pitfalls:
            Count from ``num_computed_tokens``, not ``num_tokens``: in decode the newest token is
            known but not yet placed (``test_block_manager_allocate_and_free`` pins the boundary cases).
        """
        need = self.blocks_needed(seq.num_computed_tokens + num_new_tokens)
        return max(0, need - len(seq.block_table))

    def can_append_slots(self, seq: Sequence, num_new_tokens: int) -> bool:
        """Whether the extra blocks ``blocks_needed_for(seq, n)`` are free right now.

        Args:
            seq: a RUNNING sequence.
            num_new_tokens: tokens to be scheduled for it.
        Returns:
            ``True`` iff ``blocks_needed_for(seq, num_new_tokens) <= num_free``.
        Steps:
            1. Compare ``self.blocks_needed_for(seq, num_new_tokens)`` with ``self.num_free``.
        """
        return self.blocks_needed_for(seq, num_new_tokens) <= self.num_free

    def append_slots(self, seq: Sequence, num_new_tokens: int) -> None:
        """Grow the block table so the next ``n`` positions have a home.

        Args:
            seq: a RUNNING sequence.
            num_new_tokens: tokens about to be computed.
        Returns:
            ``None``; ``seq.block_table`` gains ``blocks_needed_for(seq, num_new_tokens)`` fresh ids.
        Steps:
            1. For each of ``self.blocks_needed_for(seq, num_new_tokens)`` blocks: ``seq.block_table.append(self._alloc_block().block_id)``.
        Pitfalls:
            Call ``can_append_slots`` first (the scheduler does); ``_alloc_block`` raises on an empty pool.
        """
        for _ in range(self.blocks_needed_for(seq, num_new_tokens)):
            seq.block_table.append(self._alloc_block().block_id)

    def cache_full_blocks(self, seq: Sequence) -> None:
        """Register every newly completed block of ``seq`` in the prefix cache, prompt and decode output alike (§6).

        Args:
            seq: a sequence whose ``num_computed_tokens`` was just advanced.
        Returns:
            ``None``; ``blocks[b].hash / token_ids`` and ``self.cached`` are updated for full, unhashed blocks.
        Steps:
            1. Return immediately when ``enable_prefix_caching`` is off.
            2. ``n_full = seq.num_computed_tokens // block_size``; ``parent = None``.
            3. For ``b`` in ``range(n_full)``: ``blk = blocks[block_table[b]]``; if ``blk.hash is None`` store ``blk.token_ids = token_ids[b*bs:(b+1)*bs]``, ``blk.hash = compute_block_hash(parent, blk.token_ids, salt)`` and ``self.cached[blk.hash] = blk.block_id``.
            4. ``parent = blk.hash`` (chain through already-hashed blocks too).
        Pitfalls:
            Partial blocks are never hashed (``test_shared_prefix_hits_full_blocks_only``); a block that
            hit during ``allocate`` already has its hash and must keep it. Decode output counts:
            ``test_decode_outputs_become_cacheable`` replays prompt + answer and expects 3 full-block hits.
        """
        if not self.enable_prefix_caching:
            return
        bs = self.block_size
        n_full = seq.num_computed_tokens // bs
        parent: int | None = None
        for b in range(n_full):
            blk = self.blocks[seq.block_table[b]]
            if blk.hash is None:
                blk.token_ids = seq.token_ids[b * bs:(b + 1) * bs]
                blk.hash = compute_block_hash(parent, blk.token_ids, self.salt)
                self.cached[blk.hash] = blk.block_id
            parent = blk.hash

    def free(self, seq: Sequence) -> None:
        """Release every block of a finished or preempted sequence, tail first.

        Args:
            seq: the sequence giving up its blocks.
        Returns:
            ``None``; ``seq.block_table`` becomes ``[]``.
        Steps:
            1. ``_free_block`` each block of ``reversed(seq.block_table)`` (the deepest block becomes the oldest idle one, so it is evicted before its prefix).
            2. ``seq.block_table = []``.
        Pitfalls:
            Reverse order is graded: ``test_lru_eviction_order_and_refcount_protection`` expects the
            tail block of the least-recently-freed sequence to be evicted first.
        """
        for bid in reversed(seq.block_table):
            self._free_block(self.blocks[bid])
        seq.block_table = []

    def trim(self, seq: Sequence) -> None:
        """Drop trailing blocks the (shortened) sequence no longer covers: the block-table half of rollback (§7).

        Args:
            seq: a sequence whose ``token_ids`` was just cut back after draft verification.
        Returns:
            ``None``; the table shrinks to ``blocks_needed(seq.num_tokens)`` entries.
        Steps:
            1. ``keep = self.blocks_needed(seq.num_tokens)``.
            2. While ``len(seq.block_table) > keep``: ``self._free_block(self.blocks[seq.block_table.pop()])``.
        Pitfalls:
            Idempotent and a no-op when the table already fits; pop from the tail so the free-queue
            order matches ``free`` (``test_block_manager_trim_releases_uncovered_blocks``).
        """
        keep = self.blocks_needed(seq.num_tokens)
        while len(seq.block_table) > keep:
            self._free_block(self.blocks[seq.block_table.pop()])


# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #


class SeqStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class SamplingParams:
    temperature: float = 0.0   # <= 0 → greedy
    top_p: float = 1.0
    max_new_tokens: int = 16
    eos_id: int | None = None


class Sequence:
    """One request. ``token_ids`` = prompt + generated so far.

    Bookkeeping the scheduler relies on:
      * ``num_computed_tokens``: tokens whose K/V are in the pool. During prefill this
        climbs from ``num_cached_tokens`` to ``num_prompt_tokens``; during decode it is
        always ``num_tokens - 1`` (the newest token has not been fed yet).
      * ``block_table``: physical block ids covering positions ``[0, num_tokens)``.
      * ``num_draft_tokens``: trailing entries of ``token_ids`` that are unverified drafts (§7).
    Graded counters, set by the scheduler: ``finish_reason`` is ``"eos"``, ``"length"``
    (``max_new_tokens`` reached) or ``"max_model_len"`` (§4); ``num_preemptions`` (§5);
    ``num_accepted_drafts`` (§7).
    """

    _next_id = 0  # fallback counter for sequences built outside an engine (tests)

    def __init__(self, prompt_ids: list[int], params: SamplingParams, seq_id: int | None = None) -> None:
        if seq_id is None:
            seq_id = Sequence._next_id
            Sequence._next_id += 1
        self.seq_id = seq_id
        self.token_ids: list[int] = list(prompt_ids)
        self.num_prompt_tokens = len(prompt_ids)
        self.params = params
        self.status = SeqStatus.WAITING
        self.block_table: list[int] = []
        self.num_computed_tokens = 0
        self.num_cached_tokens = 0
        self.num_draft_tokens = 0
        self.draft_probs: torch.Tensor | None = None  # (k, V) draft distributions for §14, None = deterministic
        self.finish_reason: str | None = None
        self.num_preemptions = 0
        self.num_accepted_drafts = 0

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def output_ids(self) -> list[int]:
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def is_finished(self) -> bool:
        return self.status == SeqStatus.FINISHED

    @property
    def in_prefill(self) -> bool:
        """Still computing prompt tokens (for stats; a preempted sequence re-prefills its outputs too)."""
        return self.num_computed_tokens < self.num_prompt_tokens

    @property
    def is_decode(self) -> bool:
        """Every known token except the newest has K/V in the pool → one-token step."""
        return self.num_draft_tokens == 0 and self.num_computed_tokens == self.num_tokens - 1

    def __repr__(self) -> str:
        return f"Seq({self.seq_id}, {self.status.value}, n={self.num_tokens}, computed={self.num_computed_tokens})"


# --------------------------------------------------------------------------- #
# §4, §5, §7  Scheduler
# --------------------------------------------------------------------------- #


@dataclass
class ScheduledBatch:
    """What the model runner executes this step.

    ``num_scheduled[i]`` tokens of ``seqs[i]`` starting at ``seqs[i].num_computed_tokens``.
    ``total_tokens`` is their sum. A batch is ``is_decode_only`` when every entry is 1
    (no drafts, no prefill) — the CUDA-graph / fused-kernel fast path.
    """
    seqs: list[Sequence]
    num_scheduled: list[int]

    @property
    def total_tokens(self) -> int:
        return sum(self.num_scheduled)

    @property
    def is_decode_only(self) -> bool:
        return all(n == 1 for n in self.num_scheduled)


class NgramProposer:
    """§7 draft model that costs nothing: look up the last ``n`` tokens earlier in the
    sequence and propose the ``k`` tokens that followed the most recent earlier match.
    Returns ``[]`` when there is no match. (vLLM's ``ngram`` speculative method.)

    Proposer interface (shared with :class:`DraftModelProposer`):
    ``propose_with_probs(token_ids, params, generator) -> (tokens, probs)`` where ``probs``
    is ``(k, V)`` draft distributions, or ``None`` for a deterministic proposer (its
    distribution is a point mass on the proposed token).
    """

    def __init__(self, n: int = 2, k: int = 4) -> None:
        self.n, self.k = n, k

    def propose(self, token_ids: list[int]) -> list[int]:
        """Draft up to ``k`` tokens by n-gram lookup: find the latest earlier occurrence of the last ``n`` tokens and copy what followed.

        Args:
            token_ids: the sequence so far (prompt plus generated), length ``T``.
        Returns:
            a list of 0 to ``k`` token ids (``[]`` when ``T <= n`` or there is no earlier match).
        Steps:
            1. Return ``[]`` if ``len(token_ids) <= self.n``.
            2. ``tail = token_ids[-n:]``; scan ``start`` from ``len(token_ids) - n - 1`` down to 0.
            3. At the first ``start`` with ``token_ids[start:start + n] == tail`` return ``token_ids[start + n : start + n + k]``.
            4. Return ``[]`` if nothing matched.
        Pitfalls:
            The most recent match wins and the returned run may be shorter than ``k`` when it
            reaches the end of the sequence (``test_ngram_proposer``).
        """
        if len(token_ids) <= self.n:
            return []
        tail = token_ids[-self.n:]
        for start in range(len(token_ids) - self.n - 1, -1, -1):
            if token_ids[start:start + self.n] == tail:
                nxt = token_ids[start + self.n:start + self.n + self.k]
                return nxt
        return []

    def propose_with_probs(self, token_ids: list[int], params: SamplingParams,
                           generator: torch.Generator | None = None) -> tuple[list[int], torch.Tensor | None]:
        return self.propose(token_ids), None


class DraftModelProposer:
    """§14 draft = a smaller ``TransformerLM`` run autoregressively ``k`` times.

    Spec: ``propose_with_probs(token_ids, params, generator)``:
      * Run the draft model on the last ``context_length`` tokens, take the last row.
      * ``temperature <= 0``: append ``argmax``; probs stay ``None``.
      * else ``q = softmax(logits / temperature)`` (no top-p: any proposal distribution is
        valid as long as verification sees the *same* one), sample from ``q`` with
        ``generator``, append the token, keep ``q``.
      * Return ``(tokens, stack(q) of shape (k, V))`` (or ``None`` when greedy).
    The draft runs the naive full forward each step — it is the toy. A real engine gives
    the draft its own KV cache and runs it inside the same scheduler.
    """

    def __init__(self, draft_model, k: int = 4) -> None:
        self.model = draft_model.eval()
        self.k = k
        self.context_length = draft_model.context_length

    @torch.no_grad()
    def propose_with_probs(self, token_ids: list[int], params: SamplingParams,
                           generator: torch.Generator | None = None) -> tuple[list[int], torch.Tensor | None]:
        """Run the draft ``TransformerLM`` ``k`` times autoregressively and return its tokens and distributions (§14).

        Args:
            token_ids: the target sequence so far.
            params: the request's :class:`SamplingParams` (its ``temperature`` is used; top-p is not).
            generator: ``torch.Generator`` for the draft's samples, or ``None``.
        Returns:
            ``(tokens, probs)``: ``k`` token ids and a ``(k, V)`` tensor of the draft distributions
            they were sampled from, or ``None`` for ``probs`` when ``temperature <= 0`` (greedy drafts).
        Steps:
            1. ``ids = list(token_ids)``; for each of ``k`` rounds run the draft on ``ids[-context_length:]`` (under ``no_grad``) and take the last logits row.
            2. If ``params.temperature <= 0``: ``t = argmax``.
            3. Else ``q = softmax(logits.float() / temperature)``, ``t = multinomial(q, 1, generator)``, keep ``q``.
            4. Append ``t`` to both ``tokens`` and ``ids``.
            5. Return ``(tokens, stack(qs))`` or ``(tokens, None)``.
        Pitfalls:
            No top-p on the draft: any proposal distribution is valid as long as verification sees
            the same one (``test_draft_model_proposer`` checks that ``probs`` rows sum to 1 and give the
            sampled token positive mass).
        """
        dev = next(self.model.parameters()).device
        ids, toks, qs = list(token_ids), [], []
        for _ in range(self.k):
            logits = self.model(torch.tensor([ids[-self.context_length:]], device=dev))[0, -1]
            if params.temperature <= 0:
                t = int(logits.argmax())
            else:
                q = torch.softmax(logits.float() / params.temperature, dim=-1)
                t = int(torch.multinomial(q, 1, generator=generator))
                qs.append(q)
            toks.append(t)
            ids.append(t)
        return toks, (torch.stack(qs) if qs else None)


def rejection_sample_verify(target_probs: torch.Tensor, draft_tokens: list[int],
                            draft_probs: torch.Tensor | None,
                            generator: torch.Generator | None = None) -> list[int]:
    """Speculative sampling (Leviathan et al. 2023, Alg. 1): accept drafts so the output is distributed exactly as the target (§14).

    For draft position ``j`` with token ``x``, target ``p = target_probs[j]`` and draft ``q``:
    accept with probability ``min(1, p[x] / q[x])``; on rejection sample from the residual
    ``(p − q)⁺ / Σ(p − q)⁺`` and stop. If all ``k`` drafts are accepted, sample the bonus token
    from ``target_probs[k]``. A deterministic draft (``draft_probs is None``) is a point mass at ``x``.

    Args:
        target_probs: ``(k + 1, V)`` the target's *sampling* distributions (temperature and top-p applied) at the ``k`` draft positions plus the bonus position.
        draft_tokens: the ``k`` proposed token ids.
        draft_probs: ``(k, V)`` draft distributions, or ``None`` for a point-mass draft.
        generator: ``torch.Generator`` for the uniform draws and the residual samples.
    Returns:
        a list of 1 to ``k + 1`` token ids: the accepted drafts followed by one freshly sampled token.
    Steps:
        1. For ``j, x`` in ``enumerate(draft_tokens)``: ``p = target_probs[j]``; ``q_x = draft_probs[j][x]`` or ``1.0`` for a point mass.
        2. Draw ``r ~ U[0, 1)`` from ``generator``; if ``r * q_x < p[x]`` accept: append ``x`` and continue.
        3. Otherwise build the residual: ``q`` = the draft row, or a one-hot at ``x`` for a point mass; ``residual = (p - q).clamp_min(0)``; normalise it (fall back to ``p`` if it sums to 0).
        4. Append ``multinomial(residual, 1, generator)`` and return.
        5. All accepted: append ``multinomial(target_probs[k], 1, generator)`` and return.
    Pitfalls:
        Compare ``r * q_x < p[x]`` rather than dividing (``q_x`` can be 0 for a token the draft
        could not have produced); ``test_rejection_sampling_preserves_target_distribution`` measures
        the total-variation distance of the first two output positions over 12,000 trials.
    """
    out: list[int] = []
    k = len(draft_tokens)
    for j, x in enumerate(draft_tokens):
        p = target_probs[j]
        q = draft_probs[j] if draft_probs is not None else None
        q_x = float(q[x]) if q is not None else 1.0
        r = float(torch.rand((), generator=generator, device=p.device))
        if r * q_x < float(p[x]):
            out.append(x)
            continue
        if q is None:
            q = torch.zeros_like(p)
            q[x] = 1.0
        residual = (p - q).clamp_min(0.0)
        total = residual.sum()
        residual = p if total <= 0 else residual / total
        out.append(int(torch.multinomial(residual, 1, generator=generator)))
        return out
    out.append(int(torch.multinomial(target_probs[k], 1, generator=generator)))
    return out


class Scheduler:
    """vLLM-v1-style scheduler: one queue of WAITING, one list of RUNNING, a per-step
    token budget, and no separate prefill/decode phases.

    ``schedule()`` spec, in order:
      1. Running sequences first (they hold memory; starving them wastes it). For each,
         ``n = min(remaining_tokens, budget)`` where ``remaining = num_tokens -
         num_computed`` (1 in decode, more while a chunked prefill is unfinished).
         §7/§14: in decode with a proposer, append up to ``k`` draft tokens to
         ``token_ids`` (``num_draft_tokens = len(drafts)``, ``draft_probs`` kept for §14),
         so ``n = 1 + drafts``. Drafts count against the budget: if ``1 + drafts`` does
         not fit in what is left, drop them again (``token_ids``, ``num_draft_tokens``,
         ``draft_probs``) and schedule a plain one-token decode. Drafts are never
         scheduled partially.
         Make sure the block table covers the new positions (``append_slots``). If it
         cannot, §5: ``_preempt`` the LOWEST-priority running sequence (the last one
         admitted). Repeat until the slots fit or the current sequence itself got
         preempted (then skip it this step).
      2. Then admit WAITING sequences in FIFO order while ``len(running) <
         max_num_seqs`` and budget remains: ``allocate`` (prefix match, §6) and
         schedule ``n = min(num_prompt - num_computed, budget)``. §4: when ``n`` is less
         than the remaining prompt the prefill continues next step (chunked prefill).
         Stop at the first sequence that does not fit in memory (head-of-line blocking,
         same as vLLM).
      Return a :class:`ScheduledBatch`; may be empty.

    ``postprocess(batch, logits, generator)`` spec: ``logits[i]`` is ``(num_scheduled[i], V)``.
      * ``num_computed_tokens += num_scheduled``.
      * A sequence whose known tokens are not all computed yet (``num_computed < num_tokens``:
        a pending prefill chunk, or a preempted sequence re-prefilling its outputs) gets no
        token; ``cache_full_blocks`` and move on.
      * Otherwise sample from the last row. With drafts, verify first: §7 greedy — accept
        the longest prefix of drafts matching the argmax of the preceding row, then the
        bonus token is the argmax at the first mismatch; §14 sampled —
        :func:`rejection_sample_verify` on the target's sampling distributions. Either
        way: roll ``token_ids`` back to the accepted prefix, fix ``num_computed_tokens``,
        ``num_accepted_drafts += accepted``, ``trim`` the block table, append the fresh
        token, and only then ``cache_full_blocks`` (a block hashed while it still held
        rejected drafts would be served to a later request under the wrong tokens). An
        accepted draft equal to ``eos_id`` ends the sequence there.
      * ``_finish(seq, reason)`` with ``finish_reason`` ``"eos"`` (the new token is
        ``eos_id``), ``"length"`` (``len(output_ids) >= max_new_tokens``) or
        ``"max_model_len"`` (``num_tokens`` reached the RoPE table); it frees the blocks
        and drops the sequence from ``running``.
      Return the list of sequences that finished this step.
    """

    def __init__(self, block_manager: BlockManager, max_num_seqs: int, max_tokens_per_step: int,
                 max_model_len: int, proposer: NgramProposer | None = None) -> None:
        self.bm = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_tokens_per_step = max_tokens_per_step
        self.max_model_len = max_model_len
        self.proposer = proposer
        self.generator: torch.Generator | None = None  # set by the engine; used by sampled proposers
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        if seq.num_tokens >= self.max_model_len:
            raise ValueError(f"prompt of {seq.num_tokens} tokens >= max_model_len {self.max_model_len}")
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    # -- §5 ---------------------------------------------------------------- #
    def _preempt(self, seq: Sequence) -> None:
        """Evict ``seq`` (§5): free its blocks now, recompute everything on readmission.

        Args:
            seq: a RUNNING sequence (the victim is always ``running[-1]``, the last admitted).
        Returns:
            ``None``.
        Steps:
            1. ``self.running.remove(seq)`` and ``self.bm.free(seq)``.
            2. Drop unverified drafts: ``del seq.token_ids[num_tokens - num_draft_tokens:]``, ``num_draft_tokens = 0``, ``draft_probs = None``.
            3. ``seq.num_computed_tokens = seq.num_cached_tokens = 0``; ``seq.status = SeqStatus.WAITING``.
            4. ``seq.num_preemptions += 1`` and ``self.num_preemptions += 1``.
            5. ``self.waiting.appendleft(seq)`` so it is readmitted before requests that never ran.
        Pitfalls:
            Generated tokens stay in ``token_ids`` and are recomputed as prompt
            (``test_preemption_puts_victim_at_front_of_waiting`` checks every counter and the queue position).
        """
        self.running.remove(seq)
        self.bm.free(seq)
        del seq.token_ids[seq.num_tokens - seq.num_draft_tokens:]
        seq.num_draft_tokens = 0
        seq.draft_probs = None
        seq.num_computed_tokens = 0
        seq.num_cached_tokens = 0
        seq.status = SeqStatus.WAITING
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)

    # -- §4 ---------------------------------------------------------------- #
    def schedule(self) -> ScheduledBatch:
        """Form this step's batch: running sequences first under a token budget, then FIFO admission (§4, §5, §7).

        Args:
            none (reads ``running``, ``waiting``, ``max_tokens_per_step``, ``max_num_seqs``, ``proposer``).
        Returns:
            a :class:`ScheduledBatch` (possibly empty) of ``(seq, n)`` pairs with ``Σ n <= max_tokens_per_step``.
        Steps:
            1. ``budget = max_tokens_per_step``. For each ``seq`` in a copy of ``running`` (stop when the budget is 0; skip sequences preempted earlier in this loop):
            2. §7 / §14: if a proposer is set and ``seq.is_decode``, ``room = min(max_model_len - 1 - num_tokens, max_new_tokens - 1 - len(output_ids))``; if ``room > 0`` call ``proposer.propose_with_probs(token_ids, params, self.generator)``, cut to ``room``, extend ``token_ids``, set ``num_draft_tokens`` and ``draft_probs``.
            3. ``n = min(num_tokens - num_computed_tokens, budget)``; if drafts exist and ``n < 1 + num_draft_tokens`` drop them again (``token_ids``, ``num_draft_tokens``, ``draft_probs``) and recompute ``n``.
            4. §5: while ``not bm.can_append_slots(seq, n)``: ``_preempt(running[-1])``; stop if the victim was ``seq`` itself (then skip it).
            5. ``bm.append_slots(seq, n)``; record ``(seq, n)``; ``budget -= n``.
            6. While ``waiting`` is non-empty, ``len(running) < max_num_seqs`` and ``budget > 0``: peek at ``waiting[0]``; break if ``not bm.can_allocate`` (head-of-line blocking); else pop it, ``bm.allocate``, mark RUNNING, append to ``running``, ``n = min(num_tokens - num_computed_tokens, budget)``, record, ``budget -= n``.
            7. Return ``ScheduledBatch(seqs, nums)``.
        Pitfalls:
            Drafts are all-or-nothing against the budget (``test_speculative_draft_budget_rule``);
            chunked prefill needs no extra code, ``n < remaining`` simply continues next step
            (``test_chunked_prefill_matches_uncached`` expects 5 tokens per step).
        """
        budget = self.max_tokens_per_step
        seqs: list[Sequence] = []
        nums: list[int] = []

        # 1. running sequences
        for seq in list(self.running):
            if budget == 0:
                break
            if seq not in self.running:  # preempted earlier in this loop
                continue
            if self.proposer is not None and seq.is_decode:
                # Drafts + the bonus token must stay inside both the RoPE table and max_new_tokens.
                room = min(self.max_model_len - 1 - seq.num_tokens,
                           seq.params.max_new_tokens - 1 - len(seq.output_ids))
                if room > 0:
                    drafts, probs = self.proposer.propose_with_probs(seq.token_ids, seq.params, self.generator)
                    drafts = drafts[:room]
                    seq.token_ids.extend(drafts)
                    seq.num_draft_tokens = len(drafts)
                    seq.draft_probs = probs[:len(drafts)] if probs is not None else None
            n = min(seq.num_tokens - seq.num_computed_tokens, budget)
            if seq.num_draft_tokens and n < 1 + seq.num_draft_tokens:
                # budget too small for the drafts → drop them
                del seq.token_ids[seq.num_tokens - seq.num_draft_tokens:]
                seq.num_draft_tokens = 0
                seq.draft_probs = None
                n = min(seq.num_tokens - seq.num_computed_tokens, budget)
            while not self.bm.can_append_slots(seq, n):
                victim = self.running[-1]
                self._preempt(victim)
                if victim is seq:
                    break
            if seq not in self.running:
                continue
            self.bm.append_slots(seq, n)
            seqs.append(seq)
            nums.append(n)
            budget -= n

        # 2. admit waiting sequences
        while self.waiting and len(self.running) < self.max_num_seqs and budget > 0:
            seq = self.waiting[0]
            if not self.bm.can_allocate(seq):
                break
            self.waiting.popleft()
            self.bm.allocate(seq)
            seq.status = SeqStatus.RUNNING
            self.running.append(seq)
            n = min(seq.num_tokens - seq.num_computed_tokens, budget)
            seqs.append(seq)
            nums.append(n)
            budget -= n

        return ScheduledBatch(seqs, nums)

    # -- sampling ---------------------------------------------------------- #
    @staticmethod
    def target_probs(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
        """The sampling distribution: temperature, softmax, inclusive top-p nucleus, renormalise (§4).

        Args:
            logits: ``(..., V)`` raw logits (any number of leading rows; §14 passes ``(k + 1, V)``).
            params: ``temperature > 0`` and ``top_p`` in ``(0, 1]``.
        Returns:
            ``(..., V)`` probabilities summing to 1 per row, zero outside the nucleus.
        Steps:
            1. ``probs = softmax(logits.float() / params.temperature, dim=-1)``.
            2. If ``top_p < 1``: sort descending (``sp, si``); ``drop = (sp.cumsum(-1) - sp) >= top_p`` (the mass *before* a token already reaches ``top_p``, so the token that crosses the threshold is kept).
            3. Zero the dropped entries, scatter back to vocabulary order with ``si``, divide by the row sum.
            4. Return ``probs``.
        Pitfalls:
            Temperature before the nucleus and an inclusive cut:
            ``test_target_probs_nucleus_is_inclusive_and_applied_after_temperature`` pins
            ``log([0.5, 0.3, 0.2])`` at ``top_p = 0.6`` to ``[0.625, 0.375, 0]`` and to ``[1, 0, 0]`` at temperature 0.5.
        """
        probs = torch.softmax(logits.float() / params.temperature, dim=-1)
        if params.top_p < 1.0:
            sp, si = probs.sort(dim=-1, descending=True)
            drop = (sp.cumsum(-1) - sp) >= params.top_p
            sp = sp.masked_fill(drop, 0.0)
            probs = torch.zeros_like(probs).scatter_(-1, si, sp)
            probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs

    @staticmethod
    def sample(logits: torch.Tensor, params: SamplingParams, generator: torch.Generator | None = None) -> int:
        """One token from one logits row: ``argmax`` when greedy, else ``multinomial`` over :meth:`target_probs`.

        Args:
            logits: ``(V,)``.
            params: ``temperature <= 0`` means greedy.
            generator: ``torch.Generator`` for the multinomial draw, or ``None``.
        Returns:
            a Python ``int`` token id.
        Steps:
            1. If ``params.temperature <= 0`` return ``int(logits.argmax())``.
            2. Else return ``int(torch.multinomial(Scheduler.target_probs(logits, params), 1, generator=generator))``.
        Pitfalls:
            ``test_sampling_with_seed_is_reproducible_and_matches_reference_sampler`` draws 20 times at
            ``top_p = 0.5`` from ``[10, 9, -50, -50]`` and expects token 0 every time.
        """
        if params.temperature <= 0:
            return int(logits.argmax().item())
        return int(torch.multinomial(Scheduler.target_probs(logits, params), 1, generator=generator).item())

    def _new_tokens(self, seq: Sequence, lg: torch.Tensor, generator: torch.Generator | None) -> list[int]:
        """Tokens to append to ``seq`` this step: ``[sampled]``, or ``[accepted drafts…, one fresh token]`` after verification (§7, §14).

        Args:
            seq: the sequence; its last ``seq.num_draft_tokens`` entries of ``token_ids`` are unverified.
            lg: ``(num_scheduled, V)`` logits of the scheduled tokens; row ``j`` (counting from the first draft) predicts the token at ``base + j`` with ``base = num_tokens - num_draft_tokens``.
            generator: ``torch.Generator`` or ``None``.
        Returns:
            a list of 1 to ``k + 1`` token ids.
        Steps:
            1. ``k = seq.num_draft_tokens``; if 0 return ``[self.sample(lg[-1], seq.params, generator)]``.
            2. ``base = num_tokens - k``; ``drafts = token_ids[base:]``.
            3. Greedy (``temperature <= 0``): ``preds = lg.argmax(-1).tolist()``; accept while ``preds[accepted] == drafts[accepted]``; return ``drafts[:accepted] + [preds[accepted]]``.
            4. Sampled: return ``rejection_sample_verify(self.target_probs(lg, seq.params), drafts, seq.draft_probs, generator)``.
        Pitfalls:
            The bonus token comes from the row *at* the first mismatch, not after it; with ``k``
            drafts the logits have ``k + 1`` rows (``test_sampled_speculation_with_perfect_draft_accepts_everything``
            pins the step count).
        """
        k = seq.num_draft_tokens
        if k == 0:
            return [self.sample(lg[-1], seq.params, generator)]
        base = seq.num_tokens - k
        drafts = seq.token_ids[base:]
        if seq.params.temperature <= 0:
            preds = lg.argmax(-1).tolist()  # row j predicts position base + j
            accepted = 0
            while accepted < k and preds[accepted] == drafts[accepted]:
                accepted += 1
            return drafts[:accepted] + [preds[accepted]]
        return rejection_sample_verify(self.target_probs(lg, seq.params), drafts, seq.draft_probs, generator)

    def _finish(self, seq: Sequence, reason: str) -> None:
        seq.status = SeqStatus.FINISHED
        seq.finish_reason = reason
        self.running.remove(seq)
        self.bm.free(seq)

    def postprocess(self, batch: ScheduledBatch, logits: list[torch.Tensor],
                    generator: torch.Generator | None = None) -> list[Sequence]:
        """Consume one step's logits: advance counters, verify drafts, sample, roll back, finish (§4, §7).

        Args:
            batch: the :class:`ScheduledBatch` that was run.
            logits: one ``(num_scheduled[i], V)`` tensor per sequence, in batch order.
            generator: ``torch.Generator`` or ``None`` for sampling.
        Returns:
            the list of sequences that finished this step.
        Steps:
            1. For each ``(seq, n, lg)``: ``seq.num_computed_tokens += n``.
            2. If ``num_computed_tokens < num_tokens`` (prefill chunk still pending): ``bm.cache_full_blocks(seq)`` and continue, no token.
            3. ``new = self._new_tokens(seq, lg, generator)``; if ``eos_id`` is in ``new`` cut everything after its first occurrence.
            4. If ``seq.num_draft_tokens``: ``base = num_tokens - num_draft_tokens``, ``kept = len(new) - 1``; ``del token_ids[base + kept:]``; ``num_computed_tokens = base + kept``; ``num_accepted_drafts += kept``; clear ``num_draft_tokens`` / ``draft_probs``; ``bm.trim(seq)``.
            5. Append ``new[-1]`` to ``token_ids``; ``bm.cache_full_blocks(seq)``.
            6. ``_finish(seq, "eos")`` if the token is ``eos_id``, else ``"length"`` if ``len(output_ids) >= max_new_tokens``, else ``"max_model_len"`` if ``num_tokens >= max_model_len``; collect finished sequences.
            7. Return them.
        Pitfalls:
            Accepted drafts already have K/V in the pool, so ``num_computed_tokens`` lands on
            ``base + kept`` and the fresh token is the one not yet fed (the decode invariant
            ``num_computed == num_tokens - 1``). ``test_eos_and_max_model_len_stop`` reads
            ``finish_reason``; ``test_speculative_respects_max_new_tokens_and_eos`` stops at an accepted eos.
        """
        finished: list[Sequence] = []
        for seq, n, lg in zip(batch.seqs, batch.num_scheduled, logits):
            seq.num_computed_tokens += n
            if seq.num_computed_tokens < seq.num_tokens:
                self.bm.cache_full_blocks(seq)
                continue  # (chunked) prefill not finished: no token this step
            p = seq.params
            new = self._new_tokens(seq, lg, generator)
            if p.eos_id is not None and p.eos_id in new:
                new = new[:new.index(p.eos_id) + 1]  # nothing may follow eos, accepted draft or not
            if seq.num_draft_tokens:
                # Roll back: keep the accepted drafts (all but the last entry of ``new``), whose
                # K/V are already in the pool; the last entry is appended fresh like any token.
                base = seq.num_tokens - seq.num_draft_tokens
                kept = len(new) - 1
                del seq.token_ids[base + kept:]
                seq.num_computed_tokens = base + kept
                seq.num_accepted_drafts += kept
                seq.num_draft_tokens = 0
                seq.draft_probs = None
                self.bm.trim(seq)
            next_id = new[-1]
            seq.token_ids.append(next_id)
            self.bm.cache_full_blocks(seq)
            if p.eos_id is not None and next_id == p.eos_id:
                self._finish(seq, "eos")
            elif len(seq.output_ids) >= p.max_new_tokens:
                self._finish(seq, "length")
            elif seq.num_tokens >= self.max_model_len:
                self._finish(seq, "max_model_len")
            if seq.is_finished:
                finished.append(seq)
        return finished


# --------------------------------------------------------------------------- #
# §9  Triton fused paged-attention kernel (decode: one query per sequence)
# --------------------------------------------------------------------------- #

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False

if HAS_TRITON:

    @triton.jit
    def _paged_decode_attn_kernel(
        q_ptr, k_ptr, v_ptr, out_ptr, bt_ptr, ctx_ptr,
        scale,
        stride_qn, stride_qh,
        stride_kb, stride_ks, stride_kh,
        stride_on, stride_oh,
        stride_btn,
        max_blocks,
        BLOCK_SIZE: tl.constexpr, D: tl.constexpr,
    ):
        """One program per (sequence, head): attention of one query over paged K/V with an online softmax (§9).

        Args:
            q_ptr, k_ptr, v_ptr, out_ptr: ``q, out: (N, H, D)``; ``k, v: (num_blocks, BLOCK_SIZE, H, D)``.
            bt_ptr: ``(N, max_blocks)`` int32 block tables; ``ctx_ptr``: ``(N,)`` int32 context lengths.
            scale: ``1 / sqrt(D)``.
            stride_qn, stride_qh, stride_kb, stride_ks, stride_kh, stride_on, stride_oh, stride_btn: element strides of ``q`` (dims 0, 1), the cache (dims 0, 1, 2), ``out`` (dims 0, 1) and the block table (dim 0).
            max_blocks: the block-table width (unused: the row stride is ``stride_btn``).
            BLOCK_SIZE, D: compile-time constants (powers of two).
        Returns:
            nothing; writes ``out[n, h, :] = softmax(q·Kᵀ · scale) V`` over the first ``ctx`` positions.
        Steps:
            1. ``n, h = program_id(0), program_id(1)``; load ``q`` ``(D,)`` as fp32 and ``ctx``; ``num_blocks = (ctx + BLOCK_SIZE - 1) // BLOCK_SIZE``.
            2. Init ``m = -inf``, ``l = 0``, ``acc = zeros(D)``.
            3. For each block ``b``: ``blk = bt[n, b]``; pointer tile ``blk*stride_kb + h*stride_kh + s_off[:, None]*stride_ks + d_off[None, :]``; ``valid = b*BLOCK_SIZE + s_off < ctx``; load K and V ``(BLOCK_SIZE, D)`` with ``mask=valid[:, None], other=0``.
            4. ``s = sum(k * q[None, :], 1) * scale``; ``s = where(valid, s, -inf)``.
            5. ``m_new = max(m, max(s))``; ``alpha = exp(m - m_new)``; ``p = exp(s - m_new)``; ``l = l*alpha + sum(p)``; ``acc = acc*alpha + sum(p[:, None]*v, 0)``; ``m = m_new``.
            6. Store ``acc / l`` to ``out[n, h]`` in the output dtype.
        Pitfalls:
            Mask invalid rows to ``-inf`` *before* the max, and load them as 0 so they cannot be NaN;
            ``test_triton_decode_kernel_matches_naive`` ends contexts at 1, a block boundary, mid-block and one short of a boundary.
        """
        n = tl.program_id(0)
        h = tl.program_id(1)
        d_off = tl.arange(0, D)
        s_off = tl.arange(0, BLOCK_SIZE)

        q = tl.load(q_ptr + n * stride_qn + h * stride_qh + d_off).to(tl.float32)  # (D,)
        ctx = tl.load(ctx_ptr + n)
        num_blocks = (ctx + BLOCK_SIZE - 1) // BLOCK_SIZE

        m = -float("inf")
        l = 0.0  # noqa: E741  (FlashAttention notation: m = running max, l = running sum)
        acc = tl.zeros([D], dtype=tl.float32)
        for b in range(0, num_blocks):
            blk = tl.load(bt_ptr + n * stride_btn + b).to(tl.int64)
            base = blk * stride_kb + h * stride_kh
            ptrs = base + s_off[:, None] * stride_ks + d_off[None, :]
            valid = (b * BLOCK_SIZE + s_off) < ctx
            k = tl.load(k_ptr + ptrs, mask=valid[:, None], other=0.0).to(tl.float32)  # (BS, D)
            v = tl.load(v_ptr + ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
            s = tl.sum(k * q[None, :], axis=1) * scale  # (BS,)
            s = tl.where(valid, s, -float("inf"))
            m_new = tl.maximum(m, tl.max(s, axis=0))
            alpha = tl.exp(m - m_new)
            p = tl.exp(s - m_new)
            l = l * alpha + tl.sum(p, axis=0)  # noqa: E741
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m = m_new
        out = acc / l
        tl.store(out_ptr + n * stride_on + h * stride_oh + d_off, out.to(out_ptr.dtype.element_ty))


def paged_decode_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                           block_tables: torch.Tensor, context_lens: torch.Tensor) -> torch.Tensor:
    """Launch :func:`_paged_decode_attn_kernel` over an ``(N, H)`` grid (§9).

    Args:
        q: ``(N, H, d)`` one query per sequence.
        k_cache, v_cache: ``(num_blocks, block_size, H, d)`` one layer of the pool.
        block_tables: ``(N, max_blocks)`` int32 (padding entries may hold anything).
        context_lens: ``(N,)`` int32.
    Returns:
        ``(N, H, d)`` attention output in ``q``'s dtype.
    Steps:
        1. ``assert HAS_TRITON``; read ``n, h, d = q.shape`` and ``bs = k_cache.shape[1]``; ``out = empty_like(q)``; return it if ``n == 0``.
        2. Launch with ``grid = (n, h)``, ``scale = 1/sqrt(d)``, the strides of ``q`` (dims 0, 1), ``k_cache`` (dims 0, 1, 2), ``out`` (dims 0, 1) and ``block_tables`` (dim 0), ``block_tables.shape[1]``, ``BLOCK_SIZE=bs``, ``D=d``.
        3. Return ``out``.
    """
    assert HAS_TRITON, "triton not available"
    n, h, d = q.shape
    num_blocks, bs, _, _ = k_cache.shape
    out = torch.empty_like(q)
    if n == 0:
        return out
    grid = (n, h)
    _paged_decode_attn_kernel[grid](
        q, k_cache, v_cache, out, block_tables, context_lens,
        1.0 / math.sqrt(d),
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        out.stride(0), out.stride(1),
        block_tables.stride(0),
        block_tables.shape[1],
        BLOCK_SIZE=bs, D=d,
    )
    return out


# --------------------------------------------------------------------------- #
# §13  Triton FlashAttention-style prefill kernel over paged KV (many queries)
# --------------------------------------------------------------------------- #

if HAS_TRITON:

    @triton.jit
    def _paged_prefill_attn_kernel(
        q_ptr, k_ptr, v_ptr, out_ptr, bt_ptr, ctx_ptr, past_ptr, qstart_ptr,
        scale,
        stride_qn, stride_qh,
        stride_kb, stride_ks, stride_kh,
        stride_on, stride_oh,
        stride_btn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_SIZE: tl.constexpr,
        D: tl.constexpr, D_PAD: tl.constexpr,
    ):
        """One program per (sequence, tile of BLOCK_M queries, head): FlashAttention over paged K/V (§13).

        Args:
            q_ptr, out_ptr: ``(T_total, H, D)`` flattened queries / outputs of every sequence.
            k_ptr, v_ptr: ``(num_blocks, BLOCK_SIZE, H, D)``.
            bt_ptr: ``(N, max_blocks)`` int32; ``ctx_ptr``: ``(N,)`` context lengths; ``past_ptr``: ``(N,)`` positions of each sequence's first query; ``qstart_ptr``: ``(N + 1,)`` cumulative query offsets.
            scale: ``1 / sqrt(D)``.
            stride_qn, stride_qh, stride_kb, stride_ks, stride_kh, stride_on, stride_oh, stride_btn: element strides as in :func:`_paged_decode_attn_kernel`.
            BLOCK_M, BLOCK_N, BLOCK_SIZE, D, D_PAD: constexpr tile sizes; ``BLOCK_N >= BLOCK_SIZE`` and ``D_PAD >= max(16, D)`` are powers of two so ``tl.dot`` gets 16-aligned shapes.
        Returns:
            nothing; writes the causal attention output of the tile's valid rows.
        Steps:
            1. Read ``q_start, q_end, past, ctx``; ``n_q = q_end - q_start``; ``m_off = mb*BLOCK_M + arange(BLOCK_M)``; ``q_valid = m_off < n_q``; load the ``(BLOCK_M, D_PAD)`` query tile with mask ``q_valid & (d_off < D)``; ``q_pos = past + m_off``.
            2. ``k_end = past + min(n_q, (mb + 1)*BLOCK_M)`` (last key any row of the tile may see); ``num_kv_blocks = (k_end + BLOCK_SIZE - 1) // BLOCK_SIZE``.
            3. Init ``m_i = -inf (BLOCK_M,)``, ``l_i = 0``, ``acc = zeros(BLOCK_M, D_PAD)``.
            4. Per block ``b``: ``blk = bt[n, b]``; ``k_pos = b*BLOCK_SIZE + s_off``; ``kv_valid = (k_pos < ctx) & (s_off < BLOCK_SIZE)``; load K, V ``(BLOCK_N, D_PAD)`` with mask ``kv_valid[:, None] & d_in[None, :]``.
            5. ``s = dot(q, trans(k), input_precision="ieee") * scale``; ``allowed = (k_pos[None, :] <= q_pos[:, None]) & kv_valid[None, :]``; ``s = where(allowed, s, -inf)``.
            6. ``m_new = max(m_i, max(s, 1))``; ``alpha = exp(m_i - m_new)``; ``p = exp(s - m_new[:, None])``; ``l_i = l_i*alpha + sum(p, 1)``; ``acc = acc*alpha[:, None] + dot(p, v, input_precision="ieee")``; ``m_i = m_new``.
            7. Store ``acc / l_i[:, None]`` with mask ``q_valid[:, None] & d_in[None, :]``.
        Pitfalls:
            ``input_precision="ieee"`` on both dots or TF32 rounding breaks exactness
            (``test_triton_prefill_kernel_matches_naive`` compares at 1e-5). Rows past ``n_q`` have
            every key masked; their ``l_i`` is 0 and they are never stored.
        """
        n = tl.program_id(0)
        mb = tl.program_id(1)
        h = tl.program_id(2)
        d_off = tl.arange(0, D_PAD)
        d_in = d_off < D
        s_off = tl.arange(0, BLOCK_N)
        s_in = s_off < BLOCK_SIZE
        m_off = mb * BLOCK_M + tl.arange(0, BLOCK_M)

        q_start = tl.load(qstart_ptr + n)
        q_end = tl.load(qstart_ptr + n + 1)
        n_q = q_end - q_start
        past = tl.load(past_ptr + n)
        ctx = tl.load(ctx_ptr + n)

        q_valid = m_off < n_q
        q_rows = q_start + m_off
        q = tl.load(q_ptr + q_rows[:, None] * stride_qn + h * stride_qh + d_off[None, :],
                    mask=q_valid[:, None] & d_in[None, :], other=0.0).to(tl.float32)  # (BLOCK_M, D_PAD)
        q_pos = past + m_off

        # Last key any query in this tile may attend to (exclusive) → KV blocks to visit.
        k_end = past + tl.minimum(n_q, (mb + 1) * BLOCK_M)
        num_kv_blocks = (k_end + BLOCK_SIZE - 1) // BLOCK_SIZE

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D_PAD], dtype=tl.float32)
        for b in range(0, num_kv_blocks):
            blk = tl.load(bt_ptr + n * stride_btn + b).to(tl.int64)
            k_pos = b * BLOCK_SIZE + s_off
            kv_valid = (k_pos < ctx) & s_in
            ptrs = blk * stride_kb + s_off[:, None] * stride_ks + h * stride_kh + d_off[None, :]
            ld_mask = kv_valid[:, None] & d_in[None, :]
            k = tl.load(k_ptr + ptrs, mask=ld_mask, other=0.0).to(tl.float32)  # (BLOCK_N, D_PAD)
            v = tl.load(v_ptr + ptrs, mask=ld_mask, other=0.0).to(tl.float32)
            s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale          # (BLOCK_M, BLOCK_N)
            allowed = (k_pos[None, :] <= q_pos[:, None]) & kv_valid[None, :]
            s = tl.where(allowed, s, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
            m_i = m_new
        out = acc / l_i[:, None]
        tl.store(out_ptr + q_rows[:, None] * stride_on + h * stride_oh + d_off[None, :],
                 out.to(out_ptr.dtype.element_ty), mask=q_valid[:, None] & d_in[None, :])


def paged_prefill_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                            block_tables: torch.Tensor, context_lens: torch.Tensor,
                            past_lens: torch.Tensor, query_start_locs: torch.Tensor,
                            max_query_len: int, block_m: int = 16) -> torch.Tensor:
    """Launch :func:`_paged_prefill_attn_kernel` for a flattened batch of variable-length query chunks (§13).

    Args:
        q: ``(T_total, H, d)`` every sequence's new queries back to back.
        k_cache, v_cache: ``(num_blocks, block_size, H, d)``.
        block_tables: ``(N, max_blocks)`` int32; ``context_lens``: ``(N,)`` = ``past + num_new``.
        past_lens: ``(N,)`` int32, each sequence's ``num_computed_tokens``.
        query_start_locs: ``(N + 1,)`` int32 cumulative offsets (``q[qs[i]:qs[i+1]]`` is sequence ``i``).
        max_query_len: the largest chunk, which sets the number of query tiles.
        block_m: queries per tile (16).
    Returns:
        ``(T_total, H, d)``.
    Steps:
        1. ``assert HAS_TRITON``; ``t, h, d = q.shape``; ``bs = k_cache.shape[1]``; ``out = empty_like(q)``; return it if ``t == 0``.
        2. ``grid = (N, cdiv(max_query_len, block_m), h)``; ``d_pad = max(16, next_power_of_2(d))``; ``block_n = max(16, bs)``.
        3. Launch with the pointers, ``1/sqrt(d)``, the strides, and ``BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_SIZE=bs, D=d, D_PAD=d_pad``.
        4. Return ``out``.
    """
    assert HAS_TRITON, "triton not available"
    t, h, d = q.shape
    _, bs, _, _ = k_cache.shape
    out = torch.empty_like(q)
    n = block_tables.shape[0]
    if t == 0:
        return out
    grid = (n, triton.cdiv(max_query_len, block_m), h)
    d_pad = max(16, triton.next_power_of_2(d))   # tl.dot needs every dim ≥ 16
    block_n = max(16, bs)
    _paged_prefill_attn_kernel[grid](
        q, k_cache, v_cache, out, block_tables, context_lens, past_lens, query_start_locs,
        1.0 / math.sqrt(d),
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        out.stride(0), out.stride(1),
        block_tables.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_SIZE=bs, D=d, D_PAD=d_pad,
    )
    return out


# --------------------------------------------------------------------------- #
# §3 (+ §9, §10, §12, §13)  Model runner
# --------------------------------------------------------------------------- #


@dataclass
class EngineConfig:
    block_size: int = 16
    num_blocks: int = 256
    max_num_seqs: int = 8
    max_tokens_per_step: int = 512     # §4 token budget (chunked prefill when < prompt)
    enable_prefix_caching: bool = True  # §6
    ngram_speculative: int = 0          # §7: k n-gram draft tokens per step (0 = off); §14 makes it work when sampling
    ngram_n: int = 2
    draft_model: object | None = None   # §14: a smaller TransformerLM used as the proposer (overrides ngram)
    draft_k: int = 4
    attn_backend: str = "naive"         # §9/§13: "naive" | "triton" (fused decode + prefill kernels)
    use_cuda_graphs: bool = False       # §10: requires attn_backend == "triton"
    cuda_graph_batch_sizes: tuple[int, ...] = (1, 2, 4, 8)
    kv_dtype: torch.dtype | None = None  # §11: torch.float8_e4m3fn
    tp_group: object | None = None      # §12: torch.distributed group (model must be pre-sharded)
    seed: int | None = None


class ModelRunner:
    """Executes one :class:`ScheduledBatch` over a flattened token tensor.

    Spec for ``run(batch)`` → list of ``(num_scheduled[i], V)`` logits, one per sequence:
      1. Build flat inputs by concatenating each sequence's scheduled tokens:
         ``tokens (T,)``, ``positions (T,)`` (absolute, starting at
         ``num_computed_tokens``), ``slot_mapping (T,)`` with
         ``slot = block_table[pos // bs] * bs + pos % bs``.
      2. ``x = token_embeddings(tokens)``; for every layer: ``h = ln1(x)``; project
         ``q, k, v`` and split heads to ``(T, H, d)``; RoPE on q and k using
         ``positions``; ``pool.write(layer, k, v, slot_mapping)`` **before** attention
         (so the new tokens attend to themselves through the cache like everything
         else); attention; merge heads; ``output_proj``; §12 all-reduce; residual;
         ``ffn(ln2(x))``; §12 all-reduce; residual.
      3. Attention, naive backend: per sequence ``i``, ``gather`` K/V for
         ``context_len = num_computed + num_scheduled``, mask
         ``(n_i, context_len)`` = ``tril(diagonal=num_computed)``, scaled dot product.
         Triton backend: when ``batch.is_decode_only`` call :func:`paged_decode_attention`
         (§9), otherwise :func:`paged_prefill_attention` (§13), both on tensorised
         block tables (``build_decode_tensors`` / ``build_prefill_tensors``).
      4. ``ln_final``, ``lm_head`` → ``(T, V)``; split back per sequence.
    """

    def __init__(self, model, pool: KVPool, cfg: EngineConfig) -> None:
        self.model = model
        self.pool = pool
        self.cfg = cfg
        self.device = pool.device
        attn0 = model.layers[0].attn
        self.num_heads = attn0.num_heads
        self.d_head = pool.d_head
        self.rope = attn0.rope
        self.tp_group = cfg.tp_group
        for layer in model.layers:
            assert not getattr(layer, "post_norm", False), "engine supports pre-norm blocks only"
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor]]] = {}
        self.max_blocks_per_seq = math.ceil(self._max_model_len() / pool.block_size)

    def _max_model_len(self) -> int:
        return getattr(self.model, "context_length", None) or self.rope.cos_cached.shape[0]

    # -- flat input construction -------------------------------------------- #
    def build_inputs(self, batch: ScheduledBatch) -> dict[str, torch.Tensor]:
        """Flatten a batch into the three ``(T_total,)`` tensors the forward needs (§3).

        Args:
            batch: ``seqs`` and ``num_scheduled``; sequence ``i`` contributes ``token_ids[c : c + n_i]`` with ``c = num_computed_tokens``.
        Returns:
            ``{"tokens", "positions", "slot_mapping"}``, each ``(T_total,)`` long on ``self.device``;
            ``positions`` are absolute (``c, c+1, …``) and ``slot = block_table[p // bs] * bs + p % bs``.
        Steps:
            1. For each ``(seq, n)`` and each ``p`` in ``range(c, c + n)``: append ``seq.token_ids[p]``, ``p`` and the slot of ``p``.
            2. Convert the three lists to long tensors on ``self.device`` and return the dict.
        Pitfalls:
            ``test_runner_prefill_logits_match_full_forward`` checks all three lists exactly, including
            slots through a block table that is not ``[0, 1, 2, …]``.
        """
        bs = self.pool.block_size
        toks, poss, slots = [], [], []
        for seq, n in zip(batch.seqs, batch.num_scheduled):
            start = seq.num_computed_tokens
            for p in range(start, start + n):
                toks.append(seq.token_ids[p])
                poss.append(p)
                slots.append(seq.block_table[p // bs] * bs + p % bs)
        dev = self.device
        return {
            "tokens": torch.tensor(toks, device=dev, dtype=torch.long),
            "positions": torch.tensor(poss, device=dev, dtype=torch.long),
            "slot_mapping": torch.tensor(slots, device=dev, dtype=torch.long),
        }

    def build_decode_tensors(self, batch: ScheduledBatch, pad_to: int | None = None) -> dict[str, torch.Tensor]:
        """Padded ``block_tables (N, max_blocks) int32`` and ``context_lens (N,) int32``.
        Padding rows (``pad_to > N``) point at the scratch block with context 1."""
        n = len(batch.seqs)
        n_pad = pad_to or n
        bt = torch.full((n_pad, self.max_blocks_per_seq), self.pool.scratch_block, dtype=torch.int32)
        ctx = torch.ones(n_pad, dtype=torch.int32)
        for i, seq in enumerate(batch.seqs):
            bt[i, :len(seq.block_table)] = torch.tensor(seq.block_table, dtype=torch.int32)
            ctx[i] = seq.num_computed_tokens + batch.num_scheduled[i]
        return {"kind": "decode", "block_tables": bt.to(self.device), "context_lens": ctx.to(self.device)}

    def build_prefill_tensors(self, batch: ScheduledBatch) -> dict[str, torch.Tensor]:
        """Metadata for the §13 kernel: padded ``block_tables``, ``context_lens``,
        ``past_lens`` (= num_computed), ``query_start_locs`` (N+1 cumulative), ``max_query_len``."""
        dec = self.build_decode_tensors(batch)
        past = torch.tensor([s.num_computed_tokens for s in batch.seqs], dtype=torch.int32)
        qs = torch.zeros(len(batch.seqs) + 1, dtype=torch.int32)
        qs[1:] = torch.cumsum(torch.tensor(batch.num_scheduled, dtype=torch.int32), 0)
        return {**dec, "kind": "prefill", "past_lens": past.to(self.device),
                "query_start_locs": qs.to(self.device), "max_query_len": max(batch.num_scheduled)}

    # -- attention backends --------------------------------------------------- #
    def _attn_naive(self, layer: int, q: torch.Tensor, batch: ScheduledBatch) -> torch.Tensor:
        """Reference attention over the pool: gather each sequence's K/V, mask, softmax, in a Python loop (§3).

        Args:
            layer: layer index.
            q: ``(T_total, H, d_head)`` queries of the flat batch (RoPE applied), in batch order.
            batch: the :class:`ScheduledBatch` (for ``num_computed_tokens`` and block tables).
        Returns:
            ``(T_total, H, d_head)`` attention output, same order as ``q``.
        Steps:
            1. ``off = 0``; for each ``(seq, n)``: ``past = seq.num_computed_tokens``, ``ctx = past + n``.
            2. ``k, v = pool.gather(layer, seq.block_table, ctx)`` ``(ctx, H, d)``; ``qi = q[off:off + n]``.
            3. ``scores = einsum("qhd,khd->hqk", qi, k) / sqrt(d_head)``; ``mask = ones(n, ctx, bool).tril_(diagonal=past)``; fill ``~mask`` with ``-inf``; softmax over keys.
            4. ``out_i = einsum("hqk,khd->qhd", p, v)``; append; ``off += n``.
            5. Return ``cat(outs, 0)``.
        Pitfalls:
            The mask is rectangular: query ``i`` sits at absolute position ``past + i`` and may see keys
            ``0 … past + i`` (``test_runner_mixed_batch_matches_full_forward`` mixes a 1-token decode row
            with a mid-prompt chunk).
        """
        outs = []
        off = 0
        for seq, n in zip(batch.seqs, batch.num_scheduled):
            past = seq.num_computed_tokens
            ctx = past + n
            k, v = self.pool.gather(layer, seq.block_table, ctx)  # (ctx, H, d)
            qi = q[off:off + n]                                    # (n, H, d)
            scores = torch.einsum("qhd,khd->hqk", qi, k) / math.sqrt(self.d_head)
            mask = torch.ones(n, ctx, dtype=torch.bool, device=q.device).tril_(diagonal=past)
            scores = scores.masked_fill(~mask, float("-inf"))
            p = torch.softmax(scores, dim=-1)
            outs.append(torch.einsum("hqk,khd->qhd", p, v))
            off += n
        return torch.cat(outs, dim=0)

    def _attn_triton(self, layer: int, q: torch.Tensor, meta: dict) -> torch.Tensor:
        """Dispatch to the fused kernels: decode (§9) when every sequence has one query, else prefill (§13).

        Args:
            layer: layer index.
            q: ``(T_total, H, d_head)`` contiguous queries.
            meta: from ``build_decode_tensors`` (``kind == "decode"``: ``block_tables``, ``context_lens``) or ``build_prefill_tensors`` (``kind == "prefill"``: plus ``past_lens``, ``query_start_locs``, ``max_query_len``).
        Returns:
            ``(T_total, H, d_head)``.
        Steps:
            1. ``k_cache, v_cache = pool.k[layer], pool.v[layer]``.
            2. If ``meta["kind"] == "decode"`` return ``paged_decode_attention(q, k_cache, v_cache, meta["block_tables"], meta["context_lens"])``.
            3. Else return ``paged_prefill_attention(q, k_cache, v_cache, block_tables, context_lens, past_lens, query_start_locs, max_query_len)``.
        """
        k_cache, v_cache = self.pool.k[layer], self.pool.v[layer]
        if meta["kind"] == "decode":
            return paged_decode_attention(q, k_cache, v_cache, meta["block_tables"], meta["context_lens"])
        return paged_prefill_attention(q, k_cache, v_cache, meta["block_tables"], meta["context_lens"],
                                       meta["past_lens"], meta["query_start_locs"], meta["max_query_len"])

    # -- forward ------------------------------------------------------------ #
    def _all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_group is not None:
            torch.distributed.all_reduce(x, group=self.tp_group)
        return x

    def _forward_flat(self, inp: dict[str, torch.Tensor], batch: ScheduledBatch | None,
                      meta: dict | None) -> torch.Tensor:
        """The engine's own Transformer forward over a flat token tensor, writing K/V to the pool before attention (§3).

        Args:
            inp: ``tokens``, ``positions``, ``slot_mapping`` each ``(T_total,)`` (from :meth:`build_inputs` or the static graph buffers).
            batch: the :class:`ScheduledBatch` for naive attention, or ``None``.
            meta: fused-kernel metadata for :meth:`_attn_triton`, or ``None``. Exactly one of ``batch`` / ``meta`` is set.
        Returns:
            ``(T_total, V)`` logits.
        Steps:
            1. ``x = model.token_embeddings(tokens)`` ``(T, d_model)``.
            2. Per layer: ``h = ln1(x)``; ``q, k, v = rearrange(proj(h), "t (h d) -> t h d", h=num_heads)`` for ``q_proj`` / ``k_proj`` / ``v_proj``.
            3. If the model has RoPE: ``q = rope(q.transpose(0, 1), positions).transpose(0, 1)`` and the same for ``k`` (RoPE wants ``(..., seq, d)`` with the sequence axis second to last).
            4. ``pool.write(layer, k, v, slot_mapping)`` **before** attention.
            5. ``o = _attn_triton(layer, q.contiguous(), meta)`` if ``meta`` is given, else ``_attn_naive(layer, q, batch)``.
            6. ``o = output_proj(rearrange(o, "t h d -> t (h d)"))``; ``x = x + _all_reduce(o)``; ``x = x + _all_reduce(ffn(ln2(x)))``.
            7. Return ``lm_head(ln_final(x))``.
        Pitfalls:
            Writing first makes prefill and decode one code path (the new tokens attend to themselves
            through the pool); ``test_runner_prefill_logits_match_full_forward`` compares against the
            model's own forward at 1e-5, so keep the base model's operation order.
        """
        m = self.model
        x = m.token_embeddings(inp["tokens"])  # (T, d_model)
        positions = inp["positions"]
        for li, layer in enumerate(m.layers):
            h = layer.ln1(x)
            a = layer.attn
            q = rearrange(a.q_proj(h), "t (h d) -> t h d", h=self.num_heads)
            k = rearrange(a.k_proj(h), "t (h d) -> t h d", h=self.num_heads)
            v = rearrange(a.v_proj(h), "t (h d) -> t h d", h=self.num_heads)
            if self.rope is not None:
                # rope expects (..., seq, d) with positions (seq,): move heads in front.
                q = self.rope(q.transpose(0, 1), positions).transpose(0, 1)
                k = self.rope(k.transpose(0, 1), positions).transpose(0, 1)
            self.pool.write(li, k, v, inp["slot_mapping"])
            if meta is not None:
                o = self._attn_triton(li, q.contiguous(), meta)
            else:
                o = self._attn_naive(li, q, batch)
            o = a.output_proj(rearrange(o, "t h d -> t (h d)"))
            x = x + self._all_reduce(o)
            x = x + self._all_reduce(layer.ffn(layer.ln2(x)))
        return m.lm_head(m.ln_final(x))  # (T, V)

    @torch.no_grad()
    def run(self, batch: ScheduledBatch) -> list[torch.Tensor]:
        if not batch.seqs:
            return []
        if self.cfg.attn_backend != "triton":
            logits = self._forward_flat(self.build_inputs(batch), batch, None)
        elif batch.is_decode_only:
            if self.cfg.use_cuda_graphs:
                logits = self._run_graph(batch)
            else:
                logits = self._forward_flat(self.build_inputs(batch), None, self.build_decode_tensors(batch))
        else:
            logits = self._forward_flat(self.build_inputs(batch), None, self.build_prefill_tensors(batch))
        return list(torch.split(logits, batch.num_scheduled, dim=0))

    # -- §10 CUDA graphs ------------------------------------------------------ #
    def capture_graphs(self) -> None:
        """Record one CUDA graph of the decode step per batch size in ``cfg.cuda_graph_batch_sizes`` (§10).

        Args:
            none (uses ``cfg``, ``pool``, ``max_blocks_per_seq``).
        Returns:
            ``None``; fills ``self.graphs[n] = (graph, static_buffers)`` where the buffers hold
            ``tokens, positions, slot_mapping (n,)``, ``block_tables (n, max_blocks)``, ``context_lens (n,)`` and ``logits (n, V)``.
        Steps:
            1. ``assert cfg.attn_backend == "triton"``; ``scratch_slot = pool.scratch_block * block_size``.
            2. Per ``n``: allocate the static buffers on the device with padding defaults (token 0, position 0, slot ``scratch_slot``, block table full of ``scratch_block``, context 1).
            3. Build ``inp`` (tokens / positions / slot_mapping) and ``dec = {"kind": "decode", block_tables, context_lens}`` from those buffers.
            4. Warm up: on a side stream that waits on the current one, run ``_forward_flat(inp, None, dec)`` twice under ``no_grad`` (Triton compiles lazily), then make the current stream wait for it.
            5. ``g = torch.cuda.CUDAGraph()``; inside ``torch.cuda.graph(g)`` run ``_forward_flat`` once and keep its output as ``static["logits"]``.
            6. ``self.graphs[n] = (g, static)``.
        Pitfalls:
            Everything the kernels read must be one of the static buffers; padding rows attend over
            context 1 of the scratch block so they never touch real memory
            (``test_cuda_graph_decode_matches_eager`` pads 3 sequences to the size-4 graph).
        """
        assert self.cfg.attn_backend == "triton"
        dev = self.device
        scratch_slot = self.pool.scratch_block * self.pool.block_size
        for n in self.cfg.cuda_graph_batch_sizes:
            static = {
                "tokens": torch.zeros(n, dtype=torch.long, device=dev),
                "positions": torch.zeros(n, dtype=torch.long, device=dev),
                "slot_mapping": torch.full((n,), scratch_slot, dtype=torch.long, device=dev),
                "block_tables": torch.full((n, self.max_blocks_per_seq), self.pool.scratch_block,
                                           dtype=torch.int32, device=dev),
                "context_lens": torch.ones(n, dtype=torch.int32, device=dev),
            }
            inp = {k: static[k] for k in ("tokens", "positions", "slot_mapping")}
            dec = {"kind": "decode", **{k: static[k] for k in ("block_tables", "context_lens")}}
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(2):
                    self._forward_flat(inp, None, dec)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                static["logits"] = self._forward_flat(inp, None, dec)
            self.graphs[n] = (g, static)

    def _run_graph(self, batch: ScheduledBatch) -> torch.Tensor:
        """Replay the smallest captured graph that fits the batch, or fall back to eager (§10).

        Args:
            batch: a decode-only :class:`ScheduledBatch` with ``N`` sequences.
        Returns:
            ``(N, V)`` logits (a clone of the first ``N`` rows of the graph's static output).
        Steps:
            1. ``sizes = [b for b in graphs if b >= N]``; if empty, run ``_forward_flat(build_inputs(batch), None, build_decode_tensors(batch))`` eagerly and return it.
            2. ``n_pad = min(sizes)``; ``g, static = graphs[n_pad]``; ``inp = build_inputs(batch)``; ``dec = build_decode_tensors(batch, pad_to=n_pad)``.
            3. Reset the padding defaults (``tokens.zero_()``, ``positions.zero_()``, ``slot_mapping.fill_(scratch_slot)``) and ``copy_`` the real rows into ``[:N]``; ``copy_`` ``block_tables`` and ``context_lens`` whole.
            4. ``g.replay()``; return ``static["logits"][:N].clone()``.
        Pitfalls:
            Copy into the static buffers with ``copy_``; rebinding the dict entry to a new tensor
            silently leaves the graph reading the old one. Clone the output before the next replay overwrites it.
        """
        n = len(batch.seqs)
        sizes = [b for b in self.graphs if b >= n]
        if not sizes:  # larger than any captured size: eager
            inp = self.build_inputs(batch)
            return self._forward_flat(inp, None, self.build_decode_tensors(batch))
        n_pad = min(sizes)
        g, static = self.graphs[n_pad]
        inp = self.build_inputs(batch)
        dec = self.build_decode_tensors(batch, pad_to=n_pad)
        scratch_slot = self.pool.scratch_block * self.pool.block_size
        static["tokens"].zero_()
        static["positions"].zero_()
        static["slot_mapping"].fill_(scratch_slot)
        static["tokens"][:n].copy_(inp["tokens"])
        static["positions"][:n].copy_(inp["positions"])
        static["slot_mapping"][:n].copy_(inp["slot_mapping"])
        static["block_tables"].copy_(dec["block_tables"])
        static["context_lens"].copy_(dec["context_lens"])
        g.replay()
        return static["logits"][:n].clone()


# --------------------------------------------------------------------------- #
# §12  Tensor parallel: shard a TransformerLM across ranks
# --------------------------------------------------------------------------- #


def shard_model_for_tp(model, rank: int, world_size: int):
    """Return a deep copy of ``model`` holding only rank ``rank``'s slice (Megatron-style tensor parallelism, §12).

    Attention splits by heads (``q/k/v_proj`` keep rows, column-parallel; ``output_proj`` keeps the
    matching columns, row-parallel); the FFN splits ``d_ff`` the same way (``w1``, ``w3`` rows; ``w2``
    columns). Embeddings, norms and ``lm_head`` are replicated; the runner all-reduces after
    ``output_proj`` and after ``w2``.

    Args:
        model: an unsharded ``TransformerLM`` (any device).
        rank: this rank's index in ``[0, world_size)``.
        world_size: the tensor-parallel degree; must divide ``num_heads`` and ``d_ff``.
    Returns:
        a new model whose every ``layer.attn.num_heads`` is ``H / world_size`` and whose ``ffn.w1.weight`` has ``d_ff / world_size`` rows.
    Steps:
        1. ``m = copy.deepcopy(model)``; per layer read ``H``, ``d_model = q_proj.weight.shape[1]``, ``d_head = d_model // H``, ``h_loc = H // world_size``.
        2. ``rows = slice(rank*h_loc*d_head, (rank+1)*h_loc*d_head)``; for ``q_proj, k_proj, v_proj`` replace ``weight`` with ``Parameter(weight[rows].clone())`` and set ``out_features``.
        3. ``output_proj.weight = Parameter(weight[:, rows].clone())``, set ``in_features``; ``attn.num_heads = h_loc``.
        4. ``f_loc = d_ff // world_size``; ``frows = slice(rank*f_loc, (rank+1)*f_loc)``; ``w1.weight, w3.weight = weight[frows]``; ``w2.weight = weight[:, frows]`` (all cloned Parameters).
        5. Return ``m``.
    Pitfalls:
        Slice heads as contiguous row blocks so that each rank's K/V cache is its own heads;
        ``test_tensor_parallel_matches_single_gpu`` checks ``num_heads == H/2`` and ``w1`` rows ``== d_ff/2``
        and compares outputs with the unsharded model.
    """
    m = copy.deepcopy(model)
    for layer in m.layers:
        a = layer.attn
        H, d_model = a.num_heads, a.q_proj.weight.shape[1]
        assert H % world_size == 0, "num_heads must divide by tp size"
        d_head = d_model // H
        h_loc = H // world_size
        rows = slice(rank * h_loc * d_head, (rank + 1) * h_loc * d_head)
        for proj in (a.q_proj, a.k_proj, a.v_proj):
            proj.weight = torch.nn.Parameter(proj.weight[rows].clone())
            proj.out_features = h_loc * d_head
        a.output_proj.weight = torch.nn.Parameter(a.output_proj.weight[:, rows].clone())
        a.output_proj.in_features = h_loc * d_head
        a.num_heads = h_loc
        f = layer.ffn
        d_ff = f.w1.weight.shape[0]
        assert d_ff % world_size == 0
        f_loc = d_ff // world_size
        frows = slice(rank * f_loc, (rank + 1) * f_loc)
        f.w1.weight = torch.nn.Parameter(f.w1.weight[frows].clone())
        f.w3.weight = torch.nn.Parameter(f.w3.weight[frows].clone())
        f.w2.weight = torch.nn.Parameter(f.w2.weight[:, frows].clone())
    return m


# --------------------------------------------------------------------------- #
# §8  Radix tree prefix index (SGLang RadixAttention), standalone
# --------------------------------------------------------------------------- #


class RadixNode:
    def __init__(self) -> None:
        self.children: dict[int, RadixNode] = {}  # keyed by first token of the child's key
        self.parent: RadixNode | None = None
        self.key: list[int] = []     # tokens on the edge into this node
        self.value: list[int] = []   # one KV slot id per token in ``key``
        self.lock_ref = 0            # > 0 while a running request uses this path
        self.last_access = 0.0

    @property
    def evictable(self) -> bool:
        return self.lock_ref == 0 and not self.children

    def __lt__(self, other: RadixNode) -> bool:
        return self.last_access < other.last_access


class RadixCache:
    """Token-level prefix index. ``insert`` registers a sequence's KV slots; ``match_prefix``
    returns the slots of the longest cached prefix; ``evict`` frees LRU *leaves* only
    (so interior nodes, which other paths depend on, are never cut out from under them).

    Spec:
      * ``match_prefix(ids) -> (slots, last_node)``: walk from the root, following the
        child whose key starts with the next token, taking whole nodes while they match
        and *splitting* a node when the match ends inside it. Update ``last_access`` on
        the path.
      * ``insert(ids, slots) -> int``: same walk; returns how many leading tokens were
        already present (the caller frees those duplicate slots). Appends a new node for
        the remainder.
      * ``inc_lock(node)`` / ``dec_lock(node)``: ``lock_ref ±1`` on every node from
        ``node`` up to the root.
      * ``evict(num_tokens, free_fn)``: pop evictable leaves in LRU order, calling
        ``free_fn(slots)`` for each, deleting the leaf, until ``num_tokens`` slots were
        freed or nothing evictable remains. A parent that becomes a leaf is pushed too.
      * ``total_size`` / ``evictable_size``: tokens stored / tokens in unlocked subtrees.
    """

    def __init__(self) -> None:
        self.root = RadixNode()
        self.root.lock_ref = 1  # never evict the root
        self._clock = 0.0

    def _tick(self) -> float:
        self._clock += 1.0
        return self._clock

    @staticmethod
    def _common_prefix(a: list[int], b: list[int]) -> int:
        """Length of the common prefix of two token lists.

        Args:
            a: token id list.
            b: token id list.
        Returns:
            the largest ``i`` with ``a[:i] == b[:i]``.
        Steps:
            1. Walk ``zip(a, b)`` and count until the first mismatch.
        """
        i = 0
        for x, y in zip(a, b):
            if x != y:
                break
            i += 1
        return i

    def _split(self, node: RadixNode, at: int) -> RadixNode:
        """Split ``node`` after its first ``at`` tokens, inserting a new parent that holds that prefix.

        Args:
            node: a non-root node whose edge key is longer than ``at``.
            at: split point, ``0 < at < len(node.key)``.
        Returns:
            the new parent node (key ``node.key[:at]``), now the child of ``node.parent`` and the parent of ``node``.
        Steps:
            1. ``top = RadixNode()`` with ``key, value = node.key[:at], node.value[:at]``, ``parent = node.parent``, and ``lock_ref`` / ``last_access`` copied from ``node``.
            2. ``top.children = {node.key[at]: node}``; ``node.parent.children[top.key[0]] = top``.
            3. ``node.key, node.value = node.key[at:], node.value[at:]``; ``node.parent = top``.
            4. Return ``top``.
        Pitfalls:
            Copy ``lock_ref`` to the new parent, or a locked path becomes evictable in the middle.
        """
        top = RadixNode()
        top.key, top.value = node.key[:at], node.value[:at]
        top.parent = node.parent
        top.lock_ref = node.lock_ref
        top.last_access = node.last_access
        top.children = {node.key[at]: node}
        node.parent.children[top.key[0]] = top
        node.key, node.value = node.key[at:], node.value[at:]
        node.parent = top
        return top

    def match_prefix(self, ids: list[int]) -> tuple[list[int], RadixNode]:
        """Longest cached prefix of ``ids``: its KV slots and the node where the walk ended.

        Args:
            ids: token ids of a new request.
        Returns:
            ``(slots, last_node)``: one slot per matched token, in order, and the deepest node on the path (the root when nothing matched).
        Steps:
            1. ``node = root``, ``i = 0``, ``now = _tick()``.
            2. While ``i < len(ids)`` and ``ids[i]`` keys a child: ``n = _common_prefix(child.key, ids[i:])``; if ``n < len(child.key)`` the match ends inside the edge: ``child = _split(child, n)``.
            3. ``child.last_access = now``; extend ``slots`` with ``child.value``; ``node = child``; ``i += n``.
            4. Return ``(slots, node)``.
        Pitfalls:
            ``test_radix_insert_match_split``: matching ``[1, 2, 9]`` against a stored ``[1, 2, 3, 4]`` returns two slots *and* leaves the tree split at 2.
        """
        node, slots, i, now = self.root, [], 0, self._tick()
        while i < len(ids) and ids[i] in node.children:
            child = node.children[ids[i]]
            n = self._common_prefix(child.key, ids[i:])
            if n < len(child.key):
                child = self._split(child, n)
            child.last_access = now
            slots.extend(child.value)
            node = child
            i += n
        return slots, node

    def insert(self, ids: list[int], slots: list[int]) -> int:
        """Register a sequence's KV slots; returns how many leading tokens were already present.

        Args:
            ids: token ids, ``len(ids) == len(slots)``.
            slots: the KV slot of each token.
        Returns:
            the number ``i`` of leading tokens already in the tree (the caller frees ``slots[:i]``, which duplicate cached KV).
        Steps:
            1. Walk exactly as in :meth:`match_prefix` (splitting edges where the match ends inside them, touching ``last_access``), without collecting slots.
            2. If ``i < len(ids)``: make a leaf with ``key = ids[i:]``, ``value = slots[i:]``, ``parent = node``, ``last_access = now`` and register it under ``node.children[ids[i]]``.
            3. Return ``i``.
        Pitfalls:
            ``test_radix_insert_match_split`` expects ``insert([1, 2, 7, 8], …)`` after ``[1, 2, 3, 4]`` to return 2 and ``total_size`` to become 6, not 8.
        """
        assert len(ids) == len(slots)
        node, i, now = self.root, 0, self._tick()
        while i < len(ids) and ids[i] in node.children:
            child = node.children[ids[i]]
            n = self._common_prefix(child.key, ids[i:])
            if n < len(child.key):
                child = self._split(child, n)
            child.last_access = now
            node = child
            i += n
        if i < len(ids):
            leaf = RadixNode()
            leaf.key, leaf.value = ids[i:], slots[i:]
            leaf.parent, leaf.last_access = node, now
            node.children[ids[i]] = leaf
        return i

    def inc_lock(self, node: RadixNode) -> None:
        """Pin the path from ``node`` to the root while a running request uses it.

        Args:
            node: the ``last_node`` returned by :meth:`match_prefix`.
        Returns:
            ``None``.
        Steps:
            1. Walk ``node → parent → …`` up to the root (exclusive) and ``lock_ref += 1`` on each.
        """
        while node is not None and node is not self.root:
            node.lock_ref += 1
            node = node.parent

    def dec_lock(self, node: RadixNode) -> None:
        """Undo :meth:`inc_lock` when the request finishes.

        Args:
            node: the node that was locked.
        Returns:
            ``None``.
        Steps:
            1. Walk up to the root (exclusive) and ``lock_ref -= 1`` on each node.
        """
        while node is not None and node is not self.root:
            node.lock_ref -= 1
            node = node.parent

    def _leaves(self) -> list[RadixNode]:
        out, stack = [], [self.root]
        while stack:
            n = stack.pop()
            if n is not self.root and not n.children:
                out.append(n)
            stack.extend(n.children.values())
        return out

    def evict(self, num_tokens: int, free_fn) -> int:
        """Free least-recently-used unlocked *leaves* until ``num_tokens`` slots are released.

        Args:
            num_tokens: how many slots to free.
            free_fn: callback receiving the slot list of each evicted leaf.
        Returns:
            the number of slots actually freed (less than asked when nothing evictable remains).
        Steps:
            1. ``heap = [leaf for leaf in _leaves() if leaf.lock_ref == 0]``; ``heapify`` (nodes order by ``last_access`` via ``__lt__``).
            2. Pop the LRU leaf while the heap is non-empty and ``freed < num_tokens``; skip it if it became locked or acquired children.
            3. ``free_fn(leaf.value)``; ``freed += len(leaf.value)``; delete the leaf from ``parent.children``.
            4. If the parent is now a childless, unlocked non-root node, push it onto the heap.
            5. Return ``freed``.
        Pitfalls:
            Interior nodes are never cut out from under other paths; ``test_radix_evicts_lru_leaves_only_and_respects_locks``
            expects exactly the ``[7, 8]`` leaf and ``[9]`` to go while ``[1, 2, 3, 4]`` is locked.
        """
        heap = [n for n in self._leaves() if n.lock_ref == 0]
        heapq.heapify(heap)
        freed = 0
        while heap and freed < num_tokens:
            leaf = heapq.heappop(heap)
            if leaf.lock_ref > 0 or leaf.children:
                continue
            free_fn(leaf.value)
            freed += len(leaf.value)
            parent = leaf.parent
            del parent.children[leaf.key[0]]
            if parent is not self.root and not parent.children and parent.lock_ref == 0:
                heapq.heappush(heap, parent)
        return freed

    def _walk(self):
        stack = [self.root]
        while stack:
            n = stack.pop()
            yield n
            stack.extend(n.children.values())

    @property
    def total_size(self) -> int:
        return sum(len(n.value) for n in self._walk())

    @property
    def evictable_size(self) -> int:
        return sum(len(n.value) for n in self._walk() if n.lock_ref == 0)


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #


@dataclass
class EngineStats:
    num_steps: int = 0
    num_prefix_hit_tokens: int = 0
    num_prompt_tokens: int = 0
    num_preemptions: int = 0
    num_accepted_drafts: int = 0
    num_generated_tokens: int = 0


class LLMEngine:
    """Glue: ``add_request`` → queue; ``step()`` = schedule → run → postprocess.

    ``generate(prompts, params)`` is the offline convenience loop: add everything, step
    until the scheduler is idle, return ``output_ids`` per prompt in input order.
    """

    def __init__(self, model, cfg: EngineConfig) -> None:
        self.model = model.eval()
        self.cfg = cfg
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        attn0 = model.layers[0].attn
        num_heads = attn0.num_heads
        d_head = attn0.q_proj.weight.shape[0] // num_heads
        self.pool = KVPool(len(model.layers), cfg.num_blocks, cfg.block_size, num_heads, d_head,
                           device=device, dtype=dtype, kv_dtype=cfg.kv_dtype)
        self.bm = BlockManager(cfg.num_blocks, cfg.block_size, cfg.enable_prefix_caching)
        self.runner = ModelRunner(model, self.pool, cfg)
        max_len = self.runner._max_model_len()
        if cfg.draft_model is not None:
            proposer = DraftModelProposer(cfg.draft_model, cfg.draft_k)
        elif cfg.ngram_speculative > 0:
            proposer = NgramProposer(cfg.ngram_n, cfg.ngram_speculative)
        else:
            proposer = None
        self.scheduler = Scheduler(self.bm, cfg.max_num_seqs, cfg.max_tokens_per_step, max_len, proposer)
        self.generator = None
        if cfg.seed is not None:
            self.generator = torch.Generator(device=device).manual_seed(cfg.seed)
        self.scheduler.generator = self.generator
        if cfg.use_cuda_graphs:
            self.runner.capture_graphs()
        self.stats = EngineStats()
        self._requests: dict[int, Sequence] = {}
        self._next_id = 0

    def add_request(self, prompt_ids: list[int], params: SamplingParams | None = None) -> int:
        seq = Sequence(prompt_ids, params or SamplingParams(), seq_id=self._next_id)
        self._next_id += 1
        self.scheduler.add(seq)
        self._requests[seq.seq_id] = seq
        return seq.seq_id

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    def step(self) -> list[Sequence]:
        batch = self.scheduler.schedule()
        logits = self.runner.run(batch)
        finished = self.scheduler.postprocess(batch, logits, self.generator)
        self.stats.num_steps += 1
        return finished

    def generate(self, prompts: list[list[int]], params: SamplingParams | None = None) -> list[list[int]]:
        ids = [self.add_request(p, params) for p in prompts]
        while self.has_unfinished():
            self.step()
        for i in ids:
            s = self._requests[i]
            self.stats.num_prefix_hit_tokens += s.num_cached_tokens
            self.stats.num_prompt_tokens += s.num_prompt_tokens
            self.stats.num_accepted_drafts += s.num_accepted_drafts
        self.stats.num_preemptions = self.scheduler.num_preemptions
        return [self._requests[i].output_ids for i in ids]

    def get_request(self, seq_id: int) -> Sequence:
        return self._requests[seq_id]
