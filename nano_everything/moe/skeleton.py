"""Mixture-of-Experts on top of the base ``TransformerLM``.

SKELETON for ``modules/09_moe/README.md`` — fill in every ``raise NotImplementedError``.
The docstrings are the spec; ``modules/09_moe/test_moe.py`` is the grader:

    MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k router

Solution: ``moe/reference.py`` (resist peeking until a section passes).

The base model has a dense SwiGLU FFN
in every block; here that FFN becomes a *sparse* layer: ``num_experts`` SwiGLU experts,
a learned router that sends each token to its top-``k`` experts, and the machinery that
makes this trainable and fast:

  §1  Router + experts        top-k softmax gating (Switch / Mixtral), naive loop forward
  §2  Sorted dispatch         sort tokens by expert, contiguous expert slices, scatter back
  §3  Load balancing          Switch aux loss, router z-loss, capacity factor + token dropping
  §4  DeepSeekMoE             fine-grained experts, shared experts, aux-loss-free bias balancing
  §5  Sparse upcycling        init every expert from a dense checkpoint's FFN
  §6  Expert parallelism      all-to-all dispatch across GPUs (optional)
  §7  Experiments             dense vs active-matched vs total-matched vs upcycled

The model stays a ``TransformerLM`` from ``nano_everything.core.modules``; ``MoETransformerLM``
simply swaps ``layer.ffn`` for an :class:`MoELayer`, so the training loop, checkpoints,
decoding and the inference-engine tutorial all keep working.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from nano_everything.core.modules import SwiGLU, TransformerLM

# --------------------------------------------------------------------------- #
# §1  Router and top-k gating
# --------------------------------------------------------------------------- #


def topk_gating(logits: torch.Tensor, k: int, renormalize: bool = True,
                selection_bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-k softmax gating.

    ``logits: (T, E)`` router outputs → ``(weights (T, k), indices (T, k), probs (T, E))``.

    Spec:
      * ``probs = softmax(logits, -1)`` — always over ALL experts (the load-balancing loss
        needs the full distribution).
      * Select the top-k experts by ``logits + selection_bias`` if a bias is given (§4:
        DeepSeek-V3 uses the bias for *routing only*), else by ``logits``.
      * ``weights`` are the selected experts' ``probs``; if ``renormalize`` divide by their
        sum so they add to 1 (Mixtral / DeepSeek). Switch (k=1) and GShard keep the raw
        probabilities so the gate value still carries "how confident was the router".
      * Fidelity note: DeepSeek-V3 scores experts with an independent *sigmoid* affinity
        instead of this softmax and normalises the selected affinities. This function is
        Mixtral's softmax gate with V3's selection bias grafted on (handout §4, Appendix A).
    """
    # TODO
    raise NotImplementedError


class Router(nn.Module):
    """Linear router ``(d_model → num_experts)``, no bias, small init (std 0.02) so early
    routing is near-uniform. Holds the §4 aux-free ``selection_bias`` buffer (zeros unless
    ``bias_update_rate > 0``). The bias is used for selection in train AND eval; only its
    update is train-only (it is a learned, persistent part of the router, saved with the
    checkpoint)."""

    def __init__(self, d_model: int, num_experts: int, device=None, dtype=None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, d_model, device=device, dtype=dtype))
        nn.init.normal_(self.weight, std=0.02)
        self.register_buffer("selection_bias", torch.zeros(num_experts, device=device, dtype=torch.float32),
                             persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# §3  Auxiliary losses
# --------------------------------------------------------------------------- #


def switch_load_balancing_loss(probs: torch.Tensor, indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Switch Transformer (Fedus et al. 2021) eq. 4: ``E * Σ_e f_e · P_e``.

    ``f_e`` = fraction of token-assignments routed to expert ``e`` (hard, from ``indices``,
    counted over all ``T·k`` assignments); ``P_e`` = mean router probability of expert
    ``e`` over tokens (soft, differentiable). Minimised (= 1) when both are uniform; the
    gradient flows only through ``P_e`` and pushes probability away from busy experts.
    """
    # TODO
    raise NotImplementedError


def router_z_loss(logits: torch.Tensor) -> torch.Tensor:
    """ST-MoE (Zoph et al. 2022): ``mean_t (logsumexp_e logits)^2``. Keeps router logits
    small so the softmax stays in a well-conditioned regime (bf16 training stability)."""
    # TODO
    raise NotImplementedError


@dataclass
class MoEStats:
    """Per-forward bookkeeping for plots and tests."""
    tokens_per_expert: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    dropped_tokens: int = 0
    total_assignments: int = 0


# --------------------------------------------------------------------------- #
# §1–§4  The MoE layer
# --------------------------------------------------------------------------- #


class MoELayer(nn.Module):
    """Drop-in replacement for ``TransformerBlock.ffn``: ``x (..., d_model) → (..., d_model)``.

    Components:
      * ``experts``: ``num_experts`` SwiGLU(d_model, d_ff_expert).
      * ``shared_experts``: ``num_shared`` SwiGLU always applied to every token and added
        (DeepSeekMoE); their output is not gated.
      * ``router``: see :class:`Router`.
    Config:
      * ``top_k``, ``renormalize`` (§1); ``dispatch`` in {"naive", "sorted"} (§2);
      * ``capacity_factor``: None = dropless; else each expert takes at most
        ``ceil(capacity_factor * T * k / E)`` assignments per forward, the rest are
        dropped — the token keeps only its residual path (and shared experts) (§3);
      * ``aux_loss_coef``, ``z_loss_coef``: coefficients for the §3 losses, exposed on
        ``self.aux_loss`` / ``self.z_loss`` after every forward (the model sums them);
      * ``bias_update_rate``: > 0 enables DeepSeek-V3 aux-loss-free balancing: after each
        training forward, ``selection_bias[e] -= rate * sign(load_e - mean_load)`` (§4).
        The bias is used for selection in train and eval; only its update is train-only.
    After every forward ``self.stats`` holds tokens-per-expert and drop counts.
    """

    def __init__(self, d_model: int, d_ff_expert: int, num_experts: int, top_k: int = 2,
                 num_shared: int = 0, d_ff_shared: int | None = None, renormalize: bool = True,
                 dispatch: str = "sorted", capacity_factor: float | None = None,
                 aux_loss_coef: float = 0.01, z_loss_coef: float = 0.0, bias_update_rate: float = 0.0,
                 device=None, dtype=None) -> None:
        super().__init__()
        assert 1 <= top_k <= num_experts
        self.d_model, self.d_ff_expert = d_model, d_ff_expert
        self.num_experts, self.top_k = num_experts, top_k
        self.renormalize, self.dispatch = renormalize, dispatch
        self.capacity_factor = capacity_factor
        self.aux_loss_coef, self.z_loss_coef = aux_loss_coef, z_loss_coef
        self.bias_update_rate = bias_update_rate
        self.router = Router(d_model, num_experts, device=device, dtype=dtype)
        self.experts = nn.ModuleList(SwiGLU(d_model, d_ff_expert, device=device, dtype=dtype)
                                     for _ in range(num_experts))
        self.shared_experts = nn.ModuleList(SwiGLU(d_model, d_ff_shared or d_ff_expert, device=device, dtype=dtype)
                                            for _ in range(num_shared))
        self.aux_loss = torch.zeros(())
        self.z_loss = torch.zeros(())
        self.stats = MoEStats()

    # -- capacity ----------------------------------------------------------- #
    def expert_capacity(self, num_tokens: int) -> int | None:
        if self.capacity_factor is None:
            return None
        return math.ceil(self.capacity_factor * num_tokens * self.top_k / self.num_experts)

    # -- §1 naive forward (the oracle) -------------------------------------- #
    def _forward_naive(self, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """``x (T, d)``; loop over experts, mask the tokens that selected each one, run the
        expert on them, accumulate ``weight * expert(x)``. O(E) kernel launches and every
        expert sees a different-sized batch — correct, simple, slow."""
        # TODO
        raise NotImplementedError

    # -- §2 sorted dispatch -------------------------------------------------- #
    def _forward_sorted(self, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Flatten the ``T·k`` assignments, stable-sort them by expert so each expert's
        tokens are one contiguous slice, run each expert once on its slice, multiply by the
        gate weight and ``index_add_`` back to the owning token. Same math as the naive loop;
        one gather, one scatter, and the expert matmuls see contiguous memory. This is the
        structure a grouped GEMM (MegaBlocks, vLLM's fused_moe) executes in a single kernel.

        Capacity (§3) in this path: because the flattened assignments are in token order and
        the sort is stable, each expert's slice is in token order too. The rank of an
        assignment within its expert's slice is ``position - cumsum(counts)[e] + counts[e]``;
        keep ``rank < cap``, which keeps the EARLIEST ``cap`` tokens (in sequence order) per
        expert and drops the rest. This matches the naive path, where ``nonzero`` is row-major."""
        # TODO
        raise NotImplementedError

    # -- §4 aux-loss-free bias update ---------------------------------------- #
    @torch.no_grad()
    def update_selection_bias(self, tokens_per_expert: torch.Tensor) -> None:
        """DeepSeek-V3 (§2.1.2): overloaded experts get their routing bias decreased by
        ``rate``, underloaded increased. Sign-based, so it is a slow integral controller
        that only touches *which* experts are picked, never the gate weights."""
        # TODO
        raise NotImplementedError

    # -- forward -------------------------------------------------------------- #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO
        raise NotImplementedError

    def num_active_params(self) -> int:
        """Parameters touched per token: router + top_k experts + shared experts."""
        per_expert = sum(p.numel() for p in self.experts[0].parameters())
        shared = sum(p.numel() for p in self.shared_experts.parameters())
        return self.router.weight.numel() + self.top_k * per_expert + shared


# --------------------------------------------------------------------------- #
# §1/§5  MoE language model + upcycling
# --------------------------------------------------------------------------- #


@dataclass
class MoEConfig:
    num_experts: int = 8
    top_k: int = 2
    d_ff_expert: int = 672           # active-matched to dense d_ff=1344 at k=2
    num_shared: int = 0
    d_ff_shared: int | None = None
    renormalize: bool = True
    dispatch: str = "sorted"
    capacity_factor: float | None = None
    aux_loss_coef: float = 0.01
    z_loss_coef: float = 0.0
    bias_update_rate: float = 0.0
    moe_layers: tuple[int, ...] | None = None  # None = every layer


class MoETransformerLM(TransformerLM):
    """``TransformerLM`` whose FFNs (in ``moe_layers``, default all) are :class:`MoELayer`.

    ``forward`` is inherited unchanged; after it, ``aux_loss()`` returns the sum of every
    MoE layer's ``aux_loss + z_loss`` (already scaled by their coefficients) to add to the
    LM loss. ``expert_utilization()`` stacks tokens-per-expert over layers.
    """

    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int,
                 num_heads: int, d_ff: int, moe: MoEConfig, rope_theta: float = 10000.0,
                 device=None, dtype=None) -> None:
        super().__init__(vocab_size, context_length, d_model, num_layers, num_heads, d_ff,
                         rope_theta=rope_theta, device=device, dtype=dtype)
        self.moe_cfg = moe
        self.moe_layer_ids = tuple(moe.moe_layers) if moe.moe_layers is not None else tuple(range(num_layers))
        for i in self.moe_layer_ids:
            self.layers[i].ffn = MoELayer(
                d_model, moe.d_ff_expert, moe.num_experts, moe.top_k, moe.num_shared, moe.d_ff_shared,
                moe.renormalize, moe.dispatch, moe.capacity_factor, moe.aux_loss_coef, moe.z_loss_coef,
                moe.bias_update_rate, device=device, dtype=dtype)

    def moe_layers(self) -> list[MoELayer]:
        return [self.layers[i].ffn for i in self.moe_layer_ids]

    def aux_loss(self) -> torch.Tensor:
        # TODO
        raise NotImplementedError

    def expert_utilization(self) -> torch.Tensor:
        """``(num_moe_layers, num_experts)`` fraction of assignments per expert from the last forward."""
        # TODO
        raise NotImplementedError

    def num_active_params(self) -> int:
        total = sum(p.numel() for p in self.parameters())
        for m in self.moe_layers():
            total -= sum(p.numel() for p in m.parameters())
            total += m.num_active_params()
        return total


def upcycle_from_dense(dense_state_dict: dict[str, torch.Tensor], moe_model: MoETransformerLM,
                       mode: str = "copy") -> None:
    """Sparse Upcycling (Komatsuzaki et al. 2023): initialise an MoE from a dense checkpoint.

    Everything except the FFNs is copied verbatim. For each MoE layer:
      * ``mode="copy"``: every expert = the dense FFN (requires ``d_ff_expert == d_ff``). With
        renormalised gates the MoE then computes *exactly* the dense function at step 0
        (all experts agree), so training starts from the dense loss instead of from scratch.
      * ``mode="split"``: expert ``e`` takes rows ``[e*d_ff_expert, (e+1)*d_ff_expert)`` of
        ``w1``/``w3`` and the matching columns of ``w2`` (requires ``E * d_ff_expert == d_ff``):
        the dense FFN's hidden units are partitioned among fine-grained experts, so at
        step 0 the MoE with ``top_k = E`` and unnormalised gates summing to 1 would recover
        the dense output, and with ``top_k < E`` it computes a sparse approximation of it.
    Routers keep their fresh init. Shared experts (if any) are left untouched in "split"
    mode and copied from the dense FFN in "copy" mode when shapes match.
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------- #
# §6  Expert parallelism
# --------------------------------------------------------------------------- #


class ExpertParallelMoELayer(nn.Module):
    """§6: the experts of one :class:`MoELayer` spread over ``world_size`` ranks; every
    rank holds ``E / world_size`` *local* experts and the full router (replicated).

    Forward on each rank (its own tokens ``x``):
      1. Route locally: ``weights, indices`` for the local tokens.
      2. Flatten + sort assignments by expert (as in §2). ``send_counts[r]`` = number of
         assignments whose expert lives on rank ``r``.
      3. ``all_to_all_single`` the per-rank counts (so each rank knows its receive sizes),
         then the gathered token rows, so each rank receives exactly the rows destined to
         its experts (``recv`` grouped by source rank, and within a source by expert).
      4. ``all_to_all_single`` the per-(rank, local expert) counts, so the receiver can
         regroup the received rows by local expert across sources (one contiguous slice per
         local expert); run the local experts on those slices; undo the regrouping.
      5. ``all_to_all_single`` the outputs back (reverse split sizes), multiply by gate
         weights, ``index_add_`` into the owning local token.
    That is FOUR all-to-alls per layer: two tiny ones for counts (steps 3 and 4) and two
    carrying activations (rows out, outputs back). Production kernels fuse the two count
    exchanges into one metadata exchange, so papers say "two all-to-alls".
    Equality test: output == a single-process :class:`MoELayer` holding all experts with
    the same weights. The communication pattern is exactly what DeepSeek-V3 / Megatron EP
    run, with the token-permutation kernels replaced by ``torch.sort``.
    """

    def __init__(self, full: MoELayer, group, rank: int, world_size: int) -> None:
        super().__init__()
        assert full.num_experts % world_size == 0
        self.group, self.rank, self.world_size = group, rank, world_size
        self.num_experts, self.top_k = full.num_experts, full.top_k
        self.renormalize = full.renormalize
        self.per_rank = full.num_experts // world_size
        self.router = full.router
        lo = rank * self.per_rank
        self.local_experts = nn.ModuleList(full.experts[lo:lo + self.per_rank])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# §7  Analysis helpers
# --------------------------------------------------------------------------- #


def param_breakdown(model: TransformerLM) -> dict[str, int]:
    """Total vs active parameters, with the FFN/expert share, for the results table."""
    total = sum(p.numel() for p in model.parameters())
    active = model.num_active_params() if isinstance(model, MoETransformerLM) else total
    ffn = sum(p.numel() for layer in model.layers for p in layer.ffn.parameters())
    return {"total": total, "active": active, "ffn_or_experts": ffn}


@torch.no_grad()
def routing_table(model: MoETransformerLM, token_ids: torch.Tensor, layer: int = 0) -> torch.Tensor:
    """Run a forward and return the top-1 expert chosen for every token in ``token_ids``
    ``(B, T)`` at MoE layer ``layer`` → ``(B, T)`` expert ids (for specialization probes)."""
    chosen: dict[str, torch.Tensor] = {}
    moe: MoELayer = model.layers[layer].ffn
    orig = moe.router.forward

    def hook(x):
        logits = orig(x)
        chosen["idx"] = logits.argmax(-1)
        return logits
    moe.router.forward = hook
    try:
        model(token_ids)
    finally:
        moe.router.forward = orig
    return chosen["idx"].reshape(token_ids.shape)
