"""Mixture-of-Experts on top of the base ``TransformerLM``.

Reference solution for ``modules/09_moe/README.md``. The base model has a dense SwiGLU FFN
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
    """Top-k softmax gating: which experts each token goes to, and with what weight.

    ``probs = softmax(logits)`` over all ``E`` experts is the router's belief and is what the
    §3 balancing loss sees. The top-k *selection* uses ``logits + selection_bias`` when a bias
    is given (DeepSeek-V3's aux-loss-free balancing, §4, moves selection without touching the
    probabilities). The gate ``weights`` are the selected experts' probabilities, divided by
    their sum when ``renormalize`` (Mixtral, DeepSeek) or left raw (Switch, GShard) so the gate
    still carries the router's confidence. Fidelity note: DeepSeek-V3 scores experts with an
    independent *sigmoid* affinity instead of this softmax and normalises the selected
    affinities; this function is Mixtral's softmax gate with V3's selection bias grafted on
    (handout §4, Appendix A).

    Args:
        logits: ``(T, E)`` router outputs for ``T`` tokens and ``E`` experts.
        k: experts per token, ``1 ≤ k ≤ E``.
        renormalize: divide the selected probabilities by their sum (default ``True``).
        selection_bias: ``(E,)`` added to the logits for selection only, or ``None``.
    Returns:
        ``(weights, indices, probs)``: ``(T, k)`` gate weights in ``logits.dtype``, ``(T, k)``
        ``int64`` expert ids (highest score first), ``(T, E)`` ``float32`` softmax over all experts.
    Steps:
        1. ``probs = softmax(logits.float(), -1)`` over every expert.
        2. ``scores = logits`` or ``logits + selection_bias``; ``indices = scores.topk(k, -1).indices``.
        3. ``weights = probs.gather(-1, indices)``; if ``renormalize``, divide by ``weights.sum(-1, keepdim=True)``.
        4. Return ``weights.to(logits.dtype), indices, probs``.
    Pitfalls:
        The bias must change *which* experts are picked but never ``probs`` or the gathered
        weights (``test_selection_bias_changes_routing_but_not_probs``); with ``k = 1`` and
        ``renormalize`` every weight is exactly 1 (``test_topk_gating_renormalized_and_raw``).
    """
    probs = torch.softmax(logits.float(), dim=-1)
    scores = logits if selection_bias is None else logits + selection_bias
    _, indices = scores.topk(k, dim=-1)
    weights = probs.gather(-1, indices)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights.to(logits.dtype), indices, probs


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
        """Router logits ``x Wᵀ`` for every token.

        Args:
            x: ``(T, d_model)`` token activations (already flattened by :meth:`MoELayer.forward`).
        Returns:
            ``(T, E)`` logits, one score per expert, no bias term: the §4 ``selection_bias``
            is applied inside :func:`topk_gating`, not here, so ``probs`` stay bias-free.
        Steps:
            1. Return ``x @ self.weight.t()``.
        """
        return x @ self.weight.t()  # (T, E) logits


# --------------------------------------------------------------------------- #
# §3  Auxiliary losses
# --------------------------------------------------------------------------- #


def switch_load_balancing_loss(probs: torch.Tensor, indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Switch Transformer auxiliary load-balancing loss, ``E · Σ_e f_e P_e`` (Fedus et al. 2021, eq. 4).

    ``f_e`` is the hard fraction of the ``T·k`` assignments that went to expert ``e`` (from
    ``indices``; not differentiable) and ``P_e`` the mean softmax probability of expert ``e``
    over tokens (differentiable). Both uniform gives the minimum value 1; the gradient flows
    only through ``P_e`` and is weighted by ``f_e``, so it pushes probability off busy experts
    (handout §3, eqs. 7 and 8).

    Args:
        probs: ``(T, E)`` softmax probabilities from :func:`topk_gating`.
        indices: ``(T, k)`` selected expert ids.
        num_experts: ``E``.
    Returns:
        scalar ``float32`` loss, unscaled (the layer multiplies by ``aux_loss_coef``).
    Steps:
        1. ``counts = bincount(indices.reshape(-1), minlength=E).float()``; ``f = counts / indices.numel()``.
        2. ``P = probs.float().mean(0)``.
        3. Return ``E * (f * P).sum()``.
    Pitfalls:
        Count every one of the ``k`` slots, not only slot 0: with ``k = 2`` and every token
        routed to experts 0 and 1 the loss is 1.6, not 2.4
        (``test_switch_aux_loss_hand_cases``). ``f`` must carry no gradient (``bincount`` does not).
    """
    counts = torch.bincount(indices.reshape(-1), minlength=num_experts).float()
    f = counts / indices.numel()
    P = probs.float().mean(dim=0)
    return num_experts * (f * P).sum()


def router_z_loss(logits: torch.Tensor) -> torch.Tensor:
    """ST-MoE router z-loss, ``mean_t (logsumexp_e logits_{t,e})²`` (Zoph et al. 2022).

    Penalises large router logits so the softmax stays well conditioned (the motivation was
    bf16 training stability at scale); ``z_loss_coef = 0`` by default in this module.

    Args:
        logits: ``(T, E)`` router logits.
    Returns:
        scalar ``float32`` loss, unscaled.
    Steps:
        1. ``z = logsumexp(logits.float(), -1)`` → ``(T,)``.
        2. Return ``(z ** 2).mean()``.
    Pitfalls:
        Square *after* the logsumexp and average over tokens (``test_router_z_loss_hand_case``:
        rows ``[0, 0]`` and ``[log 3, 0]`` give ``((log 2)² + (log 4)²) / 2``).
    """
    return torch.logsumexp(logits.float(), dim=-1).pow(2).mean()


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
        """The oracle dispatch: a Python loop over experts, each run on the tokens that chose it.

        For expert ``e``, ``(indices == e).nonzero()`` gives the ``(token, slot)`` pairs that
        selected it, in token order; the expert runs on those rows and ``weight · expert(x)`` is
        accumulated into the output with ``index_add_``. ``E`` differently shaped matmuls per
        layer: correct, simple, slow (§2 fixes the speed).

        Args:
            x: ``(T, d_model)`` flattened tokens.
            weights: ``(T, k)`` gate weights from :func:`topk_gating`.
            indices: ``(T, k)`` expert ids.
        Returns:
            ``(T, d_model)`` the gated sum of the selected experts' outputs (shared experts
            are added by :meth:`forward`, not here).
        Steps:
            1. ``out = zeros_like(x)``; ``cap = self.expert_capacity(T)``; ``dropped = 0``.
            2. For each expert ``e``: ``tok, slot = (indices == e).nonzero(as_tuple=True)``.
            3. If ``cap`` is set and ``tok.numel() > cap``: add the excess to ``dropped`` and keep ``tok[:cap], slot[:cap]`` (``nonzero`` is row-major, so these are the earliest tokens).
            4. Skip empty experts; otherwise ``out.index_add_(0, tok, weights[tok, slot, None] * expert(x[tok]))``.
            5. ``self.stats.dropped_tokens = dropped``; return ``out``.
        Pitfalls:
            Multiply by the gate weight *inside* the graph so the router gets a gradient
            (``test_sorted_dispatch_gradients_match_naive`` asserts ``router.weight.grad`` is
            non-zero); a dropped token's row must stay exactly zero
            (``test_capacity_factor_drops_tokens_consistently``).
        """
        out = torch.zeros_like(x)
        cap = self.expert_capacity(x.shape[0])
        dropped = 0
        for e, expert in enumerate(self.experts):
            tok, slot = (indices == e).nonzero(as_tuple=True)  # token ids and which of their k slots
            if cap is not None and tok.numel() > cap:
                dropped += tok.numel() - cap
                tok, slot = tok[:cap], slot[:cap]  # nonzero is row-major → earliest tokens kept
            if tok.numel() == 0:
                continue
            out.index_add_(0, tok, weights[tok, slot, None] * expert(x[tok]))
        self.stats.dropped_tokens = dropped
        return out

    # -- §2 sorted dispatch -------------------------------------------------- #
    def _forward_sorted(self, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Sorted dispatch: permute assignments so each expert's tokens are one contiguous slice.

        Flatten the ``T·k`` assignments, stable-sort them by expert id, ``bincount`` the
        per-expert counts, gather the inputs once, run each expert on its slice, multiply by the
        gate weight and ``index_add_`` back to the owning token. Same function as
        :meth:`_forward_naive` (outputs and gradients to float precision); this
        permute → grouped matmul → un-permute is exactly the structure a grouped GEMM
        (MegaBlocks, vLLM ``fused_moe``) runs as one kernel (handout §2, Figure 1).

        Capacity (§3): the flattened assignments are in token order and the sort is stable, so
        each expert's slice is in token order too. The rank of an assignment inside its slice is
        ``position − start[e]`` with ``start = cumsum(counts) − counts``; keeping ``rank < cap``
        keeps the earliest ``cap`` tokens per expert, matching the naive path.

        Args:
            x: ``(T, d_model)`` flattened tokens.
            weights: ``(T, k)`` gate weights.
            indices: ``(T, k)`` expert ids.
        Returns:
            ``(T, d_model)`` gated expert outputs (shared experts excluded).
        Steps:
            1. ``flat_e = indices.reshape(-1)``, ``flat_t = arange(T).repeat_interleave(k)``, ``flat_w = weights.reshape(-1)``, each ``(T·k,)``.
            2. ``order = sort(flat_e, stable=True).indices``; permute ``flat_e, flat_t, flat_w`` by it; ``counts = bincount(sorted_e, minlength=E)``.
            3. If ``cap`` is set: ``starts = cumsum(counts) − counts``; ``rank = arange(T·k) − starts[sorted_e]``; ``keep = rank < cap``; record ``(~keep).sum()`` in ``stats.dropped_tokens``, filter the three sorted tensors and recount; else ``dropped_tokens = 0``.
            4. ``gathered = x[sorted_t]`` → ``(A, d_model)``; ``out_sorted = empty_like(gathered)``.
            5. Walk ``counts.tolist()`` with a running ``start``: ``out_sorted[start:start+n] = experts[e](gathered[start:start+n])`` for ``n > 0``.
            6. ``out = zeros_like(x)``; ``out.index_add_(0, sorted_t, sorted_w[:, None] * out_sorted)``; return ``out``.
        Pitfalls:
            ``stable=True`` is the whole point: an unstable sort drops a different set of tokens
            under capacity (``test_capacity_keeps_earliest_tokens_top2`` compares both paths at
            ``k = 2``). ``tokens_per_expert`` is computed in :meth:`forward` from the *un-dropped*
            assignments, so do not overwrite it here.
        """
        T, k = indices.shape
        flat_e = indices.reshape(-1)                       # (T*k,) expert per assignment
        flat_t = torch.arange(T, device=x.device).repeat_interleave(k)
        flat_w = weights.reshape(-1)
        order = torch.sort(flat_e, stable=True).indices    # assignments grouped by expert, token order kept
        sorted_e, sorted_t, sorted_w = flat_e[order], flat_t[order], flat_w[order]
        counts = torch.bincount(sorted_e, minlength=self.num_experts)
        cap = self.expert_capacity(T)
        if cap is not None:
            # position of each assignment within its expert's slice; drop those beyond capacity
            starts = torch.cumsum(counts, 0) - counts
            rank = torch.arange(sorted_e.numel(), device=x.device) - starts[sorted_e]
            keep = rank < cap
            self.stats.dropped_tokens = int((~keep).sum())
            sorted_e, sorted_t, sorted_w = sorted_e[keep], sorted_t[keep], sorted_w[keep]
            counts = torch.bincount(sorted_e, minlength=self.num_experts)
        else:
            self.stats.dropped_tokens = 0
        gathered = x[sorted_t]                              # (A, d) inputs in expert order
        out_sorted = torch.empty_like(gathered)
        start = 0
        for e, n in enumerate(counts.tolist()):
            if n:
                out_sorted[start:start + n] = self.experts[e](gathered[start:start + n])
            start += n
        out = torch.zeros_like(x)
        out.index_add_(0, sorted_t, sorted_w[:, None] * out_sorted)
        return out

    # -- §4 aux-loss-free bias update ---------------------------------------- #
    @torch.no_grad()
    def update_selection_bias(self, tokens_per_expert: torch.Tensor) -> None:
        """DeepSeek-V3 auxiliary-loss-free balancing: nudge the per-expert selection bias by load.

        After each training forward, ``bias_e −= γ · sign(load_e − mean load)``: an overloaded
        expert is made less likely to be *selected* next step, an underloaded one more likely.
        The bias only enters the top-k comparison in :func:`topk_gating`, never the gate
        weights, so the LM loss and its gradient are untouched (handout §4, eq. 10). A sign-based
        integral controller running outside autograd (``no_grad``).

        Args:
            tokens_per_expert: ``(E,)`` assignment counts from the forward just completed.
        Returns:
            ``None``; mutates ``self.router.selection_bias`` in place.
        Steps:
            1. Return immediately if ``self.bias_update_rate <= 0``.
            2. ``load = tokens_per_expert.float()``; ``mean = load.mean()``.
            3. ``self.router.selection_bias -= self.bias_update_rate * sign(load − mean)``.
        Pitfalls:
            Called only when ``self.training`` (from :meth:`forward`), but the bias is *used* in
            eval too: ``test_bias_controller_equalizes_skewed_router`` checks that eval forwards
            leave the bias unchanged yet still route with it, and that zeroing it brings the
            skew back.
        """
        if self.bias_update_rate <= 0:
            return
        load = tokens_per_expert.float()
        mean = load.mean()
        self.router.selection_bias -= self.bias_update_rate * torch.sign(load - mean)

    # -- forward -------------------------------------------------------------- #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Route, dispatch, add shared experts, record statistics and the §3 losses.

        Args:
            x: ``(..., d_model)`` activations; any leading shape (``(B, T, d_model)`` in the model).
        Returns:
            ``(..., d_model)`` the MoE output, same shape as ``x``: the gated routed experts
            plus the ungated sum of ``shared_experts`` (handout eq. 3).
        Steps:
            1. ``xf = x.reshape(-1, d_model)``; ``logits = self.router(xf)``.
            2. ``bias = self.router.selection_bias if self.bias_update_rate > 0 else None``; ``weights, indices, probs = topk_gating(logits, top_k, renormalize, bias)``.
            3. ``out = _forward_naive(xf, weights, indices)`` if ``dispatch == "naive"`` else ``_forward_sorted(...)``.
            4. Add ``shared(xf)`` for every shared expert.
            5. ``tpe = bincount(indices.reshape(-1), minlength=E)``; store ``stats.tokens_per_expert = tpe.detach()`` and ``stats.total_assignments = indices.numel()``.
            6. ``self.aux_loss = switch_load_balancing_loss(probs, indices, E) * aux_loss_coef``; ``self.z_loss = router_z_loss(logits) * z_loss_coef``.
            7. If ``self.training``: ``self.update_selection_bias(tpe)``. Return ``out.reshape(x.shape)``.
        Pitfalls:
            Pass the bias to :func:`topk_gating` only when ``bias_update_rate > 0`` (a zero
            buffer is harmless, but the rule keeps ``--bias_update_rate 0`` runs identical to
            plain Mixtral gating). Record ``total_assignments`` as ``T·k``, not ``T``
            (``test_naive_forward_shape_and_sparsity``, ``test_batched_input_shapes``).
        """
        shape = x.shape
        xf = x.reshape(-1, shape[-1])
        logits = self.router(xf)
        bias = self.router.selection_bias if self.bias_update_rate > 0 else None
        weights, indices, probs = topk_gating(logits, self.top_k, self.renormalize, bias)
        if self.dispatch == "naive":
            out = self._forward_naive(xf, weights, indices)
        else:
            out = self._forward_sorted(xf, weights, indices)
        for shared in self.shared_experts:
            out = out + shared(xf)
        # bookkeeping + losses
        tpe = torch.bincount(indices.reshape(-1), minlength=self.num_experts)
        self.stats.tokens_per_expert = tpe.detach()
        self.stats.total_assignments = indices.numel()
        self.aux_loss = switch_load_balancing_loss(probs, indices, self.num_experts) * self.aux_loss_coef
        self.z_loss = router_z_loss(logits) * self.z_loss_coef
        if self.training:
            self.update_selection_bias(tpe)
        return out.reshape(shape)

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
        """Sum of every MoE layer's balancing terms from the last forward, to add to the LM loss.

        Args:
            (none; reads ``layer.aux_loss`` and ``layer.z_loss``, already scaled by their coefficients)
        Returns:
            scalar tensor on the model's device; requires grad after a training forward.
        Steps:
            1. Start from ``zeros(())`` on ``self.lm_head.weight.device``.
            2. Add ``m.aux_loss + m.z_loss`` for every ``m`` in :meth:`moe_layers`.
        Pitfalls:
            Return a tensor even when both coefficients are zero; the training loop does
            ``lm_loss + model.aux_loss()`` unconditionally
            (``test_moe_lm_forward_aux_and_active_params`` checks ``requires_grad`` and ``> 0``).
        """
        return sum((m.aux_loss + m.z_loss for m in self.moe_layers()), torch.zeros((), device=self.lm_head.weight.device))

    def expert_utilization(self) -> torch.Tensor:
        """Fraction of assignments each expert received in the last forward, per MoE layer.

        Args:
            (none; reads ``stats`` of every MoE layer)
        Returns:
            ``(num_moe_layers, E)`` ``float32`` tensor whose rows sum to 1 (used by the training
            log, the utilisation plots and the showcase).
        Steps:
            1. For each ``m`` in :meth:`moe_layers`: ``m.stats.tokens_per_expert.float() / max(m.stats.total_assignments, 1)``.
            2. ``torch.stack`` the rows.
        """
        rows = [m.stats.tokens_per_expert.float() / max(m.stats.total_assignments, 1) for m in self.moe_layers()]
        return torch.stack(rows)

    def num_active_params(self) -> int:
        total = sum(p.numel() for p in self.parameters())
        for m in self.moe_layers():
            total -= sum(p.numel() for p in m.parameters())
            total += m.num_active_params()
        return total


def upcycle_from_dense(dense_state_dict: dict[str, torch.Tensor], moe_model: MoETransformerLM,
                       mode: str = "copy") -> None:
    """Sparse Upcycling (Komatsuzaki et al. 2022): initialise an MoE from a dense checkpoint.

    Everything except the FFNs is copied verbatim. For each MoE layer:
      * ``mode="copy"``: every expert = the dense FFN (requires ``d_ff_expert == d_ff``). With
        renormalised gates the MoE then computes *exactly* the dense function at step 0
        (all experts agree and the weights sum to 1; handout eq. 11), so training starts
        from the dense loss instead of from scratch.
      * ``mode="split"``: expert ``e`` takes rows ``[e·d_ff_expert, (e+1)·d_ff_expert)`` of
        ``w1`` / ``w3`` and the matching columns of ``w2`` (requires ``E · d_ff_expert == d_ff``):
        the dense FFN's hidden units are partitioned among fine-grained experts, so with all
        ``E`` experts selected and unit gates the sum of the experts is the dense FFN
        (Qwen1.5-MoE's initialisation, without its noise); with ``top_k < E`` it computes a
        sparse approximation of it.
    Routers keep their fresh init. Shared experts (if any) are left untouched in ``"split"``
    mode and copied from the dense FFN in ``"copy"`` mode when shapes match.

    Args:
        dense_state_dict: a base ``TransformerLM`` state dict; ``layers.{i}.ffn.{w1,w3}.weight`` are ``(d_ff, d_model)`` and ``layers.{i}.ffn.w2.weight`` is ``(d_model, d_ff)``.
        moe_model: the :class:`MoETransformerLM` to initialise in place.
        mode: ``"copy"`` or ``"split"``.
    Returns:
        ``None``; ``moe_model`` is modified in place.
    Steps:
        1. ``own = moe_model.state_dict()``; for every key of the dense dict not containing ``".ffn."`` whose shape matches, ``own[k] = v.clone()``; ``moe_model.load_state_dict(own)``.
        2. For each ``i`` in ``moe_model.moe_layer_ids``: fetch the dense ``w1, w3, w2`` weights, ``layer = moe_model.layers[i].ffn``, ``d_ff = w1.shape[0]``.
        3. Under ``no_grad``, for each expert: ``"copy"`` asserts ``layer.d_ff_expert == d_ff`` and ``copy_``-s all three weights; ``"split"`` asserts ``E · d_ff_expert == d_ff`` and copies ``w1[sl]``, ``w3[sl]``, ``w2[:, sl]`` with ``sl = slice(e·d_ff_expert, (e+1)·d_ff_expert)``; any other mode raises ``ValueError``.
        4. For each shared expert, in ``"copy"`` mode with a matching ``w1`` shape, copy the dense FFN into it.
    Pitfalls:
        ``test_copy_upcycling_reproduces_dense_function`` compares logits to 1e-5, so the
        embeddings, norms and attention must be copied too, not just the experts;
        ``test_split_upcycling_partitions_hidden_units`` checks ``w2`` is split along its
        *columns* (``w2.weight`` is ``(d_model, d_ff)``).
    """
    own = moe_model.state_dict()
    for k, v in dense_state_dict.items():
        if ".ffn." in k:
            continue
        if k in own and own[k].shape == v.shape:
            own[k] = v.clone()
    moe_model.load_state_dict(own)
    for i in moe_model.moe_layer_ids:
        w1, w3, w2 = (dense_state_dict[f"layers.{i}.ffn.{n}.weight"] for n in ("w1", "w3", "w2"))
        layer: MoELayer = moe_model.layers[i].ffn
        d_ff = w1.shape[0]
        with torch.no_grad():
            for e, expert in enumerate(layer.experts):
                if mode == "copy":
                    assert layer.d_ff_expert == d_ff, "copy upcycling needs d_ff_expert == dense d_ff"
                    expert.w1.weight.copy_(w1)
                    expert.w3.weight.copy_(w3)
                    expert.w2.weight.copy_(w2)
                elif mode == "split":
                    assert layer.num_experts * layer.d_ff_expert == d_ff, "split upcycling needs E * d_ff_expert == d_ff"
                    sl = slice(e * layer.d_ff_expert, (e + 1) * layer.d_ff_expert)
                    expert.w1.weight.copy_(w1[sl])
                    expert.w3.weight.copy_(w3[sl])
                    expert.w2.weight.copy_(w2[:, sl])
                else:
                    raise ValueError(mode)
            for shared in layer.shared_experts:
                if mode == "copy" and shared.w1.weight.shape == w1.shape:
                    shared.w1.weight.copy_(w1)
                    shared.w3.weight.copy_(w3)
                    shared.w2.weight.copy_(w2)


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
        """Expert-parallel forward on this rank's tokens: four ``all_to_all_single`` calls.

        Args:
            x: ``(..., d_model)`` this rank's tokens (ranks may hold different counts).
        Returns:
            ``(..., d_model)`` the same output a single-process :class:`MoELayer` holding all
            experts would give for these tokens.
        Steps:
            1. Flatten to ``xf (T, d)``; ``weights, indices, _ = topk_gating(self.router(xf), top_k, renormalize)``; flatten and stable-sort the assignments by expert as in §2 (``sorted_e, sorted_t, sorted_w``).
            2. ``counts = bincount(sorted_e, minlength=E)``; ``send_counts = counts.view(world_size, per_rank).sum(1)``; ``all_to_all_single`` it into ``recv_counts`` (exchange 1, ``world_size`` integers each way).
            3. ``send_buf = xf[sorted_t]``; ``recv_buf = xf.new_empty(sum(recv_sizes), d)``; ``all_to_all_single(recv_buf, send_buf, recv_sizes, send_sizes)`` (exchange 2, the activations out).
            4. ``all_to_all_single`` ``counts.view(world_size, per_rank)`` into ``recv_local_counts`` of shape ``(src_rank, local_e)`` (exchange 3), so the receiver knows which local expert each received row wants.
            5. Build ``row_expert`` by ``repeat_interleave`` over the ``(src_rank, local_e)`` segments; ``regroup = sort(row_expert, stable=True).indices``; run each local expert on its contiguous slice of ``recv_buf[regroup]`` (slice sizes ``recv_local_counts.sum(0)``, summed over sources); undo with ``out_recv[regroup] = out_grouped``.
            6. ``all_to_all_single(out_send, out_recv, send_sizes, recv_sizes)`` (exchange 4, outputs back, sizes reversed); ``out.index_add_(0, sorted_t, sorted_w[:, None] * out_send)``; reshape to ``x.shape``.
        Pitfalls:
            Split sizes are Python ints (``.tolist()``), which forces a device sync per exchange;
            the reverse exchange swaps ``send_sizes`` and ``recv_sizes``. Rows arrive grouped by
            source rank and, within a source, by expert, which is why exchange 3 is needed
            before the local matmuls (``test_expert_parallel_matches_single_process``, 2 GPUs).
            Routing here passes no ``selection_bias``: the layer matches a single-process
            :class:`MoELayer` with ``bias_update_rate = 0`` (the test's setting).
        """
        import torch.distributed as dist
        shape = x.shape
        xf = x.reshape(-1, shape[-1])
        T = xf.shape[0]
        weights, indices, _ = topk_gating(self.router(xf), self.top_k, self.renormalize)
        flat_e = indices.reshape(-1)
        flat_t = torch.arange(T, device=x.device).repeat_interleave(self.top_k)
        order = torch.sort(flat_e, stable=True).indices
        sorted_e, sorted_t = flat_e[order], flat_t[order]
        sorted_w = weights.reshape(-1)[order]
        counts = torch.bincount(sorted_e, minlength=self.num_experts)                 # per expert
        send_counts = counts.view(self.world_size, self.per_rank).sum(1)             # per destination rank
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=self.group)
        send_sizes, recv_sizes = send_counts.tolist(), recv_counts.tolist()
        send_buf = xf[sorted_t].contiguous()
        recv_buf = xf.new_empty(sum(recv_sizes), shape[-1])
        dist.all_to_all_single(recv_buf, send_buf, recv_sizes, send_sizes, group=self.group)
        # Which local expert does each received row want? Each source rank sent its rows
        # grouped by expert; exchange the per-expert counts so we can rebuild the grouping.
        local_counts = counts.view(self.world_size, self.per_rank)                   # (dst_rank, local_e) from me
        recv_local_counts = torch.empty_like(local_counts)
        dist.all_to_all_single(recv_local_counts, local_counts.contiguous(), group=self.group)  # (src_rank, local_e)
        # recv_buf is ordered by (src_rank, local_e); regroup by local_e across sources.
        seg = recv_local_counts.reshape(-1).tolist()
        seg_expert = torch.arange(self.per_rank, device=x.device).repeat(self.world_size)
        row_expert = torch.repeat_interleave(seg_expert, torch.tensor(seg, device=x.device))
        regroup = torch.sort(row_expert, stable=True).indices
        grouped = recv_buf[regroup]
        out_grouped = torch.empty_like(grouped)
        per_e = recv_local_counts.sum(0).tolist()
        start = 0
        for e, n in enumerate(per_e):
            if n:
                out_grouped[start:start + n] = self.local_experts[e](grouped[start:start + n])
            start += n
        out_recv = torch.empty_like(out_grouped)
        out_recv[regroup] = out_grouped                                              # back to (src_rank, local_e) order
        out_send = xf.new_empty(sum(send_sizes), shape[-1])
        dist.all_to_all_single(out_send, out_recv.contiguous(), send_sizes, recv_sizes, group=self.group)
        out = torch.zeros_like(xf)
        out.index_add_(0, sorted_t, sorted_w[:, None] * out_send)
        return out.reshape(shape)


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
