"""Masked discrete diffusion language model (the LLaDA / MDLM family) on the Module 1 Transformer blocks.

Reference solution for ``modules/03_dlm/README.md``. Sections:

  §1  forward process     q(x_t | x_0): mask each token independently with prob t; t ~ U(0,1]
                          per sequence, optionally low-discrepancy (stratified) across the batch
  §2  denoiser            a *bidirectional* Transformer built from modules.TransformerBlock,
                          no time embedding, predicting x_0 logits at every position
  §3  loss                the continuous-time ELBO: CE on masked positions weighted by 1/t,
                          averaged per token; an upper bound on NLL
  §4  sampling            reverse process from all-[MASK] in a fixed number of steps with
                          random / low-confidence remasking, semi-autoregressive blocks,
                          temperature + top-p, optional classifier-free guidance
  §5  conditioning        prompts are never masked; infilling; Monte-Carlo NLL bound for scoring
  §6  comparison          see dlm/train.py / dlm/generate.py and modules/03_dlm/README.md

Only ``modules.py`` sub-modules are reused (Embedding, Linear, RMSNorm, RoPE, TransformerBlock,
AdamW, schedules). The one architectural change from the AR model is the attention mask.
"""

from __future__ import annotations


import torch
from einops import rearrange
from torch import nn

from nano_everything.core import modules as M

# --------------------------------------------------------------------------- #
# §1  Forward (noising) process
# --------------------------------------------------------------------------- #


def sample_t(batch_size: int, low_discrepancy: bool = True, eps: float = 1e-3,
             generator: torch.Generator | None = None, device=None) -> torch.Tensor:
    """Sample the mask ratio ``t`` for each sequence in the batch, in ``[eps, 1]``.

    ``t_b`` is the probability that a token of sequence ``b`` is masked (handout eq. 1).
    With ``low_discrepancy=False`` the ratios are i.i.d. uniform. With
    ``low_discrepancy=True`` (MDLM's sampler, eq. 2) one uniform ``u`` is drawn and
    ``t_b = (u + b / B) mod 1``: a stratified sample with the same marginal whose sorted
    values are spaced exactly ``1/B`` apart, so every batch covers the whole range and the
    heavy-tailed ``1/t`` loss weight (§3) cannot land on one small ``t`` for every row.

    Args:
        batch_size: ``B``, the number of ratios to return.
        low_discrepancy: stratified (True) or i.i.d. (False) sampling.
        eps: lower clamp, keeps the ``1/t`` weight finite.
        generator: optional ``torch.Generator`` for reproducibility.
        device: device of the returned tensor.
    Returns:
        ``(B,)`` float tensor of mask ratios, every entry in ``[eps, 1]``.
    Steps:
        1. If ``low_discrepancy``: draw one scalar ``u ~ U[0, 1)`` with ``generator``, then ``t = (u + arange(B) / B) % 1``.
        2. Otherwise draw ``t = rand(B)`` with ``generator``.
        3. Clamp to ``[eps, 1]`` and return.
    Pitfalls:
        Use ``generator`` for every random draw; ``test_sample_t_range_and_low_discrepancy``
        checks the ``1/B`` spacing of the sorted values and the ``eps`` floor.
    """
    if low_discrepancy:
        u = torch.rand((), generator=generator, device=device)
        t = (u + torch.arange(batch_size, device=device) / batch_size) % 1.0
    else:
        t = torch.rand(batch_size, generator=generator, device=device)
    return t.clamp(min=eps, max=1.0)


def forward_mask(x0: torch.Tensor, t: torch.Tensor, mask_id: int,
                 keep: torch.Tensor | None = None,
                 generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The forward (noising) process ``q(x_t | x_0)``: mask each token independently with probability ``t[b]``.

    Absorbing-state diffusion (handout eq. 1): token ``i`` of sequence ``b`` becomes
    ``mask_id`` with probability ``t_b`` and is left unchanged otherwise. Positions where
    ``keep`` is True (prompt / context tokens, §5) are never masked.

    Args:
        x0: ``(B, T)`` clean token ids.
        t: ``(B,)`` mask ratio per sequence.
        mask_id: the id of ``[MASK]`` (``model.mask_id == vocab_size``).
        keep: optional bool ``(B, T)`` or ``(T,)``; True = never mask this position.
        generator: optional ``torch.Generator`` for the uniform draws.
    Returns:
        ``(x_t, masked)``: ``x_t (B, T)`` the corrupted ids and ``masked (B, T)`` bool,
        True where a token was replaced.
    Steps:
        1. Draw ``u = rand(B, T)`` with ``generator`` and set ``masked = u < t[:, None]``.
        2. If ``keep`` is given, clear ``masked`` wherever ``keep`` is True (it broadcasts over the batch when 1-D).
        3. ``x_t = x0.masked_fill(masked, mask_id)``; return ``(x_t, masked)``.
    Pitfalls:
        ``t = 1`` must mask every non-kept position (``test_forward_mask_rate_and_mask_id``);
        the ``(T,)`` form of ``keep`` applies to every row (``test_forward_mask_respects_keep``).
    """
    u = torch.rand(x0.shape, generator=generator, device=x0.device)
    masked = u < t[:, None]
    if keep is not None:
        masked = masked & ~keep.to(torch.bool)
    x_t = x0.masked_fill(masked, mask_id)
    return x_t, masked


# --------------------------------------------------------------------------- #
# §2  Denoiser: bidirectional Transformer from the repo's blocks
# --------------------------------------------------------------------------- #


class BidirectionalAttention(M.MultiHeadSelfAttention):
    """``MultiHeadSelfAttention`` without the causal mask.

    Spec: identical projections, head split, RoPE on q/k, SDPA with ``mask=None`` (every
    position attends to every position), merge heads, output projection. Weight names
    match the AR model so AR checkpoints can initialise a diffusion model if you want to
    try that (DiffuLLaMA and Dream adapt AR checkpoints this way; LLaDA trains from scratch).
    """

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        """Full (non-causal) multi-head self-attention with RoPE.

        Identical to ``modules.MultiHeadSelfAttention.forward`` except that the causal
        mask is gone: every query attends to every key (handout §2), which is what lets
        the denoiser read context on both sides of a ``[MASK]``.

        Args:
            x: ``(..., T, d_model)`` input activations.
            token_positions: ``(T,)`` absolute positions for RoPE; default ``arange(T)``.
        Returns:
            ``(..., T, d_model)`` the attention output after ``output_proj``.
        Steps:
            1. Project with ``q_proj`` / ``k_proj`` / ``v_proj`` and split heads: ``rearrange("... t (h d) -> ... h t d", h=num_heads)``.
            2. If ``self.rope`` is set, default ``token_positions`` to ``arange(T)`` and apply ``self.rope`` to ``q`` and ``k``.
            3. ``M.scaled_dot_product_attention(q, k, v, mask=None)``.
            4. Merge heads (``"... h t d -> ... t (h d)"``) and apply ``output_proj``.
        Pitfalls:
            Keep the base model's parameter names and operation order: with identical
            weights the *last* query must match the causal layer to 1e-5
            (``test_denoiser_attention_equals_causal_attention_at_last_position``).
        """
        q = rearrange(self.q_proj(x), "... t (h d) -> ... h t d", h=self.num_heads)
        k = rearrange(self.k_proj(x), "... t (h d) -> ... h t d", h=self.num_heads)
        v = rearrange(self.v_proj(x), "... t (h d) -> ... h t d", h=self.num_heads)
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(x.shape[-2], device=x.device)
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)
        out = M.scaled_dot_product_attention(q, k, v, mask=None)
        return self.output_proj(rearrange(out, "... h t d -> ... t (h d)"))


class MaskedDiffusionLM(nn.Module):
    """The denoiser ``p_θ(x_0 | x_t)``.

    Spec:
      * ``vocab_size`` real tokens plus one extra embedding row for ``[MASK]``
        (``mask_id == vocab_size``). The output head has ``vocab_size`` logits: the model
        never predicts ``[MASK]`` (MDLM's "zero masking probabilities").
      * ``num_layers`` × ``modules.TransformerBlock`` with ``attn`` swapped for
        :class:`BidirectionalAttention`; shared RoPE; ``ln_final``; ``lm_head``.
      * No time/mask-ratio embedding: the fraction of ``[MASK]`` tokens in the input
        already tells the model where it is in the process (LLaDA, Appendix A.1).
      * ``forward(x_t) -> (B, T, vocab_size)`` logits at **every** position; the loss
        picks the masked ones.
    """

    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int,
                 num_heads: int, d_ff: int, rope_theta: float = 10000.0, device=None, dtype=None) -> None:
        """Build the denoiser: ``vocab_size + 1`` embedding rows, ``num_layers`` bidirectional blocks, ``ln_final``, ``lm_head``."""
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_id = vocab_size
        self.context_length = context_length
        self.token_embeddings = M.Embedding(vocab_size + 1, d_model, device=device, dtype=dtype)
        rope = M.RotaryPositionalEmbedding(theta=rope_theta, d_k=d_model // num_heads,
                                           max_seq_len=context_length, device=device)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            block = M.TransformerBlock(d_model, num_heads, d_ff, rope=rope, device=device, dtype=dtype)
            block.attn = BidirectionalAttention(d_model, num_heads, rope, device=device, dtype=dtype)
            self.layers.append(block)
        self.ln_final = M.RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = M.Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, x_t: torch.Tensor) -> torch.Tensor:
        """Denoiser forward: logits over the real vocabulary at every position of ``x_t``.

        There is no time input (handout eq. 3, RADD): the fraction of ``[MASK]`` tokens in
        ``x_t`` already tells the model where it is in the process.

        Args:
            x_t: ``(B, T)`` token ids, possibly containing ``mask_id``.
        Returns:
            ``(B, T, vocab_size)`` logits; the ``[MASK]`` token has no logit.
        Steps:
            1. Embed: ``x = self.token_embeddings(x_t)``.
            2. ``positions = arange(T)`` on the input's device.
            3. Run every block in ``self.layers`` as ``x = layer(x, positions)``.
            4. Return ``self.lm_head(self.ln_final(x))``.
        Pitfalls:
            ``ln_final`` must come before the head (``test_denoiser_applies_ln_final_before_lm_head``
            zeroes its gain and expects all-zero logits).
        """
        x = self.token_embeddings(x_t)
        positions = torch.arange(x_t.shape[-1], device=x_t.device)
        for layer in self.layers:
            x = layer(x, positions)
        return self.lm_head(self.ln_final(x))


# --------------------------------------------------------------------------- #
# §3  The loss (negative ELBO, per token)
# --------------------------------------------------------------------------- #


def diffusion_loss(logits: torch.Tensor, x0: torch.Tensor, masked: torch.Tensor,
                   t: torch.Tensor) -> torch.Tensor:
    """Single-sample estimate of the masked-diffusion negative ELBO, in nats **per token**.

    Handout eq. 4:

        L = mean_b [ (1 / t_b) · Σ_{i : masked[b, i]} −log p_θ(x0[b, i] | x_t[b]) / T ]

    Cross-entropy at the masked positions only, weighted by ``1/t_b``: the weight is what
    turns BERT's masked-LM loss into an upper bound on ``−log p(x0) / T`` (§3). ``exp`` of
    the value is a perplexity upper bound.

    Args:
        logits: ``(B, T, V)`` denoiser output on ``x_t``.
        x0: ``(B, T)`` clean token ids (the targets).
        masked: ``(B, T)`` bool, True where ``x_t`` holds ``[MASK]``.
        t: ``(B,)`` the mask ratio each row was corrupted with.
    Returns:
        scalar tensor, the batch-mean per-token bound.
    Steps:
        1. ``logp = log_softmax(logits.float(), -1)`` and gather the target log-probabilities ``logp[b, i, x0[b, i]]`` → ``(B, T)``.
        2. Negate and zero out the unmasked positions (multiply by ``masked``).
        3. Sum over positions and divide by ``t`` per row → ``(B,)``.
        4. Divide by ``T`` and average over the batch.
    Pitfalls:
        Logits at unmasked positions must not matter (``test_loss_ignores_unmasked_positions``);
        an all-False ``masked`` gives exactly 0. ``test_loss_hand_computation`` checks the
        constant to 1e-6, so divide by ``T`` (the full length), not by the masked count.
    """
    B, T, V = logits.shape
    logp = torch.log_softmax(logits.float(), dim=-1)
    nll = -logp.gather(-1, x0.unsqueeze(-1)).squeeze(-1)  # (B, T)
    nll = nll * masked.to(nll.dtype)
    per_seq = nll.sum(dim=-1) / t.to(nll.dtype)  # (B,)
    return (per_seq / T).mean()


# --------------------------------------------------------------------------- #
# §4 / §5  Sampling, infilling, classifier-free guidance
# --------------------------------------------------------------------------- #


def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus filter on the last dim; keeps the token that crosses ``top_p``; renormalises."""
    if top_p >= 1.0:
        return probs
    sp, si = probs.sort(dim=-1, descending=True)
    drop = (sp.cumsum(-1) - sp) >= top_p
    sp = sp.masked_fill(drop, 0.0)
    out = torch.zeros_like(probs).scatter_(-1, si, sp)
    return out / out.sum(dim=-1, keepdim=True)


def predict_x0(logits: torch.Tensor, temperature: float, top_p: float,
               generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """One denoising prediction at every position: a token and its confidence.

    Greedy when ``temperature <= 0`` (argmax and its softmax probability); otherwise
    nucleus sampling from ``top_p_filter(softmax(logits / temperature))`` with the
    confidence being the probability of the *sampled* token under that filtered
    distribution. Confidence is what low-confidence remasking (§4) ranks by.

    Args:
        logits: ``(B, T, V)`` denoiser output.
        temperature: ``<= 0`` for argmax, otherwise the softmax temperature.
        top_p: nucleus mass in ``(0, 1]``; ``1.0`` disables the filter.
        generator: optional ``torch.Generator`` for ``multinomial``.
    Returns:
        ``(tokens, confidence)``: ``tokens (B, T)`` long, ``confidence (B, T)`` float in ``(0, 1]``.
    Steps:
        1. If ``temperature <= 0``: ``probs = softmax(logits.float(), -1)``; return ``probs.max(-1)`` as ``(conf, tok)`` → ``(tok, conf)``.
        2. Else ``probs = _top_p_filter(softmax(logits.float() / temperature, -1), top_p)``.
        3. ``tok = multinomial(probs.reshape(B * T, V), 1, generator=generator).reshape(B, T)``.
        4. ``conf = probs.gather(-1, tok[..., None]).squeeze(-1)``; return ``(tok, conf)``.
    Pitfalls:
        ``test_predict_x0_modes`` checks that the confidence is the filtered, tempered
        probability of the token actually drawn, not the maximum probability.
    """
    B, T, V = logits.shape
    if temperature <= 0:
        probs = torch.softmax(logits.float(), dim=-1)
        conf, tok = probs.max(dim=-1)
        return tok, conf
    probs = _top_p_filter(torch.softmax(logits.float() / temperature, dim=-1), top_p)
    tok = torch.multinomial(probs.reshape(B * T, V), 1, generator=generator).reshape(B, T)
    conf = probs.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
    return tok, conf


def unmask_schedule(num_masked: int, steps: int) -> list[int]:
    """How many tokens to reveal at each of ``steps`` denoising steps (linear schedule).

    LLaDA's ``get_num_transfer_tokens`` (handout eq. 7): the counts sum to ``num_masked``,
    differ by at most one, and the remainder goes to the *earliest* steps.

    Args:
        num_masked: ``n``, the number of masked positions to fill.
        steps: the number of denoising steps.
    Returns:
        list of ``steps`` ints, ``k_s = n // steps + [s < n mod steps]``.
    Steps:
        1. ``base, rem = divmod(num_masked, steps)``.
        2. Return ``[base + 1 if s < rem else base for s in range(steps)]``.
    Pitfalls:
        ``unmask_schedule(3, 5) == [1, 1, 1, 0, 0]``: late steps may reveal nothing
        (``test_unmask_schedule``).
    """
    base, rem = divmod(num_masked, steps)
    return [base + (1 if s < rem else 0) for s in range(steps)]


@torch.no_grad()
def denoise(model: MaskedDiffusionLM, x: torch.Tensor, steps: int, *,
            remasking: str = "low_confidence", block_length: int | None = None,
            temperature: float = 0.0, top_p: float = 1.0, cfg_scale: float = 0.0,
            cfg_keep: torch.Tensor | None = None,
            generator: torch.Generator | None = None,
            trajectory: list[torch.Tensor] | None = None) -> torch.Tensor:
    """The reverse process: fill every ``mask_id`` position of ``x`` in ``steps`` denoising steps per block.

    LLaDA's sampler (Algorithm 5) with semi-autoregressive blocks, handout §4. Blocks are
    consecutive chunks of the *masked columns in left-to-right order*, not of raw
    positions: with a ``P``-token prompt and ``block_length = 4`` the first block is
    positions ``P .. P+3``, and with several holes one block can span two holes. Within a
    block, each step predicts every position, reveals ``k_s`` still-masked positions of the
    block (the most confident, or a random subset) and re-masks the rest, hence the name
    "remasking". Prompt / context tokens are never changed. With ``cfg_scale = w > 0`` the
    logits are ``(1 + w) · cond − w · uncond`` where ``uncond`` runs the model on ``x`` with
    the ``cfg_keep`` positions masked (eq. 8).

    Args:
        model: the denoiser; ``model.mask_id`` marks the holes.
        x: ``(B, T)`` token ids with ``mask_id`` where text is to be generated.
        steps: denoising steps **per block**.
        remasking: ``"low_confidence"`` or ``"random"``; anything else raises ``ValueError``.
        block_length: masked columns per block; ``None`` = one block holding every masked column.
        temperature, top_p: passed to :func:`predict_x0`.
        cfg_scale: guidance weight ``w``; ``0`` disables guidance.
        cfg_keep: bool ``(T,)`` or ``(B, T)``, the prompt positions to mask for the unconditional pass (required when ``cfg_scale > 0``).
        generator: optional ``torch.Generator`` for sampling and random remasking.
        trajectory: optional list; a clone of ``x`` is appended after every step.
    Returns:
        ``(B, T)`` the completed ids, no ``mask_id`` left.
    Steps:
        1. Clone ``x``; collect ``masked_cols`` = columns where any row holds ``mask_id`` (return early if none); split them into ``blocks`` of ``block_length`` (or one block).
        2. For each block: build a bool ``in_block (T,)``, count masked positions per row inside it, and get one ``unmask_schedule(n_b, steps)`` per row.
        3. For each step: ``logits = model(x)``; if ``cfg_scale > 0``, ``logits = (1 + w) * logits - w * model(x.masked_fill(cfg_keep, mask_id))``.
        4. ``x0_pred, conf = predict_x0(logits, temperature, top_p, generator)``.
        5. ``score`` = ``conf`` for low-confidence remasking or ``rand`` (with ``generator``) for random; set it to ``-inf`` outside ``still_masked = (x == mask_id) & in_block``.
        6. Per row ``b`` with ``k = schedule[b][s] > 0``: ``idx = score[b].topk(k).indices``; write ``x[b, idx] = x0_pred[b, idx]``.
        7. If ``trajectory`` is a list, append ``x.clone()``; after all blocks return ``x``.
    Pitfalls:
        Blocks start after the prompt (``test_semi_autoregressive_blocks_start_after_prompt``);
        one step with greedy decoding must equal the argmax of a single forward
        (``test_one_step_equals_argmax_of_single_forward``); the CFG sign and scale are pinned
        by ``test_cfg_exact_oracle_one_step_greedy``; the trajectory must have exactly
        ``blocks × steps`` entries.
    """
    x = x.clone()
    B, T = x.shape
    mask_id = model.mask_id
    masked_cols = (x == mask_id).any(dim=0).nonzero().flatten().tolist()
    if not masked_cols:
        return x
    blk = len(masked_cols) if block_length is None else block_length
    blocks = [masked_cols[i:i + blk] for i in range(0, len(masked_cols), blk)]
    for cols in blocks:
        cols_t = torch.tensor(cols, device=x.device)
        in_block = torch.zeros(T, dtype=torch.bool, device=x.device)
        in_block[cols_t] = True
        # per-row count of masked positions in this block (rows may differ, e.g. infilling)
        n_masked = (x[:, cols_t] == mask_id).sum(dim=1)  # (B,)
        schedules = [unmask_schedule(int(n), steps) for n in n_masked.tolist()]
        for s in range(steps):
            logits = model(x)
            if cfg_scale > 0:
                assert cfg_keep is not None, "cfg needs cfg_keep (the prompt positions)"
                x_unc = x.masked_fill(cfg_keep.to(torch.bool).expand_as(x), mask_id)
                logits = (1 + cfg_scale) * logits - cfg_scale * model(x_unc)
            x0_pred, conf = predict_x0(logits, temperature, top_p, generator)
            still_masked = (x == mask_id) & in_block[None, :]
            if remasking == "random":
                score = torch.rand(x.shape, generator=generator, device=x.device)
            elif remasking == "low_confidence":
                score = conf
            else:
                raise ValueError(remasking)
            score = score.masked_fill(~still_masked, -float("inf"))
            for b in range(B):
                k = schedules[b][s]
                if k == 0:
                    continue
                idx = score[b].topk(k).indices
                x[b, idx] = x0_pred[b, idx]
            if trajectory is not None:
                trajectory.append(x.clone())
    return x


@torch.no_grad()
def generate(model: MaskedDiffusionLM, prompt: torch.Tensor | None, gen_length: int, steps: int,
             batch_size: int = 1, **kw) -> torch.Tensor:
    """Unconditional or prompted generation: append ``gen_length`` masks to the prompt and denoise.

    Args:
        model: the denoiser.
        prompt: ``(B, P)`` token ids, or ``None`` for ``batch_size`` empty prompts.
        gen_length: number of ``[MASK]`` tokens appended and filled.
        steps: denoising steps (per block if ``block_length`` is passed in ``kw``).
        batch_size: rows when ``prompt is None``.
        **kw: forwarded to :func:`denoise` (``remasking``, ``block_length``, ``temperature``, ``top_p``, ``cfg_scale``, ``generator``, ``trajectory``).
    Returns:
        ``(B, P + gen_length)`` ids; the first ``P`` columns equal ``prompt``.
    Steps:
        1. If ``prompt is None``, make an empty ``(batch_size, 0)`` long tensor on the model's device.
        2. ``x = cat([prompt, full((B, gen_length), mask_id)], dim=1)``.
        3. If ``kw.get("cfg_scale", 0) > 0`` and no ``cfg_keep`` was given, set ``cfg_keep`` to a bool ``(P + gen_length,)`` that is True on the prompt.
        4. Return ``denoise(model, x, steps, **kw)``.
    Pitfalls:
        Greedy generation must be deterministic and never leave a ``mask_id``
        (``test_generate_fills_all_masks_keeps_prompt_and_is_deterministic_greedy``).
    """
    device = next(model.parameters()).device
    if prompt is None:
        prompt = torch.empty(batch_size, 0, dtype=torch.long, device=device)
    B, P = prompt.shape
    x = torch.cat([prompt, torch.full((B, gen_length), model.mask_id, dtype=torch.long, device=device)], dim=1)
    if kw.get("cfg_scale", 0) > 0 and "cfg_keep" not in kw:
        keep = torch.zeros(P + gen_length, dtype=torch.bool, device=device)
        keep[:P] = True
        kw["cfg_keep"] = keep
    return denoise(model, x, steps, **kw)


@torch.no_grad()
def infill(model: MaskedDiffusionLM, x_with_holes: torch.Tensor, steps: int, **kw) -> torch.Tensor:
    """Fill-in-the-middle: denoise a sequence that has ``mask_id`` holes anywhere.

    Text on both sides of a hole is context; an AR model needs special FIM training for
    this, a masked diffusion model gets it from the same reverse process as generation
    (handout §5).

    Args:
        model: the denoiser.
        x_with_holes: ``(B, T)`` ids with ``mask_id`` wherever text is missing (start, middle, several spans).
        steps: denoising steps.
        **kw: forwarded to :func:`denoise`.
    Returns:
        ``(B, T)`` ids with every hole filled and every context token unchanged.
    Steps:
        1. Return ``denoise(model, x_with_holes, steps, **kw)``.
    Pitfalls:
        ``test_infill_only_changes_holes`` checks that no context token moves.
    """
    return denoise(model, x_with_holes, steps, **kw)


@torch.no_grad()
def window_nll_bound(model: MaskedDiffusionLM, x0: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """*Exact* NLL bound of a short window conditional on everything outside it, in **total nats**.

    For ``L`` window tokens masked independently at rate ``t ~ U(0, 1)``, the §3 bound
    integrates in closed form (handout eq. 6): a subset ``S`` of size ``k`` carries weight
    ``1 / (k · C(L, k))``, so

        bound = Σ_{k=1..L} (1/k) · mean_{|S| = k} Σ_{i ∈ S} −log p_θ(x0_i | x0 with S masked).

    For ``L = 1`` this is the conditional NLL of that token given everything else; for
    ``L = 2`` it is the average over the two generation orders of the chain-rule NLL.
    :func:`infill_auto` uses it to compare candidate fills of different lengths without
    Monte-Carlo noise.

    Args:
        model: the denoiser.
        x0: ``(B, T)`` complete ids (context plus the candidate window).
        start, end: the window is ``x0[:, start:end]``, ``1 <= end - start <= 10``.
    Returns:
        ``(B,)`` the bound in total nats (not per token).
    Steps:
        1. Assert ``1 <= L = end - start <= 10`` and that the window lies inside ``x0``.
        2. For ``k = 1..L`` enumerate ``itertools.combinations(range(start, end), k)``; record each subset, its weight ``1 / (k · C(L, k))``.
        3. For each row ``b``: expand ``x0[b]`` to ``(num_subsets, T)``, mask subset ``r`` in row ``r``, run the model once, ``log_softmax``.
        4. For each subset: gather ``−log p`` of the true tokens at its positions, sum, multiply by the weight, accumulate into ``total[b]``.
        5. Return ``total``.
    Pitfalls:
        ``test_window_nll_bound_is_exact_for_one_and_two_tokens`` checks ``L = 1`` against the
        plain conditional NLL and ``L = 2`` against the two-order average to 1e-5, and
        expects an ``AssertionError`` for ``L = 11``.
    """
    import itertools

    B, T = x0.shape
    L = end - start
    assert 1 <= L <= 10 and 0 <= start and end <= T, "window must hold 1..10 tokens inside x0"
    idx = list(range(start, end))
    rows, weights, members = [], [], []
    for k in range(1, L + 1):
        subsets = list(itertools.combinations(idx, k))
        for S in subsets:
            rows.append(torch.tensor(S, device=x0.device))
            weights.append(1.0 / (k * len(subsets)))
            members.append(len(S))
    total = torch.zeros(B, device=x0.device)
    for b in range(B):
        xs = x0[b].expand(len(rows), T).clone()
        for r, S in enumerate(rows):
            xs[r, S] = model.mask_id
        logp = torch.log_softmax(model(xs).float(), dim=-1)
        for r, S in enumerate(rows):
            ce = -logp[r, S].gather(-1, x0[b, S][:, None]).sum()
            total[b] += weights[r] * ce
    return total


@torch.no_grad()
def infill_auto(model: MaskedDiffusionLM, pieces: list[torch.Tensor], steps: int, *,
                hole_lengths=range(1, 7), n_candidates: int = 4, seed: int = 0,
                reject=None, **kw) -> tuple[torch.Tensor, list[tuple[int, int]], list[float]]:
    """Fill-in-the-middle when the span length is unknown: search hole lengths by the model's own likelihood.

    A masked diffusion LM cannot decide how long a span is: the number of ``[MASK]``
    tokens is fixed *before* denoising, and a hole that is too long gets padded with
    punctuation and a fresh clause. Holes are resolved left to right. For the current
    hole every ``L`` in ``hole_lengths`` is tried: ``L`` masks are inserted (later holes
    provisionally get the median candidate length so the right context stays in place),
    the **greedy** fill and then ``n_candidates`` sampled fills (one batch) are produced,
    each :func:`infill` call from a fresh generator seeded with ``seed``, every fill is
    scored with :func:`window_nll_bound`
    in **total** nats, and the lowest non-degenerate one wins. Degenerate = the fill's
    first token repeats the token before the hole, its last token repeats the token after
    it, or the optional ``reject(fill_ids, left_ids, right_ids)`` returns True; if every
    fill is degenerate the best unfiltered one is used. (Per-token scores would always
    prefer a long fill that opens a new, highly predictable sentence.)

    Args:
        model: the denoiser.
        pieces: list of ``k + 1`` 1-D long tensors, the context segments around ``k`` holes in reading order.
        steps: denoising steps per fill (capped at the number of masks in the sequence).
        hole_lengths: iterable of candidate lengths ``L >= 1`` (default ``range(1, 7)``).
        n_candidates: sampled fills per length scored alongside the greedy fill; sampling is skipped when ``kw["temperature"]`` is 0.
        seed: seed of the fresh generator used for every fill.
        reject: optional ``callable(fill_ids, left_ids, right_ids) -> bool`` marking a fill degenerate.
        **kw: forwarded to :func:`infill` (``temperature``, ``top_p``, ``remasking``, …); any ``generator`` in it is dropped.
    Returns:
        ``(filled, spans, scores)``: ``filled (T,)`` the complete ids, ``spans[j] = (start, end)``
        of hole ``j``'s fill inside ``filled``, ``scores[j]`` its bound in nats.
    Steps:
        1. Move every piece to the model's device; ``provisional`` = median of the sorted candidate lengths; ``n_samp = n_candidates`` if ``kw.get("temperature", 0) > 0`` else 0; ``greedy_kw = {**kw, temperature: 0, top_p: 1}``.
        2. While more than one segment remains: ``start = len(segs[0])``; note the token before (``prev_tok``) and after (``next_tok``) the hole.
        3. For each ``L``: build ``x`` = ``segs[0]`` + ``L`` masks + ``segs[1]`` + ``provisional`` masks + … as one row; ``steps_L = min(steps, number of masks)``.
        4. ``fills = [infill(x, steps_L, generator=Generator().manual_seed(seed), **greedy_kw)]`` plus, if ``n_samp``, ``infill(x.expand(n_samp, -1).clone(), steps_L, generator=<same seed>, **kw)``; ``filled = cat(fills)``.
        5. ``nll = window_nll_bound(model, filled, start, start + L)``; for each row keep the best overall (``fallback``) and the best non-degenerate (``best``).
        6. Take ``best`` (or ``fallback``); append ``(start, start + L)`` and its score; merge ``segs[0] + fill + segs[1]`` into one segment.
        7. Return ``(segs[0], spans, scores)``.
    Pitfalls:
        ``test_infill_auto_picks_lowest_bound_length_and_keeps_context`` replicates the search
        by hand with ``n_candidates=0``, so the greedy fill must use exactly
        ``min(steps, L)`` steps and a generator seeded with ``seed``; a rejected winner is
        skipped, and ``reject=lambda *_: True`` must fall back to the unfiltered best.
    """
    device = next(model.parameters()).device
    cands = list(hole_lengths)
    assert cands and all(L >= 1 for L in cands), "hole_lengths must be positive"
    provisional = sorted(cands)[len(cands) // 2]
    segs = [p.to(device).long().reshape(-1) for p in pieces]
    kw.pop("generator", None)
    n_samp = n_candidates if kw.get("temperature", 0.0) > 0 else 0
    greedy_kw = {**kw, "temperature": 0.0, "top_p": 1.0}
    spans: list[tuple[int, int]] = []
    scores: list[float] = []
    while len(segs) > 1:
        start = len(segs[0])  # everything before the current hole is already resolved
        prev_tok = segs[0][-1].item() if len(segs[0]) else None
        next_tok = segs[1][0].item() if len(segs[1]) else None
        best = None       # (nll, L, fill) among non-degenerate fills
        fallback = None   # (nll, L, fill) among all fills
        for L in cands:
            parts = []
            for i, seg in enumerate(segs):
                parts.append(seg)
                if i < len(segs) - 1:
                    n = L if i == 0 else provisional
                    parts.append(torch.full((n,), model.mask_id, dtype=torch.long, device=device))
            x = torch.cat(parts)[None]
            # a step that reveals nothing still costs a forward pass: never use more steps than masks
            steps_L = min(steps, int((x == model.mask_id).sum()))
            g = torch.Generator(device=device).manual_seed(seed)
            fills = [infill(model, x, steps_L, generator=g, **greedy_kw)]
            if n_samp:
                g = torch.Generator(device=device).manual_seed(seed)
                fills.append(infill(model, x.expand(n_samp, -1).clone(), steps_L, generator=g, **kw))
            filled = torch.cat(fills)  # (1 + n_samp, T)
            nll = window_nll_bound(model, filled, start, start + L)
            for j in range(filled.shape[0]):
                fill = filled[j, start:start + L]
                cand = (nll[j].item(), L, fill)
                if fallback is None or cand[0] < fallback[0]:
                    fallback = cand
                degenerate = (fill[0].item() == prev_tok or fill[-1].item() == next_tok
                              or (reject is not None and reject(fill, segs[0], segs[1])))
                if not degenerate and (best is None or cand[0] < best[0]):
                    best = cand
        nll_best, L, fill = best if best is not None else fallback
        spans.append((start, start + L))
        scores.append(nll_best)
        segs[0:2] = [torch.cat([segs[0], fill, segs[1]])]
    return segs[0], spans, scores


@torch.no_grad()
def estimate_nll_bound(model: MaskedDiffusionLM, x0: torch.Tensor, num_mc: int = 16,
                       prompt_len: int = 0, generator: torch.Generator | None = None,
                       low_discrepancy: bool = True, scheme: str = "bernoulli") -> torch.Tensor:
    """Monte-Carlo estimate of the per-token NLL upper bound of ``x0``, optionally conditional on a prompt.

    Two estimators of the *same* bound (handout eqs. 4 and 11). ``scheme="bernoulli"`` is
    the §3 training estimator: per round draw ``t``, mask every scored position
    independently with probability ``t``, accumulate ``Σ_masked −log p_θ(x0_i | x_t) / t``.
    ``scheme="fixed_count"`` is LLaDA's evaluator (``get_log_likelihood.py``): with ``n``
    scored positions draw ``l ~ U{1..n}``, mask *exactly* ``l`` of them, accumulate
    ``Σ_masked −log p_θ(x0_i | x_t) · n / l``. Same expectation, lower variance: the masked
    count never fluctuates for a given ``l`` and a one-token continuation is scored
    exactly in one round.

    Args:
        model: the denoiser.
        x0: ``(B, T)`` complete ids.
        num_mc: Monte-Carlo rounds.
        prompt_len: the first ``prompt_len`` positions are never masked and not scored; ``n = T − prompt_len``.
        generator: optional ``torch.Generator``.
        low_discrepancy: Bernoulli scheme only; stratify ``t`` across rounds as ``(u + r / num_mc) mod 1``.
        scheme: ``"bernoulli"`` or ``"fixed_count"``; anything else raises ``ValueError``.
    Returns:
        ``(B,)`` nats per scored token.
    Steps:
        1. ``n = T − prompt_len``; ``scored = arange(T) >= prompt_len``; ``keep = ~scored``; ``total = zeros(B)``.
        2. Per round, Bernoulli: ``t`` = one stratified scalar ``((u + r / num_mc) % 1).clamp(min=1e-3)`` expanded to ``(B,)`` (or ``sample_t(B, low_discrepancy=False)``); ``x_t, masked = forward_mask(x0, t, mask_id, keep=keep, generator)``; ``weight = 1 / t``.
        3. Per round, fixed count: ``l = randint(1, n + 1, (B,))``; rank the scored positions by random noise (kept positions get noise 2.0 so they rank last); ``masked = rank < l[:, None]``; ``x_t = x0.masked_fill(masked, mask_id)``; ``weight = n / l``.
        4. ``logp = log_softmax(model(x_t).float(), -1)``; ``nll = −gather(logp, x0) · masked``; ``total += nll.sum(-1) · weight``.
        5. Return ``total / num_mc / n``.
    Pitfalls:
        With one scored token the fixed-count scheme must equal the exact conditional NLL in
        a single round (``test_nll_bound_conditional_llada_fixed_count_scheme``); the
        Bernoulli scheme must converge to it over 3,000 rounds
        (``test_nll_bound_conditional_shape_and_prompt_never_masked``).
    """
    B, T = x0.shape
    n = T - prompt_len
    scored = torch.arange(T, device=x0.device) >= prompt_len
    keep = ~scored
    total = torch.zeros(B, device=x0.device)
    for r in range(num_mc):
        if scheme == "bernoulli":
            if low_discrepancy:
                u = torch.rand((), generator=generator, device=x0.device)
                t = ((u + r / num_mc) % 1.0).clamp(min=1e-3).expand(B)
            else:
                t = sample_t(B, low_discrepancy=False, generator=generator, device=x0.device)
            x_t, masked = forward_mask(x0, t, model.mask_id, keep=keep, generator=generator)
            weight = 1.0 / t
        elif scheme == "fixed_count":
            l_cnt = torch.randint(1, n + 1, (B,), generator=generator, device=x0.device)
            # rank the scored positions randomly per row; mask the first l of them
            noise = torch.rand((B, T), generator=generator, device=x0.device).masked_fill(keep, 2.0)
            rank = noise.argsort(dim=-1).argsort(dim=-1)  # 0 = smallest noise
            masked = rank < l_cnt[:, None]
            x_t = x0.masked_fill(masked, model.mask_id)
            weight = n / l_cnt.float()
        else:
            raise ValueError(scheme)
        logp = torch.log_softmax(model(x_t).float(), dim=-1)
        nll = -logp.gather(-1, x0.unsqueeze(-1)).squeeze(-1) * masked
        total += nll.sum(-1) * weight
    return total / num_mc / n


# --------------------------------------------------------------------------- #
# Helpers shared by the train / generate scripts
# --------------------------------------------------------------------------- #


def training_step_loss(model: MaskedDiffusionLM, x0: torch.Tensor, low_discrepancy: bool = True,
                       generator: torch.Generator | None = None) -> torch.Tensor:
    """One training step's loss: sample ``t``, corrupt, run the denoiser, weight the masked cross-entropy.

    Args:
        model: the denoiser.
        x0: ``(B, T)`` clean ids from the data loader.
        low_discrepancy: stratify ``t`` across the batch (§1).
        generator: optional ``torch.Generator`` for ``t`` and the masks.
    Returns:
        scalar loss, nats per token (an NELBO estimate).
    Steps:
        1. ``t = sample_t(B, low_discrepancy, generator=generator, device=x0.device)``.
        2. ``x_t, masked = forward_mask(x0, t, model.mask_id, generator=generator)``.
        3. Return ``diffusion_loss(model(x_t), x0, masked, t)``.
    Pitfalls:
        ``test_low_discrepancy_t_reduces_batch_loss_variance`` compares the variance of 40
        batch losses with and without stratification; both draws must go through ``generator``.
    """
    t = sample_t(x0.shape[0], low_discrepancy=low_discrepancy, generator=generator, device=x0.device)
    x_t, masked = forward_mask(x0, t, model.mask_id, generator=generator)
    return diffusion_loss(model(x_t), x0, masked, t)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters (the AR model's count plus one ``d_model`` row for ``[MASK]``)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
