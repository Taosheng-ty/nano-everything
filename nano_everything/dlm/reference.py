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

    Spec:
      * ``low_discrepancy=False``: i.i.d. ``t_b ~ U[eps, 1]``.
      * ``low_discrepancy=True`` (MDLM): one uniform ``u``, then
        ``t_b = (u + b / B) mod 1`` for ``b = 0..B-1`` — a stratified sample whose sorted
        values are spaced exactly ``1/B`` apart. Same marginal, far lower variance of the
        batch loss (the loss weight 1/t is heavy-tailed near 0).
      * Returned values are clamped below by ``eps`` so the 1/t weight stays finite.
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
    """``q(x_t | x_0)``: replace each token of ``x0 (B, T)`` by ``mask_id`` independently
    with probability ``t[b]``. Positions where ``keep`` (bool ``(B, T)`` or ``(T,)``) is
    True are never masked (prompts, §5). Returns ``(x_t, masked)`` with ``masked`` the
    bool mask of replaced positions.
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
    try that (LLaDA-style "adaptation" starts from an AR model).
    """

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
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
        already tells the model where it is in the process (LLaDA, Appendix B.1).
      * ``forward(x_t) -> (B, T, vocab_size)`` logits at **every** position; the loss
        picks the masked ones.
    """

    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int,
                 num_heads: int, d_ff: int, rope_theta: float = 10000.0, device=None, dtype=None) -> None:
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
    """Continuous-time masked-diffusion NELBO estimate, in nats **per token**.

    ``logits (B, T, V)``, ``x0 (B, T)``, ``masked (B, T)`` bool, ``t (B,)``.

        L = mean_b [ (1 / t_b) · Σ_{i masked} −log p_θ(x0[b,i] | x_t[b]) / T ]

    Spec: cross-entropy only at masked positions (use ``modules.cross_entropy`` or a
    numerically stable log-softmax gather), sum per sequence, multiply by ``1/t_b``,
    divide by the sequence length ``T``, mean over the batch. Unmasked positions
    contribute nothing. The result is an unbiased single-sample estimate of an upper
    bound on ``−log p(x0) / T``; ``exp`` of it is a perplexity upper bound.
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
    """One denoising prediction at every position.

    Spec: ``temperature <= 0`` → argmax and its probability under the plain softmax.
    Otherwise ``probs = top_p_filter(softmax(logits / temperature))``, sample one token
    per position with ``generator``, and return ``(tokens (B, T), confidence (B, T))``
    where confidence is the probability of the chosen token under ``probs``. Confidence is
    what low-confidence remasking (§4) ranks by.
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
    """How many tokens to reveal at each of ``steps`` steps (linear schedule): the counts
    sum to ``num_masked``, differ by at most one, and the remainder goes to the *earliest*
    steps (LLaDA's ``get_num_transfer_tokens``)."""
    base, rem = divmod(num_masked, steps)
    return [base + (1 if s < rem else 0) for s in range(steps)]


@torch.no_grad()
def denoise(model: MaskedDiffusionLM, x: torch.Tensor, steps: int, *,
            remasking: str = "low_confidence", block_length: int | None = None,
            temperature: float = 0.0, top_p: float = 1.0, cfg_scale: float = 0.0,
            cfg_keep: torch.Tensor | None = None,
            generator: torch.Generator | None = None,
            trajectory: list[torch.Tensor] | None = None) -> torch.Tensor:
    """Reverse process: fill every ``mask_id`` position of ``x (B, T)``; other positions are
    fixed (prompt / infilling context). Returns the completed ``(B, T)``.

    Spec (LLaDA Algorithm 4 + semi-autoregressive blocks):
      * Masked positions are processed in consecutive **blocks** of ``block_length``
        tokens (``None`` → one block = all masked positions at once). A block is a chunk
        of the *masked columns in left-to-right order*, not of raw positions: with a
        prompt of ``P`` tokens the first block is positions ``P .. P+block_length-1``, and
        with several holes a block can span two holes. Prompt / context tokens never count
        toward a block. Within a block, ``steps`` denoising steps run; each step reveals
        ``unmask_schedule(block_size, steps)[s]`` tokens (per row, since rows may have
        different numbers of masks in the block).
      * Each step: ``logits = model(x)``; §5 CFG: if ``cfg_scale > 0`` also run the model
        on ``x`` with the ``cfg_keep`` positions replaced by ``mask_id`` (the
        *unconditional* input) and use ``logits = (1 + w) · cond − w · uncond``.
        Then ``x0_pred, conf = predict_x0(...)``.
      * Choose which still-masked positions *in the current block* to reveal:
        ``remasking == "low_confidence"`` → the ``k`` highest-confidence ones;
        ``"random"`` → ``k`` uniformly at random. Positions outside the block and
        already-revealed positions are never changed. Write ``x0_pred`` into the chosen
        positions. (Equivalently: predict everything, then re-mask all but the top-k —
        hence the name.)
      * If ``trajectory`` is a list, append a clone of ``x`` after each step.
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
    """Unconditional (``prompt=None``) or prompted generation: append ``gen_length``
    ``[MASK]`` tokens to the prompt and :func:`denoise`. Returns ``(B, P + gen_length)``.
    With ``cfg_scale > 0`` the prompt positions are the ``cfg_keep`` set."""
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
    """Fill-in-the-middle: ``x_with_holes (B, T)`` contains ``mask_id`` wherever text is
    missing (anywhere — start, middle, several spans). Everything else is context on both
    sides. An AR model cannot do this without special FIM training; here it is the same
    reverse process as generation."""
    return denoise(model, x_with_holes, steps, **kw)


@torch.no_grad()
def window_nll_bound(model: MaskedDiffusionLM, x0: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """*Exact* NLL bound of the short window ``x0[:, start:end]`` conditional on everything
    else in ``x0 (B, T)``, in **total nats** (not per token). Returns ``(B,)``.

    Spec. For a window of ``L`` tokens masked independently with rate ``t ~ U(0,1)``, the
    §3 ELBO integrates in closed form: each subset size ``k`` carries weight ``1/L`` and
    the subsets of that size are equally likely, so

        bound = Σ_{k=1..L} (1/k) · mean_{S ⊆ window, |S|=k} Σ_{i∈S} −log p(x_i | x with S masked).

    Enumerate all ``2^L − 1`` non-empty subsets, run them as one batch, and sum. For
    ``L = 1`` this is the exact conditional NLL (compare the Monte-Carlo estimator in
    :func:`estimate_nll_bound`, which needs thousands of rounds for the same number); for
    ``L = 2`` it is the average over the two generation orders of the chain-rule NLL.
    Limited to ``L ≤ 10`` (1023 rows). Used by :func:`infill_auto` to compare candidate
    fills of different lengths without Monte-Carlo noise.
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
    """Fill-in-the-middle when the span length is unknown. ``pieces`` are the ``k+1``
    context segments (1-D token tensors) around ``k`` holes, in reading order.

    A masked diffusion LM cannot decide how long a span is: the number of ``[MASK]``
    tokens is fixed *before* denoising, and a hole that is too long gets padded with
    punctuation and a fresh clause. The practical fix is a search by likelihood:

      * holes are resolved left to right; for the current hole try every ``L`` in
        ``hole_lengths`` (later, unresolved holes provisionally get the median candidate
        length so the right context stays in place);
      * for each ``L``: insert ``L`` masks and produce ``1 + n_candidates`` fills in one
        batch: the **greedy** fill (temperature 0, top-p 1) plus ``n_candidates`` samples
        at the caller's temperature/top-p (skipped when the temperature is 0), all from a
        fresh generator seeded with ``seed``; score every fill with
        :func:`window_nll_bound` — the exact bound on ``−log p(fill | both sides)`` in
        **total** nats — and keep the lowest across lengths and candidates. (Per-token
        scores would always prefer a long fill that opens a new, highly predictable
        sentence; the total is the model's own answer to "which completion is most
        probable here".)
      * **degenerate fills are skipped**: a fill whose first token repeats the token just
        before the hole or whose last token repeats the token just after it (the
        likelihood criterion loves "The [The girl]"), and any fill for which the optional
        ``reject(fill_ids, left_ids, right_ids) -> bool`` says so (``dlm_play`` passes a
        text-level test: pure punctuation, or the same *word* as its neighbour regardless
        of the leading-space token variant; a lone "," costs almost nothing in nats but is
        never what the user wants). If every candidate is degenerate the best unfiltered
        one is returned;
      * the winning fill becomes context, and the next hole is searched.

    Returns ``(filled (T,), spans, scores)``: ``spans[j] = (start, end)`` of hole ``j``'s
    fill in ``filled`` and ``scores[j]`` its bound in nats. Cost per hole:
    ``len(hole_lengths)`` denoising runs (batch ``1 + n_candidates``, ``steps`` forward
    passes each, capped at the number of masks) plus one batched scoring forward per
    candidate, versus a single denoising run for a fixed length.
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
    """Monte-Carlo estimate of the per-token NLL upper bound for each sequence of ``x0``,
    optionally conditional on the first ``prompt_len`` tokens. Returns ``(B,)`` in
    nats/token. Two estimators of the *same* bound:

    ``scheme="bernoulli"`` (the §3 training estimator): for each of ``num_mc`` rounds draw
    ``t`` (one per sequence; low-discrepancy across rounds is fine too), mask every scored
    position independently with probability ``t`` (``keep = positions < prompt_len``), run
    the model, accumulate ``Σ_{masked} −log p(x0_i | x_t) / t``.

    ``scheme="fixed_count"`` (LLaDA's evaluator, ``get_log_likelihood.py``): with ``n``
    scored positions, draw ``l`` uniformly from ``{1, …, n}`` per sequence, mask *exactly*
    ``l`` of the scored positions (a random subset), and accumulate
    ``Σ_{masked} −log p(x0_i | x_t) · n / l``. Same expectation (integrating the Bernoulli
    count over ``t`` gives each ``l`` weight ``1/n`` and each size-``l`` subset equal
    weight, which is also how :func:`window_nll_bound` enumerates it) but lower variance:
    the number of masked tokens never fluctuates for a given ``l``, and a one-token
    continuation is scored exactly in a single round (``l = 1``, weight 1).

    Divide by ``num_mc`` and by ``n = T − prompt_len``. The §6 table reports the
    ``fixed_count`` number; training logs use ``bernoulli`` because it is the loss.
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
    """One training loss: sample ``t``, mask, forward, :func:`diffusion_loss`."""
    t = sample_t(x0.shape[0], low_discrepancy=low_discrepancy, generator=generator, device=x0.device)
    x_t, masked = forward_mask(x0, t, model.mask_id, generator=generator)
    return diffusion_loss(model(x_t), x0, masked, t)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
