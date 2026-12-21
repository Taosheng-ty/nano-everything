"""Speculative decoding on the base ``TransformerLM`` — reference solution for ``modules/18_specdec/README.md``.

The target model is frozen throughout; everything that is trained is a *drafter*. Four
drafters share one verification loop (:func:`speculative_generate`), so the loop, the
acceptance rule and the bookkeeping are written once and every drafter is a plug-in:

  §1  speculative sampling  a small draft LM proposes γ tokens one at a time; the target
                            verifies all of them in one forward through its KV cache; the
                            rejection rule keeps the target's distribution exactly
                            (Leviathan et al. 2023; Chen et al. 2023)
  §2  Medusa heads          K extra heads on the target's last hidden state predict the
                            next K tokens in parallel, no second model (Cai et al. 2024)
  §3  EAGLE                 a one-layer drafter on the target's *features*: input fusion of
                            [feature ; token embedding], autoregressive drafting, the
                            target's embedding and LM head reused (Li et al. 2024)
  §4  DFlash                a block-diffusion drafter: anchor + (B−1) [MASK] tokens filled
                            in ONE forward, bidirectional inside the block, with the target's
                            multi-layer features injected as extra keys/values at every
                            draft layer (Chen, Liang, Liu 2026)
  §5  experiments           τ (accepted length) and wall-clock speedup at batch 1

Shared machinery: :class:`CachedLM` wraps any ``TransformerLM`` with a static KV cache,
rollback, and per-layer hidden states (the features the drafters consume); :class:`FeatureBank`
stores those hidden states for every committed token. Module 1 (``modules/01_engine``) built
the cache and the rejection rule inside a serving engine; here they are the stage on which
the drafters compete.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from nano_everything.core.modules import (
    Embedding,
    Linear,
    RMSNorm,
    RotaryPositionalEmbedding,
    SwiGLU,
    TransformerBlock,
    TransformerLM,
    scaled_dot_product_attention,
    silu,
)

METHODS = ("draft_lm", "medusa", "eagle", "dflash")


# --------------------------------------------------------------------------- #
# Shared: a TransformerLM with a static KV cache that also returns its hidden states
# --------------------------------------------------------------------------- #


class LayerKV:
    """Pre-allocated K/V of one layer, ``(B, H, max_len, d_h)``, with a cursor.

    ``append(k, v)`` writes ``T`` new positions at ``[len, len + T)`` and returns views of
    everything valid so far; ``truncate(n)`` moves the cursor back (speculative rollback).
    Positions are implicit: slot ``j`` always holds token position ``j``.
    """

    def __init__(self, batch: int, heads: int, max_len: int, d_head: int, device=None, dtype=None) -> None:
        self.k = torch.empty(batch, heads, max_len, d_head, device=device, dtype=dtype)
        self.v = torch.empty_like(self.k)
        self.max_len = max_len
        self.len = 0

    def append(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = k.shape[-2]
        if self.len + t > self.max_len:
            raise ValueError(f"KV cache overflow: {self.len} + {t} > {self.max_len}")
        self.k[:, :, self.len:self.len + t] = k
        self.v[:, :, self.len:self.len + t] = v
        self.len += t
        return self.k[:, :, :self.len], self.v[:, :, :self.len]

    def truncate(self, n: int) -> None:
        self.len = max(0, min(n, self.len))


class KVCache:
    """One :class:`LayerKV` per layer; ``len`` is the number of cached token positions."""

    def __init__(self, num_layers: int, batch: int, heads: int, max_len: int, d_head: int, device=None, dtype=None) -> None:
        self.layers = [LayerKV(batch, heads, max_len, d_head, device, dtype) for _ in range(num_layers)]
        self.max_len = max_len

    @property
    def len(self) -> int:
        return self.layers[0].len

    def truncate(self, n: int) -> None:
        for layer in self.layers:
            layer.truncate(n)

    def __getitem__(self, i: int) -> LayerKV:
        return self.layers[i]


def attend_with_cache(attn, x: torch.Tensor, positions: torch.Tensor, rope: RotaryPositionalEmbedding,
                      cache: LayerKV | None) -> torch.Tensor:
    """Causal multi-head attention of ``modules.MultiHeadSelfAttention`` *through a cache*.

    ``attn`` supplies ``q_proj / k_proj / v_proj / output_proj`` and ``num_heads``; ``x`` is
    ``(B, T, d_model)`` (already normed); ``positions`` ``(T,)`` are the absolute positions
    of the ``T`` new tokens, which must be ``cache.len, …, cache.len + T − 1`` when a cache is
    given. New K/V are RoPE'd and appended; the mask lets query ``i`` see cached keys
    ``j ≤ positions[i]``. Returns ``(B, T, d_model)``. (Module 1's cached forward, in one
    function; given here so the drafters can share it.)
    """
    B, T, _ = x.shape
    H = attn.num_heads
    q = rearrange(attn.q_proj(x), "b t (h d) -> b h t d", h=H)
    k = rearrange(attn.k_proj(x), "b t (h d) -> b h t d", h=H)
    v = rearrange(attn.v_proj(x), "b t (h d) -> b h t d", h=H)
    q, k = rope(q, positions), rope(k, positions)
    if cache is not None:
        start = cache.len
        k, v = cache.append(k, v)
    else:
        start = 0
    key_pos = torch.arange(k.shape[-2], device=x.device)
    mask = key_pos[None, :] <= (start + torch.arange(T, device=x.device))[:, None]
    out = scaled_dot_product_attention(q, k, v, mask)
    return attn.output_proj(rearrange(out, "b h t d -> b t (h d)"))


@dataclass
class LMOutput:
    """What one forward of :class:`CachedLM` returns: logits ``(B, T, V)``, the hidden state
    after every layer (``hidden[0]`` is the embedding output, ``hidden[l]`` the output of layer
    ``l``, each ``(B, T, D)``), and ``final`` = ``ln_final(hidden[-1])``, the vector the LM head
    reads (Medusa's input)."""

    logits: torch.Tensor
    hidden: list[torch.Tensor]
    final: torch.Tensor


class CachedLM(nn.Module):
    """A frozen or trainable ``TransformerLM`` run through a KV cache, exposing hidden states.

    The base ``TransformerLM.forward`` recomputes the whole prefix and discards every hidden
    state. This wrapper re-implements the forward from the model's own sub-modules
    (``token_embeddings``, ``layers[i].ln1/attn/ln2/ffn``, ``ln_final``, ``lm_head``) so that
    (i) K/V of earlier tokens are read from a :class:`KVCache` and (ii) the per-layer hidden
    states come back with the logits. The RoPE table is rebuilt with ``max_len`` rows (the
    base checkpoint's table only covers its training context).
    """

    def __init__(self, lm: TransformerLM, max_len: int = 2048, rope_theta: float = 10000.0) -> None:
        super().__init__()
        self.lm = lm
        self.num_layers = len(lm.layers)
        self.num_heads = lm.layers[0].attn.num_heads
        self.d_model = lm.token_embeddings.weight.shape[1]
        self.vocab_size = lm.lm_head.weight.shape[0]
        self.d_head = self.d_model // self.num_heads
        self.max_len = max_len
        self.rope = RotaryPositionalEmbedding(rope_theta, self.d_head, max_len)

    @property
    def device(self) -> torch.device:
        return self.lm.lm_head.weight.device

    def new_cache(self, batch: int = 1, max_len: int | None = None) -> KVCache:
        w = self.lm.lm_head.weight
        return KVCache(self.num_layers, batch, self.num_heads, max_len or self.max_len, self.d_head, w.device, w.dtype)

    def forward(self, ids: torch.Tensor, cache: KVCache | None = None, start: int | None = None) -> LMOutput:
        """``ids (B, T)`` are the new tokens at positions ``start, …, start + T − 1``
        (``start`` defaults to ``cache.len``, or 0 without a cache)."""
        if start is None:
            start = cache.len if cache is not None else 0
        positions = start + torch.arange(ids.shape[1], device=ids.device)
        x = self.lm.token_embeddings(ids)
        hidden = [x]
        for i, layer in enumerate(self.lm.layers):
            x = x + attend_with_cache(layer.attn, layer.ln1(x), positions, self.rope, cache[i] if cache is not None else None)
            x = x + layer.ffn(layer.ln2(x))
            hidden.append(x)
        final = self.lm.ln_final(x)
        return LMOutput(self.lm.lm_head(final), hidden, final)


@torch.no_grad()
def greedy_generate(model: CachedLM, ids: torch.Tensor, max_new: int, eos_id: int | None = None) -> torch.Tensor:
    """The plain loop every speculative method is measured against: prefill, then one target
    forward per token through the cache. ``ids (B, T)`` → ``(B, T + n)`` (``n ≤ max_new``)."""
    cache = model.new_cache(ids.shape[0], ids.shape[1] + max_new + 1)
    logits = model(ids, cache).logits[:, -1]
    out = [ids]
    for _ in range(max_new):
        nxt = logits.argmax(-1, keepdim=True)
        out.append(nxt)
        if eos_id is not None and ids.shape[0] == 1 and int(nxt) == eos_id:
            break
        logits = model(nxt, cache).logits[:, -1]
    return torch.cat(out, dim=1)


@torch.no_grad()
def sample_generate(model: CachedLM, ids: torch.Tensor, max_new: int, temperature: float,
                    generator: torch.Generator | None = None) -> torch.Tensor:
    """Batched ancestral sampling through the cache (used to generate the drafters' training
    data from the target). ``ids (B, T)`` → ``(B, T + max_new)``."""
    cache = model.new_cache(ids.shape[0], ids.shape[1] + max_new + 1)
    logits = model(ids, cache).logits[:, -1]
    out = [ids]
    for _ in range(max_new):
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator)
        out.append(nxt)
        logits = model(nxt, cache).logits[:, -1]
    return torch.cat(out, dim=1)


class FeatureBank:
    """The target's hidden states for every *committed* token, kept by the verification loop.

    After a verification forward, the hidden states of the accepted positions are appended;
    they are exact (they came from the target), so the bank only grows and is never rolled
    back. Invariant of the loop: with ``S`` committed tokens the bank holds positions
    ``0 … S − 2`` (the last committed token has not been fed to the target yet).
    ``hidden[l]`` is ``(1, len, D)`` for layer ``l`` (0 = embeddings) and ``final`` is the
    normed last hidden state.
    """

    def __init__(self, num_layers: int, d_model: int, max_len: int, device=None, dtype=None) -> None:
        self._hidden = torch.empty(num_layers + 1, 1, max_len, d_model, device=device, dtype=dtype)
        self._final = torch.empty(1, max_len, d_model, device=device, dtype=dtype)
        self.len = 0

    def append(self, out: LMOutput, n: int) -> None:
        """Store the first ``n`` positions of ``out`` (batch 1)."""
        for l_idx, h in enumerate(out.hidden):
            self._hidden[l_idx, :, self.len:self.len + n] = h[:, :n]
        self._final[:, self.len:self.len + n] = out.final[:, :n]
        self.len += n

    def hidden(self, layer: int, start: int = 0, end: int | None = None) -> torch.Tensor:
        return self._hidden[layer, :, start:self.len if end is None else end]

    def final(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        return self._final[:, start:self.len if end is None else end]


# --------------------------------------------------------------------------- #
# §1  Speculative sampling: the acceptance rule and the loop
# --------------------------------------------------------------------------- #


def residual_distribution(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """The distribution a rejected draft is re-sampled from: ``norm(max(0, p − q))``.

    When the draft token ``x ~ q`` is rejected (with probability ``1 − min(1, p(x)/q(x))``),
    sampling the replacement from ``p'(x) = max(0, p(x) − q(x)) / Σ max(0, p − q)`` makes the
    accepted-or-replaced token exactly ``p``-distributed (Leviathan et al. 2023, Appendix A.1).
    Falls back to ``p`` itself when ``p == q`` (the residual would be all zeros).

    Args:
        p: ``(V,)`` target probabilities at this position.
        q: ``(V,)`` draft probabilities at this position.

    Returns:
        ``(V,)`` probabilities summing to 1.

    Steps:
        1. ``r = (p - q).clamp_min(0)``.
        2. ``z = r.sum()``; if ``z <= 0`` return ``p``.
        3. Return ``r / z``.

    Pitfalls:
        ``test_residual_distribution`` checks that the result is zero wherever ``q ≥ p`` and
        sums to 1; the ``p == q`` fallback is what makes a perfect drafter lossless rather
        than a division by zero.
    """
    r = (p - q).clamp_min(0.0)
    z = r.sum()
    if z <= 0:
        return p
    return r / z


def speculative_accept(target_probs: torch.Tensor, draft_tokens: torch.Tensor, draft_probs: torch.Tensor | None,
                       generator: torch.Generator | None = None) -> list[int]:
    """Verify γ draft tokens against the target's distributions (Leviathan Alg. 1; Chen Alg. 2).

    For ``j = 0 … γ − 1`` with ``x = draft_tokens[j]``, ``p = target_probs[j]``,
    ``q = draft_probs[j]``: accept ``x`` with probability ``min(1, p(x) / q(x))``; on the first
    rejection sample a replacement from :func:`residual_distribution` and stop. If every
    draft is accepted, sample one *bonus* token from ``target_probs[γ]`` (the target's
    distribution after the last draft, which the verification forward produced for free).
    The returned sequence is distributed exactly as token-by-token sampling from the target.

    Args:
        target_probs: ``(γ + 1, V)`` target probabilities at the draft positions and the bonus position
            (temperature already applied).
        draft_tokens: ``(γ,)`` proposed token ids.
        draft_probs: ``(γ, V)`` the drafter's probabilities, or ``None`` for a deterministic
            drafter (a point mass on each proposed token).
        generator: torch RNG for reproducibility.

    Returns:
        List of ``n + 1`` new token ids, ``0 ≤ n ≤ γ`` of them accepted drafts.

    Steps:
        1. Loop over the drafts; ``q_x = draft_probs[j, x]`` (1.0 when ``draft_probs`` is None).
        2. Draw ``r ~ U[0, 1)``; accept iff ``r * q_x < p[x]`` (equivalent to ``r < min(1, p/q)``).
        3. On rejection: build ``q`` (the point mass ``one_hot(x)`` for a deterministic drafter),
           sample from ``residual_distribution(p, q)``, append, return.
        4. All accepted: sample from ``target_probs[γ]``, append, return.

    Pitfalls:
        ``test_speculative_sampling_matches_target_distribution`` draws 20k samples and runs a
        chi-square test on the first and second output tokens: accepting with probability
        ``p(x)`` alone (ignoring ``q``), accepting every draft the target gives non-zero
        probability, or re-sampling from ``p`` instead of the residual, all fail it.
    """
    out: list[int] = []
    gamma = draft_tokens.shape[0]
    for j in range(gamma):
        x = int(draft_tokens[j])
        p = target_probs[j]
        q = draft_probs[j] if draft_probs is not None else None
        q_x = float(q[x]) if q is not None else 1.0
        r = torch.rand((), generator=generator, device=p.device)
        if float(r) * q_x < float(p[x]):
            out.append(x)
            continue
        if q is None:
            q = torch.zeros_like(p)
            q[x] = 1.0
        out.append(int(torch.multinomial(residual_distribution(p, q), 1, generator=generator)))
        return out
    out.append(int(torch.multinomial(target_probs[gamma], 1, generator=generator)))
    return out


def greedy_accept(target_logits: torch.Tensor, draft_tokens: torch.Tensor) -> list[int]:
    """Greedy verification: keep the longest prefix of drafts equal to the target's argmax.

    With temperature 0 the target's "distribution" is a point mass on its argmax, so the
    acceptance rule reduces to an exact match test, and the replacement / bonus token is
    the target's argmax at the first mismatch (or after the last draft).

    Args:
        target_logits: ``(γ + 1, V)`` target logits at the draft positions and the bonus position.
        draft_tokens: ``(γ,)`` proposed token ids.

    Returns:
        List of ``n + 1`` tokens: the ``n`` matching drafts, then the target's argmax at position ``n``.

    Steps:
        1. ``top = target_logits.argmax(-1)`` of shape ``(γ + 1,)``.
        2. ``n`` = number of leading positions with ``top[j] == draft_tokens[j]``.
        3. Return ``draft_tokens[:n].tolist() + [top[n]]``.

    Pitfalls:
        Stop at the FIRST mismatch; later coincidental matches are not acceptable because the
        target's argmax there was conditioned on a draft prefix it rejected
        (``test_greedy_accept_stops_at_first_mismatch``).
    """
    top = target_logits.argmax(-1)
    gamma = draft_tokens.shape[0]
    n = 0
    while n < gamma and int(top[n]) == int(draft_tokens[n]):
        n += 1
    return draft_tokens[:n].tolist() + [int(top[n])]


def expected_tau(alpha: float, gamma: int) -> float:
    """Expected accepted length per verification step when each draft token is accepted
    independently with probability ``alpha`` (Leviathan et al. 2023, eq. 1):

        E[τ] = (1 − α^{γ+1}) / (1 − α),   τ ∈ {1, …, γ + 1}.

    Args:
        alpha: per-token acceptance rate in ``[0, 1]``.
        gamma: number of draft tokens per step.

    Returns:
        The expectation as a float (``gamma + 1`` when ``alpha == 1``).

    Steps:
        1. Handle ``alpha >= 1`` (return ``gamma + 1``).
        2. Return ``(1 - alpha ** (gamma + 1)) / (1 - alpha)``.
    """
    if alpha >= 1.0:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


class Drafter(nn.Module):
    """Interface every drafter implements for :func:`speculative_generate` (batch 1).

    ``reset()`` clears per-sequence state; ``propose(ids, bank, temperature, generator)``
    returns ``(tokens (γ,), probs (γ, V) or None)`` given the committed ids ``(S,)`` and the
    :class:`FeatureBank` holding the target's hidden states for positions ``0 … S − 2``.
    ``gamma`` is the number of tokens proposed per step.
    """

    gamma: int = 0

    def reset(self) -> None:  # pragma: no cover - overridden
        pass

    def propose(self, ids: torch.Tensor, bank: FeatureBank, temperature: float,
                generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:  # pragma: no cover
        raise TypeError(f"{type(self).__name__} must implement propose()")


def _draw(logits: torch.Tensor, temperature: float, generator: torch.Generator | None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Greedy (``temperature <= 0``) → ``(argmax, None)``; else sample from
    ``softmax(logits / temperature)`` and return ``(token, probs)``. ``logits`` is ``(..., V)``."""
    if temperature <= 0:
        return logits.argmax(-1), None
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    tok = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator).reshape(probs.shape[:-1])
    return tok, probs


def _sync_prefix(cached_prefix: list[int], ids: torch.Tensor, cache_truncate) -> int:
    """How many cached entries are still valid: the longest common prefix of what the drafter
    cached (committed tokens + its own earlier drafts) and the now-committed ``ids``.
    Truncates the cache to that length and returns it."""
    n = 0
    limit = min(len(cached_prefix), ids.shape[0])
    while n < limit and cached_prefix[n] == int(ids[n]):
        n += 1
    cache_truncate(n)
    del cached_prefix[n:]
    return n


class DraftLMDrafter(Drafter):
    """§1: a small autoregressive ``TransformerLM`` as the drafter, with its own KV cache.

    The draft model is independent of the target (its own embeddings, layers and head); it
    only has to agree with the target often enough. Its cache holds the committed tokens plus
    the drafts it produced last time; on the next call the entries that were accepted are
    kept and the rest rolled back (:func:`_sync_prefix`), so each committed token is
    processed once.
    """

    def __init__(self, draft: CachedLM, gamma: int = 4) -> None:
        super().__init__()
        self.draft = draft
        self.gamma = gamma
        self.cache: KVCache | None = None
        self.cached: list[int] = []

    def reset(self) -> None:
        self.cache = self.draft.new_cache(1)
        self.cached = []

    @torch.no_grad()
    def propose(self, ids: torch.Tensor, bank: FeatureBank, temperature: float,
                generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Draft γ tokens autoregressively with the small LM.

        Args:
            ids: ``(S,)`` committed token ids (prompt + everything accepted so far).
            bank: unused by this drafter (it does not look at the target's features).
            temperature: 0 for greedy drafts, else the sampling temperature (must equal the
                target's, so the rejection rule compares like with like).
            generator: RNG for sampled drafts.

        Returns:
            ``(tokens (γ,), probs (γ, V) or None)``.

        Steps:
            1. ``n = _sync_prefix(self.cached, ids, self.cache.truncate)``: keep the cache
               entries that match the committed ids.
            2. Feed ``ids[n:]`` (at least the last committed token) through the draft LM with
               the cache; take the last logits row.
            3. Repeat γ times: ``tok, probs = _draw(logits, temperature, generator)``; record
               the token (and probs); feed it to get the next logits (skip the feed after the
               last draft).
            4. Extend ``self.cached`` with the committed and drafted tokens that are now in the
               cache (all of ``ids[n:]`` and the first γ − 1 drafts).
            5. Return the stacked tokens and probs.

        Pitfalls:
            Only γ − 1 drafts are fed to the draft model (the last one's logits are never
            needed), so the cache holds ``S + γ − 1`` entries afterwards and
            ``self.cached`` must say exactly that, or step 1 will keep stale entries.
        """
        n = _sync_prefix(self.cached, ids, self.cache.truncate)
        new = ids[n:]
        logits = self.draft(new[None], self.cache).logits[0, -1]
        self.cached.extend(new.tolist())
        toks, probs = [], []
        for j in range(self.gamma):
            tok, pr = _draw(logits, temperature, generator)
            toks.append(tok)
            if pr is not None:
                probs.append(pr)
            if j < self.gamma - 1:
                logits = self.draft(tok.view(1, 1), self.cache).logits[0, -1]
                self.cached.append(int(tok))
        return torch.stack(toks), (torch.stack(probs) if probs else None)


@dataclass
class SpecStats:
    """What one speculative run records: per-step accepted counts (drafts only, without the
    bonus token), the drafted and accepted tokens per step for rendering, and the totals.

    Each entry of ``steps`` is a dict with ``gamma``, ``accepted`` (= n), ``draft``, ``committed``,
    ``start`` (= S, the committed length when the step began) and the loop's invariant as
    observed at that moment: ``cache_len`` and ``bank_len``, both of which must equal ``S − 1``
    (``test_cache_and_bank_invariant`` asserts it for every step)."""

    accepted: list[int] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    new_tokens: int = 0

    @property
    def num_steps(self) -> int:
        return len(self.accepted)

    @property
    def tau(self) -> float:
        """Mean tokens committed per verification step (accepted drafts + the bonus / corrected token)."""
        return self.new_tokens / max(1, self.num_steps)

    @property
    def acceptance_rate(self) -> float:
        """Accepted drafts / proposed drafts."""
        prop = sum(s["gamma"] for s in self.steps)
        return sum(self.accepted) / max(1, prop)


@torch.no_grad()
def speculative_generate(target: CachedLM, drafter: Drafter, ids: torch.Tensor, max_new: int,
                         temperature: float = 0.0, eos_id: int | None = None,
                         generator: torch.Generator | None = None) -> tuple[torch.Tensor, SpecStats]:
    """The verification loop shared by every drafter (batch 1).

    Invariant at the top of each iteration, with ``S`` committed tokens: the target's cache
    holds positions ``0 … S − 2``, the :class:`FeatureBank` holds the target's hidden states
    for the same positions, and the last committed token has not been fed to the target.
    Each iteration: the drafter proposes γ tokens; the target runs ONE forward over
    ``[last committed token, d_1, …, d_γ]`` (γ + 1 positions); the acceptance rule keeps
    ``n`` drafts and adds one more token (bonus or replacement); the cache is rolled back to
    the committed length minus one and the bank extended by ``n + 1`` positions.

    Args:
        target: the frozen target wrapped in :class:`CachedLM`.
        drafter: any :class:`Drafter` (``reset()`` is called first).
        ids: ``(1, P)`` prompt token ids.
        max_new: maximum tokens to generate (the last step is trimmed to fit).
        temperature: 0 → greedy verification (:func:`greedy_accept`); else :func:`speculative_accept`
            with ``softmax(logits / temperature)``; the drafter is called with the same temperature.
        eos_id: stop after committing this token.
        generator: RNG shared by the drafter's sampling and the acceptance draws.

    Returns:
        ``(ids (1, P + n_new), SpecStats)``.

    Steps:
        1. Build the cache (``P + max_new + γ + 1`` slots) and the bank; prefill the target on
           ``ids[:, :-1]`` and append all ``P − 1`` positions to the bank.
        2. ``drafter.reset()``; loop while fewer than ``max_new`` tokens are committed:
        3. ``draft, probs = drafter.propose(ids[0], bank, temperature, generator)``.
        4. ``out = target(cat(last token, draft)[None], cache)``; logits ``(γ + 1, V)``.
        5. Greedy: ``new = greedy_accept(logits, draft)``; else
           ``new = speculative_accept(softmax(logits / T), draft, probs, generator)``.
        6. ``n = len(new) − 1``; trim ``new`` to the remaining budget; append ``new`` to ``ids``;
           ``bank.append(out, n + 1)``; ``cache.truncate(S − 1 + n + 1)``.
        7. Record the step (``gamma``, ``n``, the draft and the committed tokens, ``start`` = S,
           and ``cache_len`` / ``bank_len`` as they were at the top of the iteration); stop on EOS.

    Pitfalls:
        The cache must be truncated to ``S + n`` (one less than the new committed length),
        not to ``S + n + 1``: the bonus token has no K/V yet; ``test_lossless_greedy_*`` catch
        that because a stale K/V entry changes the target's logits. The bank must grow by
        ``n + 1`` (the accepted drafts AND the bonus / corrected token, whose hidden states the
        verification forward produced), not by ``n``: a bank one position short is NOT caught by
        the losslessness tests (a drafter fed a stale feature is still verified exactly, it only
        drafts worse), which is why ``test_cache_and_bank_invariant`` checks the recorded
        ``bank_len`` and ``cache_len`` against ``start − 1`` at every step.
    """
    assert ids.shape[0] == 1, "speculative_generate is a batch-1 loop"
    device = ids.device
    gamma = drafter.gamma
    P = ids.shape[1]
    cache = target.new_cache(1, P + max_new + gamma + 2)
    bank = FeatureBank(target.num_layers, target.d_model, P + max_new + gamma + 2, device, target.lm.lm_head.weight.dtype)
    if P > 1:
        out = target(ids[:, :-1], cache)
        bank.append(out, P - 1)
    drafter.reset()
    stats = SpecStats()
    seq = ids[0]
    while stats.new_tokens < max_new:
        S = seq.shape[0]
        cache_len, bank_len = cache.len, bank.len          # the invariant: both S − 1
        draft, probs = drafter.propose(seq, bank, temperature, generator)
        block = torch.cat([seq[-1:], draft])
        out = target(block[None], cache)
        logits = out.logits[0]
        if temperature <= 0:
            new = greedy_accept(logits, draft)
        else:
            new = speculative_accept(torch.softmax(logits.float() / temperature, dim=-1), draft, probs, generator)
        n = len(new) - 1
        budget = max_new - stats.new_tokens
        committed = new[:budget]
        seq = torch.cat([seq, torch.tensor(committed, device=device, dtype=seq.dtype)])
        bank.append(out, n + 1)
        cache.truncate(S + n)
        stats.accepted.append(n)
        stats.new_tokens += len(committed)
        stats.steps.append({"gamma": gamma, "accepted": n, "draft": draft.tolist(), "committed": committed,
                            "start": S, "cache_len": cache_len, "bank_len": bank_len})
        if eos_id is not None and eos_id in committed:
            break
    return seq[None], stats


# --------------------------------------------------------------------------- #
# §2  Medusa heads
# --------------------------------------------------------------------------- #


class ResBlock(nn.Module):
    """Medusa's head body: ``x + SiLU(W x + b)`` with ``W`` zero-initialised, so a fresh head
    starts as the identity on the hidden state (its LM head then equals the target's)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + silu(self.linear(x))


class MedusaHeads(nn.Module):
    """K Medusa heads on the target's final (normed) hidden state (Cai et al. 2024, §2.1.1).

    Head ``k`` (1-indexed) reads ``h_t`` — the vector from which the target's LM head predicts
    ``x_{t+1}`` — and predicts ``x_{t+1+k}``: one :class:`ResBlock` then a linear LM head of its
    own, initialised from the target's ``lm_head`` so that every head starts out predicting
    the *next* token (a sensible prior for the one after). Everything in the target is frozen;
    only the heads train.
    """

    def __init__(self, d_model: int, vocab_size: int, num_heads: int = 4, lm_head_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.blocks = nn.ModuleList(ResBlock(d_model) for _ in range(num_heads))
        self.heads = nn.ModuleList(Linear(d_model, vocab_size) for _ in range(num_heads))
        if lm_head_weight is not None:
            for h in self.heads:
                h.weight.data.copy_(lm_head_weight.detach())

    def forward(self, final: torch.Tensor) -> torch.Tensor:
        """Logits of every head.

        Args:
            final: ``(..., D)`` the target's ``ln_final`` output at some positions.

        Returns:
            ``(K, ..., V)``: head ``k − 1`` along the first axis predicts the token ``k + 1``
            positions after the one ``final`` was computed at.

        Steps:
            1. For each head ``k``: ``z = blocks[k](final)``; ``logits_k = heads[k](z)``.
            2. Stack along a new first axis.

        Pitfalls:
            ``test_medusa_head_shapes_and_init`` checks the shape and that a fresh head's
            logits equal the target's ``lm_head(final)`` exactly (zero-init ResBlock, copied weights).
        """
        return torch.stack([head(block(final)) for block, head in zip(self.blocks, self.heads)])


def medusa_loss(head_logits: torch.Tensor, ids: torch.Tensor, decay: float = 0.8) -> torch.Tensor:
    """Medusa training loss: cross-entropy of head ``k`` at position ``t`` against ``x_{t+1+k}``,
    weighted ``decay^k`` (Cai et al. 2024, eq. 1 uses ``λ_k = 0.8^k``).

    Args:
        head_logits: ``(K, B, T, V)`` from :meth:`MedusaHeads.forward` on the target's hidden states
            at positions ``0 … T − 1``.
        ids: ``(B, T)`` the token ids of the same sequence.

    Returns:
        Scalar: ``Σ_k λ_k · CE_k / Σ_k λ_k`` with ``CE_k`` the mean over the positions where a target exists.

    Steps:
        1. For head ``k`` (1-indexed): logits at positions ``0 … T − 1 − (k + 1)`` are paired with
           ``ids[:, k + 1:]``.
        2. ``CE_k = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))``.
        3. Return the ``λ_k``-weighted mean.

    Pitfalls:
        The offset is ``k + 1``, not ``k``: head 1 predicts the token *after* the next one
        (the LM head already covers the next). ``test_medusa_loss_offsets`` builds ids where
        only the correct offset is predictable.
    """
    K, B, T, V = head_logits.shape
    total, norm = 0.0, 0.0
    for k in range(1, K + 1):
        off = k + 1
        if off >= T:
            continue
        lg = head_logits[k - 1, :, :T - off]
        tg = ids[:, off:]
        w = decay ** k
        total = total + w * F.cross_entropy(lg.reshape(-1, V), tg.reshape(-1))
        norm += w
    return total / norm


class MedusaDrafter(Drafter):
    """§2 drafter: read the bank's last final hidden state, take each head's prediction.
    Linear (chain) verification: the K heads' tokens are the γ = K drafts in order; no tree."""

    def __init__(self, heads: MedusaHeads) -> None:
        super().__init__()
        self.heads = heads
        self.gamma = heads.num_heads

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def propose(self, ids: torch.Tensor, bank: FeatureBank, temperature: float,
                generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Draft K tokens from the K heads in one shot.

        Args:
            ids: ``(S,)`` committed ids (only used for its length).
            bank: holds ``final`` at positions ``0 … S − 2``; the last one, ``final[S − 2]``, is
                the vector that produced the last committed token ``x_{S−1}``, so head ``k``
                on it predicts ``x_{S−1+k}`` = draft ``k``.
            temperature: 0 → argmax per head; else sample each head's softmax.
            generator: RNG.

        Returns:
            ``(tokens (K,), probs (K, V) or None)``.

        Steps:
            1. ``h = bank.final(bank.len - 1, bank.len)`` → ``(1, 1, D)``.
            2. ``logits = self.heads(h)[:, 0, 0]`` → ``(K, V)``.
            3. ``_draw`` per head (vectorised: ``_draw`` works on ``(K, V)``).

        Pitfalls:
            Using ``final[S − 1]`` would be wrong twice over: it does not exist yet (the last
            token has not been fed), and the heads are trained on offsets from the position
            that produced the last token.
        """
        h = bank.final(bank.len - 1, bank.len)
        logits = self.heads(h)[:, 0, 0]
        return _draw(logits, temperature, generator)


# --------------------------------------------------------------------------- #
# §3  EAGLE: a feature-level autoregressive drafter
# --------------------------------------------------------------------------- #


class EagleDrafter(Drafter):
    """EAGLE's one-layer drafter (Li et al. 2024, §3.1) with input fusion.

    At token position ``t`` the drafter receives ``[f_{t−1} ; e(x_t)]``: the target's
    *feature* at the previous position (the last layer's output before ``ln_final``) and the
    embedding of the current token, fused by ``fc: 2D → D``. One ``TransformerBlock`` (causal,
    RoPE, its own KV cache) maps it to a predicted feature ``f̂_t``, and the target's frozen
    ``ln_final`` + ``lm_head`` turn ``f̂_t`` into logits for ``x_{t+1}``. Drafting is
    autoregressive: the drafter's own ``f̂`` stands in for the target feature of the drafted
    token (the "feature-level autoregression" that distinguishes EAGLE from Medusa).
    ``embed``, ``ln_final`` and ``lm_head`` are the target's modules, frozen and *not* part of
    this module's ``state_dict``.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, embed: Embedding, ln_final: RMSNorm, lm_head: Linear,
                 gamma: int = 4, max_len: int = 2048, rope_theta: float = 10000.0) -> None:
        super().__init__()
        self.d_model, self.gamma, self.max_len = d_model, gamma, max_len
        self.fc = Linear(2 * d_model, d_model)
        self.block = TransformerBlock(d_model, num_heads, d_ff, rope=None)
        self.rope = RotaryPositionalEmbedding(rope_theta, d_model // num_heads, max_len)
        self._shared = (embed, ln_final, lm_head)
        self.cache: KVCache | None = None
        self.cached: list[int] = []
        self.n_fed = 0

    @property
    def embed(self) -> Embedding:
        return self._shared[0]

    def head(self, feat: torch.Tensor) -> torch.Tensor:
        """Frozen target head on a (predicted) feature: ``lm_head(ln_final(feat))``."""
        return self._shared[2](self._shared[1](feat))

    def forward(self, feats: torch.Tensor, ids: torch.Tensor, positions: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        """Predicted features for a run of positions.

        Args:
            feats: ``(B, T, D)`` the target feature of the PREVIOUS position for each input token
                (``f_{t−1}`` for token ``x_t``).
            ids: ``(B, T)`` the tokens ``x_t``.
            positions: ``(T,)`` their absolute positions (used for RoPE and the causal mask).
            cache: the drafter's own :class:`KVCache` (one layer) or ``None`` for a plain forward.

        Returns:
            ``(B, T, D)`` predicted features ``f̂_t``; ``self.head(·)`` gives logits for ``x_{t+1}``.

        Steps:
            1. ``x = fc(cat([feats, embed(ids)], -1))``.
            2. ``x = x + attend_with_cache(block.attn, block.ln1(x), positions, rope, cache[0] if cache else None)``.
            3. ``x = x + block.ffn(block.ln2(x))``; return ``x``.

        Pitfalls:
            Order inside the concatenation is ``[feature ; embedding]`` (the test
            ``test_eagle_forward_shapes_and_fusion`` checks that zeroing the feature half changes
            the output and that zeroing the token half changes it too, i.e. both are used).
        """
        x = self.fc(torch.cat([feats, self.embed(ids)], dim=-1))
        x = x + attend_with_cache(self.block.attn, self.block.ln1(x), positions, self.rope, cache[0] if cache is not None else None)
        x = x + self.block.ffn(self.block.ln2(x))
        return x

    def new_cache(self) -> KVCache:
        w = self.fc.weight
        return KVCache(1, 1, self.block.attn.num_heads, self.max_len, self.d_model // self.block.attn.num_heads, w.device, w.dtype)

    def reset(self) -> None:
        self.cache = self.new_cache()
        self.cached = []   # tokens x_t whose pair (f_{t-1}, x_t) is in the cache, for t = 1, 2, …
        self.n_fed = 0

    @torch.no_grad()
    def propose(self, ids: torch.Tensor, bank: FeatureBank, temperature: float,
                generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Feed the newly committed (feature, token) pairs, then draft γ tokens autoregressively.

        Args:
            ids: ``(S,)`` committed ids; the drafter's sequence runs over ``t = 1 … S − 1``
                (``x_0`` has no previous feature).
            bank: target features ``hidden[-1]`` at positions ``0 … S − 2``.
            temperature, generator: as in :class:`Drafter`.

        Returns:
            ``(tokens (γ,), probs (γ, V) or None)``.

        Steps:
            1. ``n = _sync_prefix(self.cached, ids[1:], self.cache.truncate)``: cached pairs for
               ``t = 1 … n`` are still valid.
            2. Feed the pairs ``t = n + 1 … S − 1``: feats ``bank.hidden(-1, n, S − 1)``, ids
               ``ids[n + 1:S]``, positions ``n + 1 … S − 1``; the last output ``f̂_{S−1}``
               gives logits for ``x_S`` → draft 1.
            3. For the remaining drafts: feed ``(f̂, draft)`` at the next position, take
               ``head(f̂)``, draw again (skip the feed after the last draft).
            4. Record in ``self.cached`` every token fed (committed ones and the first γ − 1 drafts).

        Pitfalls:
            The feature paired with a *drafted* token is the drafter's own output ``f̂``, not
            a target feature (none exists); mixing them up is the EAGLE-specific bug
            ``test_lossless_greedy_eagle`` would still pass (losslessness does not depend on
            draft quality) but ``test_released_lossless_and_tau_ordering`` (EAGLE's τ above
            Medusa's on the released checkpoints) would not.
        """
        S = ids.shape[0]
        n = _sync_prefix(self.cached, ids[1:], self.cache.truncate)
        feats = bank.hidden(-1, n, S - 1)                 # f_n … f_{S-2}
        toks_in = ids[n + 1:S][None]                      # x_{n+1} … x_{S-1}
        pos = torch.arange(n + 1, S, device=ids.device)
        f_hat = self.forward(feats, toks_in, pos, self.cache)[:, -1]
        self.cached.extend(ids[n + 1:S].tolist())
        logits = self.head(f_hat)[0]
        toks, probs = [], []
        for j in range(self.gamma):
            tok, pr = _draw(logits, temperature, generator)
            toks.append(tok)
            if pr is not None:
                probs.append(pr)
            if j < self.gamma - 1:
                pos = torch.tensor([S + j], device=ids.device)
                f_hat = self.forward(f_hat[:, None], tok.view(1, 1), pos, self.cache)[:, -1]
                self.cached.append(int(tok))
                logits = self.head(f_hat)[0]
        return torch.stack(toks), (torch.stack(probs) if probs else None)


def eagle_loss(pred_feat: torch.Tensor, target_feat: torch.Tensor, logits: torch.Tensor, ids: torch.Tensor,
               w_feat: float = 1.0, w_token: float = 0.1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """EAGLE's training loss (Li et al. 2024, §3.2): feature regression plus token classification.

    For input position ``t`` the drafter predicted ``f̂_t`` from ``[f_{t−1} ; e(x_t)]``; the
    regression target is the target's true feature ``f_t`` (Smooth-L1), and the classification
    target is ``x_{t+1}`` through the frozen head (cross-entropy). EAGLE weights them
    ``1.0 : 0.1``. The paper's classification term is the cross-entropy between the target's
    full distribution ``softmax(head(f_t))`` and the drafter's (``eagle/train/main.py``,
    ``ploss``); this module uses its one-sample form, the hard target-generated token
    ``x_{t+1}`` (handout Appendix A).

    Args:
        pred_feat: ``(B, T, D)`` predicted features.
        target_feat: ``(B, T, D)`` the target's features at the same positions.
        logits: ``(B, T, V)`` ``head(pred_feat)``.
        ids: ``(B, T + 1)`` the sequence; ``ids[:, 1:]`` are the next tokens for the ``T`` positions.

    Returns:
        ``(loss, feature_loss, token_loss)``.

    Steps:
        1. ``l_feat = F.smooth_l1_loss(pred_feat, target_feat)``.
        2. ``l_tok = F.cross_entropy(logits.reshape(-1, V), ids[:, 1:].reshape(-1))``.
        3. ``loss = w_feat * l_feat + w_token * l_tok``.
    """
    l_feat = F.smooth_l1_loss(pred_feat, target_feat)
    l_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
    return w_feat * l_feat + w_token * l_tok, l_feat, l_tok


# --------------------------------------------------------------------------- #
# §4  DFlash: block-diffusion drafter with KV injection of target features
# --------------------------------------------------------------------------- #


def loss_weights(block: int, gamma_w: float) -> torch.Tensor:
    """DFlash's position-dependent loss weights ``w_k = exp(−(k − 1) / γ_w)`` for the mask
    positions ``k = 1 … B − 1`` of a block (the anchor at ``k = 0`` has no loss).

    Earlier positions in the block are accepted far more often than later ones (acceptance is
    a prefix), so the paper spends the drafter's capacity where it pays: ``γ_w = 7`` for
    block 16, ``4`` for block 8. ``gamma_w <= 0`` means uniform weights (the ablation).

    Args:
        block: block size ``B`` (anchor included).
        gamma_w: decay length; ``<= 0`` → all ones.

    Returns:
        ``(B − 1,)`` weights, ``w_1 = 1``.

    Steps:
        1. ``k = arange(1, B)``.
        2. Return ``exp(-(k - 1) / gamma_w)`` (or ones).
    """
    k = torch.arange(1, block, dtype=torch.float32)
    if gamma_w <= 0:
        return torch.ones_like(k)
    return torch.exp(-(k - 1) / gamma_w)


def make_blocks(ids: torch.Tensor, anchors: torch.Tensor, block: int, mask_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the training blocks for a batch of sequences and anchor positions.

    A block anchored at position ``a`` is the token ``x_a`` followed by ``B − 1`` ``[MASK]``
    tokens at positions ``a + 1 … a + B − 1``; its labels are ``x_{a+1} … x_{a+B−1}`` (the
    continuation the target itself produced). Anchors must satisfy ``a + B − 1 < T``.

    Args:
        ids: ``(B_, T)`` token ids.
        anchors: ``(B_, n)`` anchor positions per sequence.
        block: block size ``B``.
        mask_id: id of the ``[MASK]`` token (``vocab_size``: one extra embedding row).

    Returns:
        ``(block_ids (B_, n, B), block_pos (B_, n, B), labels (B_, n, B − 1))``.

    Steps:
        1. ``pos = anchors[..., None] + arange(B)``.
        2. ``tok = gather(ids, pos)``; ``block_ids = tok`` with positions ``1 … B − 1`` set to ``mask_id``.
        3. ``labels = tok[..., 1:]``.
    """
    B_, n = anchors.shape
    offs = torch.arange(block, device=ids.device)
    pos = anchors[..., None] + offs
    tok = torch.gather(ids[:, None, :].expand(B_, n, ids.shape[1]), 2, pos)
    block_ids = tok.clone()
    block_ids[..., 1:] = mask_id
    return block_ids, pos, tok[..., 1:]


class InjectedAttention(nn.Module):
    """Attention whose keys/values are ``[W_K H_t ; W_K H_d]``: the projected *target features* of
    the context plus the block's own tokens; queries come only from the block (DFlash §3.2).

    Contrast with EAGLE (§3), which feeds the feature into the *input* of the drafter
    (concatenation then ``fc``). Here the target's context enters as extra key/value entries
    at every layer, so (i) the block never has to re-encode the context, (ii) the context's
    K/V are a pure function of the target features and can be cached across drafting
    iterations, exactly like a KV cache, and (iii) the block attends bidirectionally to
    itself (no causal mask inside the block: every mask token sees the anchor and every other
    mask token).
    """

    def __init__(self, d_model: int, num_heads: int, rope: RotaryPositionalEmbedding) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.output_proj = Linear(d_model, d_model)
        self.rope = rope

    def project_context(self, h_ctx: torch.Tensor, ctx_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Context keys/values from fused target features ``h_ctx (B, S, D)`` at absolute positions
        ``ctx_pos (S,)`` → ``(k, v)`` each ``(B, H, S, d_h)``, RoPE applied to ``k``. Cached at inference."""
        k = rearrange(self.k_proj(h_ctx), "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(self.v_proj(h_ctx), "b s (h d) -> b h s d", h=self.num_heads)
        return self.rope(k, ctx_pos), v

    def forward(self, x: torch.Tensor, block_pos: torch.Tensor, ctx_kv: tuple[torch.Tensor, torch.Tensor] | None,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        """KV-injected attention for the block tokens.

        Args:
            x: ``(B, N, D)`` block tokens' hidden states (``N`` = blocks × block size at training,
                ``B_block`` at inference), already normed.
            block_pos: ``(B, N)`` or ``(N,)`` absolute positions of the block tokens (RoPE).
            ctx_kv: ``(k, v)`` from :meth:`project_context`, each ``(B, H, S, d_h)``, or ``None``
                (no context: the block attends only to itself).
            mask: ``(B, N, S + N)`` or ``(N, S + N)`` bool, True = may attend, or ``None`` for
                all-True (inference: one block, every entry visible).

        Returns:
            ``(B, N, D)``.

        Steps:
            1. ``q, k, v`` from ``x`` → ``(B, H, N, d_h)``; RoPE on ``q`` and ``k`` at ``block_pos``
               (the RoPE module accepts ``(B, N)`` positions broadcast over heads: pass
               ``block_pos[:, None]`` when it is 2-D).
            2. ``k = cat([ctx_k, k], dim=2)``, ``v = cat([ctx_v, v], dim=2)`` when ``ctx_kv`` is given.
            3. ``out = scaled_dot_product_attention(q, k, v, mask[:, None] if 3-D else mask)``.
            4. Merge heads; ``output_proj``.

        Pitfalls:
            Keys are ordered ``[context ; block]`` and the mask's last axis must follow that
            order (``test_dflash_training_mask_is_causal_in_context`` perturbs context features
            at positions ≥ the anchor and requires the block's output to be unchanged).
        """
        H = self.num_heads
        q = rearrange(self.q_proj(x), "b n (h d) -> b h n d", h=H)
        k = rearrange(self.k_proj(x), "b n (h d) -> b h n d", h=H)
        v = rearrange(self.v_proj(x), "b n (h d) -> b h n d", h=H)
        pos = block_pos[:, None] if block_pos.dim() == 2 else block_pos
        q, k = self.rope(q, pos), self.rope(k, pos)
        if ctx_kv is not None:
            k = torch.cat([ctx_kv[0], k], dim=2)
            v = torch.cat([ctx_kv[1], v], dim=2)
        if mask is not None and mask.dim() == 3:
            mask = mask[:, None]
        out = scaled_dot_product_attention(q, k, v, mask)
        return self.output_proj(rearrange(out, "b h n d -> b n (h d)"))


class DFlashLayer(nn.Module):
    """Pre-norm block: ``x + attn(ln1(x))`` with :class:`InjectedAttention`, then ``x + ffn(ln2(x))``."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, rope: RotaryPositionalEmbedding) -> None:
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = InjectedAttention(d_model, num_heads, rope)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x, block_pos, ctx_kv, mask=None):
        x = x + self.attn(self.ln1(x), block_pos, ctx_kv, mask)
        return x + self.ffn(self.ln2(x))


class DFlashDrafter(Drafter):
    """The DFlash block-diffusion drafter (Chen, Liang, Liu 2026).

    * **Block**: anchor token (the last committed token) + ``B − 1`` ``[MASK]`` tokens at the
      next positions; ONE forward fills every mask (discrete masked diffusion with a single
      denoising step, as in Module 3's samplers with ``steps = 1``).
    * **Target features**: hidden states of several target layers (``feature_layers``, here
      1, 2, 3 of the 4-layer target) concatenated → ``W_c: 3D → D`` → RMSNorm = ``H_t``.
    * **KV injection**: at every draft layer the keys/values are ``[W_K H_t ; W_K H_d]``; the
      context part is computed once per new position and cached (:attr:`ctx_kv`).
    * **Shared, frozen**: the target's embedding (plus one trainable ``[MASK]`` row) and
      ``ln_final`` + ``lm_head``.
    * ``ctx_source="tokens"`` is the ablation drafter: the same architecture, but the context
      K/V are computed from the *embeddings* of the context tokens instead of target features
      (what a block drafter can do without looking inside the target).
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, embed: Embedding, ln_final: RMSNorm, lm_head: Linear,
                 num_layers: int = 2, block: int = 16, feature_layers: tuple[int, ...] = (1, 2, 3),
                 ctx_source: str = "features", max_len: int = 2048, rope_theta: float = 10000.0) -> None:
        super().__init__()
        assert ctx_source in ("features", "tokens")
        self.d_model, self.block, self.max_len = d_model, block, max_len
        self.gamma = block - 1
        self.feature_layers = tuple(feature_layers)
        self.ctx_source = ctx_source
        self.mask_id = embed.weight.shape[0]
        self.mask_embed = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.mask_embed, std=0.02)
        n_in = d_model * (len(self.feature_layers) if ctx_source == "features" else 1)
        self.fuse = Linear(n_in, d_model)
        self.fuse_norm = RMSNorm(d_model)
        rope = RotaryPositionalEmbedding(rope_theta, d_model // num_heads, max_len)
        self.layers = nn.ModuleList(DFlashLayer(d_model, num_heads, d_ff, rope) for _ in range(num_layers))
        self._shared = (embed, ln_final, lm_head)
        self.ctx_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self.n_ctx = 0

    def head(self, x: torch.Tensor) -> torch.Tensor:
        return self._shared[2](self._shared[1](x))

    def embed_block(self, block_ids: torch.Tensor) -> torch.Tensor:
        """Target embedding for real tokens, the trainable ``mask_embed`` for ``[MASK]``."""
        is_mask = block_ids == self.mask_id
        e = self._shared[0](block_ids.masked_fill(is_mask, 0))
        return torch.where(is_mask[..., None], self.mask_embed.to(e.dtype), e)

    def fuse_features(self, hidden: list[torch.Tensor] | torch.Tensor, ctx_ids: torch.Tensor | None = None) -> torch.Tensor:
        """``H_t`` for the context: ``RMSNorm(W_c [h^{(1)} ; h^{(2)} ; h^{(3)}])`` from the target's
        per-layer hidden states ``hidden[l] (B, S, D)`` (``ctx_source="features"``), or
        ``RMSNorm(W_c e(x))`` from the context token embeddings (``"tokens"``)."""
        if self.ctx_source == "tokens":
            return self.fuse_norm(self.fuse(self._shared[0](ctx_ids)))
        cat = torch.cat([hidden[li] for li in self.feature_layers], dim=-1)
        return self.fuse_norm(self.fuse(cat))

    def forward(self, block_ids: torch.Tensor, block_pos: torch.Tensor, h_ctx: torch.Tensor | None, ctx_pos: torch.Tensor | None,
                mask: torch.Tensor | None = None, ctx_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None) -> torch.Tensor:
        """Fill the masks of one or many blocks in a single forward.

        Args:
            block_ids: ``(B, N)`` block tokens (anchors are real ids, the rest ``mask_id``);
                at training ``N = n_blocks · B_block`` (blocks concatenated), at inference ``N = B_block``.
            block_pos: ``(B, N)`` or ``(N,)`` absolute positions of the block tokens.
            h_ctx: ``(B, S, D)`` fused context features (:meth:`fuse_features`) or ``None`` when
                ``ctx_kv`` is given (inference, cached).
            ctx_pos: ``(S,)`` positions of the context entries.
            mask: ``(B, N, S + N)`` bool attention mask for training (block ``i`` may see context
                positions ``< a_i`` and its own ``B_block`` tokens), ``None`` at inference.
            ctx_kv: per-layer cached ``(k, v)`` for the context (inference).

        Returns:
            ``(B, N, V)`` logits at every block position (only the mask positions carry a loss or a draft).

        Steps:
            1. ``x = embed_block(block_ids)``.
            2. For each layer ``l``: ``kv = ctx_kv[l]`` if given else ``layers[l].attn.project_context(h_ctx, ctx_pos)``
               (``None`` when there is no context); ``x = layers[l](x, block_pos, kv, mask)``.
            3. Return ``head(x)``.

        Pitfalls:
            The context is projected by EVERY layer's own ``k_proj / v_proj`` (``W_K^{(l)} H_t``),
            not once; ``test_dflash_block_fill_shape`` only checks shapes, but a shared
            projection would be a different (weaker) model than the paper's.
        """
        x = self.embed_block(block_ids)
        for l_idx, layer in enumerate(self.layers):
            if ctx_kv is not None:
                kv = ctx_kv[l_idx]
            elif h_ctx is not None:
                kv = layer.attn.project_context(h_ctx, ctx_pos)
            else:
                kv = None
            x = layer(x, block_pos, kv, mask)
        return self.head(x)

    def reset(self) -> None:
        self.ctx_kv = None
        self.n_ctx = 0

    @torch.no_grad()
    def _extend_context(self, ids: torch.Tensor, bank: FeatureBank) -> None:
        """Project the target features of positions ``n_ctx … bank.len − 1`` into every layer's
        context K/V and append them to :attr:`ctx_kv` (the injected cache)."""
        end = bank.len
        if end <= self.n_ctx:
            return
        pos = torch.arange(self.n_ctx, end, device=ids.device)
        if self.ctx_source == "tokens":
            h = self.fuse_features(None, ids[self.n_ctx:end][None])
        else:
            h = self.fuse_features([bank.hidden(li, self.n_ctx, end) for li in range(bank._hidden.shape[0])])
        new = [layer.attn.project_context(h, pos) for layer in self.layers]
        if self.ctx_kv is None:
            self.ctx_kv = new
        else:
            self.ctx_kv = [(torch.cat([k0, k1], 2), torch.cat([v0, v1], 2)) for (k0, v0), (k1, v1) in zip(self.ctx_kv, new)]
        self.n_ctx = end

    @torch.no_grad()
    def propose(self, ids: torch.Tensor, bank: FeatureBank, temperature: float,
                generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Draft ``B − 1`` tokens with one block forward.

        Args:
            ids: ``(S,)`` committed ids; ``ids[S − 1]`` is the anchor (the bonus token of the last step).
            bank: target hidden states for positions ``0 … S − 2`` (the context).
            temperature, generator: as in :class:`Drafter`.

        Returns:
            ``(tokens (B − 1,), probs (B − 1, V) or None)``.

        Steps:
            1. ``_extend_context(ids, bank)``: inject the K/V of the newly committed positions.
            2. Block ids ``[ids[S − 1], mask_id × (B − 1)]`` at positions ``S − 1 … S + B − 2``.
            3. ``logits = forward(block_ids[None], pos, None, None, None, self.ctx_kv)[0, 1:]``.
            4. ``_draw`` on the ``(B − 1, V)`` logits.

        Pitfalls:
            The anchor sits at position ``S − 1``, the same position the target will give it in
            the verification forward, so the block's RoPE phases agree with the context's.
        """
        self._extend_context(ids, bank)
        S = ids.shape[0]
        block_ids = torch.full((1, self.block), self.mask_id, device=ids.device, dtype=ids.dtype)
        block_ids[0, 0] = ids[S - 1]
        pos = torch.arange(S - 1, S - 1 + self.block, device=ids.device)
        logits = self.forward(block_ids, pos, None, None, None, self.ctx_kv)[0, 1:]
        return _draw(logits, temperature, generator)


def dflash_training_mask(anchors: torch.Tensor, block: int, ctx_len: int) -> torch.Tensor:
    """The attention mask for ``n`` blocks of one sequence laid end to end (training).

    Query ``(i, k)`` (block ``i``, offset ``k``) may attend to context position ``j`` iff
    ``j < a_i`` (the target's causal features up to just before the anchor: at inference the
    bank holds exactly those) and to every token of its own block (bidirectional), never to
    another block.

    Args:
        anchors: ``(B_, n)`` anchor positions.
        block: block size.
        ctx_len: ``S``, the number of context positions (the sequence length).

    Returns:
        ``(B_, n · block, S + n · block)`` bool mask, True = may attend.

    Steps:
        1. Context part: ``arange(S)[None, None, :] < anchors[..., None]`` → ``(B_, n, S)``, repeat each row ``block`` times.
        2. Block part: ``block_diag`` of ``n`` all-True ``(block, block)`` squares → ``(n·block, n·block)``.
        3. Concatenate along the key axis.
    """
    B_, n = anchors.shape
    ctx = (torch.arange(ctx_len, device=anchors.device)[None, None, :] < anchors[..., None])  # (B_, n, S)
    ctx = ctx.repeat_interleave(block, dim=1)                                                  # (B_, n·B, S)
    own = torch.block_diag(*[torch.ones(block, block, dtype=torch.bool, device=anchors.device) for _ in range(n)])
    return torch.cat([ctx, own[None].expand(B_, -1, -1)], dim=-1)


def dflash_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """DFlash's weighted cross-entropy over the mask positions of every block.

    Args:
        logits: ``(B_, n, B, V)`` block logits (position 0 is the anchor; ignored).
        labels: ``(B_, n, B − 1)`` the target-generated tokens at the mask positions.
        weights: ``(B − 1,)`` from :func:`loss_weights`.

    Returns:
        Scalar ``Σ_k w_k · CE_k / Σ_k w_k`` with ``CE_k`` the mean cross-entropy at offset ``k``.

    Steps:
        1. ``lg = logits[..., 1:, :]``; per-position CE with ``reduction="none"`` → ``(B_, n, B − 1)``.
        2. Mean over ``(B_, n)`` → ``(B − 1,)``; dot with ``weights``; divide by ``weights.sum()``.
    """
    lg = logits[..., 1:, :]
    V = lg.shape[-1]
    ce = F.cross_entropy(lg.reshape(-1, V), labels.reshape(-1), reduction="none").reshape(labels.shape)
    per_k = ce.mean(dim=(0, 1))
    return (per_k * weights.to(per_k.device)).sum() / weights.sum().to(per_k.device)


# --------------------------------------------------------------------------- #
# Builders (shared by train.py and the tests)
# --------------------------------------------------------------------------- #


def freeze(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.requires_grad_(False)
    return module.eval()


def build_drafter(method: str, target: CachedLM, **kw) -> Drafter:
    """Construct a drafter of ``method`` around ``target`` (frozen shared modules)."""
    lm = target.lm
    D, H, V = target.d_model, target.num_heads, target.vocab_size
    d_ff = lm.layers[0].ffn.w1.weight.shape[0]
    if method == "medusa":
        heads = MedusaHeads(D, V, kw.get("num_heads", 4), lm.lm_head.weight)
        return MedusaDrafter(heads)
    if method == "eagle":
        return EagleDrafter(D, H, d_ff, lm.token_embeddings, lm.ln_final, lm.lm_head, gamma=kw.get("gamma", 4), max_len=target.max_len)
    if method == "dflash":
        return DFlashDrafter(D, H, d_ff, lm.token_embeddings, lm.ln_final, lm.lm_head, num_layers=kw.get("num_layers", 2),
                             block=kw.get("block", 16), feature_layers=tuple(kw.get("feature_layers", (1, 2, 3))),
                             ctx_source=kw.get("ctx_source", "features"), max_len=target.max_len)
    if method == "draft_lm":
        return DraftLMDrafter(kw["draft"], gamma=kw.get("gamma", 4))
    raise ValueError(method)


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def speedup_model(tau: float, t_draft: float, t_verify: float, t_target: float) -> float:
    """The latency model of the handout: tokens per second of speculative decoding relative to
    the plain loop, ``speedup = τ · T_target / (T_draft + T_verify)`` (eq. 4), where ``T_target``
    is one plain decode step and ``T_draft + T_verify`` one speculative iteration."""
    return tau * t_target / (t_draft + t_verify)


__all__ = [
    "METHODS", "LayerKV", "KVCache", "attend_with_cache", "LMOutput", "CachedLM", "greedy_generate", "sample_generate",
    "FeatureBank", "residual_distribution", "speculative_accept", "greedy_accept", "expected_tau", "Drafter",
    "DraftLMDrafter", "SpecStats", "speculative_generate", "ResBlock", "MedusaHeads", "medusa_loss", "MedusaDrafter",
    "EagleDrafter", "eagle_loss", "loss_weights", "make_blocks", "InjectedAttention", "DFlashLayer", "DFlashDrafter",
    "dflash_training_mask", "dflash_loss", "freeze", "build_drafter", "count_parameters", "speedup_model",
]
