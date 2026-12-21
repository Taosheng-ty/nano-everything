"""Contrastive vision-language pretraining, CLIP and SigLIP style (Module 12 of nano-everything).

Reference solution for ``modules/12_clip/README.md``. The ideas, in order of the handout:

  §1  DualEncoder         image tower = the Module 2 ViT (2-D RoPE) + SigLIP's attention-pool head;
                          text tower = the base ``TransformerLM`` without its head, pooled at the
                          EOT token; two bias-free projections into one L2-normalised space;
                          a learnable temperature (``logit_scale``) and, for SigLIP, a bias
  §2  clip_loss           symmetric InfoNCE over the batch: every other pair is a negative
  §3  siglip_loss         pairwise sigmoid loss; no softmax, so no normaliser over the batch
  §4  evaluation          image↔text retrieval (R@K), zero-shot classification from prompt
                          templates, kNN and linear-probe baselines that give the number context
  §5  experiments         CLIP vs SigLIP at one batch size; retrieval vs batch size

Nothing in ``nano_everything/core/modules.py`` is modified and the ViT is imported from Module 2
(``vlm/reference.py``) unchanged: the only new modules are the pooling head, the
projections and the two losses.

Conventions (the handout's Notation paragraph uses the same symbols): ``B`` pairs in the batch,
``D`` the shared embedding width (``embed_dim``), ``I`` the ``(B, D)`` matrix of unit image
embeddings, ``T`` the ``(B, D)`` matrix of unit text embeddings, ``s`` the logit scale
(``exp(logit_scale)``, the inverse temperature) and ``b`` the SigLIP bias. The logit matrix is
``L = s · I @ T.T``: row ``i`` is image ``i`` against every text, column ``j`` is text ``j``
against every image, and the matched pairs sit on the diagonal.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from nano_everything.core.modules import Linear, RMSNorm, SwiGLU, TransformerLM, scaled_dot_product_attention
from nano_everything.vlm.reference import (  # noqa: F401  (re-exported for the trainer and tests)
    IMAGE_MEAN,
    IMAGE_STD,
    VisionTransformer,
    normalize_uint8_batch,
    patchify_batch,
)

# --------------------------------------------------------------------------- #
# §1  Two towers, one space
# --------------------------------------------------------------------------- #


@dataclass
class CLIPConfig:
    """Everything that defines the dual encoder. Defaults are the released model: the Module 2
    ViT shape (patch 14, width 384, 6 layers) on 112×112 crops, the base LM shape for text,
    a 256-d shared space. ``loss`` picks the §2 / §3 objective and the temperature init:
    CLIP starts at ``1/0.07`` (``logit_scale = log(1/0.07)``, clamped at ``log 100``);
    SigLIP starts at ``t' = log 10`` with ``logit_bias = -10``."""
    embed_dim: int = 256
    # image tower
    patch_size: int = 14
    d_vit: int = 384
    vit_layers: int = 6
    vit_heads: int = 6
    vit_d_ff: int = 1024
    pool: str = "map"            # "map" (SigLIP's attention pooling) or "mean"
    # text tower = the base TransformerLM shape (so its checkpoint loads)
    vocab_size: int = 10000
    context_length: int = 256
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16
    d_ff: int = 1344
    rope_theta: float = 10000.0
    eot_id: int = 256            # <|endoftext|> in the TinyStories tokenizer
    max_text_len: int = 48       # captions are truncated to this many tokens including EOT
    # objective
    loss: str = "clip"           # "clip" or "siglip"
    max_logit_scale: float = math.log(100.0)

    @property
    def init_logit_scale(self) -> float:
        return math.log(1 / 0.07) if self.loss == "clip" else math.log(10.0)

    @property
    def init_logit_bias(self) -> float:
        return 0.0 if self.loss == "clip" else -10.0

    def to_dict(self) -> dict:
        return asdict(self)


class AttentionPool(nn.Module):
    """SigLIP's multihead-attention-pooling (MAP) head: one learned query attends over all
    patch tokens, followed by a residual RMSNorm → SwiGLU on the pooled vector.

    Parameters: ``probe (1, 1, d_model)`` (the learned query, init N(0, 0.02²)), ``q_proj``,
    ``k_proj``, ``v_proj``, ``output_proj`` (all ``d_model → d_model``, bias-free), ``ln``
    (``RMSNorm(d_model)``) and ``ffn`` (``SwiGLU(d_model, d_ff)``). At the module's shapes
    (``d_model = 384``, ``d_ff = 1024``) that is 1,770,240 parameters, 14% of the image tower.
    Big Vision's ``MAPHead`` has the same structure with LayerNorm → GELU MLP.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, device=None, dtype=None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.probe = nn.Parameter(torch.randn(1, 1, d_model, device=device, dtype=dtype) * 0.02)
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.ln = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool a set of patch tokens into one vector with a single learned query.

        One cross-attention step with ``probe`` as the only query and the ``N`` tokens as keys
        and values, then a residual MLP on the pooled vector: ``y = Attn(q = W_q probe, k = W_k x,
        v = W_v x) W_o``; ``y = y + SwiGLU(RMSNorm(y))``. Nothing depends on the order of the
        tokens, only on the set, which is what a pooling operation should guarantee.

        Args:
            x: ``(B, N, d_model)`` patch tokens out of the ViT (``N = 64`` at 112 px, patch 14).
        Returns:
            ``(B, d_model)`` pooled vector, un-normalised.
        Steps:
            1. ``q = q_proj(probe.expand(B, -1, -1))`` and split heads: ``(B, H, 1, d_model / H)``.
            2. ``k = k_proj(x)``, ``v = v_proj(x)``, split heads the same way: ``(B, H, N, d_model / H)``.
            3. ``scaled_dot_product_attention(q, k, v, mask=None)``: no mask and no RoPE, the probe may see every token.
            4. Merge heads back to ``(B, 1, d_model)`` and apply ``output_proj``.
            5. ``y = y + ffn(ln(y))`` (pre-norm residual MLP), then return ``y[:, 0]``.
        Pitfalls:
            Any mask or positional term breaks set invariance; ``test_tower_attention_pool_shape_and_set_invariance``
            permutes the tokens and requires the same output to 1e-5. The norm is applied to the
            *input* of the MLP (pre-norm), not to the residual sum.
        """
        b = x.shape[0]
        q = rearrange(self.q_proj(self.probe.expand(b, -1, -1)), "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(self.k_proj(x), "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(self.v_proj(x), "b n (h d) -> b h n d", h=self.num_heads)
        y = self.output_proj(rearrange(scaled_dot_product_attention(q, k, v, mask=None), "b h n d -> b n (h d)"))
        y = y + self.ffn(self.ln(y))
        return y[:, 0]


def eot_pool(hidden: torch.Tensor, ids: torch.Tensor, eot_id: int) -> torch.Tensor:
    """Select the hidden state at the FIRST end-of-text token of each caption.

    CLIP pools its text Transformer at the EOT token: under causal attention that position
    is the only one that has seen the whole caption, and anything padded *after* it cannot
    leak in. Captions are padded with ``eot_id`` itself (see :func:`pad_captions`), so the
    first occurrence, not the last, is the real end of the caption.

    Args:
        hidden: ``(B, T, d)`` hidden states after the final norm.
        ids: ``(B, T)`` token ids the hidden states were computed from.
        eot_id: the id of ``<|endoftext|>``.
    Returns:
        ``(B, d)`` the row of ``hidden`` at each caption's first EOT.
    Steps:
        1. ``is_eot = ids == eot_id``; assert every row has at least one (``is_eot.any(-1).all()``).
        2. ``pos = is_eot.int().argmax(-1)``: ``argmax`` returns the first maximal index, i.e. the first EOT.
        3. Return ``hidden[arange(B), pos]``.
    Pitfalls:
        ``test_tower_eot_pool_takes_first_eot`` feeds a row with three trailing EOTs and expects the
        first one, and a row with no EOT must raise ``AssertionError``.
    """
    is_eot = ids == eot_id
    assert bool(is_eot.any(-1).all()), "every caption must end with the EOT token"
    pos = is_eot.int().argmax(dim=-1)                    # first occurrence
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), pos]


def pad_captions(caps: list[list[int]], max_len: int, eot_id: int) -> torch.Tensor:
    """Token-id lists → ``(B, T)`` long tensor: each caption truncated to ``max_len - 1`` tokens,
    then ``eot_id``, then ``eot_id`` padding to the longest row (``T <= max_len``)."""
    rows = [c[:max_len - 1] + [eot_id] for c in caps]
    T = max(len(r) for r in rows)
    out = torch.full((len(rows), T), eot_id, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, :len(r)] = torch.tensor(r, dtype=torch.long)
    return out


class ImageTower(nn.Module):
    """Module 2's :class:`VisionTransformer` → pooling (``"map"`` or ``"mean"``) → bias-free
    ``proj`` to ``embed_dim``. Sub-modules: ``vit`` (patch 14, width ``d_vit``, ``vit_layers``
    blocks, 2-D RoPE, no class token), ``pool`` (an :class:`AttentionPool` when
    ``cfg.pool == "map"``, else ``None`` and the tokens are mean-pooled), ``proj``
    (``Linear(d_vit, embed_dim)``). The tower output is NOT normalised; :class:`DualEncoder`
    normalises."""

    def __init__(self, cfg: CLIPConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.vit = VisionTransformer(cfg.patch_size, cfg.d_vit, cfg.vit_layers, cfg.vit_heads, cfg.vit_d_ff,
                                     device=device, dtype=dtype)
        self.pool = AttentionPool(cfg.d_vit, cfg.vit_heads, cfg.vit_d_ff, device=device, dtype=dtype) \
            if cfg.pool == "map" else None
        self.proj = Linear(cfg.d_vit, cfg.embed_dim, device=device, dtype=dtype)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Image pixels → one un-normalised ``embed_dim`` vector per image.

        Args:
            pixels: ``(B, 3, H, W)`` images already normalised with CLIP's mean and std
                (``normalize_uint8_batch``); ``H`` and ``W`` multiples of ``cfg.patch_size``.
        Returns:
            ``(B, embed_dim)`` projected pooled features, not yet L2-normalised.
        Steps:
            1. ``patches, grid = patchify_batch(pixels, cfg.patch_size)``: ``(B, N, 3 · p · p)`` and the ``(h, w)`` grid for 2-D RoPE.
            2. ``x, _ = self.vit(patches, grid)``: ``(B, N, d_vit)`` tokens (the second output is unused here).
            3. Pool: ``self.pool(x)`` when the MAP head exists, else ``x.mean(dim=1)``.
            4. Return ``self.proj(pooled)``.
        Pitfalls:
            ``test_tower_shapes_unit_norm_and_mean_pool_option`` builds both pooling variants and checks
            ``proj.weight.shape == (embed_dim, d_vit)``; do not normalise here, the dual encoder does.
        """
        patches, grid = patchify_batch(pixels, self.cfg.patch_size)
        x, _ = self.vit(patches, grid)
        pooled = self.pool(x) if self.pool is not None else x.mean(dim=1)
        return self.proj(pooled)


class TextTower(nn.Module):
    """The base ``TransformerLM`` with its ``lm_head`` replaced by ``nn.Identity`` (so the LM's
    forward returns ``ln_final`` hidden states), pooled at EOT, then a bias-free ``proj``
    (``Linear(d_model, embed_dim)``). The constructor builds the LM at the base model's shape
    so that the TinyStories checkpoint loads through :meth:`load_base_lm`."""

    def __init__(self, cfg: CLIPConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.lm = TransformerLM(cfg.vocab_size, cfg.context_length, cfg.d_model, cfg.num_layers, cfg.num_heads,
                                cfg.d_ff, cfg.rope_theta, device=device, dtype=dtype)
        self.lm.lm_head = nn.Identity()
        self.proj = Linear(cfg.d_model, cfg.embed_dim, device=device, dtype=dtype)

    def load_base_lm(self, state_dict: dict) -> int:
        """Initialise the text tower from a base-LM checkpoint, dropping its output head.

        The text tower starts from the pretrained TinyStories LM (CLIP trains its text tower
        from scratch; §5 of the handout discusses the difference). Everything loads except
        ``lm_head.weight``, which no longer exists because ``lm_head`` is an ``Identity``.

        Args:
            state_dict: a ``TransformerLM.state_dict()`` with the same shape as ``cfg``.
        Returns:
            The number of tensors loaded (``len(state_dict) - 1``).
        Steps:
            1. ``sd = {k: v for k, v in state_dict.items() if not k.startswith("lm_head.")}``.
            2. ``missing, unexpected = self.lm.load_state_dict(sd, strict=False)``; assert both are empty.
            3. Return ``len(sd)``.
        Pitfalls:
            ``test_tower_loads_base_lm_weights_except_head`` checks the count and that the embeddings and
            a deep FFN weight are bit-identical to the source LM.
        """
        sd = {k: v for k, v in state_dict.items() if not k.startswith("lm_head.")}
        missing, unexpected = self.lm.load_state_dict(sd, strict=False)
        assert not unexpected and not missing, (missing, unexpected)
        return len(sd)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Token ids → one un-normalised ``embed_dim`` vector per caption.

        Args:
            ids: ``(B, T)`` token ids from :func:`pad_captions`: caption, EOT, EOT padding.
        Returns:
            ``(B, embed_dim)`` the projected hidden state at each caption's first EOT.
        Steps:
            1. ``hidden = self.lm(ids)``: ``(B, T, d_model)`` after ``ln_final`` (the head is an ``Identity``).
            2. ``pooled = eot_pool(hidden, ids, cfg.eot_id)``: ``(B, d_model)``.
            3. Return ``self.proj(pooled)``.
        Pitfalls:
            ``test_tower_text_ignores_padding_after_eot`` overwrites everything after the first EOT with
            random tokens and requires the same embedding to 1e-5: causal attention plus first-EOT
            pooling is what makes that true, so pool at the EOT, never at the last position or the mean.
        """
        hidden = self.lm(ids)                            # (B, T, d_model) after ln_final
        return self.proj(eot_pool(hidden, ids, self.cfg.eot_id))


class DualEncoder(nn.Module):
    """Two towers, one unit sphere, one temperature.

    Parameters beyond the towers: ``logit_scale``, a scalar initialised at
    ``cfg.init_logit_scale`` (``log(1/0.07)`` for CLIP, ``log 10`` for SigLIP), and
    ``logit_bias``, a scalar at ``cfg.init_logit_bias`` (``0`` for CLIP, where it is unused,
    ``-10`` for SigLIP). ``forward(pixels, ids)`` returns both normalised embeddings and
    ``loss(img_emb, txt_emb)`` dispatches on ``cfg.loss`` to §2 / §3.
    """

    def __init__(self, cfg: CLIPConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.image = ImageTower(cfg, device=device, dtype=dtype)
        self.text = TextTower(cfg, device=device, dtype=dtype)
        self.logit_scale = nn.Parameter(torch.tensor(cfg.init_logit_scale, device=device))
        self.logit_bias = nn.Parameter(torch.tensor(cfg.init_logit_bias, device=device))

    def scale(self) -> torch.Tensor:
        """The inverse temperature ``s = exp(min(logit_scale, log 100))``.

        CLIP parameterises the temperature in log space so that it can never go negative, and
        clamps the scale at 100 because a sharper softmax made training unstable.

        Args:
            (none; reads ``self.logit_scale`` and ``cfg.max_logit_scale``).
        Returns:
            a 0-d tensor, ``1 / 0.07 = 14.3`` at CLIP init, never above 100, differentiable.
        Steps:
            1. Return ``self.logit_scale.clamp(max=self.cfg.max_logit_scale).exp()``.
        Pitfalls:
            Clamp the *log* scale before the ``exp`` (``test_tower_logit_scale_init_and_clamp`` sets
            ``logit_scale = 10`` and expects exactly 100). Clamping the parameter in place would stop
            its gradient; clamping the value keeps the parameter trainable below the cap.
        """
        return self.logit_scale.clamp(max=self.cfg.max_logit_scale).exp()

    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        """Image tower followed by L2 normalisation.

        Args:
            pixels: ``(B, 3, H, W)`` normalised pixels.
        Returns:
            ``(B, embed_dim)`` unit vectors in fp32.
        Steps:
            1. ``self.image(pixels).float()`` (the tower may run under bf16 autocast; normalise in fp32).
            2. ``F.normalize(..., dim=-1)``.
        """
        return F.normalize(self.image(pixels).float(), dim=-1)

    def encode_text(self, ids: torch.Tensor) -> torch.Tensor:
        """Text tower followed by L2 normalisation.

        Args:
            ids: ``(B, T)`` padded token ids.
        Returns:
            ``(B, embed_dim)`` unit vectors in fp32.
        Steps:
            1. ``self.text(ids).float()``.
            2. ``F.normalize(..., dim=-1)``.
        """
        return F.normalize(self.text(ids).float(), dim=-1)

    def forward(self, pixels: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed a batch of matched pairs: row ``i`` of each output is the same pair.

        Args:
            pixels: ``(B, 3, H, W)`` normalised pixels.
            ids: ``(B, T)`` padded token ids of the matching captions.
        Returns:
            ``(img_emb, txt_emb)``, each ``(B, embed_dim)`` and unit-norm.
        Steps:
            1. Return ``(self.encode_image(pixels), self.encode_text(ids))``.
        Pitfalls:
            ``test_tower_shapes_unit_norm_and_mean_pool_option`` checks both norms equal 1 to 1e-5.
        """
        return self.encode_image(pixels), self.encode_text(ids)

    def loss(self, img_emb: torch.Tensor, txt_emb: torch.Tensor) -> torch.Tensor:
        """The training objective selected by ``cfg.loss``.

        Args:
            img_emb: ``(B, D)`` unit image embeddings.
            txt_emb: ``(B, D)`` unit text embeddings, row-aligned with ``img_emb``.
        Returns:
            a scalar: :func:`clip_loss` with ``self.scale()``, or :func:`siglip_loss` with
            ``self.scale()`` and ``self.logit_bias``.
        Steps:
            1. ``if cfg.loss == "clip"``: return ``clip_loss(img_emb, txt_emb, self.scale())``.
            2. ``if cfg.loss == "siglip"``: return ``siglip_loss(img_emb, txt_emb, self.scale(), self.logit_bias)``.
            3. Otherwise ``raise ValueError(cfg.loss)``.
        Pitfalls:
            ``test_siglip_dual_encoder_dispatch_and_gradients`` requires ``logit_bias.grad`` to be ``None``
            after a CLIP backward: the CLIP branch must not touch the bias at all.
        """
        if self.cfg.loss == "clip":
            return clip_loss(img_emb, txt_emb, self.scale())
        if self.cfg.loss == "siglip":
            return siglip_loss(img_emb, txt_emb, self.scale(), self.logit_bias)
        raise ValueError(self.cfg.loss)


# --------------------------------------------------------------------------- #
# §2  The CLIP objective: symmetric InfoNCE
# --------------------------------------------------------------------------- #


def clip_loss(img_emb: torch.Tensor, txt_emb: torch.Tensor, logit_scale: torch.Tensor | float) -> torch.Tensor:
    """CLIP's symmetric InfoNCE over the in-batch logit matrix (Radford et al. 2021, Fig. 3).

    ``L = s · I @ T.T`` is ``(B, B)``; the matching pair of row ``i`` is column ``i``. Row ``i``
    is a ``B``-way classification "which caption belongs to image ``i``" with answer ``i``;
    column ``j`` is "which image belongs to caption ``j``" with answer ``j``. The loss is the
    mean of the two cross-entropies,

        loss = ½ · [ CE(L, arange B) + CE(L.T, arange B) ].

    Every other pair in the batch is a negative; there is no memory bank or mining. With
    ``s → 0`` every row is uniform and the loss is exactly ``log B``, the number the batch
    size sets.

    Args:
        img_emb: ``(B, D)`` unit image embeddings.
        txt_emb: ``(B, D)`` unit text embeddings, row ``i`` matching image ``i``.
        logit_scale: the inverse temperature ``s`` (a 0-d tensor so its gradient flows, or a float).
    Returns:
        a scalar loss.
    Steps:
        1. ``logits = logit_scale * img_emb @ txt_emb.t()``: ``(B, B)``.
        2. ``labels = arange(B)`` on the logits' device.
        3. Return ``0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))``.
    Pitfalls:
        Multiply by the scale *before* the softmax, never after; ``test_clip_loss_is_log_batch_at_zero_scale``
        checks ``log B`` at ``s = 0`` for B = 2, 8, 64, and ``test_clip_loss_matches_manual_symmetric_cross_entropy``
        checks symmetry in the two arguments. ``cross_entropy`` averages over the batch, so no extra ``/ B``.
    """
    logits = logit_scale * img_emb @ txt_emb.t()
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


# --------------------------------------------------------------------------- #
# §3  The SigLIP objective: pairwise sigmoid
# --------------------------------------------------------------------------- #


def siglip_loss(img_emb: torch.Tensor, txt_emb: torch.Tensor, logit_scale: torch.Tensor | float,
                logit_bias: torch.Tensor | float) -> torch.Tensor:
    """SigLIP's pairwise sigmoid loss (Zhai et al. 2023, §3.2 and Algorithm 1): every ``(image_i, text_j)`` pair
    is its own binary classification.

    ``L = s · I @ T.T + b``; ``z_ij = +1`` on the diagonal and ``-1`` elsewhere;

        loss = -(1/B) · Σ_ij log σ(z_ij · L_ij).

    No softmax, so no normaliser couples the pairs: the loss of a batch is the sum of its
    pairs' terms and a pair's term does not change when the rest of the batch changes (that
    is what lets Big Vision compute it in chunks across devices). The bias, initialised at
    ``-10`` with ``s = 10``, keeps the ``B² - B`` negatives from dominating at the start:
    each contributes ``log(1 + e^{-10}) ≈ 4.5e-5`` instead of ``log 2``.

    Args:
        img_emb: ``(B, D)`` unit image embeddings.
        txt_emb: ``(B, D)`` unit text embeddings, row ``i`` matching image ``i``.
        logit_scale: the inverse temperature ``s`` (0-d tensor or float).
        logit_bias: the additive bias ``b`` (0-d tensor or float).
    Returns:
        a scalar loss, normalised by ``B`` (not by ``B²``), as in the paper.
    Steps:
        1. ``logits = logit_scale * img_emb @ txt_emb.t() + logit_bias``: ``(B, B)``.
        2. ``z = 2 * eye(B) - 1`` in the logits' dtype and device: ``+1`` on the diagonal, ``-1`` off it.
        3. Return ``-F.logsigmoid(z * logits).sum() / B``.
    Pitfalls:
        Use ``logsigmoid``, not ``log(sigmoid(·))``, or the negatives underflow at ``L = -10``.
        ``test_siglip_pair_terms_do_not_depend_on_the_rest_of_the_batch`` drops one pair and expects the
        surviving terms to be untouched; ``test_siglip_bias_init_balances_the_negatives`` expects the
        loss without the bias to be more than 5× the loss with it at B = 64.
    """
    logits = logit_scale * img_emb @ txt_emb.t() + logit_bias
    b = logits.shape[0]
    z = 2 * torch.eye(b, device=logits.device, dtype=logits.dtype) - 1
    return -F.logsigmoid(z * logits).sum() / b


# --------------------------------------------------------------------------- #
# §4  Evaluation: retrieval, zero-shot, and the baselines that give it context
# --------------------------------------------------------------------------- #


@torch.no_grad()
def retrieval_ranks(img_emb: torch.Tensor, txt_emb: torch.Tensor, txt_to_img: torch.Tensor,
                    chunk: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Both retrieval directions as 0-based ranks, computed over chunks of captions so the
    full ``M × N`` similarity matrix is never materialised at once.

    * text → image: for caption ``j``, its rank is the number of images scoring strictly
      higher than its own image ``txt_to_img[j]`` (0 = a hit at R@1).
    * image → text: for image ``i``, the rank of its BEST caption among all ``M`` captions,
      the standard COCO protocol (a hit at R@K if *any* of the image's captions is in the top K).

    Args:
        img_emb: ``(N, D)`` unit image embeddings (N = 5,000 on COCO val).
        txt_emb: ``(M, D)`` unit caption embeddings (M = 25,014).
        txt_to_img: ``(M,)`` long, the index of each caption's image.
        chunk: captions per chunk; the live tensors are ``(chunk, N)`` and ``(chunk, M)``.
    Returns:
        ``(t2i, i2t)``: long tensors ``(M,)`` and ``(N,)`` of 0-based ranks.
    Steps:
        1. Allocate ``t2i = empty(M)`` and ``i2t = full((N,), M)`` (``M`` = worse than any real rank).
        2. For each chunk of caption indices ``js``: ``own = txt_to_img[js]``.
        3. Text → image: ``sim = txt_emb[js] @ img_emb.t()`` ``(c, N)``; ``t2i[js] = (sim > sim.gather(1, own[:, None])).sum(-1)``.
        4. Image → text: ``rows = img_emb[own] @ txt_emb.t()`` ``(c, M)`` is each caption's *image's* row; ``own_score = rows[arange(c), js]``; ``rank = (rows > own_score[:, None]).sum(-1)``.
        5. ``i2t.scatter_reduce_(0, own, rank, reduce="amin")``: keep the best caption's rank per image.
        6. Return ``(t2i, i2t)``.
    Pitfalls:
        Strictly greater (``>``), so ties do not count against the caption; an image with two
        identical captions must still get rank 0 (``test_retrieval_perfect_and_hand_built_ranks``).
        ``test_retrieval_i2t_uses_the_best_caption_of_each_image`` hand-builds a 3 × 5 case where a
        bad caption of a good image must be ignored.
    """
    N, M = img_emb.shape[0], txt_emb.shape[0]
    device = img_emb.device
    t2i = torch.empty(M, dtype=torch.long, device=device)
    i2t = torch.full((N,), M, dtype=torch.long, device=device)
    for s in range(0, M, chunk):
        js = torch.arange(s, min(s + chunk, M), device=device)
        own = txt_to_img[js]
        # text → image: this caption against every image
        sim = txt_emb[js] @ img_emb.t()                        # (c, N)
        t2i[js] = (sim > sim.gather(1, own[:, None])).sum(-1)
        # image → text: this caption's rank inside ITS image's row; keep the best per image
        rows = img_emb[own] @ txt_emb.t()                      # (c, M)
        own_score = rows[torch.arange(len(js), device=device), js]
        rank = (rows > own_score[:, None]).sum(-1)
        i2t.scatter_reduce_(0, own, rank, reduce="amin")
    return t2i, i2t


def recall_at_k(ranks: torch.Tensor, ks=(1, 5, 10)) -> dict[str, float]:
    """``{"R@1": ..., "R@5": ..., "R@10": ..., "median_rank": ...}`` from 0-based ranks."""
    out = {f"R@{k}": (ranks < k).float().mean().item() for k in ks}
    out["median_rank"] = ranks.float().median().item() + 1
    return out


@torch.no_grad()
def retrieval_metrics(img_emb: torch.Tensor, txt_emb: torch.Tensor, txt_to_img: torch.Tensor,
                      ks=(1, 5, 10)) -> dict[str, float]:
    """Flat dict ``{"t2i_R@1": …, "i2t_R@1": …, …}`` from :func:`retrieval_ranks`."""
    t2i, i2t = retrieval_ranks(img_emb, txt_emb, txt_to_img)
    out = {f"t2i_{k}": v for k, v in recall_at_k(t2i, ks).items()}
    out.update({f"i2t_{k}": v for k, v in recall_at_k(i2t, ks).items()})
    return out


@torch.no_grad()
def zero_shot_weights(encode_text, tokenize, classnames: list[str], templates: list[str]) -> torch.Tensor:
    """CLIP's prompt ensembling: turn class names into a classifier's weight matrix.

    For each class, fill every template with the name (``t.format(name)``), encode the
    prompts, average the unit embeddings and re-normalise. The mean of unit vectors is
    shorter than 1, hence the re-normalisation; the averaged direction is the class weight.

    Args:
        encode_text: callable, ``(n, T) ids → (n, D)`` unit embeddings (``DualEncoder.encode_text``).
        tokenize: callable, ``list[str] → (n, T)`` padded ids.
        classnames: ``C`` class names, e.g. CIFAR-10's ``["airplane", "automobile", …]``.
        templates: prompt templates with one ``{}``, e.g. ``"a photo of a {}."``.
    Returns:
        ``(C, D)`` unit class weights.
    Steps:
        1. For each name: ``emb = encode_text(tokenize([t.format(name) for t in templates]))`` ``(len(templates), D)``.
        2. ``F.normalize(emb.mean(0), dim=-1)``.
        3. Stack the ``C`` vectors.
    Pitfalls:
        One ``tokenize`` call per class with the templates in order (``test_zero_shot_weights_are_template_averaged_and_normalised``
        records the calls and checks the strings), and re-normalise *after* the mean.
    """
    ws = []
    for name in classnames:
        emb = encode_text(tokenize([t.format(name) for t in templates]))
        ws.append(F.normalize(emb.mean(0), dim=-1))
    return torch.stack(ws)


def zero_shot_predict(img_emb: torch.Tensor, class_weights: torch.Tensor, logit_scale: torch.Tensor | float = 1.0
                      ) -> torch.Tensor:
    """Zero-shot class probabilities: a softmax over the cosine to each class weight.

    Args:
        img_emb: ``(B, D)`` unit image embeddings.
        class_weights: ``(C, D)`` unit class weights from :func:`zero_shot_weights`.
        logit_scale: the inverse temperature ``s`` (the model's learned one at evaluation).
    Returns:
        ``(B, C)`` probabilities, rows summing to 1.
    Steps:
        1. Return ``softmax(logit_scale * img_emb @ class_weights.t(), dim=-1)``.
    """
    return torch.softmax(logit_scale * img_emb @ class_weights.t(), dim=-1)


@torch.no_grad()
def knn_predict(train_emb: torch.Tensor, train_labels: torch.Tensor, test_emb: torch.Tensor, k: int,
                num_classes: int, temperature: float = 0.07) -> torch.Tensor:
    """Weighted k-nearest-neighbour vote on cosine similarity (Wu et al. 2018), the standard
    label-using probe of a frozen image embedding.

    The ``k`` most similar training embeddings vote for their label with weight
    ``exp(sim / temperature)``; the class with the largest total wins. It uses the image
    tower alone, so compared with zero-shot it says how much of the number is the text tower.

    Args:
        train_emb: ``(N_train, D)`` unit embeddings of labelled images (50,000 for CIFAR-10).
        train_labels: ``(N_train,)`` long labels in ``[0, num_classes)``.
        test_emb: ``(B, D)`` unit embeddings to classify.
        k: neighbours per query (20 in the module's evaluation).
        num_classes: ``C``.
        temperature: ``τ`` of the vote weights (0.07 as in Wu et al.).
    Returns:
        ``(B,)`` long predicted labels.
    Steps:
        1. ``sim = test_emb @ train_emb.t()`` ``(B, N_train)``; ``top, idx = sim.topk(k, dim=-1)``.
        2. ``votes = zeros(B, C)``; ``votes.scatter_add_(1, train_labels[idx], (top / temperature).exp())``.
        3. Return ``votes.argmax(-1)``.
    Pitfalls:
        ``test_knn_and_linear_probe_on_separable_clusters`` also shuffles the labels and expects chance
        accuracy, so the vote must come from the labels, not from the similarity ordering alone.
    """
    sim = test_emb @ train_emb.t()
    top, idx = sim.topk(k, dim=-1)
    votes = torch.zeros(test_emb.shape[0], num_classes, device=test_emb.device)
    votes.scatter_add_(1, train_labels[idx], (top / temperature).exp())
    return votes.argmax(-1)


def fit_linear_probe(train_emb: torch.Tensor, train_labels: torch.Tensor, num_classes: int, steps: int = 500,
                     lr: float = 1e-2, weight_decay: float = 1e-4, seed: int = 0) -> nn.Linear:
    """Multinomial logistic regression on frozen features: the linear probe.

    Full-batch AdamW on a single ``nn.Linear(D, C)``; the CLIP paper uses L-BFGS logistic
    regression, and the optimiser is immaterial at this size. Like kNN it uses the labels and
    the image tower alone.

    Args:
        train_emb: ``(N_train, D)`` frozen unit embeddings.
        train_labels: ``(N_train,)`` long labels.
        num_classes: ``C``.
        steps: full-batch optimiser steps.
        lr, weight_decay: AdamW hyperparameters.
        seed: for the head's initialisation.
    Returns:
        the fitted ``nn.Linear(D, C)`` in eval mode; ``head(x).argmax(-1)`` predicts.
    Steps:
        1. ``torch.manual_seed(seed)``; ``head = nn.Linear(D, C)`` on the features' device.
        2. ``opt = AdamW(head.parameters(), lr, weight_decay)``.
        3. For ``steps`` iterations: zero grads, ``F.cross_entropy(head(train_emb), train_labels).backward()``, ``opt.step()``.
        4. Return ``head.eval()``.
    Pitfalls:
        The trainer calls this under ``torch.no_grad()`` and re-enables grad around it; do not
        add a ``@torch.no_grad()`` decorator here or nothing trains.
    """
    torch.manual_seed(seed)
    head = nn.Linear(train_emb.shape[1], num_classes).to(train_emb.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(head(train_emb), train_labels).backward()
        opt.step()
    return head.eval()
