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

    Spec for ``forward(x (B, N, d)) -> (B, d)``: ``q = probe`` broadcast to ``(B, 1, d)`` through
    ``q_proj``; ``k, v`` from ``x``; heads split as ``(B, H, ·, d_head)``; plain (unmasked, no
    RoPE) ``scaled_dot_product_attention``; merge heads; ``output_proj``; then
    ``y = y + ffn(ln(y))``; return ``y[:, 0]``. The result does not depend on the order of the
    tokens, only on the set, which is what a *pooling* op should do."""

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
        b = x.shape[0]
        q = rearrange(self.q_proj(self.probe.expand(b, -1, -1)), "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(self.k_proj(x), "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(self.v_proj(x), "b n (h d) -> b h n d", h=self.num_heads)
        y = self.output_proj(rearrange(scaled_dot_product_attention(q, k, v, mask=None), "b h n d -> b n (h d)"))
        y = y + self.ffn(self.ln(y))
        return y[:, 0]


def eot_pool(hidden: torch.Tensor, ids: torch.Tensor, eot_id: int) -> torch.Tensor:
    """``hidden (B, T, d)``, ``ids (B, T)`` → the hidden state at the FIRST ``eot_id`` in each
    row, ``(B, d)``. CLIP pools its text Transformer at the end-of-text token: under causal
    attention that position is the only one that has seen the whole caption, and anything
    padded *after* it cannot leak in. Every row must contain ``eot_id`` (assert it)."""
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
    ``proj`` to ``embed_dim``. ``forward(pixels (B, 3, H, W) normalised) -> (B, embed_dim)``,
    NOT normalised (the :class:`DualEncoder` normalises). Patchify with ``cfg.patch_size``
    (``patchify_batch``), run the ViT, pool, project."""

    def __init__(self, cfg: CLIPConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.vit = VisionTransformer(cfg.patch_size, cfg.d_vit, cfg.vit_layers, cfg.vit_heads, cfg.vit_d_ff,
                                     device=device, dtype=dtype)
        self.pool = AttentionPool(cfg.d_vit, cfg.vit_heads, cfg.vit_d_ff, device=device, dtype=dtype) \
            if cfg.pool == "map" else None
        self.proj = Linear(cfg.d_vit, cfg.embed_dim, device=device, dtype=dtype)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        patches, grid = patchify_batch(pixels, self.cfg.patch_size)
        x, _ = self.vit(patches, grid)
        pooled = self.pool(x) if self.pool is not None else x.mean(dim=1)
        return self.proj(pooled)


class TextTower(nn.Module):
    """The base ``TransformerLM`` with its ``lm_head`` replaced by ``nn.Identity`` (so the LM's
    forward returns ``ln_final`` hidden states), pooled at EOT, then a bias-free ``proj``.
    ``forward(ids (B, T)) -> (B, embed_dim)``, not normalised. ``load_base_lm(state_dict)``
    copies every base-LM weight except ``lm_head.weight`` and returns the number loaded."""

    def __init__(self, cfg: CLIPConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.lm = TransformerLM(cfg.vocab_size, cfg.context_length, cfg.d_model, cfg.num_layers, cfg.num_heads,
                                cfg.d_ff, cfg.rope_theta, device=device, dtype=dtype)
        self.lm.lm_head = nn.Identity()
        self.proj = Linear(cfg.d_model, cfg.embed_dim, device=device, dtype=dtype)

    def load_base_lm(self, state_dict: dict) -> int:
        sd = {k: v for k, v in state_dict.items() if not k.startswith("lm_head.")}
        missing, unexpected = self.lm.load_state_dict(sd, strict=False)
        assert not unexpected and not missing, (missing, unexpected)
        return len(sd)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        hidden = self.lm(ids)                            # (B, T, d_model) after ln_final
        return self.proj(eot_pool(hidden, ids, self.cfg.eot_id))


class DualEncoder(nn.Module):
    """Two towers, one unit sphere, one temperature.

    * ``encode_image(pixels)`` / ``encode_text(ids)``: tower → L2-normalise (``F.normalize``).
    * ``logit_scale``: a scalar Parameter initialised at ``cfg.init_logit_scale``; ``scale()``
      returns ``exp(clamp(logit_scale, max=cfg.max_logit_scale))`` (CLIP clamps at 100 so the
      softmax cannot saturate). ``logit_bias``: scalar Parameter at ``cfg.init_logit_bias``,
      used only by the SigLIP loss.
    * ``forward(pixels, ids) -> (img_emb, txt_emb)`` both normalised.
    * ``loss(img_emb, txt_emb)`` dispatches on ``cfg.loss`` to §2 / §3."""

    def __init__(self, cfg: CLIPConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.image = ImageTower(cfg, device=device, dtype=dtype)
        self.text = TextTower(cfg, device=device, dtype=dtype)
        self.logit_scale = nn.Parameter(torch.tensor(cfg.init_logit_scale, device=device))
        self.logit_bias = nn.Parameter(torch.tensor(cfg.init_logit_bias, device=device))

    def scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(max=self.cfg.max_logit_scale).exp()

    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.image(pixels).float(), dim=-1)

    def encode_text(self, ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.text(ids).float(), dim=-1)

    def forward(self, pixels: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_image(pixels), self.encode_text(ids)

    def loss(self, img_emb: torch.Tensor, txt_emb: torch.Tensor) -> torch.Tensor:
        if self.cfg.loss == "clip":
            return clip_loss(img_emb, txt_emb, self.scale())
        if self.cfg.loss == "siglip":
            return siglip_loss(img_emb, txt_emb, self.scale(), self.logit_bias)
        raise ValueError(self.cfg.loss)


# --------------------------------------------------------------------------- #
# §2  The CLIP objective: symmetric InfoNCE
# --------------------------------------------------------------------------- #


def clip_loss(img_emb: torch.Tensor, txt_emb: torch.Tensor, logit_scale: torch.Tensor | float) -> torch.Tensor:
    """CLIP (Radford et al. 2021, Fig. 3): ``logits = scale · img @ txt.T`` ``(B, B)``; the
    matching pair sits on the diagonal, every other entry is a negative. Loss = mean of the
    cross-entropy over rows (each image picks its caption among ``B``) and over columns
    (each caption picks its image). Returns a scalar. With ``scale → 0`` every row is uniform
    and the loss is exactly ``log B``: the number the batch size sets."""
    logits = logit_scale * img_emb @ txt_emb.t()
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


# --------------------------------------------------------------------------- #
# §3  The SigLIP objective: pairwise sigmoid
# --------------------------------------------------------------------------- #


def siglip_loss(img_emb: torch.Tensor, txt_emb: torch.Tensor, logit_scale: torch.Tensor | float,
                logit_bias: torch.Tensor | float) -> torch.Tensor:
    """SigLIP (Zhai et al. 2023, eq. 2): every ``(image_i, text_j)`` pair is its own binary
    classification. ``logits = scale · img @ txt.T + bias``; ``z_ij = +1`` on the diagonal,
    ``-1`` elsewhere; ``loss = -(1/B) Σ_ij log σ(z_ij · logits_ij)``. No softmax, so no
    normaliser couples the pairs: the loss of a batch is the sum of its pairs' terms, and a
    pair's term does not change when the rest of the batch changes. The bias (init ``-10``)
    keeps the ``B² - B`` negatives from dominating at the start."""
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
    """Both retrieval directions as 0-based ranks, computed in chunks so a 25k × 5k similarity
    never has to be materialised at once.

    * ``t2i (M,)``: for caption ``j``, the number of images scoring strictly higher than its own
      image ``txt_to_img[j]``.
    * ``i2t (N,)``: for image ``i``, the rank of its BEST caption among all ``M`` captions
      (the standard COCO protocol: a hit if *any* of the image's captions is in the top K)."""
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
    """CLIP's prompt ensembling: for each class, fill every template (``t.format(name)``),
    encode them with ``encode_text(tokenize(list_of_strings)) -> (len(templates), D)``
    normalised embeddings, average, re-normalise. Returns ``(C, D)``. The mean of unit
    vectors is shorter than 1, hence the re-normalisation."""
    ws = []
    for name in classnames:
        emb = encode_text(tokenize([t.format(name) for t in templates]))
        ws.append(F.normalize(emb.mean(0), dim=-1))
    return torch.stack(ws)


def zero_shot_predict(img_emb: torch.Tensor, class_weights: torch.Tensor, logit_scale: torch.Tensor | float = 1.0
                      ) -> torch.Tensor:
    """``softmax(scale · img @ W.T)`` → ``(B, C)`` class probabilities."""
    return torch.softmax(logit_scale * img_emb @ class_weights.t(), dim=-1)


@torch.no_grad()
def knn_predict(train_emb: torch.Tensor, train_labels: torch.Tensor, test_emb: torch.Tensor, k: int,
                num_classes: int, temperature: float = 0.07) -> torch.Tensor:
    """Weighted k-nearest-neighbour vote on cosine similarity (Wu et al. 2018, the standard
    self-supervised-learning probe): the ``k`` most similar train embeddings vote for their
    label with weight ``exp(sim / temperature)``. Returns predicted labels ``(B,)``."""
    sim = test_emb @ train_emb.t()
    top, idx = sim.topk(k, dim=-1)
    votes = torch.zeros(test_emb.shape[0], num_classes, device=test_emb.device)
    votes.scatter_add_(1, train_labels[idx], (top / temperature).exp())
    return votes.argmax(-1)


def fit_linear_probe(train_emb: torch.Tensor, train_labels: torch.Tensor, num_classes: int, steps: int = 500,
                     lr: float = 1e-2, weight_decay: float = 1e-4, seed: int = 0) -> nn.Linear:
    """Multinomial logistic regression on frozen features with full-batch AdamW (the CLIP
    paper's linear probe uses L-BFGS logistic regression; the optimiser is immaterial here).
    Returns the fitted ``nn.Linear(D, num_classes)``."""
    torch.manual_seed(seed)
    head = nn.Linear(train_emb.shape[1], num_classes).to(train_emb.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(head(train_emb), train_labels).backward()
        opt.step()
    return head.eval()
