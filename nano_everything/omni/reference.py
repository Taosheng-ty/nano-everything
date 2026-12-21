"""An omni-modal language model (audio + image + text → text) on the base ``TransformerLM`` (Module 10 of nano-everything).

Reference solution for ``modules/10_omni/README.md``. The ideas, in order of the handout:

  §1  AudioEncoder      Whisper / Qwen2-Audio style: log-mel → conv stem (4x) → bidirectional
                        blocks → RMSNorm → Linear into the LM width; one token per 40 ms (25 Hz)
  §2  interleaving      <|audio_start|> <|audio_pad|>*n <|audio_end|> next to Module 2's vision
                        tokens; one example builder for every task; scattering variable-length audio
  §3  TMRoPE            time-aligned multimodal RoPE: three position streams; audio advances on the
                        real 40 ms clock, video frames land on the same clock, text resumes after the max
  §4  OmniModel         forward / loss / generate / answer scoring over mixed sequences; the text-only
                        path reproduces ``TransformerLM.forward`` exactly
  §5  recipe            stage A: encoders + projectors with the LM frozen; stage B: everything, with
                        text replay (see ``omni/train.py``)
  §6  evaluation        WER (Module 6), BLEU (Module 2), matching accuracy with swapped-modality controls

Nothing in ``nano_everything/core/modules.py`` changes. The vision encoder (ViT + merger), M-RoPE
tables, vocabulary extension and scatter come from Module 2 (``vlm_reference``); the mel front
end, encoder blocks and WER from Module 6 (``speech_reference``). What is new here is the audio
encoder, the boundary tokens, TMRoPE, the omni forward and the generation path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from nano_everything.core.modules import (
    Linear,
    RMSNorm,
    RotaryPositionalEmbedding,
    TransformerLM,
    scaled_dot_product_attention,
    softmax,
)
from nano_everything.speech.reference import (
    Block,
    log_mel_spectrogram,
    padding_mask,
    resample,
)
from nano_everything.vlm.reference import (
    IGNORE_INDEX,
    MRotaryEmbedding,
    PatchMerger,
    VisionTransformer,
    extend_vocab,
    rotate_interleaved,
    scatter_image_embeds,
)

# Audio front end: Module 6's ASR features — 16 kHz, 25 ms window, 10 ms hop, 80 mel bins → 100 frames/s.
AUDIO_SR, N_FFT, HOP, N_MELS = 16000, 400, 160, 80
MEL_FRAMES_PER_SECOND = AUDIO_SR // HOP          # 100
TOKENS_PER_SECOND = 25                            # after the 4x stem: one audio token per 40 ms (Qwen2.5-Omni)
SECONDS_PER_POSITION = 1.0 / TOKENS_PER_SECOND    # TMRoPE: one temporal id = 40 ms


# --------------------------------------------------------------------------- #
# §1  Audio encoder
# --------------------------------------------------------------------------- #


def log_mel_frames(wav: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Waveform ``(B, N)`` at any sample rate → raw log-mel ``(B, T, 80)`` at 100 frames/s, the
    features Module 6 trained on: resample to 16 kHz with the Module 6 resampler, then
    ``log_mel_spectrogram(n_fft=400, hop=160, n_mels=80)`` transposed to time-first.
    ``T = 1 + N16 // 160`` where ``N16`` is the number of 16 kHz samples."""
    if sample_rate != AUDIO_SR:
        wav = resample(wav, sample_rate, AUDIO_SR)
    return log_mel_spectrogram(wav, AUDIO_SR, N_FFT, HOP, N_MELS).transpose(1, 2)


def audio_token_count(mel_frames: int) -> int:
    """How many LM tokens a clip of ``mel_frames`` (100 Hz) costs: the stem's ``ceil(ceil(T/2)/2)``."""
    return ((mel_frames + 1) // 2 + 1) // 2


class AudioStem(nn.Module):
    """The convolutional front of the encoder: two stride-2 convolutions, 100 Hz mel frames → 25 Hz.

    Whisper's stem is two ``Conv1d`` over time (stride 1 then 2 → 50 Hz) and Qwen2-Audio /
    Qwen2.5-Omni average-pool pairs of encoder outputs to 25 Hz. We use Module 6's stem instead:
    ``Conv2d(1, C, 3, stride 2, pad 1) → SiLU → Conv2d(C, C, 3, stride 2, pad 1) → SiLU`` over the
    (time, mel) plane, channels × remaining mel bins flattened into ``Linear(C·F', d)``. Same
    4× rate reduction, one token per 40 ms, and — the point — the whole Module 6 encoder, stem
    included, can be copied in, exactly as Qwen2.5-Omni copies all of Whisper-large-v3.

    Spec: ``forward(mels (B, T, n_mels), lengths (B,) | None) -> (B, T', d)`` with
    ``T' = out_length(T) = ceil(ceil(T/2)/2)``. When ``lengths`` is given, frames at or beyond a
    row's length are zeroed before ``conv1`` and ``conv1``'s outputs at or beyond ``ceil(length/2)``
    are zeroed before ``conv2``: a convolution's bias turns padding into non-zero features, and
    without the masks the last valid frame of a padded row differs from the same clip encoded
    alone (the test checks the two agree exactly).
    """

    def __init__(self, n_mels: int, d_model: int, channels: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        f_out = ((n_mels + 1) // 2 + 1) // 2
        self.proj = Linear(channels * f_out, d_model)

    @staticmethod
    def out_length(lengths: torch.Tensor | int):
        return ((lengths + 1) // 2 + 1) // 2

    @staticmethod
    def _mask(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Zero ``x (B, C, T, F)`` at time steps ``>= lengths[b]``."""
        valid = torch.arange(x.shape[2], device=x.device)[None, :] < lengths.to(x.device)[:, None]
        return x * valid[:, None, :, None].to(x.dtype)

    def forward(self, mels: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = mels.unsqueeze(1)                              # (B, 1, T, n_mels)
        if lengths is not None:
            x = self._mask(x, lengths)
        x = F.silu(self.conv1(x))                          # (B, C, T/2, F/2)
        if lengths is not None:
            x = self._mask(x, (lengths + 1) // 2)
        x = F.silu(self.conv2(x))                          # (B, C, T/4, F/4)
        b, c, t, f = x.shape
        return self.proj(x.permute(0, 2, 1, 3).reshape(b, t, c * f))


class AudioEncoder(nn.Module):
    """Mel frames → LM-width audio tokens at 25 Hz.

    ``stem`` (:class:`AudioStem`) → ``num_layers`` bidirectional pre-norm :class:`Block`s from
    Module 6 (RMSNorm, RoPE, SwiGLU; key-padding mask, no causal mask) → ``ln_final`` (RMSNorm)
    → ``proj`` (``Linear(d_model, d_out)``), exactly the ``ln_post → proj`` tail of Qwen2.5-Omni's
    audio encoder. Up to ``proj`` this is Module 6's ``ASRModel`` without its CTC head, so a trained
    ASR checkpoint initialises everything but the projector. Dropout is applied after the stem and
    inside the blocks in training mode.

    Spec: ``forward(mels (B, T, n_mels), lengths (B,)) -> (tokens (B, T', d_out), out_lengths (B,))``
    where ``out_lengths = stem.out_length(lengths)`` clamped to ``T'``; frames at or beyond a
    row's ``out_length`` are padding and must not influence its valid frames (padding mask on
    the keys). Rows of ``tokens`` beyond ``out_lengths`` are garbage and are never read.
    """

    def __init__(self, n_mels: int = N_MELS, d_model: int = 384, num_layers: int = 8, num_heads: int = 6,
                 d_ff: int = 1536, d_out: int = 512, max_len: int = 2048, dropout: float = 0.0, ctc_vocab: int = 0) -> None:
        super().__init__()
        self.stem = AudioStem(n_mels, d_model)
        rope = RotaryPositionalEmbedding(10000.0, d_model // num_heads, max_len)
        self.blocks = nn.ModuleList(Block(d_model, num_heads, d_ff, rope, dropout) for _ in range(num_layers))
        self.ln_final = RMSNorm(d_model)
        self.proj = Linear(d_model, d_out)
        self.drop = nn.Dropout(dropout)
        # optional: Module 6's CTC head on the same features, for the auxiliary loss of the training recipe
        self.head = Linear(d_model, ctc_vocab) if ctc_vocab > 0 else None

    def forward(self, mels: torch.Tensor, lengths: torch.Tensor, return_hidden: bool = False):
        x = self.drop(self.stem(mels, lengths))
        out_len = self.stem.out_length(lengths).clamp(max=x.shape[1])
        mask = padding_mask(out_len, x.shape[1])
        for blk in self.blocks:
            x = blk(x, mask)
        h = self.ln_final(x)
        return (self.proj(h), out_len, h) if return_hidden else (self.proj(h), out_len)

    def ctc_log_probs(self, hidden: torch.Tensor) -> torch.Tensor:
        """``(B, T', d_model)`` encoder features → ``(B, T', ctc_vocab)`` log-probabilities for
        ``torch.nn.functional.ctc_loss`` (the auxiliary loss; needs ``ctc_vocab > 0``)."""
        assert self.head is not None, "AudioEncoder built without a CTC head (ctc_vocab=0)"
        return F.log_softmax(self.head(hidden.to(self.head.weight.dtype)).float(), dim=-1)

    def load_asr(self, asr_state_dict: dict[str, torch.Tensor]) -> int:
        """Initialise the stem (``subsample.*`` in Module 6's ``ASRModel`` → ``stem.*``), ``blocks.*``
        and ``ln_final.*`` from a Module 6 ASR state dict (and ``head.*`` when this encoder has a CTC
        head); only the projector ``proj`` stays fresh. This is Qwen2.5-Omni's "initialise the audio encoder
        from Whisper-large-v3" at our scale. Returns the number of tensors copied; a shape
        mismatch raises."""
        own = self.state_dict()
        copied = 0
        with torch.no_grad():
            for k, v in asr_state_dict.items():
                if k.startswith("head.") and self.head is None:
                    continue
                mine = k.replace("subsample.", "stem.", 1)
                if mine not in own:
                    raise ValueError(f"unexpected ASR tensor {k}")
                if own[mine].shape != v.shape:
                    raise ValueError(f"{k}: ASR {tuple(v.shape)} vs audio encoder {tuple(own[mine].shape)}")
                own[mine].copy_(v)
                copied += 1
        return copied


# --------------------------------------------------------------------------- #
# §2  Interleaving audio, images and text
# --------------------------------------------------------------------------- #

SPECIAL_TOKENS = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
                  "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>")


@dataclass
class OmniConfig:
    base_vocab_size: int                 # the text tokenizer's vocab; the six special ids follow it
    eos_id: int
    # vision (Module 2 defaults)
    patch_size: int = 14
    merge_size: int = 2
    d_vit: int = 384
    vit_layers: int = 6
    vit_heads: int = 6
    vit_d_ff: int = 1024
    # audio (Module 6's ASR encoder shape, so its blocks can be copied in)
    n_mels: int = N_MELS
    d_audio: int = 384
    audio_layers: int = 8
    audio_heads: int = 6
    audio_d_ff: int = 1536
    audio_dropout: float = 0.0
    ctc_vocab: int = 0                   # > 0 keeps Module 6's CTC head on the encoder for the auxiliary loss (29 = CharVocab)
    # LM-side
    mrope_section: tuple[int, int, int] | None = None   # (t, h, w) pairs; None → Module 2's default split
    max_positions: int = 1024            # RoPE table length; the base LM's 256 is too short for 10 s of audio
    tokens_per_second: int = TOKENS_PER_SECOND

    @property
    def vision_start_id(self) -> int:
        return self.base_vocab_size

    @property
    def image_pad_id(self) -> int:
        return self.base_vocab_size + 1

    @property
    def vision_end_id(self) -> int:
        return self.base_vocab_size + 2

    @property
    def audio_start_id(self) -> int:
        return self.base_vocab_size + 3

    @property
    def audio_pad_id(self) -> int:
        return self.base_vocab_size + 4

    @property
    def audio_end_id(self) -> int:
        return self.base_vocab_size + 5

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(SPECIAL_TOKENS)


def build_prefix(cfg: OmniConfig, prompt_ids: list[int], num_audio_tokens: int = 0,
                 num_image_tokens: int = 0) -> list[int]:
    """The conditioning part of a sequence, in this fixed order:

        [<|audio_start|> <|audio_pad|>*n_a <|audio_end|>] [<|vision_start|> <|image_pad|>*n_i <|vision_end|>] prompt

    A modality whose token count is 0 is left out entirely (no empty boundary pair)."""
    ids: list[int] = []
    if num_audio_tokens > 0:
        ids += [cfg.audio_start_id] + [cfg.audio_pad_id] * num_audio_tokens + [cfg.audio_end_id]
    if num_image_tokens > 0:
        ids += [cfg.vision_start_id] + [cfg.image_pad_id] * num_image_tokens + [cfg.vision_end_id]
    return ids + list(prompt_ids)


def build_omni_example(cfg: OmniConfig, prompt_ids: list[int], target_ids: list[int],
                       num_audio_tokens: int = 0, num_image_tokens: int = 0) -> tuple[list[int], list[int]]:
    """``(input_ids, labels)`` for one training example: :func:`build_prefix` + target + eos.
    ``labels`` is ``IGNORE_INDEX`` over the whole prefix (modalities and prompt) and equals the
    ids over the target and the eos; with :meth:`OmniModel.loss` (next-token, shifted) the
    model is trained to produce every target token and to stop, and nothing else."""
    prefix = build_prefix(cfg, prompt_ids, num_audio_tokens, num_image_tokens)
    ids = prefix + list(target_ids) + [cfg.eos_id]
    labels = [IGNORE_INDEX] * len(prefix) + list(target_ids) + [cfg.eos_id]
    return ids, labels


def scatter_audio_embeds(text_embeds: torch.Tensor, input_ids: torch.Tensor, audio_embeds: torch.Tensor,
                         audio_lengths: torch.Tensor, audio_pad_id: int) -> torch.Tensor:
    """Overwrite the ``<|audio_pad|>`` positions of row ``b`` with the first ``audio_lengths[b]``
    frames of ``audio_embeds[b]`` in order. ``text_embeds (B, T, d)``, ``audio_embeds (B, T', d)``
    (``T'`` is the padded encoder length; frames at or beyond a row's length are garbage and
    are not used). The number of pad tokens in row ``b`` must equal ``audio_lengths[b]``.
    Pure function: returns a new tensor."""
    mask = input_ids == audio_pad_id
    counts = mask.sum(1)
    assert torch.equal(counts.cpu(), audio_lengths.cpu().to(counts.dtype)), (counts.tolist(), audio_lengths.tolist())
    valid = torch.arange(audio_embeds.shape[1], device=audio_embeds.device)[None, :] < audio_lengths.to(audio_embeds.device)[:, None]
    flat = audio_embeds[valid]                       # (sum lengths, d), row-major → row b's frames are contiguous and in order
    return text_embeds.masked_scatter(mask.unsqueeze(-1), flat.to(text_embeds.dtype))


# --------------------------------------------------------------------------- #
# §3  TMRoPE: time-aligned multimodal rotary position
# --------------------------------------------------------------------------- #


@dataclass
class Segment:
    """One run of a multimodal sequence, as TMRoPE sees it.

    ``kind``  ``"text"`` (``n`` tokens) | ``"image"`` (merged ``grid``) | ``"audio"`` (``n`` tokens at
    ``tokens_per_second``) | ``"video"`` (``frames`` frames of ``grid`` tokens sampled at ``fps``) |
    ``"av"`` (a video **with** its audio: ``n`` audio tokens and ``frames`` frames, interleaved in
    2-second chunks exactly as Qwen2.5-Omni lays them out)."""
    kind: str
    n: int = 0
    grid: tuple[int, int] | None = None
    frames: int = 0
    fps: float = 0.0

    def num_tokens(self) -> int:
        per_frame = self.grid[0] * self.grid[1] if self.grid else 0
        return {"text": self.n, "audio": self.n, "image": per_frame,
                "video": self.frames * per_frame, "av": self.n + self.frames * per_frame}[self.kind]


def av_chunk_layout(num_audio_tokens: int, frames: int, fps: float, tokens_per_second: int = TOKENS_PER_SECOND,
                    chunk_seconds: float = 2.0) -> list[tuple[str, int]]:
    """Qwen2.5-Omni's audio/video interleaving: cut time into ``chunk_seconds`` windows; for each
    window emit first the video frames whose timestamp ``k / fps`` falls in it, then the audio
    tokens whose timestamp ``i / tokens_per_second`` falls in it. Returns ``[("video", k) | ("audio", i), ...]``
    covering every frame and every audio token exactly once."""
    out: list[tuple[str, int]] = []
    k = i = 0
    t0 = 0.0
    while k < frames or i < num_audio_tokens:
        t1 = t0 + chunk_seconds
        while k < frames and k / fps < t1 - 1e-9:
            out.append(("video", k))
            k += 1
        while i < num_audio_tokens and i / tokens_per_second < t1 - 1e-9:
            out.append(("audio", i))
            i += 1
        t0 = t1
    return out


def tmrope_position_ids(segments: list[Segment], tokens_per_second: int = TOKENS_PER_SECOND) -> torch.Tensor:
    """Qwen2.5-Omni's TMRoPE position ids ``(3, T)`` — streams (temporal, height, width) — for a
    sequence described by ``segments``. One temporal id is one ``1 / tokens_per_second`` tick
    (40 ms). With a running counter ``c`` (start 0):

      * text token: ``(c, c, c)``; ``c += 1``.
      * image ``(mh, mw)``: token ``j`` gets ``t = c``, ``h = c + j // mw``, ``w = c + j % mw`` (raster order).
      * audio token ``i``: ``(c + i, c + i, c + i)`` — the clock advances one tick per token.
      * video frame ``k`` (sampled at ``fps``): ``t = c + floor(k * tokens_per_second / fps)``, i.e. the
        frame's wall-clock time in ticks; ``h, w`` as for an image.
      * ``"av"``: frames and audio tokens in :func:`av_chunk_layout` order, each positioned by its
        own rule above from the **same** ``c`` — so an audio token and a video frame at the same
        wall-clock time share a temporal id.
      * after every non-text segment ``c = max(ids used so far) + 1``.

    Text-only input therefore gives ``arange(T)`` on all three streams, and an image-only
    sequence reproduces Module 2's M-RoPE ids exactly."""
    cols: list[torch.Tensor] = []
    c = 0

    def image_cols(base: int, t: int, grid: tuple[int, int]) -> torch.Tensor:
        mh, mw = grid
        j = torch.arange(mh * mw)
        return torch.stack([torch.full((mh * mw,), t), base + j // mw, base + j % mw])

    for seg in segments:
        if seg.kind == "text":
            ids = torch.arange(c, c + seg.n).repeat(3, 1)
        elif seg.kind == "image":
            ids = image_cols(c, c, seg.grid)
        elif seg.kind == "audio":
            ids = torch.arange(c, c + seg.n).repeat(3, 1)
        elif seg.kind == "video":
            ids = torch.cat([image_cols(c, c + math.floor(k * tokens_per_second / seg.fps), seg.grid)
                             for k in range(seg.frames)], dim=1)
        elif seg.kind == "av":
            parts = []
            for kind, idx in av_chunk_layout(seg.n, seg.frames, seg.fps, tokens_per_second):
                if kind == "video":
                    parts.append(image_cols(c, c + math.floor(idx * tokens_per_second / seg.fps), seg.grid))
                else:
                    parts.append(torch.full((3, 1), c + idx))
            ids = torch.cat(parts, dim=1)
        else:
            raise ValueError(seg.kind)
        cols.append(ids)
        c = int(ids.max()) + 1 if ids.numel() else c
    if not cols:
        return torch.zeros(3, 0, dtype=torch.long)
    return torch.cat(cols, dim=1).long()


def segments_from_ids(input_ids: torch.Tensor, cfg: OmniConfig, image_grids: list[tuple[int, int]]) -> list[Segment]:
    """Read a token stream back into segments: runs of ``<|image_pad|>`` become ``image`` segments
    (merged grids taken from ``image_grids`` in order), runs of ``<|audio_pad|>`` become ``audio``
    segments of their run length, everything else (including the boundary tokens) is text."""
    ids = input_ids.tolist()
    segs: list[Segment] = []
    i, img = 0, 0
    while i < len(ids):
        tok = ids[i]
        if tok == cfg.image_pad_id:
            mh, mw = image_grids[img]
            n = mh * mw
            assert all(t == cfg.image_pad_id for t in ids[i:i + n]), "pad run shorter than the image grid"
            segs.append(Segment("image", grid=(mh, mw)))
            i += n
            img += 1
        elif tok == cfg.audio_pad_id:
            j = i
            while j < len(ids) and ids[j] == cfg.audio_pad_id:
                j += 1
            segs.append(Segment("audio", n=j - i))
            i = j
        else:
            j = i
            while j < len(ids) and ids[j] not in (cfg.image_pad_id, cfg.audio_pad_id):
                j += 1
            segs.append(Segment("text", n=j - i))
            i = j
    return segs


def get_tmrope_position_ids(input_ids: torch.Tensor, cfg: OmniConfig,
                            image_grids: list[tuple[int, int]] = ()) -> torch.Tensor:
    """``(3, T)`` TMRoPE ids for ONE sequence of token ids (text, images and audio; for video pass
    explicit segments to :func:`tmrope_position_ids` instead)."""
    return tmrope_position_ids(segments_from_ids(input_ids, cfg, list(image_grids)), cfg.tokens_per_second)


def extend_rope(lm: TransformerLM, max_positions: int, theta: float = 10000.0) -> RotaryPositionalEmbedding:
    """Give every LM layer a rotary table with at least ``max_positions`` rows (the base LM was
    trained with a 256-token context; 10 s of audio alone is 250 positions). RoPE has no
    weights, so the new table's first rows equal the old ones and the text-only forward is
    unchanged. Returns the (shared) new module; a no-op if the table is already long enough."""
    rope = lm.layers[0].attn.rope
    if rope.cos_cached.shape[0] >= max_positions:
        return rope
    d_k = rope.cos_cached.shape[1] * 2
    new = RotaryPositionalEmbedding(theta, d_k, max_positions).to(rope.cos_cached.device)
    for layer in lm.layers:
        layer.attn.rope = new
    return new


# --------------------------------------------------------------------------- #
# §4  The omni model
# --------------------------------------------------------------------------- #


class OmniModel(nn.Module):
    """``lm`` (vocab-extended :class:`TransformerLM`) + ViT + merger (Module 2) + :class:`AudioEncoder` + TMRoPE.

    Forward spec — ``forward(input_ids (B, T), patches (B, N, 3p²) | None, grid | None,
    mels (B, Tm, n_mels) | None, mel_lengths (B,) | None, position_ids (B, 3, T) | None)``:
      1. ``x = lm.token_embeddings(input_ids)``.
      2. If ``patches`` is given: ``img = merger(vit(patches, grid)[0], grid)`` and
         ``x = scatter_image_embeds(x, input_ids, img, image_pad_id)`` (Module 2).
      3. If ``mels`` is given: normalise with the stored per-bin ``mel_mean / mel_std``,
         ``aud, n = audio(mels, mel_lengths)`` and ``x = scatter_audio_embeds(x, input_ids, aud, n, audio_pad_id)``.
      4. ``position_ids`` default: :func:`get_tmrope_position_ids` per row with the merged grid;
         ``cos, sin = mrope(position_ids)`` → ``(B, T, d_head/2)``.
      5. For each LM layer: ``h = ln1(x)``; q/k/v from the layer's own projections; heads split;
         q and k rotated with ``cos, sin`` (unsqueezed over heads, ``rotate_interleaved``); causal
         ``scaled_dot_product_attention``; ``output_proj``; residual; ``x + ffn(ln2(x))``.
      6. ``lm.lm_head(lm.ln_final(x))``.
    If a dict ``aux`` is passed, the encoder's pre-projection features and lengths are stored in
    it (``"audio_hidden"``, ``"audio_lengths"``) for the trainer's auxiliary CTC loss.
    The LM's own ``forward`` is never called, but every weight is the LM's; with no audio and no
    image the result equals ``lm(input_ids)`` to float precision.
    """

    def __init__(self, lm: TransformerLM, cfg: OmniConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.lm = lm
        assert lm.token_embeddings.weight.shape[0] == cfg.vocab_size, "call extend_vocab(lm, cfg.vocab_size) first"
        d_model = lm.token_embeddings.weight.shape[1]
        self.vit = VisionTransformer(cfg.patch_size, cfg.d_vit, cfg.vit_layers, cfg.vit_heads, cfg.vit_d_ff)
        self.merger = PatchMerger(cfg.d_vit, d_model, cfg.merge_size)
        self.audio = AudioEncoder(cfg.n_mels, cfg.d_audio, cfg.audio_layers, cfg.audio_heads, cfg.audio_d_ff,
                                  d_out=d_model, dropout=cfg.audio_dropout, ctc_vocab=cfg.ctc_vocab)
        self.register_buffer("mel_mean", torch.zeros(cfg.n_mels))
        self.register_buffer("mel_std", torch.ones(cfg.n_mels))
        rope = extend_rope(lm, cfg.max_positions)
        self.mrope = MRotaryEmbedding(rope, cfg.mrope_section)
        self.num_heads = lm.layers[0].attn.num_heads

    # -- encoders ---------------------------------------------------------------- #
    def set_mel_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Per-bin mean/std of the training log-mels (Module 6 stores them in its checkpoint)."""
        with torch.no_grad():
            self.mel_mean.copy_(mean.to(self.mel_mean))
            self.mel_std.copy_(std.to(self.mel_std).clamp_min(1e-3))

    def encode_images(self, patches: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        out, _ = self.vit(patches, grid)
        return self.merger(out, grid)

    def encode_audio(self, mels: torch.Tensor, lengths: torch.Tensor, return_hidden: bool = False):
        x = (mels.float() - self.mel_mean) / self.mel_std
        return self.audio(x, lengths, return_hidden=return_hidden)

    def merged_grid(self, grid: tuple[int, int]) -> tuple[int, int]:
        return grid[0] // self.cfg.merge_size, grid[1] // self.cfg.merge_size

    def position_ids_for(self, input_ids: torch.Tensor, grid: tuple[int, int] | None) -> torch.Tensor:
        grids = [self.merged_grid(grid)] if grid is not None else []
        return torch.stack([get_tmrope_position_ids(row.cpu(), self.cfg, grids) for row in input_ids]).to(input_ids.device)

    # -- one LM block with external rotary tables -------------------------------- #
    def _attention(self, attn, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q = rearrange(attn.q_proj(h), "b t (h d) -> b h t d", h=self.num_heads)
        k = rearrange(attn.k_proj(h), "b t (h d) -> b h t d", h=self.num_heads)
        v = rearrange(attn.v_proj(h), "b t (h d) -> b h t d", h=self.num_heads)
        c, s = cos.unsqueeze(1).to(q.dtype), sin.unsqueeze(1).to(q.dtype)
        q, k = rotate_interleaved(q, c, s), rotate_interleaved(k, c, s)
        T = h.shape[1]
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=h.device))
        out = scaled_dot_product_attention(q, k, v, mask)
        return attn.output_proj(rearrange(out, "b h t d -> b t (h d)"))

    def forward(self, input_ids: torch.Tensor, patches: torch.Tensor | None = None, grid: tuple[int, int] | None = None,
                mels: torch.Tensor | None = None, mel_lengths: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None, aux: dict | None = None) -> torch.Tensor:
        lm = self.lm
        x = lm.token_embeddings(input_ids)
        if patches is not None:
            x = scatter_image_embeds(x, input_ids, self.encode_images(patches, grid), self.cfg.image_pad_id)
        if mels is not None:
            aud, n, hidden = self.encode_audio(mels, mel_lengths, return_hidden=True)
            x = scatter_audio_embeds(x, input_ids, aud, n, self.cfg.audio_pad_id)
            if aux is not None:   # the trainer's hook for the auxiliary CTC loss
                aux["audio_hidden"], aux["audio_lengths"] = hidden, n
        if position_ids is None:
            position_ids = self.position_ids_for(input_ids, grid if patches is not None else None)
        cos, sin = self.mrope(position_ids)
        for layer in lm.layers:
            x = x + self._attention(layer.attn, layer.ln1(x), cos, sin)
            x = x + layer.ffn(layer.ln2(x))
        return lm.lm_head(lm.ln_final(x))

    @staticmethod
    def loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Next-token cross-entropy with ``IGNORE_INDEX`` excluded: ``logits[:, :-1]`` vs ``labels[:, 1:]``."""
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                               labels[:, 1:].reshape(-1), ignore_index=IGNORE_INDEX)

    # -- inference --------------------------------------------------------------- #
    @torch.no_grad()
    def answer_logprobs(self, input_ids: torch.Tensor, prefix_lengths: torch.Tensor, candidate_ids: list[int],
                        **modalities) -> torch.Tensor:
        """Log-probability of each candidate token as the FIRST generated token: ``(B, K)``.
        ``prefix_lengths[b]`` is the length of row ``b``'s prefix (the row may be right-padded),
        so the scored logits are ``logits[b, prefix_lengths[b] - 1]``. Used for yes/no questions,
        where comparing two candidates is a calibrated, decoding-free answer."""
        logits = self(input_ids, **modalities).float()
        idx = (prefix_lengths - 1).to(logits.device)
        last = logits[torch.arange(logits.shape[0], device=logits.device), idx]        # (B, V)
        return torch.log_softmax(last, dim=-1)[:, torch.tensor(candidate_ids, device=logits.device)]

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, prefix_lengths: torch.Tensor, max_new_tokens: int = 40,
                 temperature: float = 0.0, top_p: float = 1.0, **modalities) -> list[list[int]]:
        """Decode text after a batch of (possibly different-length) prefixes.

        ``input_ids (B, T0)`` holds each row's prefix left-aligned and right-padded with eos;
        ``prefix_lengths (B,)`` says where each prefix ends. ``modalities`` are the forward's
        ``patches / grid / mels / mel_lengths``. Each step runs a full forward over the buffer
        (short outputs; Module 1's KV cache is the fast path), reads the logits at row ``b``'s
        current end, samples (greedy when ``temperature <= 0``; nucleus with ``top_p`` otherwise),
        and writes the token at that end. Position ids are computed once from the padded buffer:
        every slot after the prefix is a text token, so they are ``max + 1, max + 2, ...``
        regardless of what gets written there. Rows that emitted eos keep emitting eos; the
        returned lists have eos and everything after it stripped."""
        cfg = self.cfg
        B, T0 = input_ids.shape
        dev = input_ids.device
        total = int(prefix_lengths.max()) + max_new_tokens
        buf = torch.full((B, total), cfg.eos_id, dtype=torch.long, device=dev)
        buf[:, :T0] = input_ids
        pos = self.position_ids_for(buf, modalities.get("grid") if modalities.get("patches") is not None else None)
        cur = prefix_lengths.clone().to(dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        rows = torch.arange(B, device=dev)
        for _ in range(max_new_tokens):
            L = int(cur.max())
            logits = self(buf[:, :L], position_ids=pos[:, :, :L], **modalities)[rows, cur - 1].float()
            if temperature <= 0:
                nxt = logits.argmax(-1)
            else:
                probs = softmax(logits / temperature, dim=-1)
                if top_p < 1.0:
                    sp, si = probs.sort(dim=-1, descending=True)
                    drop = (sp.cumsum(-1) - sp) >= top_p
                    sp = sp.masked_fill(drop, 0.0)
                    probs = torch.zeros_like(probs).scatter_(-1, si, sp)
                    probs = probs / probs.sum(-1, keepdim=True)
                nxt = torch.multinomial(probs, 1).squeeze(-1)
            nxt = torch.where(done, torch.full_like(nxt, cfg.eos_id), nxt)
            buf[rows, cur] = nxt
            cur = cur + 1
            done |= nxt == cfg.eos_id
            if bool(done.all()):
                break
        out = []
        for b in range(B):
            row = buf[b, int(prefix_lengths[b]):int(cur[b])].tolist()
            out.append(row[:row.index(cfg.eos_id)] if cfg.eos_id in row else row)
        return out


# --------------------------------------------------------------------------- #
# §6  Evaluation helpers
# --------------------------------------------------------------------------- #


def match_accuracy(yes_minus_no: torch.Tensor, labels: torch.Tensor) -> float:
    """Accuracy of ``yes if logp(yes) > logp(no)`` against 0/1 labels (balanced data → chance 0.5)."""
    pred = (yes_minus_no > 0).long()
    return float((pred == labels.long()).float().mean())


# --------------------------------------------------------------------------- #
# Building the model around the released checkpoints
# --------------------------------------------------------------------------- #


@dataclass
class InitReport:
    lm_loaded: bool = False
    vision_loaded: int = 0
    audio_loaded: int = 0
    notes: list[str] = field(default_factory=list)


def build_omni(lm_config: dict, cfg: OmniConfig, lm_checkpoint: str | None = None, vlm_checkpoint: str | None = None,
               asr_checkpoint: str | None = None, device=None) -> tuple[OmniModel, InitReport]:
    """Qwen2.5-Omni's initialisation at our scale: the LM from the base text checkpoint, the ViT
    and merger from Module 2's trained VLM, the audio encoder (stem and blocks; the projector is
    fresh) from Module 6's ASR model, mel statistics from the same ASR checkpoint."""
    rep = InitReport()
    lm = TransformerLM(**lm_config)
    if lm_checkpoint is not None:
        ck = torch.load(lm_checkpoint, map_location="cpu", weights_only=False)
        lm.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
        rep.lm_loaded = True
    extend_vocab(lm, cfg.vocab_size)
    model = OmniModel(lm, cfg)
    if vlm_checkpoint is not None:
        sd = torch.load(vlm_checkpoint, map_location="cpu", weights_only=False)["model"]
        vis = {k: v for k, v in sd.items() if k.startswith("vit.") or k.startswith("merger.")}
        missing, unexpected = model.load_state_dict(vis, strict=False)
        rep.vision_loaded = len(vis)
        assert not unexpected, unexpected
        # the merger's fc2 maps into the VLM's LM; the frozen-LM stage re-aligns it
    if asr_checkpoint is not None:
        ck = torch.load(asr_checkpoint, map_location="cpu", weights_only=False)
        rep.audio_loaded = model.audio.load_asr(ck["model"])
        if "stats" in ck:
            model.set_mel_stats(torch.tensor(ck["stats"]["mean"]), torch.tensor(ck["stats"]["std"]))
        else:
            rep.notes.append("ASR checkpoint has no mel stats; using mean 0 / std 1")
    return (model.to(device) if device is not None else model), rep
