"""Quantization of the base ``TransformerLM`` — reference solution for ``modules/16_quant/README.md``.

Everything here works *from the outside* of ``nano_everything/core/modules.py``: the base model is
never edited, its ``Linear`` / ``Embedding`` sub-modules are swapped for quantized ones.

  §1  number formats     int-b symmetric / asymmetric, per-tensor / per-channel / group-wise
                         scales, int4 nibble packing, fp8 e4m3 / e5m2, NF4 (QuantFormat, QTensor)
  §2  RTN + QuantLinear  round-to-nearest weight-only PTQ, packed storage, byte accounting
  §3  GPTQ               Hessian-based column-wise error compensation (Frantar et al. 2022)
  §4  AWQ                activation-aware per-channel scaling, folded into the previous op
  §5  FP8 W8A8           e4m3 weights and dynamic e4m3 activations through torch._scaled_mm
  §6  SmoothQuant        migrate activation outliers into the weights, then int8 W8A8 dynamic
  §7  MXFP4 / NVFP4      block-scaled e2m1 formats, simulated bit-faithfully (part of §1's code)
  §8  KV-cache quant     int8 / fp8 / int4 per-(token, head) K and V, loss by position
  §9  QAT                fake quantization with a straight-through estimator; QLoRA adapters
  §10 Triton W4A16       dequantize int4-g128 on the fly inside the decode GEMM
  §11 evaluation         fixed-batch val loss, bytes, greedy agreement with the fp16 model

The calibration machinery (``Calibrator``, ``quantize_model``) runs the model block by block
so later blocks are calibrated on the outputs of already-quantized earlier blocks, exactly as
the GPTQ / AWQ / SmoothQuant reference implementations do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from nano_everything.core.modules import Embedding, Linear, TransformerLM, softmax

try:  # §10: the fused kernel is optional; everything else is pure PyTorch and runs on CPU
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:  # pragma: no cover - depends on the host
    triton = tl = None
    HAS_TRITON = False

FP8_MAX = {torch.float8_e4m3fn: 448.0, torch.float8_e5m2: 57344.0}
# FP4 e2m1 (OCP MX spec / NVFP4): sign, 2 exponent bits, 1 mantissa bit → magnitudes
# {0, 0.5, 1, 1.5, 2, 3, 4, 6}; code = sign << 3 | magnitude index. Both block-scaled formats use it.
E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])   # decision thresholds between neighbours
_E2M1: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def e2m1_tables(device) -> tuple[torch.Tensor, torch.Tensor]:
    """``(E2M1_GRID, E2M1_MIDS)`` on ``device``, cached per device (see :func:`nf4_grid`)."""
    device = torch.device(device)
    t = _E2M1.get(device)
    if t is None:
        t = _E2M1[device] = (E2M1_GRID.to(device), E2M1_MIDS.to(device))
    return t

# bitsandbytes' NF4 grid (Dettmers et al. 2023, QLoRA): the 16 quantiles of N(0, 1) with 0
# represented exactly, normalised to [-1, 1]. Values copied from bitsandbytes/functional.py.
NF4_GRID = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0])
_NF4_GRIDS: dict[torch.device, torch.Tensor] = {}


def nf4_grid(device) -> torch.Tensor:
    """``NF4_GRID`` on ``device``, cached per device so the lookup does no host→device copy at
    call time (a copy would break CUDA-graph capture in Module 1's engine)."""
    device = torch.device(device)
    g = _NF4_GRIDS.get(device)
    if g is None:
        g = _NF4_GRIDS[device] = NF4_GRID.to(device)
    return g


# =========================================================================== #
# §1  Number formats (int, fp8, NF4, and the block-scaled e2m1 formats MXFP4 / NVFP4; §7 compares them)
# =========================================================================== #


@dataclass(frozen=True)
class QuantFormat:
    """How one weight matrix ``W (N, K)`` is quantized.

    ``kind``: ``"int"`` (uniform integer grid), ``"fp8_e4m3"``, ``"fp8_e5m2"``, ``"nf4"``
    (bitsandbytes' normal-float grid, QLoRA's storage format), ``"mxfp4"`` (OCP MX: e2m1
    elements, one e8m0 power-of-two scale per block of 32; gpt-oss), ``"nvfp4"`` (e2m1
    elements, one e4m3 scale per block of 16 times a per-tensor fp32 scale; Blackwell) or
    ``"none"`` (keep the floating-point weight).
    ``bits``: grid width (ints: 2..16; fp8: 8; nf4 / mxfp4 / nvfp4: 4; none: 16).
    ``group_size``: ``None`` = one scale per output row (per-channel), ``0`` = one scale for
    the whole tensor (per-tensor), ``g > 0`` = one scale per ``g`` consecutive input columns
    of a row (group-wise; the last group may be shorter when ``K % g != 0``).
    ``symmetric``: ints only. Symmetric uses ``scale = amax / (2^(b-1) - 1)`` and a fixed zero
    point ``2^(b-1)``; asymmetric uses the min/max range with a learned integer zero point.

    Names: ``int8``, ``int4-g128``, ``int4-g32-sym``, ``int8-pt`` (per-tensor), ``fp8``,
    ``fp8-e5m2``, ``nf4-g64``, ``mxfp4``, ``nvfp4``, ``fp16``. Ints default to symmetric at 8
    bits and asymmetric below (the GPTQ / AWQ convention); the block-scaled float formats
    have their block size fixed by their specs (32 and 16).
    """
    kind: str = "int"
    bits: int = 8
    group_size: int | None = None
    symmetric: bool = True

    @property
    def name(self) -> str:
        if self.kind == "none":
            return "fp16"
        if self.kind in ("mxfp4", "nvfp4"):
            return self.kind
        base = {"int": f"int{self.bits}", "fp8_e4m3": "fp8", "fp8_e5m2": "fp8-e5m2", "nf4": "nf4"}[self.kind]
        if self.group_size:
            base += f"-g{self.group_size}"
        elif self.group_size == 0:
            base += "-pt"
        if self.kind == "int" and self.symmetric != (self.bits >= 8):
            base += "-sym" if self.symmetric else "-asym"
        return base

    @property
    def levels(self) -> int:
        return 1 << self.bits


def parse_format(name: str) -> QuantFormat:
    """``"int4-g128"`` → ``QuantFormat("int", 4, 128, False)`` etc. (see :class:`QuantFormat`)."""
    parts = name.lower().split("-")
    head, mods = parts[0], parts[1:]
    if head in ("fp16", "bf16", "fp32", "none"):
        return QuantFormat("none", 16, None, True)
    if head.startswith("int"):
        kind, bits = "int", int(head[3:])
    elif head == "fp8":
        kind, bits = "fp8_e4m3", 8
    elif head == "nf4":
        kind, bits = "nf4", 4
    elif head in ("mxfp4", "nvfp4"):
        if mods:
            raise ValueError(f"{head} has a fixed block size; no modifiers allowed in {name!r}")
        return QuantFormat(head, 4, 32 if head == "mxfp4" else 16, True)
    else:
        raise ValueError(f"unknown format {name!r}")
    group: int | None = None
    symmetric = bits >= 8
    for m in mods:
        if m == "e5m2" and kind == "fp8_e4m3":
            kind = "fp8_e5m2"
        elif m == "e4m3":
            pass
        elif m == "pt":
            group = 0
        elif m.startswith("g"):
            group = int(m[1:])
        elif m == "sym":
            symmetric = True
        elif m == "asym":
            symmetric = False
        else:
            raise ValueError(f"unknown modifier {m!r} in {name!r}")
    if kind == "nf4" and group is None:
        group = 64  # bitsandbytes' default block size
    return QuantFormat(kind, bits, group, symmetric)


def _group_bounds(K: int, fmt: QuantFormat) -> list[tuple[int, int]]:
    """Column ranges ``[(start, end), ...]`` of the scale groups along the input dim."""
    if fmt.group_size is None or fmt.group_size == 0:
        return [(0, K)]
    g = fmt.group_size
    return [(s, min(s + g, K)) for s in range(0, K, g)]


def _expand_cols(p: torch.Tensor, K: int, fmt: QuantFormat) -> torch.Tensor:
    """Per-group parameter ``p (R, G)`` → per-column ``(R, K)`` (R = 1 for per-tensor)."""
    if fmt.group_size is None or fmt.group_size == 0:
        return p.expand(p.shape[0], K)
    return p.repeat_interleave(fmt.group_size, dim=1)[:, :K]


def nvfp4_tensor_scale(w: torch.Tensor | None = None, tensor_amax: torch.Tensor | None = None) -> torch.Tensor:
    """NVFP4's per-tensor fp32 scale ``amax / (448 · 6)``: the largest block scale (``amax / 6``)
    becomes exactly e4m3's maximum 448."""
    t_amax = (w.abs().amax() if tensor_amax is None else tensor_amax).float().clamp_min(1e-12)
    return t_amax / (FP8_MAX[torch.float8_e4m3fn] * 6.0)


def quant_params(w: torch.Tensor, fmt: QuantFormat, tensor_amax: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale and zero point of every scale group of ``w`` for the format ``fmt`` (handout §1).

    * int symmetric: ``scale = amax / (2^(b-1) - 1)``, ``zero = 2^(b-1)`` (a constant).
    * int asymmetric: ``scale = (max - min) / (2^b - 1)`` with the range widened to contain 0,
      ``zero = round(-min / scale)`` clamped to the grid, so ``min`` and ``max`` are both representable.
    * fp8: ``scale = amax / FP8_MAX`` (448 for e4m3, 57344 for e5m2), zero unused (0).
    * nf4: ``scale = amax`` (the grid is normalised to [-1, 1]), zero unused.
    * mxfp4 (OCP MX, block 32): ``scale = 2^(floor(log2 amax) - 2)``, an e8m0 power of two
      (``2`` is the e2m1 exponent of its largest magnitude, 6). Because the scale is a power of
      two, ``amax / scale`` lands in ``[4, 8)`` and the top of that range saturates at 6.
    * nvfp4 (block 16): a two-level scale. ``tensor_amax`` (default: the max over ``w``) sets
      ``s_tensor = tensor_amax / (448 · 6)`` in fp32; the block scale ``amax / 6 / s_tensor`` is
      rounded to **e4m3** (so it fits in 8 bits next to the block) and the returned scale is
      ``e4m3(block) · s_tensor``, i.e. exactly what the hardware multiplies by.

    Args:
        w: ``(N, K)`` float weights (any float dtype; the arithmetic is fp32).
        fmt: the :class:`QuantFormat`; ``fmt.group_size`` is ``None`` (one group per row), ``0``
            (one group for the tensor) or ``g`` (``g`` consecutive columns of a row; the last
            group may be shorter when ``K % g != 0``).
        tensor_amax: nvfp4 only; the per-tensor maximum to use instead of ``w.abs().amax()``
            (GPTQ passes the *original* matrix's maximum while it quantizes compensated columns).
    Returns:
        ``(scale, zero)``, both float32 ``(R, G)`` with ``R = N`` (``1`` for per-tensor) and
        ``G = ceil(K / g)`` (``1`` for per-row and per-tensor). Scales are strictly positive, so
        an all-zero group dequantizes to zeros.
    Steps:
        1. Cast to fp32 and take the column ranges from ``_group_bounds(K, fmt)``; for per-tensor reshape ``w`` to ``(1, N·K)`` with a single range.
        2. Per group: ``mins``, ``maxs`` ``(R, G)`` and ``amax = max(|mins|, |maxs|).clamp_min(1e-12)``.
        3. ints: symmetric → ``(amax / (2^(b-1) - 1), full_like(amax, 2^(b-1)))``; asymmetric → ``mins = min(mins, 0)``, ``maxs = max(maxs, 0)``, ``scale = ((maxs - mins) / (2^b - 1)).clamp_min(1e-12)``, ``zero = clamp(round(-mins / scale), 0, 2^b - 1)``.
        4. fp8 → ``amax / FP8_MAX[dtype]``; nf4 → ``amax``; both with ``zero = zeros_like(amax)``.
        5. mxfp4 → ``exp2(clamp(floor(log2 amax) - 2, -127, 127))``.
        6. nvfp4 → ``s_tensor = nvfp4_tensor_scale(w, tensor_amax)``; ``s_block = (amax / 6 / s_tensor).clamp(max=448).to(float8_e4m3fn).float()``; return ``(s_block · s_tensor).clamp_min(1e-12)``.
    Pitfalls:
        The asymmetric range must contain 0, or a one-sided group cannot represent a zero weight
        (``test_formats_asymmetric_grid_covers_min_and_max_symmetric_wastes_a_level``). The MX
        scale must be an exact power of two with ``amax / scale ∈ [4, 8)``, and the NVFP4 block
        scale divided by ``s_tensor`` must be exactly an e4m3 value
        (``test_formats_e2m1_block_scaled_mxfp4_and_nvfp4``).
    """
    N, K = w.shape
    w = w.float()
    bounds = _group_bounds(K, fmt)
    if fmt.group_size == 0:
        w = w.reshape(1, -1)
        bounds = [(0, w.shape[1])]
    mins = torch.stack([w[:, s:e].amin(1) for s, e in bounds], 1)
    maxs = torch.stack([w[:, s:e].amax(1) for s, e in bounds], 1)
    amax = torch.maximum(maxs.abs(), mins.abs()).clamp_min(1e-12)
    if fmt.kind == "int":
        if fmt.symmetric:
            qmax = (1 << (fmt.bits - 1)) - 1
            return amax / qmax, torch.full_like(amax, 1 << (fmt.bits - 1))
        qmax = (1 << fmt.bits) - 1
        mins, maxs = torch.minimum(mins, torch.zeros_like(mins)), torch.maximum(maxs, torch.zeros_like(maxs))
        scale = ((maxs - mins) / qmax).clamp_min(1e-12)
        zero = torch.clamp(torch.round(-mins / scale), 0, qmax)
        return scale, zero
    if fmt.kind.startswith("fp8"):
        dt = torch.float8_e4m3fn if fmt.kind == "fp8_e4m3" else torch.float8_e5m2
        return amax / FP8_MAX[dt], torch.zeros_like(amax)
    if fmt.kind == "nf4":
        return amax, torch.zeros_like(amax)
    if fmt.kind == "mxfp4":
        e = torch.floor(torch.log2(amax)) - 2
        return torch.exp2(e.clamp(-127, 127)), torch.zeros_like(amax)
    if fmt.kind == "nvfp4":
        s_tensor = nvfp4_tensor_scale(w, tensor_amax)
        s_block = (amax / 6.0 / s_tensor).clamp(max=FP8_MAX[torch.float8_e4m3fn]).to(torch.float8_e4m3fn).float()
        return (s_block * s_tensor).clamp_min(1e-12), torch.zeros_like(amax)
    raise ValueError(fmt)


def encode(w: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, fmt: QuantFormat) -> torch.Tensor:
    """Float weights → codes on the grid of ``fmt`` (unpacked, one code per weight).

    ints: ``clamp(round(w / s) + z, 0, 2^b - 1)``; fp8: ``w / s`` cast to the fp8 dtype (the cast
    rounds to nearest even and saturates); nf4: index of the nearest of the 16 grid values of
    ``w / s``; mxfp4 / nvfp4: e2m1 code ``sign << 3 | i`` with ``i`` the index of the nearest
    magnitude in :data:`E2M1_GRID` (``|w / s|`` saturates at 6; exact ties go to the even index,
    as hardware round-to-nearest-even does).

    Args:
        w: ``(N, K)`` float weights.
        scale: ``(R, G)`` per-group scales from :func:`quant_params`.
        zero: ``(R, G)`` per-group zero points (ignored by the float formats).
        fmt: the format.
    Returns:
        ``(N, K)`` codes: int32 for ints, ``float8_e4m3fn`` / ``float8_e5m2`` for fp8, uint8 for
        nf4 / mxfp4 / nvfp4.
    Steps:
        1. Cast ``w`` to fp32; expand ``scale`` and ``zero`` to per-column ``(R, K)`` with ``_expand_cols`` (``R = 1`` broadcasts over rows for per-tensor).
        2. ints: ``torch.clamp(torch.round(w / s) + z, 0, fmt.levels - 1).to(torch.int32)``.
        3. fp8: ``(w / s).to(torch.float8_e4m3fn)`` or ``float8_e5m2``.
        4. nf4: ``|(w / s)[..., None] - nf4_grid(device)|.argmin(-1).to(uint8)``.
        5. e2m1: ``q = w / s``, ``mag = |q|.clamp(max=6)``; ``idx = (mag[..., None] > E2M1_MIDS).sum(-1)``; where ``mag`` equals a midpoint exactly and ``idx`` is odd add 1 (round half to even); return ``((q < 0).uint8 << 3) | idx.uint8``.
    Pitfalls:
        The midpoint test is on the *scaled* magnitude: 0.25 → 0, 0.75 → 1.0, 1.25 → 1.0, 2.5 → 2,
        3.5 → 4, 5 → 4 and 7.9 → 6 (``test_formats_e2m1_block_scaled_mxfp4_and_nvfp4``).
        ``torch.round`` is already half-to-even, which the int round-trip test relies on.
    """
    N, K = w.shape
    w = w.float()
    s = _expand_cols(scale, K, fmt)
    z = _expand_cols(zero, K, fmt)
    if fmt.kind == "int":
        return torch.clamp(torch.round(w / s) + z, 0, fmt.levels - 1).to(torch.int32)
    if fmt.kind.startswith("fp8"):
        dt = torch.float8_e4m3fn if fmt.kind == "fp8_e4m3" else torch.float8_e5m2
        return (w / s).to(dt)
    if fmt.kind == "nf4":
        grid = nf4_grid(w.device)
        return (torch.abs((w / s)[..., None] - grid).argmin(-1)).to(torch.uint8)
    if fmt.kind in ("mxfp4", "nvfp4"):
        _, mids = e2m1_tables(w.device)
        q = w / s
        mag = q.abs().clamp(max=6.0)
        idx = (mag[..., None] > mids).sum(-1)                       # number of thresholds strictly below
        tie = (mag[..., None] == mids).any(-1) & (idx % 2 == 1)     # exact tie with the lower index odd → go up (RNE)
        idx = idx + tie.to(idx.dtype)
        return ((q < 0).to(torch.uint8) << 3 | idx.to(torch.uint8))
    raise ValueError(fmt)


def decode(codes: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, fmt: QuantFormat) -> torch.Tensor:
    """Codes → float32 weights: ``(u - z) · s`` for ints, ``u · s`` for fp8, ``grid[u] · s`` for nf4,
    ``±E2M1_GRID[u & 7] · s`` for mxfp4 / nvfp4.

    Args:
        codes: ``(N, K)`` unpacked codes as produced by :func:`encode`.
        scale: ``(R, G)`` per-group scales.
        zero: ``(R, G)`` per-group zero points (ints only).
        fmt: the format.
    Returns:
        ``(N, K)`` float32 dequantized weights.
    Steps:
        1. ``s = _expand_cols(scale, K, fmt)``.
        2. ints: ``(codes.float() - _expand_cols(zero, K, fmt)) * s``.
        3. fp8: ``codes.float() * s``.
        4. nf4: ``nf4_grid(codes.device)[codes.long()] * s``.
        5. e2m1: ``c = codes.long()``; ``E2M1_GRID[c & 7] * (1 - 2 · ((c >> 3) & 1).float()) * s``.
    Pitfalls:
        ``encode(decode(encode(w)))`` must return the same codes (re-quantizing a dequantized
        tensor is a fixed point), which ``test_formats_int_roundtrip_error_is_within_half_a_step``
        checks to 1e-5.
    """
    N, K = codes.shape
    s = _expand_cols(scale, K, fmt)
    if fmt.kind == "int":
        return (codes.float() - _expand_cols(zero, K, fmt)) * s
    if fmt.kind.startswith("fp8"):
        return codes.float() * s
    if fmt.kind == "nf4":
        return nf4_grid(codes.device)[codes.long()] * s
    if fmt.kind in ("mxfp4", "nvfp4"):
        grid, _ = e2m1_tables(codes.device)
        c = codes.long()
        return grid[c & 7] * (1.0 - 2.0 * ((c >> 3) & 1).float()) * s
    raise ValueError(fmt)


def pack_4bit(u: torch.Tensor) -> torch.Tensor:
    """Pack 4-bit codes two per byte: even columns in the low nibble, odd columns in the high nibble.

    Args:
        u: ``(..., K)`` integer codes in ``0..15``; ``K`` must be even.
    Returns:
        uint8 ``(..., K // 2)``.
    Steps:
        1. Assert ``K`` is even and cast to uint8.
        2. ``(u[..., 0::2] & 0xF) | (u[..., 1::2] << 4)``.
    Pitfalls:
        The §10 kernel reads ``p & 0xF`` as weight ``2j`` and ``p >> 4`` as weight ``2j + 1``;
        ``test_formats_pack_unpack_int4_is_exact`` checks that order on ``p[0, 0]``.
    """
    assert u.shape[-1] % 2 == 0, "pad K to an even number of columns before packing"
    u = u.to(torch.uint8)
    return (u[..., 0::2] & 0xF) | (u[..., 1::2] << 4)


def unpack_4bit(p: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_4bit`.

    Args:
        p: uint8 ``(..., K // 2)`` packed nibbles.
    Returns:
        uint8 ``(..., K)`` codes, even columns from the low nibbles.
    Steps:
        1. ``torch.stack([p & 0xF, p >> 4], dim=-1)`` → ``(..., K // 2, 2)``.
        2. ``flatten(-2)`` so column ``2j`` is the low nibble of byte ``j`` and ``2j + 1`` the high one.
    """
    return torch.stack([p & 0xF, p >> 4], dim=-1).flatten(-2)


@dataclass
class QTensor:
    """A quantized 2-D weight: packed codes plus scales and zero points.

    ``codes``: uint8 ``(N, K // 2)`` when ``fmt.bits == 4`` (nibble-packed: int4, nf4, mxfp4,
    nvfp4), uint8 ``(N, K)`` for 5-8 bit ints, int32 for wider ints, the fp8 dtype for fp8.
    ``scale``: float32 ``(R, G)`` (the working representation; for mxfp4 / nvfp4 every value is
    exactly an e8m0, resp. an e4m3 times ``tensor_scale``, and :class:`QuantLinear` stores them
    that way); ``zero``: uint8 ``(R, G)`` for ints up to 8 bits, int32 above, empty for the
    float formats that have none. ``tensor_scale``: nvfp4's per-tensor fp32 second-level scale.
    """
    fmt: QuantFormat
    shape: tuple[int, int]
    codes: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    tensor_scale: torch.Tensor | None = None

    @staticmethod
    def from_codes(codes: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, fmt: QuantFormat,
                   tensor_scale: torch.Tensor | None = None) -> QTensor:
        N, K = codes.shape
        if fmt.kind in ("int", "nf4", "mxfp4", "nvfp4") and fmt.bits == 4 and K % 2 == 0:
            codes = pack_4bit(codes)
        elif fmt.kind in ("int", "nf4", "mxfp4", "nvfp4") and fmt.bits <= 8:
            codes = codes.to(torch.uint8)
        zdt = torch.uint8 if fmt.bits <= 8 else torch.int32
        if fmt.kind in ("mxfp4", "nvfp4"):
            zero = torch.zeros(0, dtype=torch.uint8, device=codes.device)
        if fmt.kind == "nvfp4" and tensor_scale is None:
            raise ValueError("nvfp4 needs its per-tensor scale")
        return QTensor(fmt, (N, K), codes.contiguous(), scale.float().contiguous(), zero.to(zdt).contiguous(),
                       None if tensor_scale is None else tensor_scale.float().reshape(1))

    @property
    def packed(self) -> bool:
        return self.codes.shape[-1] != self.shape[1]

    def unpacked_codes(self) -> torch.Tensor:
        return unpack_4bit(self.codes) if self.packed else self.codes

    def dequantize(self) -> torch.Tensor:
        """``(N, K)`` float32 weights: :func:`decode` of the unpacked codes."""
        return decode(self.unpacked_codes(), self.scale, self.zero, self.fmt)

    def nbytes(self) -> int:
        """Bytes in the format's storage layout: codes + scales + zero points, with the mxfp4 /
        nvfp4 block scales at 8 bits (e8m0 / e4m3, plus one fp32 for nvfp4), which is how
        :class:`QuantLinear` stores them and how a checkpoint of them is sized."""
        if self.fmt.kind in ("mxfp4", "nvfp4"):
            return self.codes.numel() * self.codes.element_size() + self.scale.numel() + (4 if self.fmt.kind == "nvfp4" else 0)
        return sum(t.numel() * t.element_size() for t in (self.codes, self.scale, self.zero))

    def to(self, device) -> QTensor:
        return QTensor(self.fmt, self.shape, self.codes.to(device), self.scale.to(device), self.zero.to(device),
                       None if self.tensor_scale is None else self.tensor_scale.to(device))


def quantize_tensor(w: torch.Tensor, fmt: QuantFormat) -> QTensor:
    """Round-to-nearest quantization of a whole matrix: params → encode → pack into a :class:`QTensor`.

    Args:
        w: ``(N, K)`` float weights.
        fmt: the format.
    Returns:
        A :class:`QTensor` holding the codes (nibble-packed when ``fmt.bits == 4`` and ``K`` is
        even), ``scale``, ``zero`` and, for nvfp4, ``tensor_scale``.
    Steps:
        1. ``scale, zero = quant_params(w, fmt)``.
        2. ``ts = nvfp4_tensor_scale(w)`` for nvfp4, else ``None``.
        3. ``QTensor.from_codes(encode(w, scale, zero, fmt), scale, zero, fmt, ts)``.
    """
    scale, zero = quant_params(w, fmt)
    ts = nvfp4_tensor_scale(w) if fmt.kind == "nvfp4" else None
    return QTensor.from_codes(encode(w, scale, zero, fmt), scale, zero, fmt, ts)


def fake_quant(w: torch.Tensor, fmt: QuantFormat) -> torch.Tensor:
    """``dequantize(quantize(w))`` in the dtype of ``w``: the weight the quantized model sees.

    Args:
        w: ``(N, K)`` float weights.
        fmt: the format; ``kind == "none"`` returns ``w`` unchanged.
    Returns:
        ``(N, K)`` in ``w.dtype``, every entry on the grid of ``fmt``.
    Steps:
        1. If ``fmt.kind == "none"`` return ``w``.
        2. ``scale, zero = quant_params(w, fmt)``; return ``decode(encode(w, scale, zero, fmt), scale, zero, fmt).to(w.dtype)``.
    Pitfalls:
        No ``detach`` here: §9's straight-through estimator wraps this call and detaches the
        *difference* ``fake_quant(w) - w``, not the quantized value.
    """
    if fmt.kind == "none":
        return w
    scale, zero = quant_params(w, fmt)
    return decode(encode(w, scale, zero, fmt), scale, zero, fmt).to(w.dtype)


# =========================================================================== #
# §2  Weight-only quantized modules, RTN, byte accounting
# =========================================================================== #


class QuantLinear(nn.Module):
    """Drop-in for the base ``Linear`` (no bias) holding a :class:`QTensor`.

    ``forward`` dequantizes the weight and runs ``F.linear``; on CUDA, for packed int4 with
    group-wise scales and a small batch of rows, it calls the §10 Triton kernel instead when
    ``use_kernel`` is set (``nano_everything.quant.reference.HAS_TRITON`` must be true).
    Buffers ``codes``, ``scale``, ``zero`` make it save / load through ``state_dict``; the
    layout dict records the format so :func:`load_quantized` can rebuild it. The block-scaled
    float formats keep their scales in the native 8-bit form: mxfp4 as the e8m0 byte
    ``log2(scale) + 127``, nvfp4 as e4m3 block scales plus the fp32 ``tensor_scale``; the
    ``qtensor`` property turns them back into fp32 exactly.
    """

    def __init__(self, qt: QTensor, use_kernel: bool = False) -> None:
        super().__init__()
        self.fmt = qt.fmt
        self.out_features, self.in_features = qt.shape
        self.register_buffer("codes", qt.codes)
        if qt.fmt.kind == "mxfp4":
            self.register_buffer("scale", (torch.log2(qt.scale) + 127).round().to(torch.uint8))
        elif qt.fmt.kind == "nvfp4":
            self.register_buffer("scale", (qt.scale / qt.tensor_scale).to(torch.float8_e4m3fn))
            self.register_buffer("tensor_scale", qt.tensor_scale.clone())
        else:
            self.register_buffer("scale", qt.scale)
        self.register_buffer("zero", qt.zero)
        self.use_kernel = use_kernel
        self.cache_dequant = False      # keep a dequantized copy after the first forward (CPU demos)
        self._cached: torch.Tensor | None = None

    @property
    def qtensor(self) -> QTensor:
        if self.fmt.kind == "mxfp4":
            scale, ts = torch.exp2(self.scale.float() - 127), None
        elif self.fmt.kind == "nvfp4":
            scale, ts = self.scale.float() * self.tensor_scale, self.tensor_scale
        else:
            scale, ts = self.scale, None
        return QTensor(self.fmt, (self.out_features, self.in_features), self.codes, scale, self.zero, ts)

    @property
    def weight(self) -> torch.Tensor:
        """Dequantized weight (so code that reads ``linear.weight.shape`` keeps working)."""
        return self.qtensor.dequantize()

    def nbytes(self) -> int:
        return self.qtensor.nbytes()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``F.linear(x, dequantize(W))``, or the §10 kernel for packed int4-g weights with ≤ 64 rows on CUDA."""
        if (self.use_kernel and HAS_TRITON and x.is_cuda and self.fmt.kind == "int" and self.fmt.bits == 4
                and self.fmt.group_size and self.qtensor.packed and x.shape[:-1].numel() <= 64):
            return w4a16_linear(x, self.codes, self.scale, self.zero, self.fmt.group_size, self.in_features)
        if self.cache_dequant:
            if self._cached is None or self._cached.dtype != x.dtype:
                self._cached = self.weight.to(x.dtype)
            return F.linear(x, self._cached)
        return F.linear(x, self.weight.to(x.dtype))

    def extra_repr(self) -> str:
        return f"{self.in_features} -> {self.out_features}, {self.fmt.name}"


class QuantEmbedding(nn.Module):
    """Int8 per-row lookup table: ``codes (V, d)`` int8 and ``scale (V,)``; ``forward``
    returns ``codes[ids] * scale[ids]`` in ``out_dtype``."""

    def __init__(self, weight: torch.Tensor, out_dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        scale = weight.float().abs().amax(1).clamp_min(1e-12) / 127.0
        codes = torch.clamp(torch.round(weight.float() / scale[:, None]), -128, 127).to(torch.int8)
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)
        self.out_dtype = out_dtype
        self.num_embeddings, self.embedding_dim = weight.shape

    @property
    def weight(self) -> torch.Tensor:
        return (self.codes.float() * self.scale[:, None]).to(self.out_dtype)

    def nbytes(self) -> int:
        return self.codes.numel() + self.scale.numel() * 4

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return (self.codes[ids].float() * self.scale[ids][..., None]).to(self.out_dtype)


def quantize_linear_rtn(lin: nn.Module, fmt: QuantFormat) -> QuantLinear:
    """Round-to-nearest weight-only quantization of one Linear.

    Args:
        lin: a base-model ``Linear`` with ``weight (N, K)`` and no bias.
        fmt: the weight format.
    Returns:
        A :class:`QuantLinear` whose ``forward(x)`` equals ``F.linear(x, dequantize(W))``.
    Steps:
        1. ``QuantLinear(quantize_tensor(lin.weight.detach(), fmt))``.
    Pitfalls:
        ``test_rtn_quant_linear_matches_dequantized_matmul`` runs int8, int4-g16, fp8 and nf4-g16
        through the same path; the module, not this function, decides between dequantize-then-matmul
        and the §10 kernel.
    """
    return QuantLinear(quantize_tensor(lin.weight.detach(), fmt))


def model_bytes(model: nn.Module) -> int:
    """Bytes of every persistent tensor in ``model.state_dict()`` (RoPE tables are
    non-persistent buffers and are excluded, as in a checkpoint file)."""
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


def block_linear_bytes(model: nn.Module) -> int:
    """Bytes of the Transformer-block weights only (attention + FFN), excluding embeddings,
    ``lm_head`` and norms: the part the main weight format applies to."""
    total = 0
    for layer in model.layers:
        for mod in list(layer.attn.children()) + list(layer.ffn.children()):
            if isinstance(mod, QuantLinear | W8A8Linear | FP8Linear):
                total += mod.nbytes()
            elif isinstance(mod, (Linear, nn.Linear)):
                total += mod.weight.numel() * mod.weight.element_size()
            elif isinstance(mod, FakeQuantLinear):
                total += mod.weight.numel() * mod.fmt.bits // 8
            elif isinstance(mod, LoRAQuantLinear):   # the frozen base plus its unmerged adapters
                total += mod.base.nbytes() + sum(p.numel() * p.element_size() for p in (mod.lora_A, mod.lora_B))
    return total


# =========================================================================== #
# Calibration: block-by-block statistics of the inputs to every Linear
# =========================================================================== #


@dataclass
class LinearStats:
    """Input statistics of one ``Linear`` over the calibration set, ``K`` = in_features.

    ``H``: ``(K, K)`` = ``2/n Σ x xᵀ`` (GPTQ's Hessian of the layer-wise squared error);
    ``act_absmax``: ``(K,)`` max |x| per input channel (SmoothQuant);
    ``act_absmean``: ``(K,)`` mean |x| per input channel (AWQ's activation scale);
    ``x_sample``: ``(n_sample, K)`` random rows of the inputs (AWQ's search loss).
    """
    H: torch.Tensor
    act_absmax: torch.Tensor
    act_absmean: torch.Tensor
    x_sample: torch.Tensor
    n: int = 0


class Calibrator:
    """Hooks the given ``{name: module}`` and accumulates :class:`LinearStats` on each.

    Use as a context manager around forward passes over the calibration batches::

        with Calibrator(mods, n_sample=512) as cal:
            for x in batches: model(x)
        stats = cal.stats   # {name: LinearStats}
    """

    def __init__(self, modules: dict[str, nn.Module], n_sample: int = 512, seed: int = 0) -> None:
        self.modules = modules
        self.n_sample = n_sample
        self.gen = torch.Generator().manual_seed(seed)
        self.stats: dict[str, LinearStats] = {}
        self._handles: list = []

    def _hook(self, name: str):
        """Build the forward hook that accumulates :class:`LinearStats` for the module ``name``.

        The hook sees ``inp[0]`` of shape ``(..., K)``, flattens it to ``n`` rows and updates
        running statistics so that after every batch ``H = 2/n_total Σ x xᵀ`` exactly (GPTQ's
        Hessian of the layer output error), ``act_absmean`` is the mean |x| per channel,
        ``act_absmax`` the max |x| per channel, and ``x_sample`` holds up to ``self.n_sample``
        random input rows for AWQ's search loss.

        Args:
            name: key of the module in ``self.modules`` and of its entry in ``self.stats``.
        Returns:
            ``fn(mod, inp, out)`` suitable for ``module.register_forward_hook``.
        Steps:
            1. In ``fn``: ``x = inp[0].detach().reshape(-1, K).float()``, ``n, K = x.shape``.
            2. On the first call create ``self.stats[name] = LinearStats(zeros(K, K), zeros(K), zeros(K), x.new_zeros(0, K))``.
            3. Running mean of ``2 x xᵀ``: ``H.mul_(n_old / (n_old + n)).add_(2 / (n_old + n) · xᵀ x)``; the same row-count weighting for ``act_absmean`` with ``|x|.mean(0)``; ``act_absmax = max(act_absmax, |x|.amax(0))``.
            4. ``st.n += n``; if fewer than ``n_sample`` rows are stored, append ``x[randperm(n, generator=self.gen)[:want]]`` to ``x_sample``.
        Pitfalls:
            Weight old and new sums by *row counts*, not batch counts, so batches of 10 and 6 rows
            give exactly ``2 Xᵀ X / 16`` (``test_eval_calibrator_hessian_and_samples``).
        """
        def fn(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            n, K = x.shape
            st = self.stats.get(name)
            if st is None:
                st = LinearStats(torch.zeros(K, K, device=x.device), torch.zeros(K, device=x.device),
                                 torch.zeros(K, device=x.device), x.new_zeros(0, K))
                self.stats[name] = st
            # running mean of 2 x xᵀ (GPTQ divides by the number of rows seen so far)
            st.H.mul_(st.n / (st.n + n)).add_(2.0 / (st.n + n) * (x.T @ x))
            st.act_absmean.mul_(st.n / (st.n + n)).add_(n / (st.n + n) * x.abs().mean(0))
            st.act_absmax = torch.maximum(st.act_absmax, x.abs().amax(0))
            st.n += n
            want = self.n_sample - st.x_sample.shape[0]
            if want > 0:
                idx = torch.randperm(n, generator=self.gen)[:want].to(x.device)
                st.x_sample = torch.cat([st.x_sample, x[idx]], 0)
        return fn

    def __enter__(self) -> Calibrator:
        for name, mod in self.modules.items():
            self._handles.append(mod.register_forward_hook(self._hook(name)))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def calibration_batches(ids, n_seqs: int, seq_len: int, seed: int = 0) -> torch.Tensor:
    """``(n_seqs, seq_len)`` windows drawn at seeded random offsets from a 1-D token array."""
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(ids) - seq_len - 1, (n_seqs,), generator=g)
    return torch.stack([torch.as_tensor(ids[int(s):int(s) + seq_len].astype("int64")) for s in starts])


# =========================================================================== #
# §3  GPTQ
# =========================================================================== #


def gptq_quantize(W: torch.Tensor, H: torch.Tensor, fmt: QuantFormat, blocksize: int = 128,
                  percdamp: float = 0.01) -> QTensor:
    """GPTQ (Frantar et al. 2022): quantize ``W`` column by column, after each column spreading
    its rounding error over the not-yet-quantized columns so the layer output ``X Wᵀ`` is
    preserved under the Hessian ``H = 2/n Σ x xᵀ`` (Algorithm 1 of the paper, with the reference
    implementation's lazy batching and its Cholesky trick).

    With ``U`` the upper Cholesky factor of ``H⁻¹``, quantizing column ``i`` to ``q`` and applying
    ``W[:, i:] -= (w_i − q) / U[i, i] · U[i, i:]`` is the Optimal Brain Surgeon update restricted
    to the remaining columns, for every row at once. Per-row and per-tensor formats compute
    their parameters once from the original ``W``; group-wise formats compute each group's
    parameters when the column loop reaches the group, from the compensated columns; nvfp4's
    per-tensor second-level scale always comes from the original ``W``.

    Args:
        W: ``(N, K)`` float weight (``N`` output rows, ``K`` input columns).
        H: ``(K, K)`` Hessian from the :class:`Calibrator` (``LinearStats.H``).
        fmt: the format: group-wise, per-row or per-tensor, any ``kind``.
        blocksize: columns per lazy block (128 in the paper and here).
        percdamp: damping as a fraction of ``mean(diag H)`` (0.01).
    Returns:
        A :class:`QTensor` in ``fmt`` with the same layout :func:`quantize_tensor` produces.
    Steps:
        1. Work on fp32 clones; ``tensor_amax = W.abs().amax()``. Dead inputs ``diag(H) == 0``: set ``H[i, i] = 1`` and ``W[:, i] = 0``.
        2. ``H += percdamp · mean(diag H) · I``; ``Hinv = cholesky_inverse(cholesky(H))``; ``U = cholesky(Hinv, upper=True)``.
        3. Allocate ``scale, zero (R, G)`` (``R = 1`` per-tensor, else ``N``); for per-row / per-tensor formats fill them once with ``quant_params(W, fmt)``; allocate ``codes (N, K)`` (int32 for ints, int64 for grid indices, the fp8 dtype for fp8); ``col_fmt = QuantFormat(fmt.kind, fmt.bits, None, fmt.symmetric)`` is the one-group view used per column.
        4. For each block ``[i1, i2)`` of ``blocksize`` columns: ``W1 = W[:, i1:i2].clone()``, ``Err1 = zeros_like(W1)``, ``U1 = U[i1:i2, i1:i2]``.
        5. For each column ``i`` of the block (``col = i1 + i``, group ``gi = col // g``): if ``col % g == 0`` compute ``quant_params(current W[:, col:col+g], col_fmt, tensor_amax=tensor_amax)`` from the compensated columns (``W1[:, i:]`` continued by ``W[:, i2:]`` when the group crosses the block edge) and store them in ``scale[:, gi], zero[:, gi]``.
        6. ``c = encode(w[:, None], scale[:, gi:gi+1], zero[:, gi:gi+1], col_fmt)``, ``q = decode(c, …)[:, 0]``; store ``c`` in ``codes[:, col]``; ``err = (w − q) / U1[i, i]``; ``W1[:, i:] -= err[:, None] · U1[i, i:][None, :]``; ``Err1[:, i] = err``.
        7. After the block: ``W[:, i2:] -= Err1 @ U[i1:i2, i2:]``.
        8. Cast grid-index codes (nf4 / mxfp4 / nvfp4) to uint8; ``ts = nvfp4_tensor_scale(tensor_amax=tensor_amax)`` for nvfp4; return ``QTensor.from_codes(codes, scale, zero, fmt, ts)``.
    Pitfalls:
        Group parameters must come from the compensated columns, not from the original ``W``, or
        part of the cancellation is undone. Dead columns must come out as zeros, never NaN
        (``test_gptq_output_is_a_valid_quantized_tensor``). At 16 bits the result equals ``W`` to
        1e-3 (``test_gptq_at_16_bits_equals_the_original_weight``); at int4-g32, int4-g16-sym,
        nvfp4 and int8 the layer output error must beat RTN on the calibration set *and* on a
        fresh sample (``test_gptq_int_error_is_below_rtn_on_the_calibration_set``).
    """
    W = W.detach().float().clone()
    tensor_amax = W.abs().amax()
    H = H.detach().float().clone()
    N, K = W.shape
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    damp = percdamp * torch.mean(torch.diag(H))
    H += damp * torch.eye(K, device=W.device)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(Hinv, upper=True)

    grouped = bool(fmt.group_size)
    g = fmt.group_size if grouped else K
    G = len(_group_bounds(K, fmt))
    R = 1 if fmt.group_size == 0 else N
    scale = torch.zeros(R, G, device=W.device)
    zero = torch.zeros(R, G, device=W.device)
    if not grouped:
        scale[:, 0:1], zero[:, 0:1] = quant_params(W, fmt)
    codes = torch.zeros(N, K, device=W.device, dtype=torch.int32 if fmt.kind == "int" else torch.int64)
    fp8_codes = None
    if fmt.kind.startswith("fp8"):
        fp8_codes = torch.zeros(N, K, device=W.device, dtype=torch.float8_e4m3fn if fmt.kind == "fp8_e4m3" else torch.float8_e5m2)
    col_fmt = QuantFormat(fmt.kind, fmt.bits, None, fmt.symmetric)  # per-column view: one group
    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            gi = col // g if grouped else 0
            if grouped and col % g == 0:
                # parameters of this group from the error-compensated columns seen so far
                cur = torch.cat([W1[:, i:], W[:, i2:]], 1)[:, :g] if i2 < col + g else W1[:, i:i + g]
                s, z = quant_params(cur, col_fmt, tensor_amax=tensor_amax)
                scale[:, gi], zero[:, gi] = s[:, 0], z[:, 0]
            w = W1[:, i]
            d = U1[i, i]
            c = encode(w[:, None], scale[:, gi:gi + 1], zero[:, gi:gi + 1], col_fmt)
            q = decode(c, scale[:, gi:gi + 1], zero[:, gi:gi + 1], col_fmt)[:, 0]
            if fp8_codes is not None:
                fp8_codes[:, col] = c[:, 0]
            else:
                codes[:, col] = c[:, 0].to(codes.dtype)
            err = (w - q) / d
            W1[:, i:] -= err[:, None] * U1[i, i:][None, :]
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ U[i1:i2, i2:]
    out_codes = fp8_codes if fp8_codes is not None else codes
    if fmt.kind in ("nf4", "mxfp4", "nvfp4"):
        out_codes = out_codes.to(torch.uint8)
    ts = nvfp4_tensor_scale(tensor_amax=tensor_amax) if fmt.kind == "nvfp4" else None
    return QTensor.from_codes(out_codes, scale, zero, fmt, ts)


def layer_output_error(X: torch.Tensor, W: torch.Tensor, Wq: torch.Tensor) -> float:
    """``‖X Wᵀ − X Wqᵀ‖²`` summed over outputs and averaged over rows: the quantity GPTQ and AWQ minimise.

    Args:
        X: ``(n, K)`` input rows.
        W: ``(N, K)`` original weight.
        Wq: ``(N, K)`` dequantized weight.
    Returns:
        A Python float.
    Steps:
        1. ``((X @ W.T - X @ Wq.T) ** 2).sum(1).mean().item()``.
    """
    return ((X @ W.T - X @ Wq.T) ** 2).sum(1).mean().item()


# =========================================================================== #
# §4  AWQ,  §5  FP8 W8A8,  §6  SmoothQuant (int8 W8A8): per-input-channel scaling folded into the previous op
# =========================================================================== #


@dataclass
class ScaleGroup:
    """Linears that share an input (so one per-channel scale ``s`` fits them all) and the
    op before them that absorbs ``1/s``: an ``RMSNorm`` gain (``prev_kind="norm"``) or the
    output rows of a Linear (``prev_kind="linear"``: ``v_proj`` before ``output_proj``,
    ``w3`` before ``w2``)."""
    name: str
    linears: dict[str, nn.Module]
    prev: nn.Module
    prev_kind: str


def scale_groups(model: TransformerLM, layer_idx: int | None) -> list[ScaleGroup]:
    """The four groups of block ``layer_idx`` (``ln1 → q,k,v``; ``v_proj → output_proj``;
    ``ln2 → w1,w3``; ``w3 → w2``), or ``ln_final → lm_head`` when ``layer_idx`` is None."""
    if layer_idx is None:
        return [ScaleGroup("lm_head", {"lm_head": model.lm_head}, model.ln_final, "norm")]
    p = f"layers.{layer_idx}."
    L = model.layers[layer_idx]
    return [
        ScaleGroup(p + "qkv", {p + "attn.q_proj": L.attn.q_proj, p + "attn.k_proj": L.attn.k_proj,
                               p + "attn.v_proj": L.attn.v_proj}, L.ln1, "norm"),
        ScaleGroup(p + "o", {p + "attn.output_proj": L.attn.output_proj}, L.attn.v_proj, "linear"),
        ScaleGroup(p + "w13", {p + "ffn.w1": L.ffn.w1, p + "ffn.w3": L.ffn.w3}, L.ln2, "norm"),
        ScaleGroup(p + "w2", {p + "ffn.w2": L.ffn.w2}, L.ffn.w3, "linear"),
    ]


@torch.no_grad()
def fold_scales(group: ScaleGroup, s: torch.Tensor) -> None:
    """Fold a per-input-channel scale into a :class:`ScaleGroup` without changing the network function.

    ``W x = (W diag(s)) (diag(s)⁻¹ x)``: every Linear in the group gets its input columns
    multiplied by ``s`` and the op that produces ``x`` is divided by ``s``: an RMSNorm gain
    (``prev_kind="norm"``) or the output rows of the previous Linear (``prev_kind="linear"``).

    Args:
        group: the :class:`ScaleGroup` (Linears sharing an input, plus ``prev`` and ``prev_kind``).
        s: ``(K,)`` positive scales, ``K`` the shared input width.
    Returns:
        ``None``; the modules are modified in place (the function runs under ``torch.no_grad``).
    Steps:
        1. For every Linear in ``group.linears``: ``lin.weight.mul_(s.to(dtype)[None, :])``.
        2. ``prev_kind == "norm"``: ``group.prev.weight.div_(s)``; otherwise ``group.prev.weight.div_(s[:, None])`` (rows of the producing Linear).
    Pitfalls:
        Columns of the consumers, rows of the producer. Folding random scales into all four
        groups of every block and into ``ln_final → lm_head`` must leave the logits unchanged to
        1e-4 (``test_awq_fold_scales_leaves_the_network_function_unchanged``).
    """
    for lin in group.linears.values():
        lin.weight.mul_(s.to(lin.weight.dtype)[None, :])
    if group.prev_kind == "norm":
        group.prev.weight.div_(s.to(group.prev.weight.dtype))
    else:
        group.prev.weight.div_(s.to(group.prev.weight.dtype)[:, None])


def awq_search_scale(group: ScaleGroup, stats: dict[str, LinearStats], fmt: QuantFormat,
                     n_grid: int = 20) -> tuple[torch.Tensor, float]:
    """AWQ (Lin et al. 2023): grid-search the activation-aware scale of one group.

    ``s = (mean|x|)^α`` normalised to ``s / √(max s · min s)``, with ``α ∈ {0, 1/n_grid, …, 1}``
    chosen to minimise Σ over the group's Linears of ``‖X Wᵀ − (X / s) fake_quant(W · s)ᵀ‖²`` on
    the sampled calibration inputs. ``α = 0`` gives ``s = 1`` (plain RTN), so the search never
    does worse than RTN on the calibration sample.

    Args:
        group: the :class:`ScaleGroup` to scale.
        stats: ``{name: LinearStats}`` from the :class:`Calibrator`; ``act_absmean (K,)`` and
            ``x_sample (n, K)`` of the group's first Linear are used (all Linears share the input).
        fmt: the weight format the Linears will be quantized to.
        n_grid: number of grid steps (20 → the 21 values ``0, 0.05, …, 1``).
    Returns:
        ``(s, α)``: ``s`` ``(K,)`` float32 and the winning ``α``.
    Steps:
        1. ``act = act_absmean`` and ``X = x_sample`` of the first Linear; ``Ws = {name: weight.float()}``; reference outputs ``outs = {name: X @ Wᵀ}``.
        2. For ``i in 0..n_grid``: ``α = i / n_grid``; ``s = act.clamp_min(1e-4) ** α``; ``s = s / sqrt(s.max() · s.min())``.
        3. ``Xs = X / s[None, :]``; loss = Σ over Linears of ``((outs − Xs @ fake_quant(W · s[None, :], fmt)ᵀ) ** 2).sum(1).mean()``.
        4. Keep the ``(s, α)`` with the smallest loss (start from ``best = inf``, ``α = 0``, ``s = 1``).
    Pitfalls:
        Scale the *columns* of ``W`` (input channels) and divide ``X`` by the same ``s``. With four
        input channels 30× larger than the rest the four largest ``s`` must be exactly those
        channels, ``α > 0`` and the error below RTN's
        (``test_awq_search_picks_alpha_on_the_grid_and_beats_rtn_with_outliers``).
    """
    first = next(iter(group.linears))
    act = stats[first].act_absmean.float()
    X = stats[first].x_sample.float()
    Ws = {n: lin.weight.detach().float() for n, lin in group.linears.items()}
    outs = {n: X @ W.T for n, W in Ws.items()}
    best, best_alpha, best_s = float("inf"), 0.0, torch.ones_like(act)
    for i in range(n_grid + 1):
        alpha = i / n_grid
        s = act.clamp_min(1e-4).pow(alpha)
        s = s / (s.max() * s.min()).sqrt()
        loss = 0.0
        Xs = X / s[None, :]
        for n, W in Ws.items():
            Wq = fake_quant(W * s[None, :], fmt)
            loss += ((outs[n] - Xs @ Wq.T) ** 2).sum(1).mean().item()
        if loss < best:
            best, best_alpha, best_s = loss, alpha, s
    return best_s, best_alpha


def smooth_scale(act_absmax: torch.Tensor, weights: list[torch.Tensor], alpha: float = 0.5) -> torch.Tensor:
    """SmoothQuant (Xiao et al. 2022): the per-input-channel migration scale
    ``s_j = max|X_j|^α / max_i|W_ij|^(1−α)``, with the weight maximum over every Linear sharing the input.

    Args:
        act_absmax: ``(K,)`` max |x| per input channel from calibration.
        weights: list of ``(N_i, K)`` weights of the Linears consuming that input.
        alpha: migration strength; 0.5 splits the difficulty evenly, 1 moves all of it into the weights.
    Returns:
        ``(K,)`` float32 scales, strictly positive.
    Steps:
        1. ``w_max = stack([|W|.amax(0) for W in weights]).amax(0).clamp_min(1e-5)`` (per input column).
        2. ``(act_absmax.clamp_min(1e-5) ** alpha / w_max ** (1 − alpha)).clamp_min(1e-5)``.
    Pitfalls:
        ``α = 1`` must return ``act_absmax`` and ``α = 0`` must return ``1 / w_max``
        (``test_smoothquant_scale_formula``).
    """
    w_max = torch.stack([w.detach().float().abs().amax(0) for w in weights]).amax(0).clamp_min(1e-5)
    return (act_absmax.float().clamp_min(1e-5).pow(alpha) / w_max.pow(1 - alpha)).clamp_min(1e-5)


def quantize_activations_int8(x: torch.Tensor, per_token: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic symmetric int8 quantization of activations, one scale per token or per tensor.

    Args:
        x: ``(..., K)`` activations (any float dtype).
        per_token: one scale per row (``amax / 127`` over ``K``) when True; else one scale for the tensor.
    Returns:
        ``(codes, scale)``: int8 codes of ``x``'s shape and a float32 ``scale`` broadcastable to
        ``x`` (``(..., 1)`` per token; ``x.ndim`` singleton axes per tensor).
    Steps:
        1. ``xf = x.float()``; per token ``scale = |xf|.amax(-1, keepdim=True).clamp_min(1e-8) / 127``; per tensor ``|xf|.amax().clamp_min(1e-8)`` reshaped to ``x.ndim`` ones, ``/ 127``.
        2. ``torch.clamp(torch.round(xf / scale), -128, 127).to(torch.int8)``.
    Pitfalls:
        Per-tensor with two 50× outlier channels must be more than 3× worse than per-token, and
        every value within half a step
        (``test_smoothquant_per_tensor_activation_quant_fails_on_outliers_and_smoothing_rescues_it``).
    """
    xf = x.float()
    if per_token:
        scale = xf.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127.0
    else:
        scale = xf.abs().amax().clamp_min(1e-8).reshape(*([1] * xf.ndim)) / 127.0
    return torch.clamp(torch.round(xf / scale), -128, 127).to(torch.int8), scale


def int8_matmul(xq: torch.Tensor, wq: torch.Tensor) -> torch.Tensor:
    """``xq (M, K) int8 @ wq (N, K) int8ᵀ`` with exact int32 accumulation: ``torch._int_mm``
    on CUDA when its shape constraints hold, otherwise float64 emulation (exact up to 2^53)."""
    M, K = xq.shape
    N = wq.shape[0]
    if xq.is_cuda and M > 16 and N > 16 and K > 16 and K % 8 == 0 and N % 8 == 0:
        return torch._int_mm(xq, wq.T)   # wq.T is column-major, the layout cuBLAS wants for B
    return (xq.double() @ wq.double().T).to(torch.int64)


class W8A8Linear(nn.Module):
    """Int8 weights (per-output-channel symmetric) × int8 activations (dynamic, per token by
    default): ``y = (xq @ wqᵀ) · s_x · s_w``. ``act_quant`` is ``"per_token"`` or
    ``"per_tensor"`` (the variant that fails without smoothing); ``"none"`` keeps fp
    activations (W8A16, for ablations)."""

    def __init__(self, weight: torch.Tensor, act_quant: str = "per_token") -> None:
        super().__init__()
        fmt = QuantFormat("int", 8, None, True)
        qt = quantize_tensor(weight.detach(), fmt)
        self.register_buffer("codes", (qt.codes.to(torch.int16) - 128).to(torch.int8))
        self.register_buffer("scale", qt.scale[:, 0])
        self.act_quant = act_quant
        self.out_features, self.in_features = weight.shape
        self.fmt = fmt

    @property
    def weight(self) -> torch.Tensor:
        return self.codes.float() * self.scale[:, None]

    def nbytes(self) -> int:
        return self.codes.numel() + self.scale.numel() * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``y = (x_q @ w_qᵀ) · s_x · s_w`` with int8 × int8 → int32 accumulation.

        Args:
            x: ``(..., K)`` activations.
        Returns:
            ``(..., N)`` in ``x.dtype``.
        Steps:
            1. ``act_quant == "none"``: return ``F.linear(x, self.weight.to(x.dtype))`` (W8A16, for ablations).
            2. Flatten to ``x2 (M, K)``; ``xq, sx = quantize_activations_int8(x2, per_token=(self.act_quant == "per_token"))``.
            3. ``acc = int8_matmul(xq, self.codes).float()`` (exact int32 sums).
            4. ``y = acc · sx.reshape(-1, 1) · self.scale[None, :]``; reshape to ``(..., N)`` and cast to ``x.dtype``.
        Pitfalls:
            Rescale *after* the integer matmul, never before;
            ``test_smoothquant_w8a8_linear_matches_reference_math`` compares against the explicit
            formula to 1e-4 in both activation modes.
        """
        if self.act_quant == "none":
            return F.linear(x, self.weight.to(x.dtype))
        shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        xq, sx = quantize_activations_int8(x2, per_token=self.act_quant == "per_token")
        acc = int8_matmul(xq, self.codes).float()
        y = acc * sx.reshape(-1, 1) * self.scale[None, :]
        return y.reshape(*shape, self.out_features).to(x.dtype)

    def extra_repr(self) -> str:
        return f"{self.in_features} -> {self.out_features}, W8A8 ({self.act_quant})"


def quantize_activations_fp8(x: torch.Tensor, per_token: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic fp8 e4m3 quantization of activations: ``scale = amax / 448`` per token or per tensor.

    No zero point and no clipping search: the e4m3 grid has 3 bits of relative precision at
    every magnitude, so one scale per token (or per tensor) is enough even with outlier
    channels, which is why FP8 W8A8 needs no SmoothQuant.

    Args:
        x: ``(..., K)`` activations.
        per_token: one scale per row when True, else one scale for the tensor.
    Returns:
        ``(codes, scale)``: ``float8_e4m3fn`` codes of ``x``'s shape and a float32 ``scale``
        broadcastable to ``x``.
    Steps:
        1. ``xf = x.float()``; per token ``scale = |xf|.amax(-1, keepdim=True).clamp_min(1e-12) / 448``; per tensor the tensor-wide ``amax`` reshaped to ``x.ndim`` ones, ``/ 448``.
        2. ``(xf / scale).to(torch.float8_e4m3fn)``.
    Pitfalls:
        With two 50× outlier channels the per-tensor e4m3 error on the other 62 channels must be
        below a tenth of int8's, and the per-token error within half an ulp of the 3-bit mantissa
        (``test_fp8_w8a8_activations_survive_outliers_without_smoothing``).
    """
    xf = x.float()
    if per_token:
        scale = xf.abs().amax(-1, keepdim=True).clamp_min(1e-12) / FP8_MAX[torch.float8_e4m3fn]
    else:
        scale = xf.abs().amax().clamp_min(1e-12).reshape(*([1] * xf.ndim)) / FP8_MAX[torch.float8_e4m3fn]
    return (xf / scale).to(torch.float8_e4m3fn), scale


def fp8_matmul(xq: torch.Tensor, wq: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """``(xq (M, K) e4m3 · sx) @ (wq (N, K) e4m3 · sw)ᵀ`` with fp32 accumulation: ``torch._scaled_mm``
    (the Hopper / Ada fp8 tensor-core GEMM, row-wise or tensor-wise scales) on CUDA when its
    shape constraints hold (``K`` and ``N`` multiples of 16), otherwise fp32 emulation of the
    same arithmetic. ``sx`` is ``(M, 1)`` or ``(1, 1)``; ``sw`` is ``(N,)`` or ``(1,)``."""
    M, K = xq.shape
    N = wq.shape[0]
    if xq.is_cuda and K % 16 == 0 and N % 16 == 0:
        sa = sx.reshape(-1, 1).expand(M, 1).contiguous() if sx.numel() == 1 and sw.numel() > 1 else sx.reshape(-1, 1).contiguous()
        sb = sw.reshape(1, -1).contiguous()
        if sa.numel() == 1 and sb.numel() == 1:
            return torch._scaled_mm(xq, wq.T, scale_a=sa.reshape(()), scale_b=sb.reshape(()), out_dtype=out_dtype)
        sb = sb.expand(1, N).contiguous()
        return torch._scaled_mm(xq, wq.T, scale_a=sa, scale_b=sb, out_dtype=out_dtype)
    y = (xq.float() * sx.reshape(-1, 1)) @ (wq.float() * sw.reshape(-1, 1)).T
    return y.to(out_dtype)


class FP8Linear(nn.Module):
    """FP8 W8A8, the default serving quantization of vLLM and TensorRT-LLM: e4m3 weights with
    one fp32 scale per output channel (``weight_scale="per_channel"``) or per tensor
    (``"per_tensor"``), e4m3 activations quantized dynamically per token (``act_quant=
    "per_token"``) or per tensor, fp32-accumulated GEMM through :func:`fp8_matmul`.
    No calibration, no smoothing, no zero points: the whole recipe is two ``amax`` reductions."""

    def __init__(self, weight: torch.Tensor, weight_scale: str = "per_channel", act_quant: str = "per_token") -> None:
        super().__init__()
        fmt = QuantFormat("fp8_e4m3", 8, None if weight_scale == "per_channel" else 0, True)
        qt = quantize_tensor(weight.detach(), fmt)
        self.register_buffer("codes", qt.codes.reshape(weight.shape))
        self.register_buffer("scale", qt.scale.reshape(-1))
        self.weight_scale, self.act_quant = weight_scale, act_quant
        self.out_features, self.in_features = weight.shape
        self.fmt = fmt

    @property
    def weight(self) -> torch.Tensor:
        return self.codes.float() * self.scale.reshape(-1, 1)

    def nbytes(self) -> int:
        return self.codes.numel() + self.scale.numel() * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """FP8 W8A8 forward: quantize the activations on the fly, then one scaled fp8 GEMM.

        Args:
            x: ``(..., K)`` activations.
        Returns:
            ``(..., N)`` in ``x.dtype``.
        Steps:
            1. Flatten to ``x2 (M, K)``; ``xq, sx = quantize_activations_fp8(x2, per_token=(self.act_quant == "per_token"))``.
            2. ``y = fp8_matmul(xq, self.codes, sx.reshape(-1, 1), self.scale, x.dtype)``.
            3. Reshape to ``(..., N)``.
        Pitfalls:
            ``test_fp8_w8a8_linear_matches_emulation_and_stays_close_to_fp`` compares against
            ``(xq · sx) @ (codes · scale)ᵀ`` to 1e-4 for both scale granularities and, on a GPU,
            against ``torch._scaled_mm``.
        """
        shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        xq, sx = quantize_activations_fp8(x2, per_token=self.act_quant == "per_token")
        y = fp8_matmul(xq, self.codes, sx.reshape(-1, 1), self.scale, x.dtype)
        return y.reshape(*shape, self.out_features)

    def extra_repr(self) -> str:
        return f"{self.in_features} -> {self.out_features}, FP8 W8A8 (weights {self.weight_scale}, activations {self.act_quant})"


# =========================================================================== #
# The driver: block-by-block PTQ of a whole model
# =========================================================================== #


def _set_module(model: nn.Module, name: str, new: nn.Module) -> None:
    parent = model
    parts = name.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new)


def _get_module(model: nn.Module, name: str) -> nn.Module:
    mod = model
    for p in name.split("."):
        mod = getattr(mod, p)
    return mod


@dataclass
class QuantRecipe:
    """What :func:`quantize_model` does to each part of the model.

    ``fmt``: weight format for the Transformer blocks; ``method``: ``"rtn"``, ``"gptq"``,
    ``"awq"`` (AWQ scaling, then RTN at ``fmt``), ``"smooth"`` (SmoothQuant α-scaling, then
    int8 W8A8 with ``act_quant``) or ``"fp8"`` (FP8 W8A8: e4m3 weights with ``weight_scale``
    granularity, e4m3 activations with ``act_quant``). ``head_fmt``: format of ``lm_head`` (quantized with the same
    method; ``"fp16"`` keeps it). ``embed_int8``: int8 per-row embeddings. ``n_calib`` windows
    of ``calib_len`` tokens are drawn from the calibration ids.
    """
    fmt: QuantFormat = field(default_factory=lambda: parse_format("int4-g128"))
    method: str = "gptq"
    head_fmt: QuantFormat = field(default_factory=lambda: parse_format("int8"))
    embed_int8: bool = True
    act_quant: str = "per_token"
    weight_scale: str = "per_channel"
    smooth_alpha: float = 0.5
    n_calib: int = 128
    calib_len: int = 256
    gptq_blocksize: int = 128
    gptq_percdamp: float = 0.01
    awq_grid: int = 20
    use_kernel: bool = False

    @property
    def tag(self) -> str:
        if self.method == "smooth":
            return "w8a8_smooth" if self.act_quant == "per_token" else f"w8a8_smooth_{self.act_quant}"
        return f"{self.fmt.name.replace('-', '')}_{self.method}" if self.method != "rtn" else self.fmt.name.replace("-", "")


@torch.no_grad()
def quantize_model(model: TransformerLM, recipe: QuantRecipe, calib_ids: torch.Tensor | None,
                   batch_size: int = 16, log=print) -> dict:
    """Quantize ``model`` in place, block by block, returning the layout dict
    ``{module_name: {"kind", "fmt" | "act_quant", ...}}`` that :func:`load_quantized` needs.

    For each block (then ``lm_head``): run the calibration windows through the *current*
    model with a :class:`Calibrator` on the block's Linears; for ``awq`` / ``smooth``
    search or compute ``s`` per :class:`ScaleGroup` and :func:`fold_scales`; then replace
    every Linear by ``QuantLinear`` (``rtn`` / ``awq``: :func:`quantize_tensor`; ``gptq``:
    :func:`gptq_quantize` with the group's Hessian), ``W8A8Linear`` (``smooth``) or
    ``FP8Linear`` (``fp8``). ``rtn`` and ``fp8`` need no calibration and skip the forward passes. Embeddings become
    :class:`QuantEmbedding` when ``recipe.embed_int8``.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    layout: dict[str, dict] = {}
    needs_calib = recipe.method not in ("rtn", "fp8")
    if needs_calib and calib_ids is None:
        raise ValueError(f"method {recipe.method!r} needs calibration data")
    units: list[int | None] = list(range(len(model.layers))) + [None]
    for unit in units:
        groups = scale_groups(model, unit)
        fmt = recipe.head_fmt if unit is None else recipe.fmt
        if fmt.kind == "none" and recipe.method not in ("smooth", "fp8"):
            continue   # keep this unit in floating point (e.g. head_fmt="fp16", or re-quantizing only the head after QAT)
        mods = {n: lin for grp in groups for n, lin in grp.linears.items()}
        stats: dict[str, LinearStats] = {}
        if needs_calib:
            with Calibrator(mods) as cal:
                for i in range(0, len(calib_ids), batch_size):
                    model(calib_ids[i:i + batch_size].to(device))
            stats = cal.stats
        # ---- scaling methods: pick s per group, fold it into the previous op -------------
        notes = []
        if recipe.method == "awq":
            for grp in groups:
                s, alpha = awq_search_scale(grp, stats, fmt, recipe.awq_grid)
                fold_scales(grp, s)
                notes.append(f"{grp.name.split('.')[-1]}:α={alpha:.2f}")
        elif recipe.method == "smooth":
            for grp in groups:
                first = next(iter(grp.linears))
                s = smooth_scale(stats[first].act_absmax, [lin.weight for lin in grp.linears.values()], recipe.smooth_alpha)
                fold_scales(grp, s)
        # ---- quantize every Linear of the unit ----------------------------------------
        for name, lin in mods.items():
            if recipe.method == "smooth":
                new = W8A8Linear(lin.weight, recipe.act_quant)
                layout[name] = {"kind": "w8a8", "act_quant": recipe.act_quant}
            elif recipe.method == "fp8":
                new = FP8Linear(lin.weight, recipe.weight_scale, recipe.act_quant)
                layout[name] = {"kind": "fp8w8a8", "weight_scale": recipe.weight_scale, "act_quant": recipe.act_quant}
            else:
                if recipe.method == "gptq":
                    # the Hessian was measured on the unscaled inputs; AWQ-style scaling is not combined with GPTQ here
                    qt = gptq_quantize(lin.weight, stats[name].H, fmt, recipe.gptq_blocksize, recipe.gptq_percdamp)
                else:
                    qt = quantize_tensor(lin.weight, fmt)
                new = QuantLinear(qt, use_kernel=recipe.use_kernel)
                layout[name] = {"kind": "qlinear", "fmt": fmt.name}
            _set_module(model, name, new.to(device))
        if log:
            what = "lm_head" if unit is None else f"block {unit}"
            log(f"  quantized {what:8s} {fmt.name:10s} {recipe.method:6s} " + " ".join(notes))
    if recipe.embed_int8:
        emb = model.token_embeddings
        if isinstance(emb, Embedding | nn.Embedding):
            model.token_embeddings = QuantEmbedding(emb.weight, out_dtype=dtype).to(device)
            layout["token_embeddings"] = {"kind": "qembed"}
    return layout


def save_quantized(model: nn.Module, layout: dict, meta: dict, path) -> None:
    """Write ``{"meta", "layout", "state_dict"}``; ``meta`` holds the base config, format,
    method and calibration info (``quant/train.py quantize`` fills it in)."""
    torch.save({"meta": meta, "layout": layout, "state_dict": model.state_dict()}, path)


def apply_layout(model: TransformerLM, layout: dict, dtype: torch.dtype, use_kernel: bool = False) -> None:
    """Swap the modules named in ``layout`` for empty quantized shells of the right shapes so
    ``load_state_dict`` can fill them."""
    for name, spec in layout.items():
        mod = _get_module(model, name)
        if spec["kind"] == "qlinear":
            fmt = parse_format(spec["fmt"])
            N, K = mod.weight.shape
            qt = quantize_tensor(torch.zeros(N, K), fmt)   # shapes only
            _set_module(model, name, QuantLinear(qt, use_kernel=use_kernel))
        elif spec["kind"] == "w8a8":
            _set_module(model, name, W8A8Linear(torch.zeros_like(mod.weight), spec["act_quant"]))
        elif spec["kind"] == "fp8w8a8":
            _set_module(model, name, FP8Linear(torch.zeros_like(mod.weight), spec["weight_scale"], spec["act_quant"]))
        elif spec["kind"] == "qembed":
            _set_module(model, name, QuantEmbedding(torch.zeros_like(mod.weight), out_dtype=dtype))
        elif spec["kind"] == "lora":
            fmt = parse_format(spec["fmt"])
            N, K = mod.weight.shape
            base = QuantLinear(quantize_tensor(torch.zeros(N, K), fmt), use_kernel=use_kernel)
            _set_module(model, name, LoRAQuantLinear(base, spec["r"], spec["alpha"]))


def load_quantized(path, device: str = "cpu", dtype: torch.dtype | None = None, use_kernel: bool = False):
    """Rebuild a quantized model from :func:`save_quantized` output. Returns ``(model, meta)``."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    dtype = dtype or (torch.float16 if device != "cpu" else torch.float32)
    model = TransformerLM(**meta["config"]).to(dtype)
    apply_layout(model, ck["layout"], dtype, use_kernel=use_kernel)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), meta


# =========================================================================== #
# §8  KV-cache quantization
# =========================================================================== #


def quantize_kv(x: torch.Tensor, fmt: QuantFormat) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize K or V with one symmetric scale per ``(..., head)`` over the head dimension.

    ``scale = amax / qmax`` with ``qmax = 127`` (int8), ``7`` (int4) or ``448`` (fp8 e4m3). This is
    the per-token, per-head scheme of Module 1's ``KVPool(kv_dtype=float8_e4m3fn)``; the fp8
    branch reproduces its ``_quantize`` bit for bit.

    Args:
        x: ``(..., H, d)`` keys or values; the scale is taken over the last axis.
        fmt: ``int8``, ``int4``, ``fp8`` or ``fp8-e5m2``.
    Returns:
        ``(codes, scale)``: codes of ``x``'s shape (int8 for the integer formats, the fp8 dtype
        for fp8) and float32 ``scale`` ``(..., H)``.
    Steps:
        1. ``amax = |x.float()|.amax(-1).clamp_min(1e-12)``.
        2. fp8: ``scale = amax / FP8_MAX[dtype]``; codes ``(x / scale[..., None]).to(dtype)``.
        3. ints: ``qmax = 2^(b-1) − 1``; ``scale = amax / qmax``; codes ``clamp(round(x / scale[..., None]), −qmax − 1, qmax).to(int8)``.
    Pitfalls:
        ``test_kv_fp8_matches_module_1_kv_pool`` compares the raw bytes against the engine's pool,
        so the fp8 scale is ``amax / 448`` exactly; int4 codes live in an int8 tensor (storage
        packing is not modelled here).
    """
    xf = x.float()
    amax = xf.abs().amax(dim=-1).clamp_min(1e-12)
    if fmt.kind.startswith("fp8"):
        dt = torch.float8_e4m3fn if fmt.kind == "fp8_e4m3" else torch.float8_e5m2
        scale = amax / FP8_MAX[dt]
        return (xf / scale[..., None]).to(dt), scale
    qmax = (1 << (fmt.bits - 1)) - 1
    scale = amax / qmax
    return torch.clamp(torch.round(xf / scale[..., None]), -qmax - 1, qmax).to(torch.int8), scale


def dequantize_kv(codes: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Inverse of :func:`quantize_kv`: ``codes (..., H, d) · scale (..., H)`` in ``dtype``."""
    return (codes.float() * scale[..., None]).to(dtype)


def kv_fake_quant(x: torch.Tensor, fmt: QuantFormat | None) -> torch.Tensor:
    """``dequantize_kv(quantize_kv(x))`` in ``x.dtype``; ``fmt=None`` (or ``"none"``) returns ``x``."""
    if fmt is None or fmt.kind == "none":
        return x
    codes, scale = quantize_kv(x, fmt)
    return dequantize_kv(codes, scale, x.dtype)


@torch.no_grad()
def forward_with_kv_quant(model: TransformerLM, ids: torch.Tensor, kv_fmt: QuantFormat | None,
                          k_fmt: QuantFormat | None = None) -> torch.Tensor:
    """The base forward re-implemented over the model's sub-modules, with K and V fake-quantized.

    Written the way an engine runs the model: per block, norm → q/k/v projections → RoPE →
    (quantize → dequantize K and V) → causal attention → output projection → FFN. ``k_fmt``
    overrides the key format (``kv_fmt`` then applies to V only). With ``kv_fmt=None`` the
    result equals ``model(ids)``.

    Args:
        model: a base ``TransformerLM`` (its Linears may already be quantized modules).
        ids: ``(B, T)`` token ids.
        kv_fmt: format for V (and for K unless ``k_fmt`` is given); ``None`` = no quantization.
        k_fmt: optional format for K only.
    Returns:
        logits ``(B, T, V)``.
    Steps:
        1. ``x = model.token_embeddings(ids)``; ``pos = arange(T)``; ``mask = tril(ones(T, T, bool))``; ``k_fmt = k_fmt or kv_fmt``.
        2. Per layer: ``h = layer.ln1(x)``; ``q, k, v = rearrange(proj(h), "b t (h d) -> b h t d", h=num_heads)`` for ``q_proj``, ``k_proj``, ``v_proj``.
        3. If ``attn.rope`` is set, apply it to ``q`` and ``k`` at ``pos`` (engines cache K *after* RoPE).
        4. ``k = kv_fake_quant(k, k_fmt)``; ``v = kv_fake_quant(v, kv_fmt)``.
        5. ``scores = q @ kᵀ / √d_head``, ``masked_fill(~mask, -inf)``, ``softmax(-1) @ v``; ``x = x + output_proj(rearrange(o, "b h t d -> b t (h d)"))``; ``x = x + layer.ffn(layer.ln2(x))``.
        6. Return ``model.lm_head(model.ln_final(x))``.
    Pitfalls:
        Quantize K after RoPE, not before. ``test_kv_forward_without_quant_equals_model_and_error_grows_as_bits_drop``
        requires equality with ``model(ids)`` to 1e-4 and the error ordering int8 < fp8 < int4.
    """
    B, T = ids.shape
    x = model.token_embeddings(ids)
    pos = torch.arange(T, device=ids.device)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=ids.device))
    k_fmt = k_fmt or kv_fmt
    for layer in model.layers:
        a = layer.attn
        h = layer.ln1(x)
        q = rearrange(a.q_proj(h), "b t (h d) -> b h t d", h=a.num_heads)
        k = rearrange(a.k_proj(h), "b t (h d) -> b h t d", h=a.num_heads)
        v = rearrange(a.v_proj(h), "b t (h d) -> b h t d", h=a.num_heads)
        if a.rope is not None:
            q, k = a.rope(q, pos), a.rope(k, pos)
        k = kv_fake_quant(k, k_fmt)
        v = kv_fake_quant(v, kv_fmt)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        scores = scores.masked_fill(~mask, float("-inf"))
        o = softmax(scores, -1) @ v
        x = x + a.output_proj(rearrange(o, "b h t d -> b t (h d)"))
        x = x + layer.ffn(layer.ln2(x))
    return model.lm_head(model.ln_final(x))


# =========================================================================== #
# §9  Quantization-aware training (STE) and QLoRA
# =========================================================================== #


class FakeQuantLinear(nn.Module):
    """A trainable Linear whose forward uses ``w + (fake_quant(w) − w).detach()``: the
    quantized weight in the forward pass, the identity (straight-through) in the backward
    pass. The scale is recomputed from the current ``w`` every step (``quant_params``), so
    training can move weights across grid boundaries. :func:`export_fake_quant` turns it
    into a :class:`QuantLinear` with identical outputs."""

    def __init__(self, weight: torch.Tensor, fmt: QuantFormat) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone().float())
        self.fmt = fmt
        self.out_features, self.in_features = weight.shape

    def quantized_weight(self) -> torch.Tensor:
        """The straight-through estimator: ``w + (fake_quant(w) − w).detach()``.

        The forward value is the quantized weight; the gradient reaches ``w`` as if the rounding
        were the identity. The scale is recomputed from the current ``w`` on every call, so
        weights can migrate across grid boundaries during training.

        Args:
            None beyond ``self``: uses ``self.weight`` ``(N, K)`` and ``self.fmt``.
        Returns:
            ``(N, K)`` float32 tensor whose values lie on the grid of ``self.fmt`` and whose
            gradient w.r.t. ``self.weight`` is the identity.
        Steps:
            1. ``w = self.weight``; return ``w + (fake_quant(w, self.fmt) - w).detach()``.
        Pitfalls:
            Detach the *difference* only. ``test_qat_straight_through_estimator_passes_the_gradient``
            checks that the gradient equals that of a plain Linear evaluated at the quantized weight
            and that the output stays on the grid after an update.
        """
        w = self.weight
        return w + (fake_quant(w, self.fmt) - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.quantized_weight().to(x.dtype))


def export_fake_quant(lin: FakeQuantLinear) -> QuantLinear:
    """Pack a trained :class:`FakeQuantLinear` into a :class:`QuantLinear` with identical outputs.

    Args:
        lin: the trained module (``weight (N, K)`` and ``fmt``).
    Returns:
        A :class:`QuantLinear` whose dequantized weight equals ``lin.quantized_weight()`` exactly,
        because :func:`quantize_tensor` uses the same ``quant_params`` the forward used.
    Steps:
        1. ``QuantLinear(quantize_tensor(lin.weight.detach(), lin.fmt))``.
    Pitfalls:
        ``test_qat_export_is_exact_and_init_from_ptq_copies_weights`` demands identical logits
        before and after the export.
    """
    return QuantLinear(quantize_tensor(lin.weight.detach(), lin.fmt))


def prepare_qat(model: TransformerLM, fmt: QuantFormat, init_from: nn.Module | None = None) -> list[str]:
    """Replace every block Linear by a :class:`FakeQuantLinear` at ``fmt``. When ``init_from``
    is a quantized model (e.g. the GPTQ one), start from *its* dequantized weights so step 0
    of QAT is the PTQ model. Returns the replaced module names."""
    names = []
    for li, layer in enumerate(model.layers):
        for sub in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.output_proj", "ffn.w1", "ffn.w3", "ffn.w2"):
            name = f"layers.{li}.{sub}"
            src = _get_module(init_from, name) if init_from is not None else _get_module(model, name)
            w = src.weight.detach().float()
            _set_module(model, name, FakeQuantLinear(w, fmt).to(w.device))
            names.append(name)
    return names


def export_qat(model: TransformerLM) -> dict:
    """Every :class:`FakeQuantLinear` → :class:`QuantLinear`; returns the layout dict."""
    layout = {}
    lora_prefixes: list[str] = []
    for name, mod in list(model.named_modules()):
        if any(name.startswith(p + ".") for p in lora_prefixes):
            continue   # the QuantLinear inside a LoRA wrapper is described by the wrapper's entry
        if isinstance(mod, LoRAQuantLinear):
            layout[name] = {"kind": "lora", "fmt": mod.base.fmt.name, "r": mod.r, "alpha": mod.alpha}
            lora_prefixes.append(name)
        elif isinstance(mod, FakeQuantLinear):
            _set_module(model, name, export_fake_quant(mod))
            layout[name] = {"kind": "qlinear", "fmt": mod.fmt.name}
        elif isinstance(mod, QuantLinear):
            layout[name] = {"kind": "qlinear", "fmt": mod.fmt.name}
        elif isinstance(mod, W8A8Linear):
            layout[name] = {"kind": "w8a8", "act_quant": mod.act_quant}
        elif isinstance(mod, QuantEmbedding):
            layout[name] = {"kind": "qembed"}
    return layout


class LoRAQuantLinear(nn.Module):
    """QLoRA (Dettmers et al. 2023): a frozen quantized base ``QuantLinear`` plus a trainable
    low-rank update ``(α / r) · B A x`` with ``A (r, K)`` Kaiming-init and ``B (N, r)`` zero,
    so the model starts exactly at the quantized one. Only ``A, B`` get gradients."""

    def __init__(self, base: QuantLinear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha = r, alpha
        K, N = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.empty(r, K))
        self.lora_B = nn.Parameter(torch.zeros(N, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight + (self.alpha / self.r) * (self.lora_B @ self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``y = base(x) + (α / r) · B (A x)``: the frozen quantized Linear plus the low-rank adapter.

        Args:
            x: ``(..., K)`` activations.
        Returns:
            ``(..., N)`` in ``x.dtype``.
        Steps:
            1. ``y = self.base(x)`` (dequantize-then-matmul or the §10 kernel; no gradient to the base).
            2. ``lora = F.linear(F.linear(x, lora_A.to(x.dtype)), lora_B.to(x.dtype)) · (self.alpha / self.r)``.
            3. Return ``y + lora``.
        Pitfalls:
            ``A`` ``(r, K)`` first, then ``B`` ``(N, r)``. With ``B = 0`` at init the output must equal
            the quantized model's exactly and only ``lora_A`` / ``lora_B`` may receive gradients
            (``test_qat_lora_starts_at_the_quantized_model_and_trains_only_adapters``).
        """
        y = self.base(x)
        lora = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * (self.alpha / self.r)
        return y + lora


def add_lora(model: nn.Module, r: int = 8, alpha: float = 16.0) -> list[str]:
    """Wrap every ``QuantLinear`` inside the blocks with :class:`LoRAQuantLinear`."""
    names = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, QuantLinear) and name.startswith("layers."):
            _set_module(model, name, LoRAQuantLinear(mod, r, alpha).to(mod.scale.device))
            names.append(name)
    return names


# =========================================================================== #
# §10  Triton W4A16: dequantize int4 groups inside the GEMM
# =========================================================================== #

if HAS_TRITON:

    @triton.jit
    def _w4a16_kernel(x_ptr, w_ptr, s_ptr, z_ptr, y_ptr, M, N, K, G, groups_per_split,
                      stride_xm, stride_wn, stride_sn, stride_ys, stride_ym,
                      GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        """``y[m, n] = Σ_k x[m, k] · (u[n, k] − z[n, k // GROUP]) · s[n, k // GROUP]`` for a batch of rows.

        One program per ``(BLOCK_N output columns, BLOCK_M rows, K-split)``. It walks its share
        of the K axis one scale group at a time: loads the packed uint8 tile ``(BLOCK_N,
        GROUP / 2)``, splits it into low and high nibbles (even and odd k), dequantizes both in
        registers with the group's scale and zero, and accumulates two ``tl.dot`` products
        against the even and odd columns of the ``x`` tile. The weights are read once, as 4-bit
        codes; nothing of size ``N × K × 2`` bytes is ever materialised. Each K-split writes its
        partial sum to ``y[split]``; the launcher adds the splits (deterministic, no atomics).

        Args:
            x_ptr: ``(M, K)`` fp16 / bf16 / fp32 activations, row stride ``stride_xm``.
            w_ptr: uint8 ``(N, K // 2)`` packed codes, row stride ``stride_wn``.
            s_ptr, z_ptr: ``(N, G)`` fp32 scales and uint8 zeros, row stride ``stride_sn``.
            y_ptr: fp32 ``(split_k, M, N)`` partial sums, strides ``stride_ys`` (split) and ``stride_ym`` (row).
            M, N, K, G: sizes; ``groups_per_split``: scale groups handled by one program.
            GROUP, BLOCK_M, BLOCK_N: compile-time tile sizes (``GROUP`` a multiple of 32).
        Returns:
            Nothing; writes its K-split's partial ``(BLOCK_M, BLOCK_N)`` tile into ``y[pid_k]``.
        Steps:
            1. ``pid_n, pid_m, pid_k = program_id(0), (1), (2)``; ``rn = pid_n · BLOCK_N + arange(BLOCK_N)``, ``rm = pid_m · BLOCK_M + arange(BLOCK_M)``, ``rk2 = arange(GROUP // 2)``; masks ``rn < N``, ``rm < M``; ``acc = zeros((BLOCK_M, BLOCK_N), f32)``.
            2. ``g_start = pid_k · groups_per_split``, ``g_end = min(g_start + groups_per_split, G)``.
            3. Per group ``g``: ``k0 = g · GROUP``; ``k_even = k0 + 2 rk2``, ``k_odd = k_even + 1``; load ``xe``, ``xo`` ``(BLOCK_M, GROUP / 2)`` with masks ``m_mask & (k < K)``, ``other=0``.
            4. Load the packed tile ``p = w[rn, k0 // 2 + rk2]`` ``(BLOCK_N, GROUP / 2)`` with mask ``n_mask & (k_even < K)``; ``s = s[rn, g]``; ``z = z[rn, g].to(f32)``.
            5. ``lo = ((p & 0xF).f32 − z[:, None]) · s[:, None]``; ``hi = ((p >> 4).f32 − z[:, None]) · s[:, None]``.
            6. ``acc += tl.dot(xe.f16, tl.trans(lo).f16) + tl.dot(xo.f16, tl.trans(hi).f16)``.
            7. ``tl.store(y_ptr + pid_k · stride_ys + rm[:, None] · stride_ym + rn[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])``.
        Pitfalls:
            Low nibble = even ``k``, high nibble = odd ``k`` (the :func:`pack_4bit` convention). The
            ragged last group (``K = 1344``, ``g = 128``) relies on the ``k < K`` masks loading zeros
            (``test_kernel_w4a16_matches_dequantized_matmul`` covers both, symmetric and not).
        """
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_k = tl.program_id(2)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rk2 = tl.arange(0, GROUP // 2)
        n_mask = rn < N
        m_mask = rm < M
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        g_start = pid_k * groups_per_split
        g_end = tl.minimum(g_start + groups_per_split, G)
        for g in range(g_start, g_end):
            k0 = g * GROUP
            k_even = k0 + 2 * rk2
            k_odd = k_even + 1
            xe = tl.load(x_ptr + rm[:, None] * stride_xm + k_even[None, :],
                         mask=m_mask[:, None] & (k_even[None, :] < K), other=0.0)
            xo = tl.load(x_ptr + rm[:, None] * stride_xm + k_odd[None, :],
                         mask=m_mask[:, None] & (k_odd[None, :] < K), other=0.0)
            p = tl.load(w_ptr + rn[:, None] * stride_wn + (k0 // 2 + rk2)[None, :],
                        mask=n_mask[:, None] & (k_even[None, :] < K), other=0)
            s = tl.load(s_ptr + rn * stride_sn + g, mask=n_mask, other=0.0)
            z = tl.load(z_ptr + rn * stride_sn + g, mask=n_mask, other=0).to(tl.float32)
            lo = ((p & 0xF).to(tl.float32) - z[:, None]) * s[:, None]
            hi = ((p >> 4).to(tl.float32) - z[:, None]) * s[:, None]
            acc += tl.dot(xe.to(tl.float16), tl.trans(lo).to(tl.float16))
            acc += tl.dot(xo.to(tl.float16), tl.trans(hi).to(tl.float16))
        tl.store(y_ptr + pid_k * stride_ys + rm[:, None] * stride_ym + rn[None, :], acc,
                 mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def _w4a16_gemv_kernel(x_ptr, w_ptr, s_ptr, z_ptr, y_ptr, N, K, G, groups_per_split,
                           stride_wn, stride_sn, stride_ys, GROUP: tl.constexpr, BLOCK_N: tl.constexpr):
        """The batch-1 case: ``y[n] = Σ_k x[k] · (u[n, k] − z) · s``, one program per ``(BLOCK_N columns, K-split)``.

        No tensor cores. Per group it loads the packed tile, splits the nibbles, and uses
        ``Σ_k (u − z) s x = s · (Σ_k u x − z Σ_k x)`` so the zero point costs one multiply per
        row instead of one per weight. Reductions are plain ``tl.sum`` over the group axis;
        partial sums per K-split are written to ``y[split]``.

        Args:
            x_ptr: ``(K,)`` activations of the single row.
            w_ptr: uint8 ``(N, K // 2)`` packed codes, row stride ``stride_wn``.
            s_ptr, z_ptr: ``(N, G)`` fp32 scales and uint8 zeros, row stride ``stride_sn``.
            y_ptr: fp32 ``(split_k, N)`` partial sums, split stride ``stride_ys``.
            N, K, G, groups_per_split: sizes; ``GROUP``, ``BLOCK_N``: compile-time tile sizes.
        Returns:
            Nothing; writes the partial ``(BLOCK_N,)`` sum of its K-split into ``y[pid_k]``.
        Steps:
            1. ``pid_n, pid_k = program_id(0), (1)``; ``rn = pid_n · BLOCK_N + arange(BLOCK_N)``; ``rk2 = arange(GROUP // 2)``; ``n_mask = rn < N``; ``acc = zeros((BLOCK_N,), f32)``.
            2. Per group ``g`` in ``[pid_k · groups_per_split, min(… + groups_per_split, G))``: ``k_even = g · GROUP + 2 rk2``; load ``xe = x[k_even]``, ``xo = x[k_even + 1]`` as f32 with masks ``< K``.
            3. Load ``p = w[rn, k0 // 2 + rk2]`` (mask ``n_mask & (k_even < K)``), ``s = s[rn, g]``, ``z = z[rn, g].f32``.
            4. ``dot = tl.sum((p & 0xF).f32 · xe[None, :], 1) + tl.sum((p >> 4).f32 · xo[None, :], 1)``.
            5. ``acc += s · (dot − z · (tl.sum(xe) + tl.sum(xo)))``.
            6. ``tl.store(y_ptr + pid_k · stride_ys + rn, acc, mask=n_mask)``.
        Pitfalls:
            Masked-out ``x`` entries must load as 0 so the factored ``Σ_k x`` stays correct on the
            ragged last group; the launcher sums the splits, so write only your own ``y[pid_k]``.
        """
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk2 = tl.arange(0, GROUP // 2)
        n_mask = rn < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g_start = pid_k * groups_per_split
        g_end = tl.minimum(g_start + groups_per_split, G)
        for g in range(g_start, g_end):
            k0 = g * GROUP
            k_even = k0 + 2 * rk2
            xe = tl.load(x_ptr + k_even, mask=k_even < K, other=0.0).to(tl.float32)
            xo = tl.load(x_ptr + k_even + 1, mask=k_even + 1 < K, other=0.0).to(tl.float32)
            p = tl.load(w_ptr + rn[:, None] * stride_wn + (k0 // 2 + rk2)[None, :],
                        mask=n_mask[:, None] & (k_even[None, :] < K), other=0)
            s = tl.load(s_ptr + rn * stride_sn + g, mask=n_mask, other=0.0)
            z = tl.load(z_ptr + rn * stride_sn + g, mask=n_mask, other=0).to(tl.float32)
            dot = tl.sum((p & 0xF).to(tl.float32) * xe[None, :], 1) + tl.sum((p >> 4).to(tl.float32) * xo[None, :], 1)
            acc += s * (dot - z * (tl.sum(xe) + tl.sum(xo)))
        tl.store(y_ptr + pid_k * stride_ys + rn, acc, mask=n_mask)


def w4a16_linear(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor,
                 group_size: int, K: int, block_n: int | None = None, target_programs: int = 512) -> torch.Tensor:
    """``x (..., K)`` fp16/bf16/fp32 × packed int4 weight ``codes (N, K // 2)`` with per-group
    ``scale, zero (N, G)`` → ``(..., N)`` in ``x.dtype``. Launcher: a single row goes to
    :func:`_w4a16_gemv_kernel` (``BLOCK_N`` 128, 2 warps), several rows to the tensor-core
    :func:`_w4a16_kernel` (``BLOCK_N`` 32 for small N, else 64); either way the K axis is split so
    the grid has about ``target_programs`` programs (one program per 64 columns cannot fill a
    GPU) and the per-split partial sums are added on the host side of the launch, which keeps
    the result deterministic. The group size must be a multiple of 32 (``tl.dot`` needs
    16-wide tiles per nibble)."""
    assert HAS_TRITON and x.is_cuda, "the W4A16 kernel needs Triton and a CUDA tensor"
    assert group_size % 32 == 0 and group_size <= 256, "group size must be a multiple of 32 (and ≤ 256)"
    shape = x.shape[:-1]
    x2 = x.reshape(-1, K).contiguous()
    M = x2.shape[0]
    N, G = scale.shape
    if M == 1:
        block_n = block_n or 128
        n_blocks = triton.cdiv(N, block_n)
        split_k = max(1, min(G, -(-target_programs // n_blocks)))
        groups_per_split = -(-G // split_k)
        split_k = -(-G // groups_per_split)
        y = torch.empty(split_k, N, device=x.device, dtype=torch.float32)
        _w4a16_gemv_kernel[(n_blocks, split_k)](x2[0], codes, scale, zero, y, N, K, G, groups_per_split,
                                                codes.stride(0), scale.stride(0), y.stride(0),
                                                GROUP=group_size, BLOCK_N=block_n, num_warps=2)
        out = y[0] if split_k == 1 else y.sum(0)
        return out.to(x.dtype).reshape(*shape, N)
    block_n = block_n or (32 if N <= 2048 else 64)
    block_m = max(16, triton.next_power_of_2(min(M, 64)))
    n_blocks, m_blocks = triton.cdiv(N, block_n), triton.cdiv(M, block_m)
    split_k = max(1, min(G, -(-target_programs // (n_blocks * m_blocks))))
    groups_per_split = -(-G // split_k)
    split_k = -(-G // groups_per_split)
    y = torch.empty(split_k, M, N, device=x.device, dtype=torch.float32)
    grid = (n_blocks, m_blocks, split_k)
    _w4a16_kernel[grid](x2, codes, scale, zero, y, M, N, K, G, groups_per_split,
                        x2.stride(0), codes.stride(0), scale.stride(0), y.stride(0), y.stride(1),
                        GROUP=group_size, BLOCK_M=block_m, BLOCK_N=block_n)
    out = y[0] if split_k == 1 else y.sum(0)
    return out.to(x.dtype).reshape(*shape, N)


def weight_bytes_per_token(model: nn.Module) -> int:
    """Bytes of weights a batch-1 decode step must read: every Linear / embedding row the
    forward touches (embeddings count one row; everything else is read in full)."""
    total = 0
    for mod in model.modules():
        if isinstance(mod, QuantLinear | W8A8Linear | FP8Linear):
            total += mod.nbytes()
        elif isinstance(mod, (Linear, nn.Linear)):
            total += mod.weight.numel() * mod.weight.element_size()
        elif isinstance(mod, FakeQuantLinear):
            total += mod.weight.numel() * 2
        elif isinstance(mod, LoRAQuantLinear):   # its base QuantLinear is visited separately; add the adapters a decode step also reads
            total += sum(p.numel() * p.element_size() for p in (mod.lora_A, mod.lora_B))
        elif isinstance(mod, QuantEmbedding):
            total += mod.embedding_dim + 4
        elif isinstance(mod, (Embedding, nn.Embedding)):
            total += mod.weight.shape[1] * mod.weight.element_size()
    return total


# =========================================================================== #
# §11  Evaluation helpers
# =========================================================================== #


@torch.no_grad()
def fixed_val_loss(model: nn.Module, val_ids, device: str, n_batches: int = 100, batch_size: int = 32,
                   seq_len: int = 256, seed: int = 1234, forward=None) -> float:
    """Mean next-token cross-entropy over ``n_batches`` seeded windows (the same windows for
    every model). ``forward(model, x)`` overrides ``model(x)`` (used by §8)."""
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(val_ids) - seq_len - 1, (n_batches, batch_size), generator=g)
    total = 0.0
    import numpy as np
    arr = np.asarray(val_ids)
    for b in range(n_batches):
        idx = starts[b][:, None] + torch.arange(seq_len + 1)[None, :]
        batch = torch.from_numpy(arr[idx.numpy()].astype("int64")).to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        logits = forward(model, x) if forward is not None else model(x)
        total += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1)).item()
    return total / n_batches


@torch.no_grad()
def loss_by_position(model: nn.Module, val_ids, device: str, n_batches: int = 50, batch_size: int = 32,
                     seq_len: int = 256, seed: int = 1234, forward=None) -> torch.Tensor:
    """Per-position mean NLL ``(seq_len,)`` over the same seeded windows as :func:`fixed_val_loss`."""
    import numpy as np
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(val_ids) - seq_len - 1, (n_batches, batch_size), generator=g)
    arr = np.asarray(val_ids)
    total = torch.zeros(seq_len, dtype=torch.float64)
    for b in range(n_batches):
        idx = starts[b][:, None] + torch.arange(seq_len + 1)[None, :]
        batch = torch.from_numpy(arr[idx.numpy()].astype("int64")).to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        logits = forward(model, x) if forward is not None else model(x)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        total += nll.reshape(batch_size, seq_len).mean(0).double().cpu()
    return (total / n_batches).float()


@torch.no_grad()
def greedy_generate(model: nn.Module, prompt_ids: list[int], max_new: int, eos_id: int | None = None,
                    context_length: int | None = None) -> list[int]:
    """Greedy continuation with the plain full-context loop (the oracle every engine matches)."""
    device = next(model.parameters()).device
    ctx = context_length or getattr(model, "context_length", 256)
    ids = list(prompt_ids)
    out = []
    for _ in range(max_new):
        x = torch.tensor([ids[-ctx:]], device=device)
        nxt = int(model(x)[0, -1].float().argmax())
        out.append(nxt)
        ids.append(nxt)
        if eos_id is not None and nxt == eos_id:
            break
    return out


def agreement(ref: list[int], other: list[int]) -> tuple[bool, int]:
    """``(identical, length of the common prefix)`` of two token lists."""
    n = 0
    for a, b in zip(ref, other):
        if a != b:
            break
        n += 1
    return (n == len(ref) == len(other)), n
