"""Transformer building blocks for CS336 assignment 1."""

import math
import pickle
import regex as re

import torch
import torch.nn as nn
from einops import einsum, rearrange


class Linear(nn.Module):
    """Linear transformation y = W x with no bias term.

    Weight is stored as (out_features, in_features), matching nn.Linear,
    so state dicts from the reference model load directly.
    """

    def __init__(self, in_features: int, out_features: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype)
        )
        # assignment spec: N(0, 2/(d_in+d_out)) truncated at +-3 sigma
        std = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")


class Embedding(nn.Module):
    """Token-ID -> vector lookup table.

    Weight is (num_embeddings, embedding_dim): row i is the embedding for
    token id i, matching nn.Embedding's layout so reference state dicts load.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        )
        # assignment spec: N(0, 1) truncated at +-3
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # integer indexing selects rows: (...,) int64 -> (..., embedding_dim)
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """Root mean square layer normalization (Zhang & Sennrich, 2019).

    y = x / RMS(x) * g,  RMS(x) = sqrt(mean(x^2, over d_model) + eps)

    Unlike LayerNorm there is no mean subtraction and no bias — only the
    learned gain g of shape (d_model,).
    """

    def __init__(self, d_model: int, eps: float = 1e-5,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        # upcast: mean of squares overflows/loses precision in fp16/bf16
        x = x.to(torch.float32)
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x = x / rms * self.weight
        return x.to(in_dtype)


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU / swish activation: x * sigmoid(x)."""
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)   # gate proj
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)   # up proj
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)   # down proj

    def forward(self, x):
        up1 = self.w1(x)
        gate_up1 = silu(up1)
        up2 = self.w3(x)
        return self.w2(gate_up1*up2)


class SiLUFFN(nn.Module):
    """FFN with SiLU activation but no gating (ablation baseline for SwiGLU).
    Uses d_ff = 4 * d_model to approximately match SwiGLU param count."""
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x):
        return self.w2(silu(self.w1(x)))


class RotaryPositionalEmbedding(nn.Module):
    """Rotary positional embedding (RoPE).

    Treats each consecutive pair of dims in the last axis as 2-D coordinates
    and rotates pair k at position i by angle i / theta^(2k/d_k).
    """

    def __init__(self, theta: float, d_k: int, max_seq_len: int,
                 device: torch.device | None = None):
        super().__init__()
        # 1. frequencies for each pair:  inv_freq[k] = 1 / theta^(2k/d_k),
        #    shape (d_k/2,)  — k = 0, 1, ..., d_k/2 - 1
        # 2. angle table for every position 0..max_seq_len-1:
        #    angles[i, k] = i * inv_freq[k],  shape (max_seq_len, d_k/2)
        # 3. precompute cos(angles) and sin(angles) and store them with
        #    self.register_buffer("cos_cached", ..., persistent=False)
        #    self.register_buffer("sin_cached", ..., persistent=False)
        #    (buffers, not Parameters: not trainable, but move with .to(device))
        # raise NotImplementedError
        inv_freq=torch.asarray([1/theta**((2*k)/d_k) for k in range(d_k//2)])
        pos=torch.arange(max_seq_len)
        angle=pos[:,None]*inv_freq[None,:]
        cos_cached=torch.cos(angle)
        sin_cached=torch.sin(angle)
        self.register_buffer("cos_cached", cos_cached, persistent=False)
        self.register_buffer("sin_cached", sin_cached, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # x:               (..., seq_len, d_k)
        # token_positions: (..., seq_len)  int  — indices into the cached tables
        #
        # 1. look up cos/sin rows for these positions (fancy indexing rule 1:
        #    cos_cached[token_positions] -> (..., seq_len, d_k/2))
        # 2. split x into even/odd interleaved halves: x1 = x[..., 0::2],
        #    x2 = x[..., 1::2]                        (each (..., seq_len, d_k/2))
        # 3. rotate each pair:
        #    out1 = x1 * cos - x2 * sin
        #    out2 = x1 * sin + x2 * cos
        # 4. re-interleave out1/out2 back into shape (..., seq_len, d_k)
        #    so that out[..., 0::2] = out1 and out[..., 1::2] = out2
        # raise NotImplementedError
        x1=x[...,0::2]
        x2=x[...,1::2]
        output1=x1*self.cos_cached[token_positions]-x2*self.sin_cached[token_positions]
        output2=x1*self.sin_cached[token_positions]+x2*self.cos_cached[token_positions]
        output=torch.zeros_like(x)
        output[...,0::2]=output1
        output[...,1::2]=output2
        return output


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Softmax along dimension `dim`; output shape == input shape.

    softmax(x)_i = exp(x_i) / sum_j exp(x_j)   along `dim`
    """
    # 1. numerical stability: subtract the max along `dim` from x.
    #    torch.max(x, dim=..., keepdim=True) returns a (values, indices)
    #    namedtuple — you want .values, and keepdim=True so it broadcasts
    #    back against x (same reason as RMSNorm's keepdim).
    #    (why this is safe: softmax(x - c) == softmax(x) for any constant c;
    #     why it's needed: exp(1000) overflows to inf, but after subtracting
    #     the max the largest exponent is exp(0) = 1.)
    # 2. exponentiate the shifted tensor.
    # 3. divide by the sum of exps along `dim` (again keepdim=True).
    # raise NotImplementedError
    
    #step.1  get the max of x and minus it to get the stable version

    max_x=x.max(dim=dim,keepdim=True).values
    x=x-max_x
    sofmax_v=torch.exp(x) / torch.sum(torch.exp(x),dim=dim,keepdim=True)
    return sofmax_v


def cross_entropy(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy loss averaged over all batch dimensions.

    Args:
        inputs: (..., V) unnormalized logits — last dim is vocab/class.
        targets: (...) integer class indices in [0, V).

    Returns:
        Scalar tensor — mean cross-entropy across all batch positions.
    """
    # 1. Subtract the max along the last dim for numerical stability.
    #    max_logit = inputs.max(dim=-1, keepdim=True).values
    #    shifted  = inputs - max_logit
    #
    # 2. Compute log-softmax WITHOUT calling exp then log (cancel them):
    #    log_softmax(x)_i = shifted_i - log(sum_j exp(shifted_j))
    #    Use torch.logsumexp(shifted, dim=-1) for the log-sum-exp part —
    #    or compute it by hand: log(sum(exp(shifted))) along dim=-1.
    #
    # 3. Gather the log-prob of the correct class for each position.
    #    torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1))
    #    then squeeze out the trailing 1-dim.
    #
    # 4. Return the NEGATIVE mean over all batch elements.
    # raise NotImplementedError

    # shift with minus max of logits, 
    inputs=inputs-torch.max(inputs,dim=-1,keepdim=True).values

    # for  logit-log (sum exp(logits))
    inputs=inputs-torch.log(torch.sum(torch.exp(inputs),dim=-1,keepdim=True))

    l=torch.gather(inputs,dim=-1,index=targets.unsqueeze(-1))
    # index get the target. 
    # get the neg mean 
    loss=-l.mean()
    return loss


class AdamW(torch.optim.Optimizer):
    """AdamW optimizer (Loshchilov & Hutter, 2019).

    Combines Adam's adaptive per-parameter learning rates with
    *decoupled* weight decay (applied directly to params, not gradients).

    Algorithm (per parameter θ at step t):
        g_t = ∇L(θ_{t-1})
        m_t = β1 * m_{t-1} + (1 - β1) * g_t
        v_t = β2 * v_{t-1} + (1 - β2) * g_t²
        m̂_t = m_t / (1 - β1^t)          # bias correction
        v̂_t = v_t / (1 - β2^t)          # bias correction
        θ_t = θ_{t-1} - α * (m̂_t / (√v̂_t + ε) + λ * θ_{t-1})
    """

    def __init__(self, params, lr: float = 1e-3,
                 betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)


    def step(self, closure=None):
        """Single optimization step.

        For each parameter p with gradient p.grad:
        1. If this is the first step for p, initialize m=0, v=0, t=0 in self.state[p].
        2. Increment t.
        3. Update m (first moment): m = β1*m + (1-β1)*grad
        4. Update v (second moment): v = β2*v + (1-β2)*grad²
        5. Bias-correct: m̂ = m/(1-β1^t),  v̂ = v/(1-β2^t)
        6. Update param: p = p - lr * (m̂ / (√v̂ + ε) + weight_decay * p)

        Use self.param_groups to get hyperparams (lr, betas, eps, weight_decay).
        Use self.state[p] as a dict to store m, v, t per parameter.
        """
        # raise NotImplementedError
        loss = None if closure is None else closure()
        # first iterate the param_groups, 
        for param_group_i in self.param_groups:
            lr=param_group_i["lr"]
            for param in param_group_i["params"]:
                if param.grad is None:
                    continue
                state=self.state[param]
                m=state.get("m",0)
                v=state.get("v",0)
                step=state.get("t",0)+1
                beta1=param_group_i["betas"][0]
                beta2=param_group_i["betas"][1]
                grad=param.grad.data
                m=beta1*m+(1-beta1)*grad
                v=beta2*v+(1-beta2)*grad**2
                state["m"]=m
                state["v"]=v
                state["t"]=step
                m_t=m/(1-beta1**step)
                v_t=v/(1-beta2**step)
                eps=param_group_i["eps"]
                weight_decay=param_group_i["weight_decay"]
                param.data=param.data-lr*(m_t/(torch.sqrt(v_t)+eps)+weight_decay*param.data)
        return loss
                



        # get the lr for the param_group, 
        # and each parameter in the param group, 
        # first need to figure out whehter we require grad or not
        #get the param's state , get the grad, step, first/second moment
        # get the current param






def get_batch(
    dataset,  # 1-D numpy array of int token IDs
    batch_size: int,
    context_length: int,
    device: str,
):
    """Sample a batch of (input, target) pairs for language modeling.

    For each example in the batch:
      1. Sample a random starting index i from [0, len(dataset) - context_length - 1].
         The -1 is because we need one extra token for the target.
      2. input  = dataset[i   : i + context_length]
      3. target = dataset[i+1 : i + context_length + 1]

    Args:
        dataset: 1-D numpy array of integer token IDs.
        batch_size: number of sequences in the batch.
        context_length: length of each sequence.
        device: PyTorch device string ('cpu', 'cuda:0', etc.).

    Returns:
        (x, y) — both LongTensors of shape (batch_size, context_length) on `device`.
    """
    # 1. Use np.random.randint to sample `batch_size` random start indices
    #    from [0, len(dataset) - context_length)  (note: dataset needs context_length + 1
    #    tokens starting from i, so max start = len(dataset) - context_length - 1)
    # 2. For each start index, slice input and target from dataset
    # 3. Stack into tensors and move to device
    # raise NotImplementedError

    #sample a start point
    import random
    import numpy as np
    start_list=[random.randint(0,len(dataset)-context_length-1) for i in range(batch_size)]
    x=[]
    y=[]
    for start_p in start_list:
        x.append(dataset[start_p:start_p+context_length])
        y.append(dataset[start_p+1:start_p+context_length+1])
    x=np.array(x)
    y=np.array(y)
    x=torch.from_numpy(x).long().to(device)
    y=torch.from_numpy(y).long().to(device)

    return (x,y)
    #get the chunk

    #convert to tensor on spcified device


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out,
):
    """Save model, optimizer state and iteration number to a checkpoint file.

    Args:
        model: the model whose state_dict to save.
        optimizer: the optimizer whose state_dict to save.
        iteration: the current training iteration number.
        out: path or file-like object to write the checkpoint to.
    """
    # 1. Build a dict with keys "model", "optimizer", "iteration"
    #    using model.state_dict(), optimizer.state_dict(), and the int.
    # 2. torch.save(that_dict, out)
    # raise NotImplementedError
    output={}
    output["model"]=model.state_dict()
    output["optimizer"]=optimizer.state_dict()
    output["iteration"]=iteration
    torch.save(output,out)

    



def load_checkpoint(
    src,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """Load model and optimizer state from a checkpoint file.

    Args:
        src: path or file-like object to read the checkpoint from.
        model: model to restore state into (via load_state_dict).
        optimizer: optimizer to restore state into (via load_state_dict).

    Returns:
        The iteration number that was saved in the checkpoint.
    """
    # 1. checkpoint = torch.load(src, weights_only=False)
    # 2. model.load_state_dict(checkpoint["model"])
    # 3. optimizer.load_state_dict(checkpoint["optimizer"])
    # 4. return checkpoint["iteration"]
    # raise NotImplementedError
    checkpoints=torch.load(src, weights_only=False)
    model.load_state_dict(checkpoints["model"])
    optimizer.load_state_dict(checkpoints["optimizer"])
    iteration=checkpoints["iteration"]
    return iteration


def gradient_clipping(parameters, max_l2_norm: float, eps: float = 1e-6) -> None:
    """Clip gradients of parameters so their combined L2 norm <= max_l2_norm.

    Algorithm:
      1. Compute the global L2 norm of all gradients combined:
         grad_norm = sqrt(sum of (grad_i ** 2).sum() for all params with grad)
      2. If grad_norm > max_l2_norm, scale every gradient by:
         clip_factor = max_l2_norm / (grad_norm + eps)
      3. Modify gradients in-place: param.grad.data *= clip_factor

    Args:
        parameters: iterable of nn.Parameter (may include params with grad=None)
        max_l2_norm: maximum allowed L2 norm
        eps: small constant for numerical stability (default 1e-6)
    """
    # 1. Collect all param.grad tensors that are not None
    # 2. Compute global grad norm: sqrt(sum of grad.norm()**2)
    # 3. If grad_norm > max_l2_norm, compute clip_factor and scale each grad in-place
    # raise NotImplementedError


    # we will need to get the l2 norm 
    parameters = list(parameters)
    l2_norm=0
    for p in parameters:
        if p.grad is not None:
            l2_norm+=(p.grad.data**2).sum()
        else:
            continue
    # check if the l2 norm is greater than max_l2_norm or not
    scale=1
    l2_norm=torch.sqrt(l2_norm)
    if l2_norm>max_l2_norm:
        scale=max_l2_norm/(l2_norm+eps)
        for p in parameters:
            if p.grad is not None:
                p.grad.data=p.grad.data*scale
    
    # if yes, apply the scaling of max_l2_norm/(|l2_norm|+eps) to every parameters

    




def lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """Cosine learning rate schedule with linear warmup.

    Three phases:
      1. Linear warmup (0 <= t < T_w):
         α_t = t / T_w * α_max

      2. Cosine decay (T_w <= t < T_c):
         α_t = α_min + 0.5 * (α_max - α_min) * (1 + cos(π * (t - T_w) / (T_c - T_w)))

      3. Constant (t >= T_c):
         α_t = α_min

    Args:
        it: current iteration t
        max_learning_rate: α_max
        min_learning_rate: α_min
        warmup_iters: T_w
        cosine_cycle_iters: T_c

    Returns:
        The learning rate α_t.
    """
    # Hint: use math.cos and math.pi
    # raise NotImplementedError
    # decided by step
    
    # max_learning_rate: float,
    # min_learning_rate: float,
    # warmup_iters: int,
    # cosine_cycle_iters: int,

    # first warm up, linearly go up util T_w
    if it <warmup_iters:
        lr=it/warmup_iters*max_learning_rate
    elif it>=warmup_iters and it<cosine_cycle_iters:
        lr=min_learning_rate+0.5*(1+math.cos((it-warmup_iters)/(cosine_cycle_iters-warmup_iters)*math.pi))*(max_learning_rate-min_learning_rate)
    else:
        lr=min_learning_rate
    return lr


    # the cosin step

    # constant step


def scaled_dot_product_attention(
    Q: torch.Tensor,               # (batch, ..., seq_len_q, d_k)
    K: torch.Tensor,               # (batch, ..., seq_len_k, d_k)
    V: torch.Tensor,               # (batch, ..., seq_len_k, d_v)
    mask: torch.Tensor | None = None,   # (seq_len_q, seq_len_k) bool
) -> torch.Tensor:                 # (batch, ..., seq_len_q, d_v)
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V, optionally masked.

    mask semantics: True = "may attend" (keep the score);
    False = "may not attend" (probability must come out exactly 0).
    """
    # 1. scores = Q @ K^T scaled by 1/sqrt(d_k):
    #      einsum(Q, K, "... q d_k, ... k d_k -> ... q k") / math.sqrt(d_k)
    #    shape (..., seq_len_q, seq_len_k) — one score per (query, key) pair.
    #    d_k comes from Q.shape[-1].
    # 2. if mask is not None, set the DISALLOWED (False) positions to -inf
    #    BEFORE the softmax:
    #      scores = scores.masked_fill(~mask, float("-inf"))
    #    (why -inf and not 0: softmax(-inf) = exp(-inf) = 0, so the forbidden
    #     positions get exactly zero probability AND the remaining True
    #     positions renormalize to sum to 1. Zeroing scores instead would
    #     leave them with probability exp(0)=1 share — a classic bug.)
    #    (~mask flips True/False; masked_fill writes where its argument is True.
    #     The (seq_q, seq_k) mask broadcasts across all leading batch dims.)
    # 3. attn = softmax(scores, dim=-1)   — over the KEYS axis: each query's
    #    row of scores becomes a probability distribution (your softmax above).
    # 4. return attn @ V:
    #      einsum(attn, V, "... q k, ... k d_v -> ... q d_v")
    #    each output row = probability-weighted average of the value vectors.
    # raise NotImplementedError

    # step : get the pre-softmax Q@K.T, 
    dm=Q.shape[-1]
    pre_softmax=einsum(Q,K, "... seq_len_q d_k, ... seq_len_k d_k -> ... seq_len_q seq_len_k")

    # apply the scaling facto /sqrt(dm) normalize and get the final pre-softmax
    pre_softmax=pre_softmax/math.sqrt(dm)
    # apply the mask (if not None) with addition (we will need subs True as 0 and False as -inf) due to exponential in sofmax,
    if mask is not None:
        pre_softmax=pre_softmax.masked_fill(~mask, float("-inf"))
    
    #  then use the numberical stable softmax to get the attention map to get the softmax
    softmax_attn=softmax(pre_softmax,dim=-1)
    output=einsum(softmax_attn,V,"... seq_len_q seq_len_k, ... seq_len_k d_v -> ... seq_len_q d_v")
    return output
    # do softmax @V to get the final rsults.


class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention.

    Pipeline:  x --(q/k/v projections)--> Q,K,V
               split d_model into (num_heads, d_head)
               [optionally RoPE on Q and K]
               scaled_dot_product_attention with a causal mask, heads in batch dims
               merge heads back, output projection.

    Attribute names q_proj/k_proj/v_proj/output_proj match the reference
    checkpoint keys (layers.N.attn.q_proj.weight etc.) so load_state_dict works.
    """

    def __init__(self, d_model: int, num_heads: int,
                 rope: "RotaryPositionalEmbedding | None" = None,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()
        # 1. d_model must divide evenly: d_head = d_model // num_heads
        #    (store num_heads and d_head on self)
        # 2. four Linear children (your Linear — registers + loads automatically):
        #    self.q_proj      = Linear(d_model, d_model, ...)
        #    self.k_proj      = Linear(d_model, d_model, ...)
        #    self.v_proj      = Linear(d_model, d_model, ...)
        #    self.output_proj = Linear(d_model, d_model, ...)
        #    (all d_model -> d_model: the heads live INSIDE that dim, sliced later)
        # 3. store rope (may be None; shared module applied to q and k only)
        # raise NotImplementedError
        # step  the create the linear layers , create the rope

        self.q_proj=Linear(d_model,d_model,device=device, dtype=dtype)
        self.k_proj=Linear(d_model,d_model,device=device, dtype=dtype)
        self.v_proj=Linear(d_model,d_model,device=device, dtype=dtype)
        self.output_proj=Linear(d_model,d_model,device=device, dtype=dtype)
        self.rope=rope
        self.num_heads=num_heads

    def forward(self, x: torch.Tensor,
                token_positions: torch.Tensor | None = None) -> torch.Tensor:
        # x: (..., seq_len, d_model) -> (..., seq_len, d_model)
        #
        # 1. project: q = self.q_proj(x), k = ..., v = ...   (..., seq, d_model)
        # 2. split heads — move num_heads NEXT TO the batch dims so that
        #    scaled_dot_product_attention treats it as just another batch dim:
        #      from einops import rearrange
        #      q = rearrange(q, "... seq (h d) -> ... h seq d", h=self.num_heads)
        #    same for k, v.
        #    (why "(h d)" and not "(d h)": the checkpoint's projection rows are
        #     laid out head-major — head 0's d_head rows first. Wrong order =
        #     shapes fine, numbers garbage.)
        # 3. if self.rope is not None: apply it to q and k (NOT v).
        #    token_positions defaults to arange(seq_len) if None —
        #    broadcastable over the leading dims.
        # 4. causal mask, True = may attend (lower triangle):
        #      seq = x.shape[-2]
        #      mask = torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=x.device))
        # 5. out = scaled_dot_product_attention(q, k, v, mask)   # (..., h, seq, d)
        # 6. merge heads back (inverse rearrange):
        #      out = rearrange(out, "... h seq d -> ... seq (h d)")
        # 7. return self.output_proj(out)
        # raise NotImplementedError

        # first we do the projection to get Q K and V.
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)




        # rearange for multi-head represntation same for Q K and V
        Q=rearrange(Q,"... seq_len (h d) -> ... h seq_len d", h=self.num_heads)
        K=rearrange(K,"... seq_len (h d) -> ... h seq_len d", h=self.num_heads)
        V=rearrange(V,"... seq_len (h d) -> ... h seq_len d", h=self.num_heads)

        # if rope is not None, we will need to apply rope to Q and K 
        if self.rope is not None:
            if token_positions is None:
                seq_len=x.shape[-2]
                token_positions=torch.arange(seq_len, device=x.device)
            Q=self.rope(Q,token_positions=token_positions)
            K=self.rope(K,token_positions=token_positions)
        
        # casual mask (tril)
        seq_len=x.shape[-2]
        mask=torch.tril(torch.ones(seq_len,seq_len,dtype=torch.bool, device=x.device))
        # apply the sdpa
        output=scaled_dot_product_attention(Q,K,V,mask)

        # rearange back
        output=rearrange(output,"... h seq_len d -> ... seq_len (h d)", h=self.num_heads)
        # apply the output projection
        output=self.output_proj(output)
        return output


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: LN → Attention → residual, LN → FFN → residual."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 rope: "RotaryPositionalEmbedding | None" = None,
                 device=None, dtype=None,
                 no_rmsnorm=False, post_norm=False, silu_ffn=False):
        super().__init__()
        self.post_norm = post_norm
        norm_cls = (lambda d, **kw: nn.Identity()) if no_rmsnorm else (lambda d, **kw: RMSNorm(d, **kw))
        self.ln1 = norm_cls(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope, device=device, dtype=dtype)
        self.ln2 = norm_cls(d_model, device=device, dtype=dtype)
        ffn_cls = SiLUFFN if silu_ffn else SwiGLU
        self.ffn = ffn_cls(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x, token_positions=None):
        if self.post_norm:
            x = self.ln1(x + self.attn(x, token_positions=token_positions))
            x = self.ln2(x + self.ffn(x))
        else:
            x = x + self.attn(self.ln1(x), token_positions=token_positions)
            x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    """Decoder-only Transformer language model.

    Architecture (Figure 1):
        token_ids -> Embedding -> [TransformerBlock] x num_layers -> RMSNorm -> Linear -> logits
    """

    def __init__(self, vocab_size: int, context_length: int, d_model: int,
                 num_layers: int, num_heads: int, d_ff: int,
                 rope_theta: float = 10000.0,
                 device=None, dtype=None,
                 no_rmsnorm=False, post_norm=False, no_rope=False, silu_ffn=False):
        super().__init__()
        self.context_length=context_length
        self.token_embeddings=Embedding(num_embeddings=vocab_size,embedding_dim=d_model,device=device,dtype=dtype)
        d_k=d_model//num_heads
        rope = None if no_rope else RotaryPositionalEmbedding(theta=rope_theta,d_k=d_k,max_seq_len=context_length)
        self.layers=nn.ModuleList(
            TransformerBlock(d_model=d_model,num_heads=num_heads,d_ff=d_ff,rope=rope,
                             device=device,dtype=dtype,
                             no_rmsnorm=no_rmsnorm,post_norm=post_norm,silu_ffn=silu_ffn)
            for _ in range(num_layers))
        if no_rmsnorm:
            self.ln_final = nn.Identity()
        else:
            self.ln_final=RMSNorm(d_model=d_model,device=device,dtype=dtype)
        self.lm_head=Linear(in_features=d_model,out_features=vocab_size,device=device,dtype=dtype)


    def forward(self, token_ids, token_positions=None):
        # token_ids: (batch, seq_len) int
        # 1. x = self.embedding(token_ids)
        # 2. if token_positions is None: token_positions = arange(seq_len)
        # 3. for layer in self.layers: x = layer(x, token_positions)
        # 4. x = self.ln(x)
        # 5. return self.output(x)   — logits (batch, seq_len, vocab_size)
        # raise NotImplementedError
        x=self.token_embeddings(token_ids)
        for layer in  self.layers:
            x=layer(x,token_positions)
        x=self.ln_final(x)
        return self.lm_head(x)


@torch.no_grad()
def decode(
    model: TransformerLM,
    tokenizer,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 1.0,
    top_p: float = 0.9,
    eos_token: str = "<|endoftext|>",
) -> str:
    """Generate a completion from the language model.

    Algorithm:
      1. Encode the prompt into token IDs using tokenizer.encode(prompt).
      2. Convert to a (1, seq_len) LongTensor on the model's device.
      3. Loop up to max_tokens times:
         a. Forward pass -> logits of shape (1, seq_len, vocab_size).
            Take the last position: logits[:, -1, :] -> (1, vocab_size).
         b. Temperature scaling: divide logits by temperature.
            (temperature < 1 = sharper / more greedy,
             temperature > 1 = flatter / more random,
             temperature = 1 = unchanged)
         c. Convert logits to probabilities with softmax (dim=-1).
         d. Top-p (nucleus) sampling:
            - Sort probs descending.
            - Compute cumulative sum.
            - Zero out all tokens whose cumulative prob exceeds top_p.
            - Re-normalize the remaining probs.
         e. Sample one token: torch.multinomial(filtered_probs, num_samples=1).
         f. Append the sampled token to the sequence.
         g. If the sampled token is eos_token_id, stop.
      4. Decode the generated token IDs back to a string with tokenizer.decode().

    Args:
        model: a trained TransformerLM in eval mode.
        tokenizer: object with .encode(str)->list[int] and .decode(list[int])->str.
        prompt: the text prompt to complete.
        max_tokens: maximum number of new tokens to generate.
        temperature: softmax temperature (> 0). Lower = more deterministic.
        top_p: nucleus sampling threshold (0 < top_p <= 1).
            1.0 = no filtering (sample from full distribution).
        eos_token: stop generation when this token is produced.

    Returns:
        The full generated string (prompt + completion).
    """
    model.eval()
    device = next(model.parameters()).device

    # Encode the eos token to get its ID
    eos_token_id = tokenizer.encode(eos_token)[0] if eos_token else None

    # Step 1-2: encode prompt and create input tensor
    #   token_ids = tokenizer.encode(prompt)
    #   input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    # raise NotImplementedError
    token_ids=tokenizer.encode(prompt) #[seq_len]
    input_ids=torch.tensor([token_ids],device=device,dtype=torch.long)

    # Step 3: autoregressive generation loop
    # generated_ids = list(token_ids)
    generated_ids=list(token_ids)
    for _ in range(max_tokens):
        # Truncate to context_length if needed (keep the last context_length tokens)
        #   if input_ids.size(1) > model.context_length:
        #       context = input_ids[:, -model.context_length:]
        #   else:
        #       context = input_ids
        # raise NotImplementedError

        if input_ids.shape[-1]>model.context_length:
            context=input_ids[:,-model.context_length:]
        else:
            context=input_ids
        # 3a. Forward pass -- get logits for the last position
        #   logits = model(context)          # (1, seq_len, vocab_size)
        #   logits = logits[:, -1, :]        # (1, vocab_size)
        # raise NotImplementedError
        logits=model(context)
        logits=logits[:,-1,:]
        # 3b. Temperature scaling
        #   logits = logits / temperature
        # raise NotImplementedError
        logits=logits/temperature
        # 3c. Softmax to get probabilities
        #   probs = softmax(logits, dim=-1)  # (1, vocab_size)
        # raise NotImplementedError
        probs=softmax(logits,dim=-1)

        # 3d. Top-p (nucleus) sampling
        #   sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        #   cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        #   # Create mask: True for tokens to REMOVE (cumulative exceeds top_p)
        #   # Key: subtract the current prob so the token that crosses the
        #   # threshold is kept (same logic as your numpy nucleus function)
        #   sorted_mask = (cumulative_probs - sorted_probs) >= top_p
        #   sorted_probs[sorted_mask] = 0.0
        #   # Re-normalize
        #   sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        #   # Scatter back to original vocab order
        #   probs = torch.zeros_like(probs).scatter_(-1, sorted_indices, sorted_probs)
        # raise NotImplementedError

        sorted_probs,sorted_indices=torch.sort(probs,descending=True)
        cumu_prob=torch.cumsum(sorted_probs,dim=-1)
        sorted_mask=(cumu_prob-sorted_probs)>=top_p
        # wiped_indices=sorted_indices[sorted_mask]
        # probs[wiped_indices]=0.0
        # probs=probs/probs.sum(dim=-1,keepdim=True)
        sorted_probs[sorted_mask]=0.0
        sorted_probs=sorted_probs/sorted_probs.sum(dim=-1,keepdim=True)
        probs=torch.zeros_like(probs).scatter_(-1,sorted_indices,sorted_probs)
        



        # 3e. Sample one token
        #   next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)
        # raise NotImplementedError
        next_token=torch.multinomial(probs,num_samples=1)
        # 3f. Append to sequence
        #   input_ids = torch.cat([input_ids, next_token], dim=-1)
        #   generated_ids.append(next_token.item())
        # raise NotImplementedError
        input_ids=torch.concat((input_ids,next_token),dim=-1)
        generated_ids.append(next_token.item())
        # 3g. Stop if EOS
        #   if eos_token_id is not None and next_token.item() == eos_token_id:
        #       break
        if eos_token_id is not None and next_token.item()==eos_token_id:
            break

        # raise NotImplementedError

    # Step 4: decode back to string
    return tokenizer.decode(generated_ids)
    #   return tokenizer.decode(generated_ids)
    # raise NotImplementedError


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]],
                special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        self.vocab_reverse={vocab[key]:key for key in vocab}
        self.merges_index={tuple(merges[i]): i for i in range(len(merges))}
    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str,
                    special_tokens: list[str] | None = None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)
    def decode(self,token):
        byte_list=bytes()
        for token_i in token:
            byte_list+=self.vocab[token_i]
        final_string=byte_list.decode("utf-8", errors="replace")
        return final_string
    def encode(self,string):
        pretoken_list=self.pretokenization_w_string(string)
        token_ids=[]
        for pretoken_tuple in  pretoken_list:
            if isinstance(pretoken_tuple, str) and pretoken_tuple in self.special_tokens:
                token_ids.append(self.vocab_reverse[pretoken_tuple.encode("utf-8")])
            else:
                merged_pair=self.merge_pair(pretoken_tuple)
                for merged in  merged_pair:
                    token_id=self.vocab_reverse[merged]
                    token_ids.append(token_id)
        return token_ids
    def encode_iterable(self,iterable):
        for chunk in iterable:
            yield from self.encode(chunk)

    def pretokenization_w_string(self,string):
        pretoken_list=[]
        special_tokens=self.special_tokens
        if special_tokens:
            split_pat="("+"|".join(re.escape(t) for t in sorted(special_tokens,key=len,reverse=True))+")"
            pieces=re.split(split_pat,string)
        else:
            pieces=[string]
        for piece in pieces:
            if piece in special_tokens:
                pretoken_list.append(piece)
                continue
            words=re.findall(PAT, piece)
            for word in words:
                pretoken_tuple=tuple(bytes([i])for i in word.encode("utf-8"))
                pretoken_list.append(pretoken_tuple)
        return pretoken_list

    def merge_pair(self,pretoken_tuple):
        merge_id,min_pair= self.get_min_merge(pretoken_tuple)
        while min_pair:
            pretoken_tuple=self.update_pretoekn_with_merge(pretoken_tuple,min_pair)
            merge_id,min_pair= self.get_min_merge(pretoken_tuple)
        return pretoken_tuple

    def get_min_merge(self,pretoken_tuple):
        merges_index=self.merges_index
        ind=0
        min_ind=math.inf
        min_pair=tuple()
        while ind<len(pretoken_tuple)-1:
            new_pair=tuple([pretoken_tuple[ind],pretoken_tuple[ind+1]])
            if new_pair in merges_index:
                if merges_index[new_pair]<min_ind:
                    min_ind=merges_index[new_pair]
                    min_pair=new_pair
            ind+=1
        return min_ind,min_pair

    def update_pretoekn_with_merge(self,pretoken_tuple,min_pair):
        ind=0
        pretoken_tuple_new=[]
        new_merged_token=min_pair[0]+min_pair[1]
        while ind<len(pretoken_tuple):
            if ind<len(pretoken_tuple)-1 and pretoken_tuple[ind]==min_pair[0] and pretoken_tuple[ind+1]==min_pair[1]:
                pretoken_tuple_new.append(new_merged_token)
                ind+=1
            else:
                pretoken_tuple_new.append(pretoken_tuple[ind])
            ind+=1
        return tuple(pretoken_tuple_new)

