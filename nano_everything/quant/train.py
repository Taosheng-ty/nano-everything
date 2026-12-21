"""Quantize, evaluate, QAT-finetune and play with quantized base models (modules/16_quant/README.md).

    # write the released checkpoints: int8, int4-g128 GPTQ, int4-g128 AWQ, W8A8 SmoothQuant
    python -m nano_everything.quant.train quantize --model tinystories --release
    python -m nano_everything.quant.train quantize --model owt --format int4-g128 --method gptq

    # the (format, method) sweep: val loss, perplexity, bytes, decode tok/s, greedy agreement
    python -m nano_everything.quant.train eval --model tinystories
    python -m nano_everything.quant.train kv --model tinystories        # KV-cache formats, loss by position
    python -m nano_everything.quant.train qat --steps 400                # STE fine-tune from the GPTQ model
    python -m nano_everything.quant.train qat --steps 400 --lora 16      # QLoRA: frozen int4 base + adapters
    python -m nano_everything.quant.train bench                          # W4A16 kernel vs fp16 GEMV
    python -m nano_everything.quant.train outliers                       # the activation-outlier figure
    python -m nano_everything.quant.train report                         # modules/16_quant/results.md from the JSONs

    # generate with a quantized model next to the fp16 one, differing tokens highlighted (CPU is fine)
    python -m nano_everything.quant.train play --format int4-g128 --method gptq --prompt "Once upon a time"

Models: ``tinystories`` (``data/base/ckpt/tinystories.pt``, 10k BPE) and ``owt``
(``data/base/ckpt/owt.pt``, 32k BPE). Calibration / evaluation ids come from
``data/dlm/tinystories_{train,valid}_ids.npy`` and ``data/base/owt_{train,valid}_ids.npy``
(``results/`` in the repo is the fallback for OWT). Quantized checkpoints go to
``data/quant/ckpt/<model>_<tag>.pt``; result JSONs to ``data/quant/results/``; figures to
``modules/16_quant/results/``. ``--impl skeleton`` runs your implementation.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nano_everything.core.modules import AdamW, Tokenizer, TransformerLM, cross_entropy, get_batch, gradient_clipping, lr_cosine_schedule
from nano_everything.core.paths import REPO_ROOT, TOKENIZER_MERGES, TOKENIZER_VOCAB, ckpt_path, data_dir, require_ckpt, require_file, set_threads

EOS = "<|endoftext|>"
SPECS = {
    "tinystories": dict(ckpt="tinystories.pt", vocab=TOKENIZER_VOCAB, merges=TOKENIZER_MERGES,
                        cfg=dict(vocab_size=10000, context_length=256, d_model=512, num_layers=4, num_heads=16,
                                 d_ff=1344, rope_theta=10000),
                        train=data_dir("dlm") / "tinystories_train_ids.npy", valid=data_dir("dlm") / "tinystories_valid_ids.npy",
                        how="python -m nano_everything.core.prepare_tinystories"),
    "owt": dict(ckpt="owt.pt", vocab=REPO_ROOT / "results" / "owt_bpe_32k_vocab.pkl",
                merges=REPO_ROOT / "results" / "owt_bpe_32k_merges.pkl",
                cfg=dict(vocab_size=32000, context_length=256, d_model=512, num_layers=4, num_heads=16, d_ff=1344,
                         rope_theta=10000),
                train=data_dir("base") / "owt_train_ids.npy", valid=data_dir("base") / "owt_valid_ids.npy",
                how="tokenize OpenWebText with results/owt_bpe_32k_* (nano_everything/tokenize_data.py) into data/base/"),
}
# the (format, method) grid of the evaluation sweep; "smooth" rows are int8 W8A8, "fp8" rows FP8 W8A8
SWEEP = [("int8", "rtn"), ("int8", "gptq"), ("int8", "awq"),
         ("int4-g128", "rtn"), ("int4-g128", "gptq"), ("int4-g128", "awq"),
         ("int4-g32", "rtn"), ("int4-g32", "gptq"), ("int4-g32", "awq"),
         ("mxfp4", "rtn"), ("mxfp4", "gptq"), ("nvfp4", "rtn"), ("nvfp4", "gptq"),
         ("nf4-g64", "rtn"), ("fp8", "rtn"),
         ("fp8-w8a8", "fp8"), ("fp8-w8a8-pertensor", "fp8"),
         ("w8a8", "smooth"), ("w8a8-pertensor", "smooth"), ("w8a8-pertensor-nosmooth", "smooth")]
RELEASE = [("int8", "rtn"), ("int4-g128", "gptq"), ("int4-g128", "awq"), ("fp8-w8a8", "fp8"), ("w8a8", "smooth")]

PROMPTS = {
    "tinystories": [
        "Once upon a time", "Once upon a time, there was a little girl named", "Tom had a big red ball.",
        "The dog ran into the", "Lily looked up at the sky and saw", "The cat was hungry, so",
        "One day, a little boy named Tim found a shiny key under his bed. He",
        "Mia and her mom went to the park. It was a sunny day, and Mia wanted to",
        "Sam was scared of the dark. Every night, his dad would", "The little bird could not fly yet. Its mom said,",
        "Ben wanted to bake a cake for his sister's birthday, but he did not have any",
        "Anna loved her grandma very much. One summer day, Anna", "It was snowing outside. Max put on his warm coat and",
        "A big bear lived in a cave near the river.", "The frog jumped into the pond and",
        "Mom said, \"Do not touch the hot stove,\" but Tim", "Every night, the old owl sat on the tree and",
        "Sara and her brother built a tall tower with blocks.", "The little fish was lost in the big sea.",
        "Jack wanted to ride his new bike, but it was raining.", "A tiny mouse found a big piece of cheese in the kitchen.",
        "The sun went down and the stars came out. Emma", "Bob the bunny loved to hop in the tall grass.",
        "Lucy had a magic pencil. Whatever she drew", "The robot was sad because", "Dad took Leo to the zoo. Leo saw",
        "Kim planted a seed in the garden and waited.", "There was a tiny dragon who could not breathe fire.",
        "Nina found a lost puppy on her way home.", "Two friends, Pip and Zoe, wanted to build a boat.",
        "Grandpa told Ella a story about the moon.", "The train went up the hill, slowly, slowly, until",
    ],
    "owt": [
        "The history of the city begins", "In a statement released on Tuesday, the company said",
        "Scientists have discovered a new species of", "The best way to learn a programming language is",
        "According to the report, the economy", "The recipe calls for two cups of flour and",
        "When the war ended in 1945,", "The senator told reporters that", "Climate change is expected to",
        "The team won the championship after", "Researchers at the university published a study showing",
        "The film, directed by", "A spokesperson for the police department said", "The new smartphone features",
        "In the 19th century, the railway", "Doctors recommend that patients", "The museum's collection includes",
        "Stock markets fell sharply on Monday as", "The book tells the story of", "Astronomers observed",
        "The mayor announced a plan to", "Last year, the festival attracted", "The study, published in the journal",
        "Critics have praised the album for", "The software update fixes", "Engineers designed the bridge to",
        "The recipe is simple: first,", "In an interview with the BBC, the author", "The company's quarterly earnings",
        "Archaeologists have uncovered", "The court ruled that", "Fans gathered outside the stadium to",
    ],
}


class _HelpFormatter(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    """Keep the docstring's layout and append every flag's default."""


# --------------------------------------------------------------------------- loading
def impl(name: str):
    return importlib.import_module(f"nano_everything.quant.{name}")


def device_of(args) -> str:
    want = getattr(args, "device", None)
    if want:
        return want
    return "cuda" if torch.cuda.is_available() else "cpu"


def ref_dtype(device: str) -> torch.dtype:
    """The 'full precision' reference: fp16 on a GPU, fp32 on CPU (where half matmuls are slow)."""
    return torch.float16 if device == "cuda" else torch.float32


def load_base(model_name: str, device: str, dtype: torch.dtype | None = None, ckpt: str | None = None) -> TransformerLM:
    spec = SPECS[model_name]
    path = require_ckpt("base", spec["ckpt"], ckpt)
    model = TransformerLM(**spec["cfg"])
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    return model.to(device=device, dtype=dtype or ref_dtype(device)).eval()


def load_tokenizer(model_name: str) -> Tokenizer:
    spec = SPECS[model_name]
    return Tokenizer.from_files(str(spec["vocab"]), str(spec["merges"]), special_tokens=[EOS])


def load_ids(model_name: str, split: str) -> np.ndarray:
    spec = SPECS[model_name]
    p = Path(spec[split])
    if not p.exists() and model_name == "owt":
        alt = REPO_ROOT / "results" / p.name
        if alt.exists():
            p = alt
    require_file(p, f"{model_name} {split} token ids", spec["how"])
    return np.load(p, mmap_mode="r")


def calib_ids(model_name: str, Q, n: int, length: int, seed: int = 0) -> torch.Tensor:
    try:
        ids = load_ids(model_name, "train")
    except SystemExit:
        # no train ids: calibrate on the first half of the validation ids, evaluate on the second
        ids = load_ids(model_name, "valid")
        ids = ids[: len(ids) // 2]
    return Q.calibration_batches(ids, n, length, seed)


def eval_ids(model_name: str) -> np.ndarray:
    ids = load_ids(model_name, "valid")
    try:
        load_ids(model_name, "train")
        return ids
    except SystemExit:
        return ids[len(ids) // 2:]


def results_dir() -> Path:
    p = data_dir("quant") / "results"
    p.mkdir(parents=True, exist_ok=True)
    return p


FIG_DIR = REPO_ROOT / "modules" / "16_quant" / "results"


def recipe_for(Q, fmt_name: str, method: str, use_kernel: bool = False):
    """``(format, method)`` → ``QuantRecipe``; the ``w8a8*`` pseudo-formats select SmoothQuant variants,
    ``fp8-w8a8[-pertensor]`` the FP8 W8A8 variants (per-channel weight + per-token activation scales, or both per-tensor)."""
    if method == "fp8":
        pt = "pertensor" in fmt_name
        return Q.QuantRecipe(fmt=Q.parse_format("fp8"), method="fp8", weight_scale="per_tensor" if pt else "per_channel",
                             act_quant="per_tensor" if pt else "per_token")
    if method == "smooth":
        act = "per_tensor" if "pertensor" in fmt_name else "per_token"
        alpha = 0.0 if "nosmooth" in fmt_name else 0.5
        return Q.QuantRecipe(fmt=Q.parse_format("int8"), method="smooth", act_quant=act, smooth_alpha=alpha)
    return Q.QuantRecipe(fmt=Q.parse_format(fmt_name), method=method, use_kernel=use_kernel)


def tag_for(fmt_name: str, method: str) -> str:
    if method == "fp8":
        return {"fp8-w8a8": "fp8_w8a8", "fp8-w8a8-pertensor": "fp8_w8a8_pertensor"}[fmt_name]
    if method == "smooth":
        return {"w8a8": "w8a8_smooth", "w8a8-pertensor": "w8a8_smooth_pertensor",
                "w8a8-pertensor-nosmooth": "w8a8_pertensor_nosmooth"}[fmt_name]
    if method == "rtn":
        return fmt_name.replace("-", "")
    return f"{fmt_name.replace('-', '')}_{method}"


def default_ckpt(model_name: str, fmt_name: str, method: str) -> Path:
    return ckpt_path("quant", f"{model_name}_{tag_for(fmt_name, method)}.pt")


def quantize_one(Q, model_name: str, fmt_name: str, method: str, device: str, n_calib: int, log=print, use_kernel=False):
    """Fresh copy of the base model → quantized in place. Returns ``(model, layout, meta)``."""
    base = load_base(model_name, device)
    recipe = recipe_for(Q, fmt_name, method, use_kernel=use_kernel)
    recipe.n_calib = n_calib
    calib = None if method in ("rtn", "fp8") else calib_ids(model_name, Q, n_calib, recipe.calib_len)
    t0 = time.perf_counter()
    layout = Q.quantize_model(base, recipe, calib, log=log)
    meta = dict(config=SPECS[model_name]["cfg"], model=model_name, format=fmt_name, method=method,
                tag=tag_for(fmt_name, method), head_fmt=recipe.head_fmt.name, embed_int8=recipe.embed_int8,
                act_quant=recipe.act_quant if method == "smooth" else None, smooth_alpha=recipe.smooth_alpha,
                n_calib=0 if calib is None else int(calib.shape[0]), calib_len=recipe.calib_len,
                quantize_seconds=round(time.perf_counter() - t0, 1), model_bytes=Q.model_bytes(base),
                block_bytes=Q.block_linear_bytes(base))
    return base, layout, meta


# --------------------------------------------------------------------------- measurements
@torch.no_grad()
def decode_tok_s(model, tok, device: str, max_new: int = 128, prompt: str = "Once upon a time", use_engine: bool = True,
                 graphs: bool = False) -> float:
    """Batch-1 greedy decode throughput. On a GPU: through Module 1's engine (paged KV, Triton
    attention, no speculation); elsewhere: the plain full-context loop."""
    ids = tok.encode(prompt)
    if device == "cuda" and use_engine:
        try:
            E = importlib.import_module("nano_everything.engine.reference")
        except Exception:
            E = None
        if E is not None:
            cfg = E.EngineConfig(block_size=16, num_blocks=128, max_num_seqs=2, max_tokens_per_step=512,
                                 enable_prefix_caching=False, attn_backend="triton" if E.HAS_TRITON else "naive",
                                 ngram_speculative=0, seed=0, use_cuda_graphs=graphs and E.HAS_TRITON,
                                 cuda_graph_batch_sizes=(1,))
            eng = E.LLMEngine(model, cfg)
            eng.generate([ids], E.SamplingParams(temperature=0.0, max_new_tokens=4))
            torch.cuda.synchronize()
            best = 0.0
            for _ in range(2):
                t0 = time.perf_counter()
                out = eng.generate([ids], E.SamplingParams(temperature=0.0, max_new_tokens=max_new))[0]
                torch.cuda.synchronize()
                best = max(best, len(out) / (time.perf_counter() - t0))
            return best
    Q = impl("reference")
    Q.greedy_generate(model, ids, 4)
    t0 = time.perf_counter()
    out = Q.greedy_generate(model, ids, max_new)
    return len(out) / (time.perf_counter() - t0)


@torch.no_grad()
def greedy_agreement(Q, ref_model, model, tok, model_name: str, max_new: int = 32, n_prompts: int | None = None) -> dict:
    prompts = PROMPTS[model_name][:n_prompts] if n_prompts else PROMPTS[model_name]
    eos = tok.encode(EOS)[0]
    same, prefix, texts = 0, [], []
    for p in prompts:
        ids = tok.encode(p)
        a = Q.greedy_generate(ref_model, ids, max_new, eos)
        b = Q.greedy_generate(model, ids, max_new, eos)
        ok, n = Q.agreement(a, b)
        same += ok
        prefix.append(n / max(1, len(a)))
        texts.append((p, tok.decode(a), tok.decode(b), n))
    return dict(identical=same / len(prompts), mean_prefix=float(np.mean(prefix)), n=len(prompts), max_new=max_new, texts=texts)


def perplexity(loss: float) -> float:
    return math.exp(loss)


# --------------------------------------------------------------------------- subcommands
def cmd_quantize(args):
    Q = impl(args.impl)
    device = device_of(args)
    set_threads()
    todo = RELEASE if args.release else [(args.format, args.method)]
    out_dir = ckpt_path("quant", "x").parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt_name, method in todo:
        print(f"== {args.model} {fmt_name} {method}")
        model, layout, meta = quantize_one(Q, args.model, fmt_name, method, device, args.n_calib)
        if args.eval:
            val = eval_ids(args.model)
            meta["val_loss"] = Q.fixed_val_loss(model, val, device, n_batches=args.n_batches)
            print(f"   val loss {meta['val_loss']:.4f}")
        path = Path(args.out) if args.out and not args.release else default_ckpt(args.model, fmt_name, method)
        Q.save_quantized(model, layout, meta, path)
        print(f"   wrote {path}  ({meta['model_bytes'] / 1e6:.1f} MB of tensors, {meta['quantize_seconds']}s)")


def speeds(model, tok, device: str, enabled: bool) -> tuple[float, float]:
    """(eager tok/s, CUDA-graph tok/s) through Module 1's engine; NaN when speed is disabled or there is no GPU."""
    if not enabled:
        return float("nan"), float("nan")
    eager = decode_tok_s(model, tok, device)
    if device != "cuda":
        return eager, float("nan")
    try:
        graph = decode_tok_s(model, tok, device, graphs=True)
    except RuntimeError as e:  # a format whose forward cannot be captured; keep the sweep going
        print(f"   (CUDA-graph capture failed: {str(e).splitlines()[0][:100]})")
        graph = float("nan")
    return eager, graph


def cmd_eval(args):
    Q = impl(args.impl)
    device = device_of(args)
    set_threads()
    tok = load_tokenizer(args.model)
    val = eval_ids(args.model)
    ref = load_base(args.model, device)
    rows = []
    t0 = time.perf_counter()
    base_loss = Q.fixed_val_loss(ref, val, device, n_batches=args.n_batches)
    fp32 = load_base(args.model, device, dtype=torch.float32)
    fp32_loss = Q.fixed_val_loss(fp32, val, device, n_batches=args.n_batches)
    del fp32
    ref_tps, ref_tps_g = speeds(ref, tok, device, not args.no_speed)
    rows.append(dict(format="fp16" if device == "cuda" else "fp32", method="-", val_loss=base_loss, ppl=perplexity(base_loss),
                     delta=0.0, model_mb=Q.model_bytes(ref) / 1e6, block_mb=Q.block_linear_bytes(ref) / 1e6,
                     bytes_per_token=Q.weight_bytes_per_token(ref), tok_s=ref_tps, tok_s_graph=ref_tps_g, identical=1.0, mean_prefix=1.0,
                     fp32_loss=fp32_loss))
    print(f"{rows[0]['format']:28s} loss {base_loss:.4f}  ppl {rows[0]['ppl']:.2f}  {rows[0]['model_mb']:.1f} MB  "
          f"{ref_tps:.0f} / {ref_tps_g:.0f} tok/s (eager / CUDA graphs)  (fp32 loss {fp32_loss:.4f})")
    sweep = [(f, m) for f, m in SWEEP if (not args.formats or f in args.formats) and (not args.methods or m in args.methods)]
    for fmt_name, method in sweep:
        model, layout, meta = quantize_one(Q, args.model, fmt_name, method, device, args.n_calib, log=None,
                                           use_kernel=fmt_name.startswith("int4"))
        loss = Q.fixed_val_loss(model, val, device, n_batches=args.n_batches)
        agree = greedy_agreement(Q, ref, model, tok, args.model, n_prompts=args.n_prompts)
        tps, tps_g = speeds(model, tok, device, not args.no_speed)
        row = dict(format=fmt_name, method=method, val_loss=loss, ppl=perplexity(loss), delta=loss - base_loss,
                   model_mb=meta["model_bytes"] / 1e6, block_mb=meta["block_bytes"] / 1e6,
                   bytes_per_token=Q.weight_bytes_per_token(model), tok_s=tps, tok_s_graph=tps_g, identical=agree["identical"],
                   mean_prefix=agree["mean_prefix"], quantize_seconds=meta["quantize_seconds"],
                   worst=sorted(agree["texts"], key=lambda t: t[3])[:3])
        rows.append(row)
        print(f"{fmt_name:14s} {method:6s} loss {loss:.4f} (Δ {loss - base_loss:+.4f})  ppl {row['ppl']:.2f}  "
              f"{row['model_mb']:.1f} MB  {tps:.0f} / {tps_g:.0f} tok/s  identical {agree['identical']:.2f}  prefix {agree['mean_prefix']:.2f}", flush=True)
        del model
    # QAT / QLoRA checkpoints written by `qat`, if present
    for tag in ("int4g128_qat", "int4g128_qlora"):
        p = ckpt_path("quant", f"{args.model}_{tag}.pt")
        if p.exists():
            model, meta = Q.load_quantized(p, device, dtype=ref_dtype(device), use_kernel=True)
            loss = Q.fixed_val_loss(model, val, device, n_batches=args.n_batches)
            agree = greedy_agreement(Q, ref, model, tok, args.model, n_prompts=args.n_prompts)
            tps, tps_g = speeds(model, tok, device, not args.no_speed)
            rows.append(dict(format="int4-g128", method=tag.split("_")[-1], val_loss=loss, ppl=perplexity(loss), delta=loss - base_loss,
                             model_mb=Q.model_bytes(model) / 1e6, block_mb=Q.block_linear_bytes(model) / 1e6,
                             bytes_per_token=Q.weight_bytes_per_token(model), tok_s=tps, tok_s_graph=tps_g, identical=agree["identical"],
                             mean_prefix=agree["mean_prefix"], worst=sorted(agree["texts"], key=lambda t: t[3])[:3]))
            print(f"{'int4-g128':14s} {tag.split('_')[-1]:6s} loss {loss:.4f} (Δ {loss - base_loss:+.4f})  {tps:.0f} / {tps_g:.0f} tok/s  identical {agree['identical']:.2f}")
    out = results_dir() / f"eval_{args.model}.json"
    out.write_text(json.dumps(dict(model=args.model, device=device, gpu=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                                   n_batches=args.n_batches, n_calib=args.n_calib, rows=rows,
                                   seconds=round(time.perf_counter() - t0)), indent=1))
    print(f"wrote {out}")


def cmd_kv(args):
    Q = impl(args.impl)
    device = device_of(args)
    set_threads()
    val = eval_ids(args.model)
    ref = load_base(args.model, device)
    rows = []
    for name in ["none", "int8", "fp8", "fp8-e5m2", "int4", "k-int4", "v-int4"]:
        if name == "none":
            kv, k = None, None
        elif name.startswith("k-"):
            kv, k = None, Q.parse_format(name[2:])
        elif name.startswith("v-"):
            kv, k = Q.parse_format(name[2:]), Q.parse_format("fp16")
        else:
            kv, k = Q.parse_format(name), None

        def fwd(m, x, kv=kv, k=k):
            return Q.forward_with_kv_quant(m, x, kv, k_fmt=k)
        loss = Q.fixed_val_loss(ref, val, device, n_batches=args.n_batches, forward=fwd)
        pos = Q.loss_by_position(ref, val, device, n_batches=args.n_batches // 2, forward=fwd)
        bytes_per_tok = {"none": 2, "int8": 1, "fp8": 1, "fp8-e5m2": 1, "int4": 0.5, "k-int4": 1.25, "v-int4": 1.25}[name]
        rows.append(dict(kv=name, val_loss=loss, by_position=pos.tolist(), kv_bytes_per_elem=bytes_per_tok))
        print(f"kv {name:9s} loss {loss:.4f}  (positions 0-31: {pos[:32].mean():.4f}, 224-255: {pos[224:].mean():.4f})", flush=True)
    for r in rows:
        r["delta"] = r["val_loss"] - rows[0]["val_loss"]
    out = results_dir() / f"kv_{args.model}.json"
    out.write_text(json.dumps(dict(model=args.model, rows=rows), indent=1))
    print(f"wrote {out}")
    plot_kv(args.model)


def cmd_qat(args):
    """STE fine-tuning of the block weights at int4-g128, starting from the GPTQ model."""
    Q = impl(args.impl)
    device = device_of(args)
    set_threads()
    torch.manual_seed(args.seed)
    train = load_ids(args.model, "train")
    val = eval_ids(args.model)
    fmt = Q.parse_format(args.format)
    base = load_base(args.model, device, dtype=torch.float32)
    base_loss = Q.fixed_val_loss(base, val, device, n_batches=args.n_batches)
    ptq_path = default_ckpt(args.model, args.format, "gptq")
    if ptq_path.exists():
        ptq, _ = Q.load_quantized(ptq_path, device, dtype=torch.float32)
    else:
        ptq, _, _ = quantize_one(Q, args.model, args.format, "gptq", device, 128, log=None)
        ptq = ptq.float()
    ptq_loss = Q.fixed_val_loss(ptq, val, device, n_batches=args.n_batches)
    rtn = copy.deepcopy(base)
    Q.quantize_model(rtn, Q.QuantRecipe(fmt=fmt, method="rtn"), None, log=None)
    rtn_loss = Q.fixed_val_loss(rtn, val, device, n_batches=args.n_batches)
    del rtn
    print(f"fp32 {base_loss:.4f}   RTN {rtn_loss:.4f}   GPTQ {ptq_loss:.4f}   ({args.format})")

    def finetune(model, label, lr, steps):
        params = [p for p in model.parameters() if p.requires_grad]
        opt = AdamW(params, lr=lr, weight_decay=args.weight_decay)
        hist = []
        model.train()
        t0 = time.perf_counter()
        for step in range(steps + 1):
            if step % args.eval_every == 0 or step == steps:
                model.eval()
                vl = Q.fixed_val_loss(model, val, device, n_batches=args.n_batches)
                hist.append((step, vl))
                print(f"  {label:10s} step {step:4d}  val {vl:.4f}  {time.perf_counter() - t0:.0f}s", flush=True)
                model.train()
                if step == steps:
                    break
            cur_lr = lr_cosine_schedule(step, lr, lr / 10, args.warmup, steps)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            x, y = get_batch(train, args.batch_size, SPECS[args.model]["cfg"]["context_length"], device)
            logits = model(x)
            loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            opt.zero_grad()
            loss.backward()
            gradient_clipping(params, 1.0)
            opt.step()
        model.eval()
        return hist, time.perf_counter() - t0

    runs = {}
    if args.lora:
        model = copy.deepcopy(ptq)
        for p in model.parameters():
            p.requires_grad_(False)
        Q.add_lora(model, r=args.lora, alpha=2.0 * args.lora)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"QLoRA r={args.lora}: {n_train:,} trainable adapter parameters on a frozen {args.format} base")
        hist, secs = finetune(model, "qlora", args.lora_lr, args.steps)
        runs["qlora"] = dict(hist=hist, seconds=secs, trainable=n_train)
        layout = Q.export_qat(model)
        meta = dict(config=SPECS[args.model]["cfg"], model=args.model, format=args.format, method="qlora", tag="int4g128_qlora",
                    lora_r=args.lora, steps=args.steps, lr=args.lora_lr, val_loss=hist[-1][1])
        path = ckpt_path("quant", f"{args.model}_int4g128_qlora.pt")
        Q.save_quantized(model, layout, meta, path)
        print(f"wrote {path}")
    else:
        # control: the fp32 model gets the same extra steps (so the QAT gain is not just 'more training')
        ctrl = copy.deepcopy(base)
        hist_c, secs_c = finetune(ctrl, "fp32+steps", args.lr, args.steps)
        runs["fp32_control"] = dict(hist=hist_c, seconds=secs_c)
        ctrl_q = ctrl
        Q.quantize_model(ctrl_q, Q.QuantRecipe(fmt=fmt, method="rtn"), None, log=None)
        runs["fp32_control_then_rtn"] = Q.fixed_val_loss(ctrl_q, val, device, n_batches=args.n_batches)
        del ctrl_q
        model = copy.deepcopy(base)
        Q.prepare_qat(model, fmt, init_from=ptq)
        hist, secs = finetune(model, "qat", args.lr, args.steps)
        runs["qat"] = dict(hist=hist, seconds=secs)
        # export: block weights exactly as the fake-quant forward saw them; head / embeddings int8 like the PTQ models
        layout = Q.export_qat(model)
        head_layout = Q.quantize_model(model, Q.QuantRecipe(fmt=Q.parse_format("fp16"), method="rtn",
                                                           head_fmt=Q.parse_format("int8")), None, log=None)
        layout.update(head_layout)
        model = model.to(ref_dtype(device))
        final = Q.fixed_val_loss(model, val, device, n_batches=args.n_batches)
        print(f"exported QAT model ({ref_dtype(device)}, int8 head/embeddings): val {final:.4f}")
        meta = dict(config=SPECS[args.model]["cfg"], model=args.model, format=args.format, method="qat", tag="int4g128_qat",
                    steps=args.steps, lr=args.lr, val_loss=final, init="gptq")
        path = ckpt_path("quant", f"{args.model}_int4g128_qat.pt")
        Q.save_quantized(model, layout, meta, path)
        print(f"wrote {path}")
        runs["qat_exported"] = final
    out = results_dir() / f"qat_{args.model}{'_lora' if args.lora else ''}.json"
    out.write_text(json.dumps(dict(model=args.model, format=args.format, base_loss=base_loss, ptq_loss=ptq_loss, rtn_loss=rtn_loss,
                                   steps=args.steps, lr=args.lr, batch_size=args.batch_size, runs=runs), indent=1))
    print(f"wrote {out}")
    if not args.lora:
        plot_qat(args.model)


def graph_time_us(fn, iters: int = 20) -> float:
    """Device time per call: capture ``iters`` calls in one CUDA graph and time its replay with
    events. This removes the host-side launch cost (about 20 µs for a cuBLAS call through
    PyTorch, 60-80 µs for a Triton launch plus the split-K reduction), which is what a serving
    engine removes with CUDA graphs (Module 1, §10)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(5):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / (5 * iters) * 1e3


def wall_time_us(fn, iters: int = 50) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def cmd_bench(args):
    """W4A16 GEMV: fp16 cuBLAS vs int4 dequant+matmul vs the Triton kernels, device time under
    CUDA graphs (plus eager wall time for M = 1, to show the launch floor)."""
    Q = impl(args.impl)
    if not (torch.cuda.is_available() and Q.HAS_TRITON):
        raise SystemExit("bench needs a GPU with Triton")
    device = "cuda"
    fmt = Q.parse_format("int4-g128")
    rows = []
    for n in args.sizes:
        W = torch.randn(n, n, device=device) * 0.02
        W16 = W.half()
        qt = Q.quantize_tensor(W, fmt)
        for M in args.batch_rows:
            x = torch.randn(M, n, device=device).half()
            t_fp16 = graph_time_us(lambda: x @ W16.T)
            t_dq = graph_time_us(lambda: x @ qt.dequantize().half().T)
            t_k = graph_time_us(lambda: Q.w4a16_linear(x, qt.codes, qt.scale, qt.zero, 128, n))
            w_fp16 = wall_time_us(lambda: x @ W16.T)
            w_k = wall_time_us(lambda: Q.w4a16_linear(x, qt.codes, qt.scale, qt.zero, 128, n))
            err = (Q.w4a16_linear(x, qt.codes, qt.scale, qt.zero, 128, n).float() - x.float() @ qt.dequantize().T).abs().max().item()
            fp16_bytes = n * n * 2
            q_bytes = qt.nbytes()
            rows.append(dict(n=n, M=M, fp16_us=t_fp16, dequant_us=t_dq, kernel_us=t_k, fp16_wall_us=w_fp16, kernel_wall_us=w_k,
                             fp16_gbs=fp16_bytes / t_fp16 / 1e3, kernel_gbs=q_bytes / t_k / 1e3, fp16_bytes=fp16_bytes, q_bytes=q_bytes, max_err=err))
            print(f"n={n:5d} M={M:2d}  device: fp16 {t_fp16:6.1f} µs ({fp16_bytes / t_fp16 / 1e3:5.0f} GB/s)  dequant+matmul {t_dq:7.1f} µs  "
                  f"W4A16 {t_k:6.1f} µs ({q_bytes / t_k / 1e3:4.0f} GB/s of int4, {t_fp16 / t_k:.2f}x)   eager wall: fp16 {w_fp16:5.1f} µs  W4A16 {w_k:5.1f} µs   maxerr {err:.3f}", flush=True)
    out = results_dir() / "bench_kernel.json"
    out.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), rows=rows), indent=1))
    print(f"wrote {out}")
    plot_bench()


@torch.no_grad()
def cmd_outliers(args):
    """Per-channel activation magnitudes at the input of every Linear of one block, before and
    after SmoothQuant scaling: the figure behind §6."""
    Q = impl(args.impl)
    device = device_of(args)
    set_threads()
    model = load_base(args.model, device)
    calib = calib_ids(args.model, Q, 32, 256)
    layer = args.layer
    groups = Q.scale_groups(model, layer)
    mods = {n: lin for g in groups for n, lin in g.linears.items()}
    with Q.Calibrator(mods, n_sample=0) as cal:
        for i in range(0, len(calib), 16):
            model(calib[i:i + 16].to(device))
    before = {n: st.act_absmax.cpu() for n, st in cal.stats.items()}
    wmax_before = {n: lin.weight.detach().float().abs().amax(0).cpu() for n, lin in mods.items()}
    for grp in groups:
        first = next(iter(grp.linears))
        s = Q.smooth_scale(cal.stats[first].act_absmax, [lin.weight for lin in grp.linears.values()], 0.5)
        Q.fold_scales(grp, s)
    with Q.Calibrator(mods, n_sample=0) as cal2:
        for i in range(0, len(calib), 16):
            model(calib[i:i + 16].to(device))
    after = {n: st.act_absmax.cpu() for n, st in cal2.stats.items()}
    wmax_after = {n: lin.weight.detach().float().abs().amax(0).cpu() for n, lin in mods.items()}
    out = results_dir() / f"outliers_{args.model}.json"
    out.write_text(json.dumps(dict(model=args.model, layer=layer,
                                   before={n: v.tolist() for n, v in before.items()}, after={n: v.tolist() for n, v in after.items()},
                                   wmax_before={n: v.tolist() for n, v in wmax_before.items()},
                                   wmax_after={n: v.tolist() for n, v in wmax_after.items()}), indent=0))
    for n in before:
        b, a = before[n], after[n]
        print(f"{n:28s} act max/median before {b.max() / b.median():7.1f}  after {a.max() / a.median():6.1f}   "
              f"weight max/median before {wmax_before[n].max() / wmax_before[n].median():5.1f} after {wmax_after[n].max() / wmax_after[n].median():5.1f}")
    print(f"wrote {out}")
    plot_outliers(args.model)


# --------------------------------------------------------------------------- figures + report
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    return plt


COLORS = {"rtn": "#9aa0a6", "gptq": "#3fb950", "awq": "#58a6ff", "smooth": "#e6a23c", "qat": "#f778ba", "qlora": "#bc8cff", "fp8": "#d2a8ff"}


def plot_loss_vs_format():
    plt = _plt()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    files = [p for p in (results_dir() / "eval_tinystories.json", results_dir() / "eval_owt.json") if p.exists()]
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(5.2 * len(files), 3.6), squeeze=False)
    order = ["int8", "int4-g32", "int4-g128", "nvfp4", "mxfp4"]
    for ax, f in zip(axes[0], files):
        D = json.loads(f.read_text())
        rows = D["rows"]
        base = rows[0]
        for method in ("rtn", "awq", "gptq"):
            pts = [(order.index(r["format"]), r["delta"]) for r in rows if r["method"] == method and r["format"] in order]
            pts.sort()
            ax.plot([p[0] for p in pts], [max(p[1], 1e-5) for p in pts], "o-", color=COLORS[method], label=method.upper())
        for r in rows:
            if r["method"] in ("qat", "qlora"):
                ax.plot([order.index("int4-g128")], [max(r["delta"], 1e-5)], "*", ms=12, color=COLORS[r["method"]], label=f"int4-g128 {r['method']}")
            if r["format"] == "w8a8":
                ax.axhline(max(r["delta"], 1e-5), color=COLORS["smooth"], ls="--", lw=1, label="int8 W8A8 SmoothQuant")
            if r["format"] == "fp8-w8a8":
                ax.axhline(max(r["delta"], 1e-5), color=COLORS["fp8"], ls=":", lw=1.2, label="FP8 W8A8")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_yscale("log")
        ax.set_ylabel("val loss − fp16 (nats)")
        ax.set_title(f"{D['model']}: base loss {base['val_loss']:.3f}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "loss_vs_format.png")
    plt.close(fig)


def plot_kv(model_name: str):
    plt = _plt()
    f = results_dir() / f"kv_{model_name}.json"
    if not f.exists():
        return
    D = json.loads(f.read_text())
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    base = np.array(D["rows"][0]["by_position"])
    for r in D["rows"][1:]:
        if r["kv"] in ("k-int4", "v-int4"):
            continue
        d = np.array(r["by_position"]) - base
        w = 16
        sm = np.convolve(d, np.ones(w) / w, mode="valid")
        ax.plot(np.arange(len(sm)) + w // 2, sm, label=f"{r['kv']} (Δ {r['delta']:+.4f})")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("position in the 256-token context")
    ax.set_ylabel("NLL − fp16 KV (nats, 16-pos moving avg)")
    ax.set_title(f"{model_name}: KV-cache quantization error vs context position")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"kv_loss_by_position_{model_name}.png")
    plt.close(fig)


def plot_qat(model_name: str):
    plt = _plt()
    f = results_dir() / f"qat_{model_name}.json"
    if not f.exists():
        return
    D = json.loads(f.read_text())
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    h = np.array(D["runs"]["qat"]["hist"])
    ax.plot(h[:, 0], h[:, 1], "o-", color=COLORS["qat"], label="QAT int4-g128 (STE), from GPTQ")
    hc = np.array(D["runs"]["fp32_control"]["hist"])
    ax.plot(hc[:, 0], hc[:, 1], "s--", color="#444", label="fp32, same extra steps (control)")
    fl = f"qat_{model_name}_lora.json"
    if (results_dir() / fl).exists():
        L = json.loads((results_dir() / fl).read_text())
        hl = np.array(L["runs"]["qlora"]["hist"])
        ax.plot(hl[:, 0], hl[:, 1], "^-", color=COLORS["qlora"], label=f"QLoRA ({L['runs']['qlora']['trainable']:,} adapter params) on the frozen GPTQ int4 base")
    ax.axhline(D["base_loss"], color="k", lw=1, label=f"fp32 base {D['base_loss']:.4f}")
    ax.axhline(D["ptq_loss"], color=COLORS["gptq"], lw=1, ls=":", label=f"GPTQ PTQ {D['ptq_loss']:.4f}")
    ax.axhline(D["rtn_loss"], color=COLORS["rtn"], lw=1, ls=":", label=f"RTN PTQ {D['rtn_loss']:.4f}")
    ax.set_xlabel("fine-tuning step")
    ax.set_ylabel("val loss (fixed batches)")
    ax.set_title(f"{model_name}: closing the int4-g128 gap with QAT")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"qat_{model_name}.png")
    plt.close(fig)


def plot_bench():
    plt = _plt()
    f = results_dir() / "bench_kernel.json"
    if not f.exists():
        return
    D = json.loads(f.read_text())
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = [r for r in D["rows"] if r["M"] == 1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    ns = [r["n"] for r in rows]
    axes[0].plot(ns, [r["fp16_us"] for r in rows], "o-", color="#444", label="fp16 torch GEMV")
    axes[0].plot(ns, [r["dequant_us"] for r in rows], "s-", color=COLORS["rtn"], label="int4: dequantize, then fp16 GEMV")
    axes[0].plot(ns, [r["kernel_us"] for r in rows], "^-", color=COLORS["gptq"], label="int4-g128 Triton W4A16 (fused)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("square weight matrix n (batch 1)")
    axes[0].set_ylabel("µs per GEMV (device time, CUDA graph)")
    axes[0].legend(fontsize=7)
    axes[0].set_title(f"decode GEMV time, {D['gpu'].replace('NVIDIA ', '')}")
    axes[1].plot(ns, [r["fp16_gbs"] for r in rows], "o-", color="#444", label="fp16 (bytes read / time)")
    axes[1].plot(ns, [r["kernel_gbs"] for r in rows], "^-", color=COLORS["gptq"], label="W4A16 kernel (int4 bytes read / time)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("n")
    axes[1].set_ylabel("effective GB/s")
    axes[1].set_title("achieved bandwidth: both saturate HBM at large n")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "gemv_bandwidth.png")
    plt.close(fig)


def plot_outliers(model_name: str):
    plt = _plt()
    f = results_dir() / f"outliers_{model_name}.json"
    if not f.exists():
        return
    D = json.loads(f.read_text())
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = [n for n in D["before"] if n.endswith(("q_proj", "output_proj", "w1", "w2"))]
    fig, axes = plt.subplots(2, len(names), figsize=(3.2 * len(names), 4.6), sharey="row")
    for j, n in enumerate(names):
        b, a = np.array(D["before"][n]), np.array(D["after"][n])
        wb, wa = np.array(D["wmax_before"][n]), np.array(D["wmax_after"][n])
        axes[0, j].plot(b, color="#d9534f", lw=0.7, label="before")
        axes[0, j].plot(a, color=COLORS["smooth"], lw=0.7, label="after SmoothQuant (α=0.5)")
        axes[0, j].set_title(n.split(".", 2)[-1], fontsize=8)
        axes[0, j].set_yscale("log")
        axes[1, j].plot(wb, color="#d9534f", lw=0.7)
        axes[1, j].plot(wa, color=COLORS["smooth"], lw=0.7)
        axes[1, j].set_yscale("log")
        axes[1, j].set_xlabel("input channel")
    axes[0, 0].set_ylabel("max |activation| per channel")
    axes[1, 0].set_ylabel("max |weight| per input column")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{model_name}, block {D['layer']}: SmoothQuant moves the outliers from activations into weights", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"activation_outliers_{model_name}.png")
    plt.close(fig)


def cmd_report(args):
    """Assemble modules/16_quant/results.md from the JSON files in data/quant/results/."""
    plot_loss_vs_format()
    for m in ("tinystories", "owt"):
        plot_kv(m)
        plot_qat(m)
        plot_outliers(m)
    plot_bench()
    L = ["# Quantization tutorial: experimental results", ""]
    for m in ("tinystories", "owt"):
        f = results_dir() / f"eval_{m}.json"
        if not f.exists():
            continue
        D = json.loads(f.read_text())
        rows = D["rows"]
        base = rows[0]
        L += [f"## {m}: weight-only PTQ, W8A8, QAT", "",
              f"Fixed validation protocol: {D['n_batches']} seeded batches of 32 × 256 tokens, identical for every row; "
              f"calibration: {D['n_calib']} random 256-token windows of the training ids (GPTQ / AWQ / SmoothQuant). "
              f"Decode tok/s: one request, greedy, 128 new tokens through Module 1's engine (Triton attention, no "
              f"speculation) on one {D['gpu']}, eager and with the engine's CUDA graphs (Module 1, §10). A 4-layer model "
              f"is launch-bound in eager mode (every format pays about the same per-step Python cost, and the Triton launcher "
              f"more than cuBLAS), so the eager column is noise on a shared host; the CUDA-graph column is device time and is the one "
              f"to read. Even there the model is far too small to be bandwidth-bound (see the kernel benchmark below). 'identical' is "
              f"the share of 32 prompts whose 32 greedy tokens equal the fp16 model's; 'prefix' is the mean fraction of "
              f"those tokens before the first divergence. The fp32 model scores {base['fp32_loss']:.4f}.", "",
              "| format | method | val loss | Δ vs fp16 | ppl | model MB | block-weight MB | bytes / token | tok/s eager | tok/s CUDA graphs | identical | prefix |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['format']} | {r['method']} | {r['val_loss']:.4f} | {r['delta']:+.4f} | {r['ppl']:.2f} | {r['model_mb']:.1f} | "
                     f"{r['block_mb']:.1f} | {r['bytes_per_token'] / 1e6:.1f} MB | {r['tok_s']:.0f} | {r.get('tok_s_graph', float('nan')):.0f} | "
                     f"{r['identical']:.2f} | {r['mean_prefix']:.2f} |")
        L.append("")
        worst = [(r, t) for r in rows[1:] for t in r.get("worst", [])[:1] if r["format"] in ("int4-g128", "mxfp4", "w8a8-pertensor-nosmooth") and r["method"] in ("gptq", "rtn", "smooth")]
        if worst:
            L += ["Worst greedy divergence per selected row (prompt → fp16 continuation | quantized continuation; number = tokens before the first difference):", ""]
            for r, (p, a, b, n) in worst:
                L.append(f"- {r['format']} {r['method']} ({n} tokens agree): “{p}” → {a.strip()[:110]} | {b.strip()[:110]}")
            L.append("")
    L += ["![](quant_results/loss_vs_format.png)", ""]
    for m in ("tinystories", "owt"):
        f = results_dir() / f"kv_{m}.json"
        if not f.exists():
            continue
        D = json.loads(f.read_text())
        L += [f"## {m}: KV-cache quantization", "", "| K/V format | val loss | Δ | KV bytes / element |", "|---|---|---|---|"]
        for r in D["rows"]:
            L.append(f"| {r['kv']} | {r['val_loss']:.4f} | {r['delta']:+.4f} | {r['kv_bytes_per_elem']} |")
        L += ["", f"![](quant_results/kv_loss_by_position_{m}.png)", ""]
    for m in ("tinystories", "owt"):
        f = results_dir() / f"qat_{m}.json"
        if not f.exists():
            continue
        D = json.loads(f.read_text())
        q = D["runs"]["qat"]
        c = D["runs"]["fp32_control"]
        L += [f"## {m}: QAT (int4-g128, STE) from the GPTQ model", "",
              f"{D['steps']} steps, batch {D['batch_size']} × 256, AdamW, cosine {D['lr']} → {D['lr'] / 10}. fp32 base {D['base_loss']:.4f}; "
              f"RTN {D['rtn_loss']:.4f}; GPTQ {D['ptq_loss']:.4f}.", "",
              "| run | val loss at step 0 | final val loss | Δ vs fp32 base | minutes |", "|---|---|---|---|---|",
              f"| QAT int4-g128 (fake-quant forward, STE backward), exported to packed int4 | {q['hist'][0][1]:.4f} | {D['runs']['qat_exported']:.4f} | {D['runs']['qat_exported'] - D['base_loss']:+.4f} | {q['seconds'] / 60:.1f} |",
              f"| fp32 control: same steps, no quantization | {c['hist'][0][1]:.4f} | {c['hist'][-1][1]:.4f} | {c['hist'][-1][1] - D['base_loss']:+.4f} | {c['seconds'] / 60:.1f} |",
              f"| fp32 control, then RTN int4-g128 | – | {D['runs']['fp32_control_then_rtn']:.4f} | {D['runs']['fp32_control_then_rtn'] - D['base_loss']:+.4f} | – |"]
        fl = results_dir() / f"qat_{m}_lora.json"
        if fl.exists():
            Lr = json.loads(fl.read_text())["runs"]["qlora"]
            L.append(f"| QLoRA: frozen GPTQ int4 base + fp32 adapters ({Lr['trainable']:,} params) | {Lr['hist'][0][1]:.4f} | {Lr['hist'][-1][1]:.4f} | {Lr['hist'][-1][1] - D['base_loss']:+.4f} | {Lr['seconds'] / 60:.1f} |")
        L += ["", f"![](quant_results/qat_{m}.png)", ""]
    f = results_dir() / "bench_kernel.json"
    if f.exists():
        D = json.loads(f.read_text())
        L += [f"## W4A16 kernel microbenchmark ({D['gpu']})", "",
              "Square weight matrices, fp16 activations, batch of M rows (M = 1 is decode). Device time per call, measured by "
              "replaying a CUDA graph of 20 calls (the eager columns include the host-side launch cost: PyTorch's cuBLAS call vs the "
              "Triton launcher plus the split-K reduction). The kernel reads 4-bit codes plus one fp32 scale and one uint8 zero per 128 weights; "
              "'kernel GB/s' counts those bytes.", "",
              "| n | M | fp16 GEMV µs | int4 dequant + GEMV µs | W4A16 Triton µs | fp16 GB/s | kernel GB/s (int4 bytes) | W4A16 / fp16 speed | eager fp16 µs | eager W4A16 µs | max abs err |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in D["rows"]:
            L.append(f"| {r['n']} | {r['M']} | {r['fp16_us']:.1f} | {r['dequant_us']:.1f} | {r['kernel_us']:.1f} | {r['fp16_gbs']:.0f} | {r['kernel_gbs']:.0f} | "
                     f"{r['fp16_us'] / r['kernel_us']:.2f}x | {r['fp16_wall_us']:.1f} | {r['kernel_wall_us']:.1f} | {r['max_err']:.3f} |")
        L += ["", "![](quant_results/gemv_bandwidth.png)", ""]
    for m in ("tinystories", "owt"):
        if (results_dir() / f"outliers_{m}.json").exists():
            L += [f"## {m}: activation outliers before and after SmoothQuant", "", f"![](quant_results/activation_outliers_{m}.png)", ""]
    out = REPO_ROOT / "modules" / "16_quant" / "results.md"
    out.write_text("\n".join(L))
    print(f"wrote {out}")


# --------------------------------------------------------------------------- play
RED, GREEN, AMBER, DIM, BOLD, RESET = "\033[31m", "\033[32m", "\033[33m", "\033[2m", "\033[1m", "\033[0m"


def render_diff(tok, ref_ids: list[int], q_ids: list[int], color: bool) -> tuple[str, str, int]:
    """Two decoded lines; tokens of the quantized model that differ from the fp16 token at the same
    position are highlighted (and the fp16 token at that position too)."""
    eos = tok.encode(EOS)[0]
    cut = lambda ids: ids[:ids.index(eos)] if eos in ids else ids  # noqa: E731
    ref_ids, q_ids = cut(ref_ids), cut(q_ids)
    n = len(ref_ids)
    a_parts, b_parts, same = [], [], 0
    for i in range(max(len(ref_ids), len(q_ids))):
        a = tok.decode([ref_ids[i]]) if i < len(ref_ids) else ""
        b = tok.decode([q_ids[i]]) if i < len(q_ids) else ""
        if a == b:
            same += 1
            a_parts.append(a)
            b_parts.append(b)
        else:
            a_parts.append(f"{AMBER}{a}{RESET}" if color else f"{{{a}}}")
            b_parts.append(f"{RED}[{b}]{RESET}" if color else f"[{b}]")
    return "".join(a_parts), "".join(b_parts), same if n else 0


def cmd_play(args):
    Q = impl(args.impl)
    device = device_of(args)
    set_threads()
    color = sys.stdout.isatty() and not args.no_color
    model_name = "owt" if args.owt else "tinystories"
    path = Path(args.ckpt) if args.ckpt else default_ckpt(model_name, args.format, args.method)
    if not path.exists():
        raise SystemExit(f"quantized checkpoint not found: {path}\n"
                         f"  released weights:  bash scripts/download_checkpoints.sh quant\n"
                         f"  or make it:        python -m nano_everything.quant.train quantize --model {model_name} "
                         f"--format {args.format} --method {args.method}\n  (data root is $NANO_DATA)")
    tok = load_tokenizer(model_name)
    ref = load_base(model_name, device)
    qmodel, meta = Q.load_quantized(path, device, dtype=ref_dtype(device), use_kernel=args.kernel)
    if args.cache_dequant:
        for mod in qmodel.modules():
            if isinstance(mod, Q.QuantLinear):
                mod.cache_dequant = True
    what = f"{meta['format']} weights, {meta['method'].upper()}" if meta["method"] != "smooth" else f"W8A8 SmoothQuant ({meta.get('act_quant')})"
    print(f"checkpoint: {path}   ({what}; lm_head {meta.get('head_fmt', 'int8')}, embeddings {'int8' if meta.get('embed_int8', True) else 'fp16'})")
    ref_label = "fp16" if device == "cuda" else "fp32 (fp16 on a GPU)"
    print(f"device: {device}   reference: {ref_label}   quantized matmuls: "
          f"{'Triton W4A16 kernel' if args.kernel and device == 'cuda' else ('cached dequantized weights' if args.cache_dequant else 'dequantize + matmul')}")
    rb, qb = Q.model_bytes(ref), Q.model_bytes(qmodel)
    rbb, qbb = Q.block_linear_bytes(ref), Q.block_linear_bytes(qmodel)
    ref_mb = rb / 1e6 if device == "cuda" else rb / 2e6
    print(f"model bytes:   reference {ref_mb:6.1f} MB (fp16)   quantized {qb / 1e6:6.1f} MB   ({ref_mb * 1e6 / qb:.2f}x smaller; "
          f"block weights {rbb / 1e6 / (1 if device == 'cuda' else 2):.1f} → {qbb / 1e6:.1f} MB, {rbb / (1 if device == 'cuda' else 2) / qbb:.1f}x)")
    if "val_loss" in meta:
        print(f"val loss:      quantized {meta['val_loss']:.4f} (from the checkpoint's own evaluation)")
    eos = tok.encode(EOS)[0]
    prompts = args.prompt if args.prompt else ["Once upon a time" if model_name == "tinystories" else "The history of the city begins"]
    tot_same, tot_n = 0, 0
    for prompt in prompts:
        ids = tok.encode(prompt)
        t0 = time.perf_counter()
        a = Q.greedy_generate(ref, ids, args.max_tokens, eos)
        t_ref = time.perf_counter() - t0
        t0 = time.perf_counter()
        b = Q.greedy_generate(qmodel, ids, args.max_tokens, eos)
        t_q = time.perf_counter() - t0
        la, lb, same = render_diff(tok, a, b, color)
        _, n_prefix = Q.agreement(a, b)
        n = max(len(a), 1)
        print()
        print(f"{BOLD if color else ''}prompt: {prompt!r}{RESET if color else ''}")
        print(f"  {ref_label.split()[0]:>9s}: {la.strip()}")
        print(f"  {'quantized':>9s}: {lb.strip()}")
        print(f"  {DIM if color else ''}{len(a)} greedy tokens; identical for the first {n_prefix}; {same}/{n} positions match"
              f"  |  {ref_label.split()[0]} {len(a) / t_ref:.0f} tok/s, quantized {len(b) / t_q:.0f} tok/s (plain full-context loop on {device}){RESET if color else ''}")
        tot_same += same
        tot_n += n
    if len(prompts) > 1:
        print(f"\nposition-wise agreement over {len(prompts)} prompts: {tot_same / tot_n:.1%}")


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_HelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, model=True):
        p.add_argument("--impl", default="reference", choices=["reference", "skeleton"], help="which quant_*.py to run")
        p.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
        if model:
            p.add_argument("--model", default="tinystories", choices=list(SPECS), help="which base model")
        p.add_argument("--n-batches", type=int, default=100, help="fixed validation batches (32 × 256 tokens each)")

    p = sub.add_parser("quantize", help="write a quantized checkpoint (or the release set)", formatter_class=_HelpFormatter)
    common(p)
    p.add_argument("--format", default="int4-g128")
    p.add_argument("--method", default="gptq", choices=["rtn", "gptq", "awq", "smooth"])
    p.add_argument("--release", action="store_true", help="write int8, int4-g128 GPTQ, int4-g128 AWQ, FP8 W8A8 and int8 W8A8 SmoothQuant")
    p.add_argument("--n-calib", type=int, default=128, help="calibration windows of 256 tokens")
    p.add_argument("--eval", action="store_true", help="also store the fixed val loss in the checkpoint's meta")
    p.add_argument("--out", default=None, help="output path (default data/quant/ckpt/<model>_<tag>.pt)")
    p.set_defaults(fn=cmd_quantize)

    p = sub.add_parser("eval", help="the (format, method) sweep", formatter_class=_HelpFormatter)
    common(p)
    p.add_argument("--n-calib", type=int, default=128)
    p.add_argument("--formats", nargs="*", default=None, help="subset of formats")
    p.add_argument("--methods", nargs="*", default=None, help="subset of methods")
    p.add_argument("--n-prompts", type=int, default=None, help="prompts for the greedy-agreement metric (default: all 32)")
    p.add_argument("--no-speed", action="store_true", help="skip the decode tok/s measurement")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("kv", help="KV-cache formats: loss and loss by position", formatter_class=_HelpFormatter)
    common(p)
    p.set_defaults(fn=cmd_kv)

    p = sub.add_parser("qat", help="STE fine-tuning (or QLoRA) at int4-g128", formatter_class=_HelpFormatter)
    common(p)
    p.add_argument("--format", default="int4-g128")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora", type=int, default=0, help="QLoRA rank (0 = full STE QAT)")
    p.add_argument("--lora-lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_qat)

    p = sub.add_parser("bench", help="W4A16 kernel microbenchmark", formatter_class=_HelpFormatter)
    common(p, model=False)
    p.add_argument("--sizes", type=int, nargs="*", default=[512, 1024, 2048, 4096, 8192, 16384])
    p.add_argument("--batch-rows", type=int, nargs="*", default=[1, 8])
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("outliers", help="activation-outlier figure", formatter_class=_HelpFormatter)
    common(p)
    p.add_argument("--layer", type=int, default=2)
    p.set_defaults(fn=cmd_outliers)

    p = sub.add_parser("report", help="modules/16_quant/results.md + figures from the JSONs", formatter_class=_HelpFormatter)
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("play", help="generate with a quantized model next to the fp16 one", formatter_class=_HelpFormatter)
    p.add_argument("--impl", default="reference", choices=["reference", "skeleton"])
    p.add_argument("--device", default=None)
    p.add_argument("--format", default="int4-g128", help="selects data/quant/ckpt/<model>_<format><method>.pt")
    p.add_argument("--method", default="gptq", choices=["rtn", "gptq", "awq", "smooth", "fp8", "qat", "qlora"])
    p.add_argument("--ckpt", default=None, help="explicit quantized checkpoint")
    p.add_argument("--owt", action="store_true", help="the OpenWebText model instead of TinyStories")
    p.add_argument("--prompt", action="append", default=None, help="prompt (repeatable)")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--kernel", action="store_true", help="use the Triton W4A16 kernel for int4 layers (GPU)")
    p.add_argument("--cache-dequant", action="store_true",
                   help="dequantize each weight once and keep it (CPU speed of the fp model; the memory saving is gone)")
    p.add_argument("--no-color", action="store_true")
    p.set_defaults(fn=cmd_play)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
