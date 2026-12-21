"""Pick valid Module 1 examples and render them as naive-loop-vs-engine streaming GIFs.

Runs a set of TinyStories prompts through the released base model twice, greedy, with the
same token budget: once through the naive decode loop (the whole context recomputed every
step, as ``modules.decode`` does) and once through the engine (paged KV cache, Triton
kernels, n-gram speculation, prefix caching). Every token is timestamped. A candidate is
*valid* when the engine's token ids equal the naive loop's exactly. The kept ones become:

  modules/01_engine/samples/showcase_<k>.gif      one prompt: naive loop (left) | engine (right), bannered
  modules/01_engine/samples/showcase_gallery.gif  the kept prompts streaming side by side, for the README
  modules/01_engine/samples/showcase.md           the table of what was kept and why, pass rate, worst cases

    python modules/01_engine/make_showcase.py                 # measure on the GPU, then render
    python modules/01_engine/make_showcase.py --render-only   # re-render from the cached measurements

The animation replays the measured per-token timestamps slowed down by one factor (printed
on the frame) so that a 4-layer model's half-second story is watchable; relative rates are
exact.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402

OUT = ROOT / "modules" / "01_engine" / "samples"
CACHE = Path(os.environ.get("NANO_GIF_CACHE", Path(tempfile.gettempdir()) / "nano_gif_cache")) / "engine_showcase.json"
PANEL = (24, 29, 37)
BORDER = (52, 58, 70)
NAIVE_COLOR = (170, 176, 190)
MAX_NEW = 64

SYSTEM = ("Once upon a time, in a small town by the sea, there lived a kind old baker who loved to tell "
          "stories. ")
# (group, prompt). The "shared" group reuses SYSTEM, so prompts 2-4 of that group find the
# first full block of the prefix in the engine's cache (the naive loop has no such thing).
CANDIDATES: list[tuple[str, str]] = [
    ("short", "The dog ran into the"),
    ("short", "Once upon a time, there was a little girl named"),
    ("short", "Tom had a big red ball."),
    ("short", "Lily looked up at the sky and saw"),
    ("short", "The cat was hungry, so"),
    ("medium", "One day, a little boy named Tim found a shiny key under his bed. He"),
    ("medium", "Mia and her mom went to the park. It was a sunny day, and Mia wanted to"),
    ("medium", "Sam was scared of the dark. Every night, his dad would"),
    ("medium", "The little bird could not fly yet. Its mom said,"),
    ("medium", "Ben wanted to bake a cake for his sister's birthday, but he did not have any"),
    ("shared", SYSTEM + "One day, a little boy came in and asked"),
    ("shared", SYSTEM + "Every morning, the baker's cat would"),
    ("shared", SYSTEM + "On a rainy afternoon, a girl named Lily"),
    ("shared", SYSTEM + "The baker's best friend was a fisherman who"),
    ("long", "Anna loved her grandma very much. Grandma lived in a small house with a big garden full of "
             "flowers and trees. One summer day, Anna"),
    ("long", "It was snowing outside. Max put on his warm coat, his hat and his mittens, and ran out to play. "
             "He wanted to build"),
]


# --------------------------------------------------------------------------- measurement
def tinystories_words(tok, n_tokens: int = 2_000_000) -> set[str]:
    """Lower-cased alphabetic words of the tokenizer-decoded TinyStories validation split."""
    ids = np.load(ROOT / "results" / "tinystories_valid_ids.npy", mmap_mode="r")[:n_tokens]
    text = tok.decode([int(i) for i in ids])
    return set(re.findall(r"[a-z']+", text.lower()))


def text_checks(words: set[str], continuation: str, ids: list[int]) -> dict:
    toks = re.findall(r"[A-Za-z']+", continuation)
    valid = sum(w.lower() in words for w in toks) / max(1, len(toks))
    grams = [tuple(ids[i:i + 4]) for i in range(max(0, len(ids) - 3))]
    distinct4 = len(set(grams)) / max(1, len(grams))
    return dict(valid_word_rate=valid, distinct_4gram=distinct4, n_words=len(toks))


def measure() -> dict:
    import torch

    from nano_everything.engine import play as EP
    from nano_everything.core.paths import set_threads

    set_threads()
    args = argparse.Namespace(ckpt=None, owt=False, engine="reference", spec_k=4, seed=0)
    model, tok, E, eng, device = EP.load(args)
    assert device == "cuda", "the showcase measures the engine's Triton backend; it needs a GPU"
    eos = tok.encode(EP.EOS)[0]
    words = tinystories_words(tok)
    EP.warm_up(eng, E, tok, device)

    def sync():
        torch.cuda.synchronize()

    @torch.no_grad()
    def naive(prompt_ids: list[int]):
        """modules.decode's algorithm at temperature 0: recompute the whole context every step."""
        x = torch.tensor([prompt_ids], device=device)
        gen, times = [], []
        sync()
        t0 = time.perf_counter()
        for _ in range(MAX_NEW):
            logits = model(x[:, -model.context_length:])[:, -1, :]
            nxt = int(logits.argmax())
            sync()
            times.append(time.perf_counter() - t0)
            gen.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=device)], 1)
            if nxt == eos:
                break
        return gen, times

    def engine(prompt_ids: list[int]):
        params = E.SamplingParams(temperature=0.0, max_new_tokens=MAX_NEW, eos_id=eos)
        rid = eng.add_request(prompt_ids, params)
        steps = []
        sync()
        t0 = time.perf_counter()
        while eng.has_unfinished():
            eng.step()
            sync()
            steps.append((time.perf_counter() - t0, len(eng.get_request(rid).output_ids)))
        req = eng.get_request(rid)
        return list(req.output_ids), steps, req.num_cached_tokens, req.num_accepted_drafts, req.finish_reason

    naive(tok.encode("Once"))  # naive warm-up (CUDA init is shared, but keep the first timed loop clean)
    results = []
    for group, prompt in CANDIDATES:
        pid = tok.encode(prompt)
        EP.check_prompt_length(pid, MAX_NEW, model.context_length)
        n_ids, n_t = naive(pid)
        e_ids, e_steps, hits, drafts, reason = engine(pid)
        exact = n_ids == e_ids
        n_txt = tok.decode(EP.strip_eos(tok, n_ids)).replace("\n", " ")
        e_txt = tok.decode(EP.strip_eos(tok, e_ids)).replace("\n", " ")
        chk = text_checks(words, e_txt, EP.strip_eos(tok, e_ids))
        r = dict(group=group, prompt=prompt, prompt_tokens=len(pid), naive_ids=n_ids, engine_ids=e_ids,
                 naive_t=n_t, engine_steps=e_steps, naive_total=n_t[-1], engine_total=e_steps[-1][0],
                 naive_text=n_txt, engine_text=e_txt, exact=exact, cache_hits=hits, accepted_drafts=drafts,
                 engine_steps_n=len(e_steps), finish=reason,
                 naive_prefixes=[tok.decode(EP.strip_eos(tok, n_ids)[:k]).replace("\n", " ")
                                 for k in range(len(EP.strip_eos(tok, n_ids)) + 1)],
                 engine_prefixes=[tok.decode(EP.strip_eos(tok, e_ids)[:k]).replace("\n", " ")
                                  for k in range(len(EP.strip_eos(tok, e_ids)) + 1)],
                 **chk)
        results.append(r)
        print(f"{group:6} {len(pid):3d} tok  naive {r['naive_total']:.3f}s  engine {r['engine_total']:.3f}s  "
              f"exact={exact}  valid-words {chk['valid_word_rate']:.2f}  distinct-4gram {chk['distinct_4gram']:.2f}  "
              f"hits {hits}  drafts {drafts}  steps {len(e_steps)}  {reason}")
        if not exact:
            k = next(i for i, (a, b) in enumerate(zip(n_ids, e_ids)) if a != b) if len(n_ids) == len(e_ids) else min(len(n_ids), len(e_ids))
            print(f"   MISMATCH at token {k}: naive {n_ids[k:k + 3]} vs engine {e_ids[k:k + 3]}")
    # the serving scenario for the gallery: the kept prompts all at once on a fresh engine (empty
    # cache, so no prompt is served from blocks left over from the runs above)
    kept_idx = [results.index(r) for r in select(results)]
    eng2 = E.LLMEngine(model, eng.cfg)
    eng2.generate([tok.encode("Once")], E.SamplingParams(temperature=0.0, max_new_tokens=1, eos_id=eos))
    params = E.SamplingParams(temperature=0.0, max_new_tokens=MAX_NEW, eos_id=eos)
    rids = [eng2.add_request(tok.encode(results[i]["prompt"]), params) for i in kept_idx]
    bsteps = []
    sync()
    t0 = time.perf_counter()
    while eng2.has_unfinished():
        eng2.step()
        sync()
        bsteps.append((time.perf_counter() - t0, [len(eng2.get_request(i).output_ids) for i in rids]))
    b_exact = [list(eng2.get_request(i).output_ids) == results[j]["naive_ids"] for i, j in zip(rids, kept_idx)]
    batch = dict(kept_idx=kept_idx, steps=bsteps, total=bsteps[-1][0], exact=b_exact,
                 naive_sequential=sum(results[i]["naive_total"] for i in kept_idx),
                 drafts=[eng2.get_request(i).num_accepted_drafts for i in rids],
                 cache_hits=[eng2.get_request(i).num_cached_tokens for i in rids])
    print(f"batched: {len(kept_idx)} prompts at once {batch['total']:.3f}s vs naive one after another "
          f"{batch['naive_sequential']:.3f}s, exact {b_exact}, {len(bsteps)} steps")
    return dict(results=results, batch=batch, gpu=torch.cuda.get_device_name(0), backend=eng.cfg.attn_backend,
                block_size=eng.cfg.block_size, max_new=MAX_NEW, spec_k=args.spec_k)


# --------------------------------------------------------------------------- selection
def select(results: list[dict], per_group: int = 2) -> list[dict]:
    """Exact matches only; the best two of each length group by (distinct 4-grams, valid words),
    with the shared-prefix group contributing one prompt that actually hit the prefix cache."""
    ok = [r for r in results if r["exact"]]
    key = lambda r: (r["distinct_4gram"], r["valid_word_rate"])  # noqa: E731
    kept = []
    for g in ("short", "medium", "long"):
        kept += sorted([r for r in ok if r["group"] == g], key=key, reverse=True)[:per_group]
    shared = sorted([r for r in ok if r["group"] == "shared" and r["cache_hits"] > 0], key=key, reverse=True)
    if shared:
        kept = kept[:5] + shared[:1]
    return sorted(kept, key=lambda r: r["prompt_tokens"])


# --------------------------------------------------------------------------- rendering
def wrap_spans(text: str, f, max_w: int) -> list[tuple[int, int]]:
    """Greedy word wrap: (start, end) character spans per line, so any prefix of ``text`` draws
    on the same layout as the whole."""
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    spans, line_start, i = [], 0, 0
    while i < len(text):
        j = text.find(" ", i + 1)
        j = len(text) if j == -1 else j
        if d.textlength(text[line_start:j], font=f) > max_w and i > line_start:
            spans.append((line_start, i))
            line_start = i + 1 if text[i] == " " else i
            i = line_start
        else:
            i = j
    spans.append((line_start, len(text)))
    return spans


def draw_prefix(d, text: str, k: int, spans, x: int, y: int, f, fill, lh: int, cursor=None) -> None:
    for s, e in spans:
        if s >= k:
            break
        seg = text[s:min(e, k)]
        d.text((x, y), seg, fill=fill, font=f)
        if cursor is not None and k < len(text) and e >= k:
            cx = x + d.textlength(seg, font=f) + 2
            d.rectangle([cx, y + 2, cx + 7, y + lh - 3], fill=cursor)
        y += lh


class RowLayout:
    """Geometry of one prompt row: amber prompt line(s), then naive | engine panes.

    ``naive_t0`` shifts the naive loop's timestamps (in the gallery the loop serves the prompts
    one after another); ``engine_steps`` is the (time, tokens) trace to replay for the engine
    (alone, or this prompt's column of a batched run)."""

    def __init__(self, r: dict, width: int, naive_t0: float = 0.0, engine_steps=None, cache_hits=None,
                 text_size: int = 14):
        self.r = r
        self.W = width
        self.naive_t0 = naive_t0
        self.cache_hits = r["cache_hits"] if cache_hits is None else cache_hits
        self.engine_steps = engine_steps if engine_steps is not None else r["engine_steps"]
        self.engine_total = self.engine_steps[-1][0]
        self.naive_total = naive_t0 + r["naive_total"]
        self.gap, self.pad = 12, 10
        self.PW = (width - 3 * self.gap) // 2
        self.f_text = font(text_size, bold=True, mono=True)
        self.f_lab = font(15, bold=True)
        self.f_small = font(14, bold=True, mono=True)
        self.lh = text_size + 5
        self.tag = f"{r['prompt_tokens']}-token prompt"
        if self.cache_hits:
            self.tag += f" \u00b7 {self.cache_hits} tok from the prefix cache"
        tag_w = ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(self.tag, font=self.f_small)
        self.prompt_spans = wrap_spans("\u201c" + r["prompt"] + "\u201d", self.f_lab, int(width - 2 * self.gap - 24 - tag_w))
        inner = self.PW - 2 * self.pad
        self.spans_n = wrap_spans(r["naive_text"], self.f_text, inner)
        self.spans_e = wrap_spans(r["engine_text"], self.f_text, inner)
        lines = max(len(self.spans_n), len(self.spans_e))
        self.prompt_h = len(self.prompt_spans) * 20 + 6
        self.pane_h = 26 + lines * self.lh + 8
        self.H = self.prompt_h + self.pane_h + 24

    @property
    def t_end(self) -> float:
        return max(self.naive_total, self.engine_total)

    def state(self, t: float) -> tuple[int, int]:
        """Tokens of the naive loop and of the engine visible at (real) time t."""
        n = int(np.searchsorted(np.array(self.r["naive_t"]) + self.naive_t0, t, side="right"))
        e = 0
        for st, ln in self.engine_steps:
            if st <= t:
                e = ln
        return min(n, len(self.r["naive_prefixes"]) - 1), min(e, len(self.r["engine_prefixes"]) - 1)

    def draw(self, d: ImageDraw.ImageDraw, x0: int, y0: int, t: float) -> None:
        r, g, p = self.r, self.gap, self.pad
        ptxt = "\u201c" + r["prompt"] + "\u201d"
        d.rectangle([x0 + g, y0 + 3, x0 + g + 4, y0 + self.prompt_h - 4], fill=INPUT_COLOR)
        yy = y0
        for s, e in self.prompt_spans:
            d.text((x0 + g + 12, yy), ptxt[s:e], fill=INPUT_COLOR, font=self.f_lab)
            yy += 20
        d.text((x0 + self.W - g, y0), self.tag, fill=DIM, font=self.f_small, anchor="ra")
        n, e = self.state(t)
        py = y0 + self.prompt_h
        panes = (("naive decode loop", NAIVE_COLOR, r["naive_text"], self.spans_n, n, r["naive_prefixes"],
                  self.naive_total, self.naive_t0),
                 ("engine", OUTPUT_COLOR, r["engine_text"], self.spans_e, e, r["engine_prefixes"],
                  self.engine_total, 0.0))
        for col, (title, color, text, spans, k_tok, prefixes, done_at, start) in enumerate(panes):
            px = x0 + g + col * (self.PW + g)
            d.rounded_rectangle([px, py, px + self.PW, py + self.pane_h], radius=8, fill=PANEL,
                                outline=color if col else BORDER)
            d.text((px + p, py + 5), title, fill=color, font=self.f_lab)
            done = t >= done_at
            n_all = len(prefixes) - 1
            if done:
                status = f"{n_all} tok \u00b7 {n_all / (done_at - start):.0f} tok/s \u00b7 done {done_at:.2f} s"
            elif t < start:
                status = "waiting (previous prompt)"
            else:
                status = f"{k_tok}/{n_all} tok \u00b7 {t:.2f} s"
            d.text((px + self.PW - p, py + 6), status, fill=color if done else DIM, font=self.f_small, anchor="ra")
            k = len(prefixes[k_tok])
            draw_prefix(d, text, k, spans, px + p, py + 26, self.f_text, FG, self.lh,
                        cursor=None if (done or t < start) else color)
        fy = py + self.pane_h + 4
        if t >= self.t_end:
            ratio = r["naive_total"] / r["engine_total"]
            mark = "identical output \u2713" if r["exact"] else "OUTPUT DIFFERS \u2717"
            d.text((x0 + self.W // 2, fy + 8), f"{mark}   \u00b7   this prompt alone: naive {r['naive_total']:.2f} s vs "
                   f"engine {r['engine_total']:.2f} s ({ratio:.1f}\u00d7, {r['accepted_drafts']} accepted n-gram drafts)",
                   fill=OUTPUT_COLOR if r["exact"] else (255, 90, 90), font=self.f_small, anchor="mm")


def save_gif(path: Path, frames: list[Image.Image], durs: list[int]) -> None:
    """One 128-colour palette shared by all frames (no flicker), last frame held."""
    picks = frames[::max(1, len(frames) // 10)]
    sheet = Image.new("RGB", (picks[0].width, picks[0].height * len(picks)))
    for i, pck in enumerate(picks):
        sheet.paste(pck, (0, i * picks[0].height))
    pal = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    print(f"wrote {path.relative_to(ROOT)}  {len(frames)} frames, {sum(durs) / 1000:.1f} s, "
          f"{frames[0].width}x{frames[0].height}, {path.stat().st_size / 1e6:.2f} MB")


def timeline(t_real_end: float, slow: float, fps: int, hold: float) -> tuple[list[float], list[int]]:
    """Real-time instants to render and their frame durations (ms); the last frame is held."""
    n = int(np.ceil(t_real_end * slow * fps)) + 1
    ts = [min(i / fps / slow, t_real_end) for i in range(n)]
    durs = [int(1000 / fps)] * n
    durs[-1] = int(hold * 1000)
    return ts, durs


def render_single(r: dict, D: dict, path: Path, screen_seconds: float = 4.0, fps: int = 10) -> None:
    """One prompt, alone: the naive loop and the engine both start at t = 0."""
    W = 1000
    lay = RowLayout(r, W)
    slow = max(1, round(screen_seconds / lay.t_end))
    ts, durs = timeline(lay.t_end, slow, fps, hold=1.5)
    ratio = r["naive_total"] / r["engine_total"]
    verdict = (f"{len(r['engine_prefixes']) - 1} greedy tokens; engine {r['engine_total']:.2f} s vs naive loop "
               f"{r['naive_total']:.2f} s ({ratio:.1f}\u00d7), token ids identical: {r['exact']}; "
               f"replayed at 1/{slow:.0f} speed")
    if r["cache_hits"]:
        verdict += f"; {r['cache_hits']} prompt tokens came from the prefix cache (an earlier prompt shared the opening)"
    banner = io_banner(W, r["prompt"], verdict, size=17)
    frames = []
    for t in ts:
        im = Image.new("RGB", (W, lay.H + 8), BG)
        lay.draw(ImageDraw.Draw(im), 0, 6, t)
        frames.append(with_banner(im, banner))
    save_gif(path, frames, durs)


def render_gallery(kept: list[dict], D: dict, path: Path, slow: float, fps: int = 10) -> None:
    """The serving picture: the naive loop takes the prompts one after another (each row starts
    when the previous finished); the engine takes all of them in one continuous batch."""
    W = 1000
    B = D["batch"]
    lays, t0 = [], 0.0
    for col, r in enumerate(kept):
        lays.append(RowLayout(r, W, naive_t0=t0, engine_steps=[(st, lens[col]) for st, lens in B["steps"]],
                              cache_hits=B["cache_hits"][col]))
        t0 += r["naive_total"]
    t_end = max(ly.t_end for ly in lays)
    ts, durs = timeline(t_end, slow, fps, hold=1.5)
    foot_h = 58
    H = 8 + sum(ly.H + 6 for ly in lays) + foot_h
    banner = io_banner(W, f"{len(kept)} TinyStories prompts (amber), greedy, up to {D['max_new']} new tokens each",
                       f"engine (green pane) serving all {len(kept)} at once vs the naive decode loop (grey pane) taking "
                       f"them one after another; tokens appear at their measured times, replayed at 1/{slow:.0f} speed",
                       size=17, quote=False)
    f_foot, f_big = font(14, bold=True), font(18, bold=True)
    ratio = B["naive_sequential"] / B["total"]
    frames = []
    for t in ts:
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        y = 8
        for ly in lays:
            ly.draw(d, 0, y, t)
            y += ly.H + 6
        if t >= t_end:
            d.text((W // 2, y + 14), f"{sum(B['exact'])}/{len(kept)} identical  \u00b7  naive loop {B['naive_sequential']:.2f} s "
                   f"one after another vs engine {B['total']:.2f} s all at once  =  {ratio:.1f}\u00d7 faster",
                   fill=OUTPUT_COLOR, font=f_big, anchor="mm")
            d.text((W // 2, y + 40), f"{D['gpu'].replace('NVIDIA ', '')}  \u00b7  {D['backend']} attention  \u00b7  paged KV  \u00b7  "
                   f"{D['spec_k']} n-gram drafts/step  \u00b7  prefix cache (block {D['block_size']})  \u00b7  "
                   f"{sum(len(r['engine_prefixes']) - 1 for r in kept) / B['total']:.0f} tok/s aggregate",
                   fill=DIM, font=f_foot, anchor="mm")
        else:
            d.text((W // 2, y + 14), f"t = {t:.2f} s real time  \u00b7  replayed at 1/{slow:.0f} speed",
                   fill=DIM, font=f_foot, anchor="mm")
        frames.append(with_banner(im, banner))
    save_gif(path, frames, durs)


def write_md(D: dict, kept: list[dict], slow: float) -> None:
    rs, B = D["results"], D["batch"]
    n_exact = sum(r["exact"] for r in rs)
    med_ratio = float(np.median([r["naive_total"] / r["engine_total"] for r in rs]))
    med_valid = float(np.median([r["valid_word_rate"] for r in rs]))
    lines = ["# Module 1 showcase: what was kept and why", "",
             f"{len(rs)} prompts, each decoded greedily for up to {D['max_new']} new tokens by the naive decode loop "
             f"(whole context recomputed every step, as `modules.decode` does) and by the engine "
             f"(`engine_reference`: paged KV cache, {D['backend']} attention, {D['spec_k']} n-gram drafts per step, "
             f"prefix caching with block size {D['block_size']}), one request at a time on one {D['gpu']}.", "",
             "**Validity check:** the engine's token ids must equal the naive loop's exactly (greedy decoding is "
             "deterministic, so any difference is an engine bug). Secondary, reported but not selected on: the share "
             "of words in the continuation that occur in the tokenizer-decoded TinyStories validation text, and the "
             "share of distinct 4-grams (1.0 = no repetition).", "",
             f"**Pass rate:** {n_exact}/{len(rs)} prompts bit-exact. Median single-request speedup {med_ratio:.1f}x: "
             f"with one request a 4-layer model is bound by Python and kernel-launch overhead in both loops, so the "
             f"KV cache + kernels + speculation buy little on their own. "
             f"Median valid-word rate {med_valid:.2f}.", "",
             f"**Serving round (the gallery):** the {len(B['kept_idx'])} kept prompts submitted together to a fresh engine "
             f"(empty cache) finished in {B['total']:.2f} s ({len(B['steps'])} steps, {sum(B['drafts'])} accepted drafts), "
             f"against {B['naive_sequential']:.2f} s for the naive loop taking them one after another: "
             f"{B['naive_sequential'] / B['total']:.1f}x. Token ids identical to the naive loop for "
             f"{sum(B['exact'])}/{len(B['exact'])} prompts in the batched run too (batched prefill + decode over paged KV "
             f"must not change a single greedy token).", "",
             f"**Selection:** of the exact matches, the two best by (distinct 4-grams, valid words) in each length "
             f"group (short / medium / long prompts), with the long slot shared with one prompt of the shared-system-prompt "
             f"group that actually hit the prefix cache. Six kept, sorted by prompt length. GIFs replay the measured "
             f"per-token timestamps at 1/{slow:.0f} speed.", "",
             "| file | prompt | prompt tok | new tok | naive | engine | speedup | engine steps / drafts | cache hits | "
             "valid words | distinct 4-grams | exact |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(kept):
        n_new = len(r["engine_prefixes"]) - 1
        lines.append(f"| showcase_{k}.gif | {r['prompt']} | {r['prompt_tokens']} | {n_new} ({r['finish']}) | "
                     f"{r['naive_total']:.2f} s | {r['engine_total']:.2f} s | {r['naive_total'] / r['engine_total']:.1f}x | "
                     f"{r['engine_steps_n']} / {r['accepted_drafts']} | {r['cache_hits']} | {r['valid_word_rate']:.2f} | "
                     f"{r['distinct_4gram']:.2f} | {'yes' if r['exact'] else 'NO'} |")
    lines += ["", "Kept continuations (engine output; the naive loop's is identical):", ""]
    for k, r in enumerate(kept):
        lines.append(f"- showcase_{k}: \u201c{r['prompt']}\u201d \u2192 {r['engine_text'].strip()}")
    lines += ["", "All candidates:", "", "| prompt | group | tok | naive | engine | speedup | cache hits | valid words | distinct 4-grams | exact |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        lines.append(f"| {r['prompt']} | {r['group']} | {r['prompt_tokens']} | "
                     f"{r['naive_total']:.2f} s | {r['engine_total']:.2f} s | {r['naive_total'] / r['engine_total']:.1f}x | "
                     f"{r['cache_hits']} | {r['valid_word_rate']:.2f} | {r['distinct_4gram']:.2f} | {'yes' if r['exact'] else 'NO'} |")
    bad = [r for r in rs if not r["exact"]]
    lines += ["", "Mismatches (engine != naive):", ""]
    if bad:
        for r in bad:
            k = next((i for i, (a, b) in enumerate(zip(r["naive_ids"], r["engine_ids"])) if a != b), min(len(r["naive_ids"]), len(r["engine_ids"])))
            lines.append(f"- \u201c{r['prompt']}\u201d diverges at new token {k}: naive \u2026{r['naive_text'][-80:]!r} vs engine \u2026{r['engine_text'][-80:]!r}")
    else:
        lines.append("- none")
    lines += ["", "Worst candidates not kept (by distinct 4-grams, i.e. most repetitive):", ""]
    kept_ids = {id(r) for r in kept}
    for r in sorted([r for r in rs if id(r) not in kept_ids], key=lambda r: r["distinct_4gram"])[:4]:
        lines.append(f"- \u201c{r['prompt']}\u201d: distinct 4-grams "
                     f"{r['distinct_4gram']:.2f}, valid words {r['valid_word_rate']:.2f}, exact {r['exact']} \u2192 "
                     f"{r['engine_text'].strip()[:160]}\u2026")
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render-only", action="store_true", help="reuse the cached measurements")
    ap.add_argument("--screen-seconds", type=float, default=5.0, help="replay length of the slowest prompt on screen")
    a = ap.parse_args()
    if a.render_only and CACHE.exists():
        D = json.loads(CACHE.read_text())
    else:
        D = measure()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(D))
    OUT.mkdir(parents=True, exist_ok=True)
    kept = [D["results"][i] for i in D["batch"]["kept_idx"]]
    t_end = max(D["batch"]["naive_sequential"], D["batch"]["total"])
    slow = max(1, round(a.screen_seconds / t_end))
    for k, r in enumerate(kept):
        render_single(r, D, OUT / f"showcase_{k}.gif")
    render_gallery(kept, D, OUT / "showcase_gallery.gif", slow)
    write_md(D, kept, slow)


if __name__ == "__main__":
    main()
