# Promo video: Chinese version + platform sizes

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** `scripts/make_promo.py` renders the 50-second promo in English or Chinese, at 16:9, 9:16, 1:1 and 4:5, with each scene re-laid out for the frame instead of letterboxed.

**Architecture:** one script, same seven scenes and timeline. Every on-screen string moves into a `STRINGS = {"en": {...}, "zh": {...}}` table; `set_lang()` picks the table and the font set (Cantarell / Source Code Pro for `en`, Noto Sans SC variable weights for `zh`). Scenes receive a `Frame(W, H)` that exposes `mode` (`land` / `square` / `port`) and the type scale `s`; the three scenes whose geometry is horizontal (Showcase, Stats, EndCard) branch on `mode`, Cascade changes its column count, Title picks the portrait hero GIF in `port`.

**Tech Stack:** Pillow 13 (variable-font axes via `set_variation_by_axes`), numpy, imageio-ffmpeg. Font file `/mnt/nvme/toyng/fonts/NotoSansSC-VF.ttf` (outside the repo; `DroidSansFallbackFull.ttf` is the fallback).

**Spec:** this document. Decided in conversation on 2026-12-27: scope is the promo video only (hero posters stay English); sizes 16:9 1920×1080, 9:16 1080×1920, 1:1 1080×1080, 4:5 1080×1350; vertical and square frames are re-laid out, not cropped; Chinese headlines use a bold CJK face.

## Global Constraints

- `python scripts/make_promo.py` with no flags still writes `docs/share/promo.mp4` (English, 1920×1080) exactly as before: the README links it.
- New renders are named `docs/share/promo_<lang>_<size>.mp4` (`promo_zh_16x9.mp4`, `promo_en_9x16.mp4`, …) and are git-ignored; only `promo.mp4` / `promo_silent.mp4` stay tracked (repo weight).
- Type scale `s`: `land` W/1920, `square` W/1920 × 1.25, `port` W/1920 × 1.45. Any string wider than 0.9 W wraps (on spaces for `en`, per character for `zh`).
- Chinese copy follows `docs/share/promo_zh.md` in tone; numbers and names (CS336, DFlash, DiT, π0, 5.4×, 3.05, 501) are kept verbatim.

## Review Focus

- A `zh` label that mixes CJK and ASCII (`04 · 图像生成`) must not fall back to tofu boxes: the `zh` font set maps `mono` to Noto too (Task 1 still check).
- Portrait Showcase with three items must keep every GIF at least ~250 px tall at 1080×1920 (Task 3 stills check).
- Square EndCard must leave the QR code at least 330 px on a side so it scans from a phone (Task 3 stills check).
- `--size all --lang all` renders 8 files; a failure in one must not leave a half-written mp4 behind (render to `*.part.mp4`, rename on success).
- `Backdrop` is sized per frame; the cache must be rebuilt per (W, H).

---

### Task 1: strings table, language switch, fonts

**Files:** Modify `scripts/make_promo.py` (top: `MODULES`, `FONTS`, `font()`).

- [ ] Add `STRINGS` with `en` (the current literals) and `zh` keys: `cold1 cold2 cold3 title_sub title_cap showcases[6]{headline, caption, labels[]} stats_head stats[4]{num, unit, line} cascade_head modules[18] end_line end_foot end_scan`.
- [ ] Add `set_lang(lang: str) -> None` setting globals `L` (the strings dict) and the font table. `zh`: every kind → `NotoSansSC-VF.ttf` with weight display 900, bold 700, regular 400, light 300, mono 500. Cache key `(lang, kind, size)`; a fresh `truetype` object per key, `set_variation_by_axes([weight])` once.
- [ ] `text_layer(..., max_w: int | None = None)` wraps and centre-aligns multi-line text.
- [ ] Still check: `python scripts/make_promo.py --stills --lang zh` renders seven PNGs with no tofu glyphs.

### Task 2: frame-aware layout

**Files:** Modify `scripts/make_promo.py` (scenes, `build_timeline`, `render`, `main`).

- [ ] `SIZES = {"16x9": (1920, 1080), "9x16": (1080, 1920), "1x1": (1080, 1080), "4x5": (1080, 1350)}`; `class Frame` with `W H mode s`; `mode` = `port` if H > 1.1 W, `square` if |W − H| < 0.3 W, else `land`.
- [ ] Scene.render signature becomes `render(self, t, fr: Frame, bd)`; `s = fr.s` everywhere.
- [ ] Showcase: `land` row (unchanged); `square` row with area 0.92 W; `port` column stack of cards 0.88 W wide sharing 0.62 H.
- [ ] Stats: `port` one column of four cards; otherwise two columns sized from W.
- [ ] Cascade: `port` 2 × 9 chips; otherwise 3 × 6; chip width from W.
- [ ] Title: hero GIF covers the frame (`hero_3x6.gif` in `port`, `hero_6x3.gif` otherwise), centre-cropped.
- [ ] EndCard: `land` unchanged; otherwise line, name, URL, QR tile, scan label, foot stacked and centred.
- [ ] CLI: `--lang {en,zh,all}` `--size {16x9,9x16,1x1,4x5,all}`; `--stills` writes to `docs/share/promo_stills/<lang>_<size>/`; `.gitignore` gets `docs/share/promo_*.mp4` and `docs/share/promo_stills/`.

### Task 3: verify and render

- [ ] Stills for all 8 (lang, size) pairs; inspect each PNG for overlap, clipping, tofu, tiny GIFs, QR size.
- [ ] Full render of the 8 videos in the background; confirm durations (ffprobe) and sizes; `promo.mp4` byte-identical in content to the old layout (spot-check stills).
- [ ] README line in `docs/share` paragraph mentions the Chinese and vertical variants and the command; commit script, plan, .gitignore, README.
