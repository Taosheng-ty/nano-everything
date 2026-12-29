# Share assets

Everything here is rendered from the same module showcase clips as the README hero; nothing is staged.

| File | What it is | Use it for |
|---|---|---|
| `hero_6x3.{png,gif,mp4}` | the 18 tiles in 6 columns × 3 rows | X / LinkedIn / 知乎 cards, 16:9-ish |
| `hero_3x6.{png,gif,mp4}` | the same tiles in 3 columns × 6 rows | 小红书 / Instagram feed, portrait |
| `promo.mp4` | one-minute promo, English, 1920×1080 | X, LinkedIn, YouTube |
| `promo_en_9x16.mp4` | English, 1080×1920 | Shorts, Reels, TikTok |
| `promo_zh_16x9.mp4` | Chinese, 1920×1080 | B站, 知乎, 公众号 |
| `promo_zh_9x16.mp4` | Chinese, 1080×1920 | 抖音, 视频号, 小红书 |
| `promo_cover_{en,zh}_{16x9,9x16}.png` | cover / thumbnail for each video | upload as the video cover |
| `promo_zh.md` | Chinese copy: long post, short post, titles | 知乎 / 公众号 / 小红书 text |
| `qr_repo.png`, `qr_repo_card.png` | QR code for the repo URL, bare and on a card | slides, posters |

Regenerate:

```bash
python scripts/make_hero.py --share                     # hero_6x3.* and hero_3x6.*
python scripts/make_promo.py --lang all --size 16x9     # promo.mp4, promo_zh_16x9.mp4
python scripts/make_promo.py --lang all --size 9x16     # promo_en_9x16.mp4, promo_zh_9x16.mp4
python scripts/make_promo.py --cover --lang all --size 16x9   # covers (and --size 9x16)
```

The Chinese on-screen text uses Noto Sans SC (variable); put `NotoSansSC-VF.ttf` in `~/.local/share/fonts/` if it is not installed system-wide.
