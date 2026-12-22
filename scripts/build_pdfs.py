"""Build a PDF of every module handout (``modules/NN_<track>/README.md``) with pandoc + tectonic.

    python scripts/build_pdfs.py            # all modules → modules/NN_<track>/handout.pdf
    python scripts/build_pdfs.py attn vlm   # a subset
    python scripts/build_pdfs.py --out build/pdf   # write elsewhere

Requirements (not in pyproject; this is a maintainer tool): ``pip install pypandoc_binary pymupdf``
and a ``tectonic`` binary on ``PATH`` (https://tectonic-typesetting.github.io, a single static
executable; it downloads the LaTeX packages it needs on first run). GIFs become their first
frame; ``<details>`` answer blocks become visible "Answer." paragraphs; the Markdown stays the
source of truth.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULES = ROOT / "modules"

HEADER = r"""
\usepackage{fvextra}
\fvset{breaklines=true, breakanywhere=true, fontsize=\small}
% unlabelled ``` blocks become plain `verbatim`, which does not wrap; re-route them through fvextra
\RecustomVerbatimEnvironment{verbatim}{Verbatim}{breaklines=true, breakanywhere=true, fontsize=\small}
\usepackage{etoolbox}
\AtBeginEnvironment{longtable}{\footnotesize}
\usepackage[htt]{hyphenat}
\sloppy
\emergencystretch 3em
\setlength{\parskip}{4pt plus 1pt}
\usepackage{float}
\floatplacement{figure}{H}
% unicode-math maps \setminus to U+29F5, which neither Latin Modern Math nor DejaVu Math has (null glyph)
\AtBeginDocument{\let\setminus\smallsetminus}
"""


def preprocess(md: str, src_dir: pathlib.Path, tmp: pathlib.Path) -> tuple[str, dict[str, str]]:
    """Return (body, metadata). Title → metadata; headings shifted up one level; images fixed."""
    lines = md.splitlines()
    meta: dict[str, str] = {}
    if lines and lines[0].startswith("# "):
        meta["title"] = lines[0][2:].strip()
        lines = lines[1:]
    # the italic banner on line 3 becomes the subtitle
    for i, line in enumerate(lines[:4]):
        if line.startswith("*Part of"):
            banner = line
            j = i
            while not lines[j].rstrip().endswith("*"):
                j += 1
                banner += " " + lines[j].strip()
            meta["subtitle"] = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", banner.strip("*").strip())
            del lines[i:j + 1]
            break
    body = "\n".join(lines)
    body = re.sub(r"^(#{2,6}) ", lambda m: "#" * (len(m.group(1)) - 1) + " ", body, flags=re.M)
    # the handout's inline "Contents." paragraph duplicates the PDF's table of contents
    body = re.sub(r"^\*\*Contents\.\*\*.*?(?:\n\n|\Z)", "", body, flags=re.M | re.S)
    # an image followed by an italic "*Figure k. ...*" paragraph: drop the alt text so pandoc
    # does not add a second caption ("Figure 2: Figure 2"); the italic paragraph is the caption
    body = re.sub(r"!\[[^\]]*\]\(([^)]+)\)(\n\n\*Figure \d)", r"![](\1)\2", body)
    # any other standalone image: drop the alt text too, or pandoc's implicit_figures labels it
    # "Figure 1:" with the alt text (showcase GIFs are deliberately uncaptioned)
    body = re.sub(r"^!\[[^\]]+\]\(([^)]+)\)[ \t]*$", r"![](\1)", body, flags=re.M)
    # HTML images → markdown images
    body = re.sub(r'<img\s+[^>]*src="([^"]+)"[^>]*>', r"![](\1)", body)
    # <details> answers → visible paragraphs
    body = re.sub(r"<details>\s*<summary>([^<]*)</summary>", r"**\1.**", body)
    body = body.replace("</details>", "")
    body = re.sub(r"</?(div|p|br|table|tr|td|th|tbody|thead|center)[^>]*>", "", body)

    def fix_img(m: re.Match) -> str:
        rel = m.group(1)
        if rel.startswith(("http://", "https://", "/")):
            return m.group(0)
        p = (src_dir / rel).resolve()
        if not p.exists():
            return m.group(0)
        if p.suffix.lower() == ".gif":
            from PIL import Image
            png = tmp / (p.stem + "_still.png")
            Image.open(p).convert("RGB").save(png)
            return f"]({png})"
        return f"]({p})"

    body = re.sub(r"\]\(([^)\s]+\.(?:gif|png|jpg|jpeg|svg))\)", fix_img, body, flags=re.I)
    # GitHub-safe math back to pandoc math: ```math fences (GitHub strips the backslash of
    # \{ \, \; inside bare $$) become $$ blocks, and $`…`$ inline spans become $…$
    body = re.sub(r"^([ \t]*)```math[ \t]*\n(.*?)\n[ \t]*```[ \t]*$", r"\1$$\n\2\n\1$$", body, flags=re.M | re.S)
    body = re.sub(r"\$`(.+?)`\$", r"$\1$", body, flags=re.S)
    # GitHub cannot render \tag (Chrome collapses MathML mlabeledtr) so handouts number
    # equations with "\qquad (n)"; the PDF gets a real right-aligned \tag back
    body = re.sub(r"\\qquad \((\d+)\)[ \t]*$", r"\\tag{\1}", body, flags=re.M)
    body = greek_to_math(body)
    body = unescape_table_pipes(body)
    return body, meta


def greek_to_math(body: str) -> str:
    """Literal Greek letters in prose → math mode. DejaVu Serif's upright π reads as Cyrillic п
    in print (π0 looked like п0), so prose π / π0 / π₀ become $\\pi$ / $\\pi_0$. Code spans,
    code blocks and existing math are left alone."""
    parts = re.split(r"(```.*?```|`[^`\n]*`|\$\$.*?\$\$|\$[^$\n]+\$)", body, flags=re.S)
    for i in range(0, len(parts), 2):          # even indices are prose
        parts[i] = re.sub(r"π0\.5", r"$\\pi_{0.5}$", parts[i])   # before the π0 rule; "$\\pi$0.5" breaks pandoc math
        parts[i] = re.sub(r"π(?:₀|0(?![\d.]))", r"$\\pi_0$", parts[i])
        parts[i] = re.sub(r"π", r"$\\pi$", parts[i])
        parts[i] = parts[i].replace("≪", "$\\ll$").replace("≫", "$\\gg$")   # DejaVu Serif has no U+226A/B
    return "".join(parts)


def unescape_table_pipes(body: str) -> str:
    """GitHub needs `\\|` for a pipe inside a code span in a table cell; pandoc's markdown reader
    keeps the backslash (prints `<\\|image_pad\\|>`) but splits cells correctly on a bare `|`
    inside backticks, so drop the escape in code spans on table rows. Fenced blocks untouched."""
    out, fenced = [], False
    for line in body.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and line.lstrip().startswith("|"):
            line = re.sub(r"`[^`\n]*`", lambda m: m.group(0).replace("\\|", "|"), line)
        out.append(line)
    return "\n".join(out)


def build(module_dir: pathlib.Path, out_pdf: pathlib.Path) -> None:
    import pypandoc

    readme = module_dir / "README.md"
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = pathlib.Path(tmpd)
        body, meta = preprocess(readme.read_text(), module_dir, tmp)
        header = tmp / "header.tex"
        header.write_text(HEADER)
        md_path = tmp / "handout.md"
        front = "---\n" + "".join(f'{k}: "{v}"\n' for k, v in meta.items()) + "---\n\n"
        md_path.write_text(front + body)
        pypandoc.convert_file(
            str(md_path), "pdf", outputfile=str(out_pdf),
            extra_args=[
                "--pdf-engine=tectonic", "--toc", "--toc-depth=1",
                "-V", "geometry:margin=0.9in", "-V", "colorlinks=true", "-V", "linkcolor=NavyBlue",
                "-V", "fontsize=10pt", "-V", "mainfont=DejaVu Serif", "-V", "monofont=DejaVu Sans Mono",
                "-V", "monofontoptions=Scale=0.82", "-V", "documentclass=article",
                "--include-in-header", str(header),
                "--pdf-engine-opt=-Z", "--pdf-engine-opt=continue-on-errors",
            ],
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tracks", nargs="*", help="track names (default: all modules)")
    ap.add_argument("--out", default=None, help="output directory (default: next to each README)")
    args = ap.parse_args()
    if shutil.which("tectonic") is None:
        sys.exit("tectonic not on PATH")
    dirs = sorted(d for d in MODULES.iterdir() if d.is_dir() and (d / "README.md").exists() and d.name[:2].isdigit() and d.name[:2] != "00")
    if args.tracks:
        dirs = [d for d in dirs if d.name.split("_", 1)[1] in args.tracks]
    for d in dirs:
        out = pathlib.Path(args.out) / f"{d.name}.pdf" if args.out else d / "handout.pdf"
        out.parent.mkdir(parents=True, exist_ok=True)
        build(d, out)
        print(f"{d.name:14s} → {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
