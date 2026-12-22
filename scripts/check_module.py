"""Structural gate for a module: does ``modules/NN_<track>/`` meet the v2 handout + skeleton spec?

    python scripts/check_module.py 13_attn            # structure only (fast)
    python scripts/check_module.py 13_attn --tests    # + reference / skeleton pytest, ruff
    python scripts/check_module.py --all               # every module, structure only

Exit code 0 = every check passed. The checks are the mechanical half of
``docs/STYLE.md`` ("Required structure of a handout (v2)" and "Code"); judgment calls
(is the math right, are the written problems meaningful) are reviewed by a person.
"""
from __future__ import annotations

import argparse
import ast
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = sys.executable
HOST_PATHS = ("/mnt/nvme", "/home/toyng", "/fsx-alignment", "toyng_ws")


class Report:
    def __init__(self) -> None:
        self.fails: list[str] = []
        self.passes: list[str] = []

    def check(self, ok: bool, msg: str) -> bool:
        (self.passes if ok else self.fails).append(msg)
        return ok


def strip_fences(md: str, keep_math: bool = False) -> str:
    """Drop fenced code blocks (a line-walk, so a closing fence is never mistaken for an
    opening one); ```math fences are kept when keep_math is set."""
    out, fence, keep = [], None, False
    for ln in md.split("\n"):
        st = ln.strip()
        if fence is None and st.startswith("```"):
            fence, keep = st[:3], keep_math and st[3:].strip() == "math"
            if keep:
                out.append(ln)
            continue
        if fence is not None and st == fence:
            if keep:
                out.append(ln)
            fence = None
            continue
        if fence is None or keep:
            out.append(ln)
    return "\n".join(out)


def problem_blocks(md: str) -> list[tuple[str, str]]:
    """(name, text) for every ``> **Problem (name): ...`` blockquote."""
    out = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"> \*\*Problem \(([^)]+)\):", lines[i])
        if m:
            j = i
            while j < len(lines) and lines[j].startswith(">"):
                j += 1
            out.append((m.group(1), "\n".join(lines[i:j])))
            i = j
        else:
            i += 1
    return out


def test_names(mod: pathlib.Path) -> list[str]:
    """Every ``test_*`` function in the module's test file(s), including methods."""
    names = []
    for tf in sorted(mod.glob("test_*.py")):
        for node in ast.walk(ast.parse(tf.read_text())):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                names.append(node.name)
    return names


def k_matches(expr: str, names: list[str]) -> set[str]:
    """Approximate pytest ``-k`` selection: substring match of each term against the test name,
    combined with and / or / not / parentheses."""
    tokens = re.findall(r"\(|\)|\b(?:and|or|not)\b|[\w\-\.\[\]]+", expr)
    py = " ".join(t if t in ("(", ")", "and", "or", "not") else f"({t!r} in name)" for t in tokens)
    try:
        return {name for name in names if eval(py, {"__builtins__": {}}, {"name": name})}
    except SyntaxError:
        return set()


def grader_filters(block: str) -> list[str]:
    """``-k`` expressions on grader command lines (pytest / test_with_impl.py) of a Problem box."""
    return [m for line in block.splitlines() if "pytest" in line or "test_with_impl.py" in line
            for m in re.findall(r'-k "([^"]+)"', line)]


def anchor(h: str) -> str:
    a = re.sub(r"[^\w\- ]", "", h.strip().lower())
    return a.replace(" ", "-")


def check_readme(mod: pathlib.Path, r: Report) -> None:
    md_path = mod / "README.md"
    if not r.check(md_path.exists(), "README.md exists"):
        return
    md = md_path.read_text()
    lines = md.splitlines()
    num = mod.name[:2]
    r.check(bool(re.match(rf"# Module {int(num)}: ", lines[0])), f"line 1 is '# Module {int(num)}: …'")
    r.check("*Part of [nano-everything](../../README.md), module" in md, "banner links ../../README.md")
    for key in ("**Contents.**", "**What you will learn.**", "**Budget.**"):
        r.check(key in md, f"front matter has {key}")
    nums = [int(x) for x in re.findall(r"\\qquad \((\d+)\)[ \t]*$", md, flags=re.M)]
    r.check(len(nums) >= 6, f"≥ 6 numbered equations '\\qquad (n)' (found {len(nums)})")
    r.check(nums == list(range(1, len(nums) + 1)), "equation numbers are 1..n in order")
    # GitHub's math renderer: \operatorname / \phantom are blocked, \tag collapses the equation
    # (MathML mlabeledtr in Chrome), \_ inside \text/\texttt errors, a mid-line "\\ " row break
    # is eaten. Worse, Markdown strips the backslash of \{ \, \; \! \# \| inside bare $$…$$ and
    # $…$ (\, becomes a comma), so display math is a ```math fence and an inline span that
    # contains a backslash-escaped punctuation character uses the $`…`$ form.
    prose = strip_fences(md, keep_math=True)                          # keep ```math fences, drop code
    r.check("\\operatorname" not in prose, "no \\operatorname (GitHub: 'macros are not allowed'); use \\mathrm")
    r.check("\\phantom" not in prose and "\\hphantom" not in prose, "no \\phantom/\\hphantom (GitHub blocks them); use \\hspace{1.6em}")
    r.check("\\tag{" not in prose, "no \\tag{n} (GitHub collapses the equation); number with '\\qquad (n)'")
    r.check(not re.search(r"\\(?:text|texttt)\{[^}]*\\_", prose), "no \\_ inside \\text/\\texttt (GitHub errors); use \\textunderscore or \\mathtt")
    bare_dd = [i + 1 for i, ln in enumerate(lines) if ln.strip() == "$$"]
    r.check(not bare_dd, "display math is a ```math fence, not $$ (GitHub strips \\{ \\, \\; inside $$)" + (f" (lines {bare_dd})" if bare_dd else ""))
    fences = re.findall(r"```math\n(.*?)\n[ \t]*```", prose, re.S)
    mid = [ln for b in fences for ln in b.split("\n") if "\\\\" in ln and not ln.rstrip().endswith("\\\\")]
    r.check(not mid, "row breaks '\\\\' end their line inside math fences (GitHub eats a mid-line one)" + (f" ({len(mid)} lines)" if mid else ""))
    inline_src = re.sub(r"```math.*?```", "", prose, flags=re.S)
    inline_src = re.sub(r"`[^`\n]*`", "", inline_src)                  # code spans and $`…`$ math
    esc = [t for t in re.findall(r"(?<![$`\\])\$(?!`)([^$\n]*(?:\n[^$\n]*)?)\$", inline_src)
           if re.search(r"\\[!-/:-@\[\]^_`{|}~]", t.replace("\\\\", ""))]
    r.check(not esc, "inline math with \\{ \\, \\; \\! \\# \\| \\_ uses the $`…`$ form (bare $…$ loses the backslash on GitHub)" + (f" ({len(esc)}: {esc[0][:40]!r})" if esc else ""))
    math_src = "\n".join(fences) + "\n".join(re.findall(r"\$`(.+?)`\$", prose, re.S)) + "\n".join(re.findall(r"(?<![$`\\])\$(?!`)([^$\n]*(?:\n[^$\n]*)?)\$", inline_src))
    lt = re.findall(r"<[A-Za-z]\w*", math_src)
    r.check(not lt, "no '<' directly followed by a letter inside math (GitHub's sanitizer reads '<a' as an HTML tag and truncates the equation); write '< a'" + (f" ({lt[:3]})" if lt else ""))
    figs = re.findall(r"^\*Figure (\d+)\.", md, flags=re.M)
    r.check(len(figs) >= 1, f"≥ 1 captioned figure (found {len(figs)})")
    imgs = re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", md) + re.findall(r'<img[^>]*src="([^"]+)"', md)
    missing = [p for p in imgs if not p.startswith("http") and not (mod / p).exists()]
    r.check(not missing, f"all {len(imgs)} images exist" + (f" (missing {missing})" if missing else ""))
    probs = problem_blocks(md)
    r.check(len(probs) >= 3, f"≥ 3 Problem boxes (found {len(probs)})")
    no_deliv = [n for n, t in probs if "**Deliverable:**" not in t]
    r.check(not no_deliv, "every Problem box has a Deliverable" + (f" (missing in {no_deliv})" if no_deliv else ""))
    bad_title = [n for n, t in probs if not re.match(r"> \*\*Problem \([^)]+\): .+ \((\d+|\d+ \+ \d+) points?\)\*\*", t.splitlines()[0])]
    r.check(not bad_title, "Problem titles are 'Problem (name): Title (N points)' or '(N + M points)'" + (f" ({bad_title})" if bad_title else ""))
    roman = [i + 1 for i, ln in enumerate(lines) if re.match(r">\s*\((?:i{1,3}|iv|v|vi{0,3})\)", ln)]
    r.check(not roman, "no blockquote line starts with a roman numeral (pandoc makes it a list item)" + (f" (lines {roman})" if roman else ""))
    wrapped, in_math = [], False                   # skip ```math fences: "+ \\tfrac" is fine there
    for i, ln in enumerate(lines):
        if ln.strip() == "```math" or (in_math and ln.strip() == "```"):
            in_math = not in_math
        elif not in_math and re.match(r"\s*[-*+]\s+\\[A-Za-z]", ln):
            wrapped.append(i + 1)
    r.check(not wrapped, "no line starts with '- \\cmd' (wrapped math that Markdown parses as a list item)" + (f" (lines {wrapped})" if wrapped else ""))
    names = test_names(mod)
    sel: dict[str, set[str]] = {}
    terms: dict[str, set[str]] = {}
    empty = []
    for n, t in probs:
        fl = grader_filters(t)
        if not fl:
            continue
        sel[n] = set().union(*(k_matches(f, names) for f in fl))
        terms[n] = {tok for f in fl for tok in re.findall(r"[\w\-\.\[\]]+", f) if tok not in ("and", "or", "not")}
        if not sel[n]:
            empty.append(n)
    r.check(not empty, "every grader -k filter selects at least one test" + (f" (none: {empty})" if empty else ""))
    leaks = []
    keys = list(sel)
    for a_i, a in enumerate(keys):
        for b in keys[a_i + 1:]:
            shared_terms = terms[a] & terms[b]
            for tname in sorted(sel[a] & sel[b]):
                if not any(term in tname for term in shared_terms):   # a test both filters name explicitly is a deliberate share
                    leaks.append(f"{tname} ({a} ∩ {b})")
    r.check(not leaks, "grader -k filters do not leak into each other's tests" + (f" ({leaks})" if leaks else ""))
    written = sum(len(re.findall(r"\*Written", t)) for _, t in probs)
    r.check(written >= 2, f"≥ 2 written problem parts (found {written})")
    details = len(re.findall(r"<details>", md))
    r.check(details >= written, f"Appendix D has an answer block per written part ({details} blocks, {written} parts)")
    order = ["## Appendix A: how this maps to the real system", "## Appendix B", "## Appendix C: scoring",
             "## Appendix D: answers to the written problems", "## References"]
    pos = [md.find(h) for h in order]
    r.check(all(p >= 0 for p in pos), "appendices A, B, C, D and References present")
    r.check(pos == sorted(pos), "appendices in order A, B, C, D, References")
    refs = re.findall(r"^\d+\. .+", md[pos[-1]:] if pos[-1] >= 0 else "", flags=re.M)
    r.check(len(refs) >= 5, f"≥ 5 numbered references (found {len(refs)})")
    prose = strip_fences(md[: pos[-1] if pos[-1] >= 0 else len(md)])                           # citations are counted in prose only,
    prose = re.sub(r"`[^`\n]*`", "", prose)                                                       # not inside code spans or blocks
    cites = {int(c) for grp in re.findall(r"\[(\d+(?:, ?\d+)*)\]", prose) for c in re.split(r", ?", grp)}
    r.check(bool(cites) and max(cites, default=0) <= len(refs), f"citations [n] all ≤ number of references ({len(cites)} distinct)")
    r.check("## Appendix C: scoring" in md and "Written" in md[md.find("## Appendix C: scoring"):md.find("## Appendix D")], "scoring table has a Written column")
    r.check("DIVERGENT" not in md, "Appendix A verdicts are only SAME / SIMPLIFIED / OMITTED (no DIVERGENT)")
    heads = {anchor(h) for h in re.findall(r"^#{1,6} (.+)$", md, flags=re.M)}
    bad_anchor = [a for a in re.findall(r"\]\(#([^)]+)\)", md) if a not in heads]
    r.check(not bad_anchor, "all in-page anchors resolve" + (f" (bad: {bad_anchor})" if bad_anchor else ""))
    hosts = [h for h in HOST_PATHS if h in md]
    r.check(not hosts, "no host paths" + (f" (found {hosts})" if hosts else ""))
    r.check(len(md.split()) >= 6000, f"≥ 6000 words (found {len(md.split())})")
    pdf = mod / "handout.pdf"
    r.check(pdf.exists() and pdf.stat().st_mtime >= md_path.stat().st_mtime, "handout.pdf exists and is newer than README.md")
    if pdf.exists():
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import fitz
            bad = [i + 1 for i, page in enumerate(fitz.open(pdf)) if "\x00" in page.get_text()]
            r.check(not bad, "handout.pdf has no missing-glyph characters (U+0000; a symbol the font lacks)" + (f" (pages {bad})" if bad else ""))
        except ImportError:
            pass


def stripped_functions(skel_src: str) -> list[tuple[str, ast.FunctionDef]]:
    out = []

    def visit(node, prefix=""):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                visit(ch, ch.name + ".")
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(isinstance(n, ast.Raise) and isinstance(getattr(n.exc, "id", None) or getattr(getattr(n.exc, "func", None), "id", None), str)
                       and "NotImplementedError" in ast.unparse(n.exc) for n in ast.walk(ch)):
                    out.append((prefix + ch.name, ch))
            elif isinstance(ch, (ast.If, ast.Try)):
                visit(ch, prefix)

    visit(ast.parse(skel_src))
    return out


def check_code(mod: pathlib.Path, track: str, r: Report) -> None:
    pkg = ROOT / "nano_everything" / track
    skel, ref = pkg / "skeleton.py", pkg / "reference.py"
    if not r.check(skel.exists() and ref.exists(), "skeleton.py and reference.py exist"):
        return
    ssrc, rsrc = skel.read_text(), ref.read_text()
    # a function that raises NotImplementedError in the reference too is an interface, not a stub
    ref_raising = {q for q, _ in stripped_functions(rsrc)}
    stubs = [(q, fn) for q, fn in stripped_functions(ssrc) if q not in ref_raising]
    r.check(len(stubs) >= 5, f"≥ 5 stubs in skeleton (found {len(stubs)})")
    slines = ssrc.splitlines()
    no_todo, no_grader, no_steps = [], [], []
    for q, fn in stubs:
        body = "\n".join(slines[fn.lineno - 1:fn.end_lineno])
        if "# TODO — Problem (" not in body:
            no_todo.append(q)
        if "# Grader:" not in body:
            no_grader.append(q)
        if not re.search(r"#   1\. ", body):
            no_steps.append(q)
    r.check(not no_todo, "every stub has a '# TODO — Problem (…)' header" + (f" (missing: {no_todo})" if no_todo else ""))
    r.check(not no_grader, "every stub has a '# Grader:' line" + (f" (missing: {no_grader})" if no_grader else ""))
    r.check(not no_steps, "every stub lists numbered steps" + (f" (missing: {no_steps})" if no_steps else ""))
    # reference docstrings of the stripped functions
    rfuncs = {}

    def visit(node, prefix=""):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                visit(ch, ch.name + ".")
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                rfuncs[prefix + ch.name] = ch
            elif isinstance(ch, (ast.If, ast.Try)):
                visit(ch, prefix)

    visit(ast.parse(rsrc))
    rlines = rsrc.splitlines()
    weak = []
    for q, _ in stubs:
        fn = rfuncs.get(q)
        doc = ast.get_docstring(fn) if fn else None
        if not doc or not re.search(r"^\s*(Args|Arguments):", doc, flags=re.M) or not re.search(r"^\s*(Returns|Yields):", doc, flags=re.M) \
                or not re.search(r"^\s*Steps:", doc, flags=re.M):
            weak.append(q)
            continue
        node = fn.body[0]
        if not rlines[node.end_lineno - 1].strip().startswith(('"""', "'''")):
            weak.append(q + " (closing quotes not on own line)")
    r.check(not weak, "reference docstrings of stubs have Args/Returns/Steps, closing quotes alone" + (f" (weak: {weak})" if weak else ""))
    hosts = [h for h in HOST_PATHS if h in ssrc or h in rsrc]
    r.check(not hosts, "no host paths in code" + (f" ({hosts})" if hosts else ""))
    mk = mod / "make_skeleton.py"
    if r.check(mk.exists(), "make_skeleton.py exists"):
        r.check("skeleton_tools" in mk.read_text() and "PROBLEMS" in mk.read_text(), "make_skeleton.py uses skeleton_tools and a PROBLEMS list")
        before = ssrc
        proc = subprocess.run([PY, str(mk)], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        after = skel.read_text()
        if after != before:
            skel.write_text(before)
        r.check(proc.returncode == 0 and after == before, "make_skeleton.py reproduces the committed skeleton" + ("" if proc.returncode == 0 else f" (exit {proc.returncode}: {proc.stderr[-300:]})"))
    r.check((mod / "make_figures.py").exists(), "make_figures.py exists")


def run_tests(mod: pathlib.Path, track: str, r: Report) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)}
    env.setdefault("NANO_DATA", str(ROOT / "data"))
    var = f"{track.upper()}_IMPL"
    if track == "engine":
        cmds = {"reference": [PY, "test_with_impl.py", "reference", "--engine", "reference", "modules/01_engine/test_engine.py"],
                "skeleton": [PY, "test_with_impl.py", "reference", "--engine", "skeleton", "modules/01_engine/test_engine.py"]}
    else:
        cmds = {"reference": [PY, "-m", "pytest", str(mod), "-q"], "skeleton": [PY, "-m", "pytest", str(mod), "-q"]}
    for impl, cmd in cmds.items():
        e = {**env, var: impl}
        proc = subprocess.run(cmd, capture_output=True, text=True, env=e, cwd=ROOT, timeout=1800)
        tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr.strip()[-200:]
        if impl == "reference":
            r.check(proc.returncode == 0 and " failed" not in tail and " error" not in tail, f"reference tests pass ({tail})")
        else:
            r.check(" failed" in tail and " error" not in tail, f"skeleton tests fail without errors ({tail})")
    proc = subprocess.run([PY, "-m", "ruff", "check", str(ROOT / "nano_everything" / track), str(mod), "-q"], capture_output=True, text=True, cwd=ROOT)
    r.check(proc.returncode == 0, "ruff clean" + ("" if proc.returncode == 0 else f": {proc.stdout[-400:]}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("module", nargs="?", help="e.g. 13_attn")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--tests", action="store_true", help="also run pytest (reference + skeleton) and ruff")
    args = ap.parse_args()
    mods = sorted(d for d in (ROOT / "modules").iterdir() if d.is_dir() and d.name[:2].isdigit() and d.name[:2] != "00") if args.all \
        else [ROOT / "modules" / args.module]
    worst = 0
    for mod in mods:
        track = mod.name.split("_", 1)[1]
        r = Report()
        check_readme(mod, r)
        check_code(mod, track, r)
        if args.tests:
            run_tests(mod, track, r)
        print(f"== {mod.name}: {len(r.passes)} passed, {len(r.fails)} failed")
        for f in r.fails:
            print("   FAIL", f)
        worst = max(worst, 1 if r.fails else 0)
    sys.exit(worst)


if __name__ == "__main__":
    main()
