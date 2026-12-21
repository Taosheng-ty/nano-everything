"""Regenerate nano_everything/rvideo/skeleton.py from rvideo/reference.py (run from the repo root)."""
import ast
import pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
src = (ROOT / "nano_everything/rvideo/reference.py").read_text()
lines = src.splitlines(keepends=True)
tree = ast.parse(src)
KEEP = {  # glue / boilerplate left intact in the skeleton
    "camel_to_words", "class_phrase", "caption", "all_captions", "class_of_caption", "to_float", "ClipDataset.*",
    "augment", "_triple", "CausalConv3d.__init__", "ChannelRMSNorm.__init__", "ResBlock3d.__init__", "SpatialDown.*",
    "SpatialUp.*", "TemporalDown.__init__", "TemporalUp.__init__", "VAEConfig.*", "CausalVAE.__init__",
    "CausalVAE.forward", "CausalVAE.reconstruct", "LatentStats.*", "ConvBlock3d.*", "ActionClassifier.__init__",
    "ActionClassifier.forward", "classifier_augment", "repeat_first_frame", "random_same_class", "ContinuationScores",
    "continuation_scores", "LatentVideoModel.__init__", "LatentVideoModel.device", "LatentVideoModel.generate",
}
def keep(q):
    return q in KEEP or f"{q.split('.')[0]}.*" in KEEP
targets = []
def visit(node, prefix=""):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            visit(child, child.name + ".")
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            q = prefix + child.name
            if not keep(q):
                targets.append((q, child))
visit(tree)
for q, fn in sorted(targets, key=lambda t: -t[1].lineno):
    body = fn.body
    has_doc = isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str)
    first_stmt = body[1] if has_doc and len(body) > 1 else body[0]
    indent = " " * first_stmt.col_offset
    repl = f"{indent}# TODO\n{indent}raise NotImplementedError\n"
    if has_doc:
        lines[body[0].end_lineno:fn.end_lineno] = [repl]
    else:
        lines[body[0].lineno - 1:fn.end_lineno] = [repl]
out = "".join(lines)
out = out.replace("Reference solution for ``modules/17_rvideo/README.md`` (Module 17).",
    "SKELETON for ``modules/17_rvideo/README.md`` (Module 17) — fill in every ``raise NotImplementedError``.\nThe docstrings are the spec; ``modules/17_rvideo/test_rvideo.py`` is the grader:\n\n    RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py\n\nSolution: ``rvideo/reference.py`` (resist peeking until a section passes).")
out = out.replace("import math\n", "import math  # noqa: F401  (needed by your implementation)\n")
out = out.replace("import re\n", "import re  # noqa: F401\n")
out = out.replace("import numpy as np\n", "import numpy as np  # noqa: F401\n")
out = out.replace("import torch.nn.functional as F\n", "import torch.nn.functional as F  # noqa: F401\n")
out = out.replace("    psnr, sample_t_logit_normal, ssim,\n)", "    psnr, sample_t_logit_normal, ssim,  # noqa: F401\n)")
(ROOT / "nano_everything/rvideo/skeleton.py").write_text(out)
ast.parse(out)
print(len(targets), "stripped:", ", ".join(q for q, _ in targets))
