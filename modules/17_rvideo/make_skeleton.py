"""Generate ``nano_everything/rvideo/skeleton.py`` from ``rvideo/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/17_rvideo/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/rvideo/reference.py"
OUT = ROOT / "nano_everything/rvideo/skeleton.py"
GRADER = "RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py"

KEEP = {  # glue / boilerplate left intact in the skeleton
    "camel_to_words", "class_phrase", "caption", "all_captions", "class_of_caption", "to_float", "ClipDataset.*",
    "augment", "_triple", "CausalConv3d.__init__", "ChannelRMSNorm.__init__", "ResBlock3d.__init__", "SpatialDown.*",
    "SpatialUp.*", "TemporalDown.__init__", "TemporalUp.__init__", "VAEConfig.*", "CausalVAE.__init__",
    "CausalVAE.forward", "CausalVAE.reconstruct", "LatentStats.*", "ConvBlock3d.*", "ActionClassifier.__init__",
    "ActionClassifier.forward", "classifier_augment", "repeat_first_frame", "random_same_class", "ContinuationScores",
    "continuation_scores", "LatentVideoModel.__init__", "LatentVideoModel.device", "LatentVideoModel.generate",
}

# The handout's problem boxes (modules/17_rvideo/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("rvideo_data", "§1", 1, "resample or windows or crop or dataset or captions",
            ["resample_indices", "windows", "center_crop_resize"]),
    Problem("causal_vae", "§2", 4,
            "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize_and_kl",
            ["CausalConv3d.forward", "ChannelRMSNorm.forward", "ResBlock3d.forward", "TemporalDown.forward",
             "TemporalUp.forward", "CausalVAE.encode", "CausalVAE.decode", "reparameterize", "latent_frame_of"]),
    Problem("vae_objective", "§3", 2, "gradient_difference or loss_terms or bilinear_baseline or reparameterize_and_kl",
            ["kl_divergence", "gradient_difference_loss", "vae_loss", "bilinear_baseline"]),
    Problem("latent_dit", "§4", 3, "latent_dit_config or latent_stats or latent_flow or sample_latent or generate",
            ["latent_dit_config", "latent_flow_loss", "sample_latent", "LatentVideoModel.encode_first_frame"]),
    Problem("judge", "§5", 1, "classifier or judge", ["ActionClassifier.features", "judge"]),
    Problem("evaluation", "§6", 1, "frechet or motion", ["frechet_distance", "motion_magnitude"]),
]

HEADER_OLD = "Reference solution for ``modules/17_rvideo/README.md`` (Module 17)."
HEADER_NEW = (
    "SKELETON for ``modules/17_rvideo/README.md`` (Module 17) — fill in every ``raise NotImplementedError``.\n"
    "Each stub's docstring is the spec (arguments, shapes, return value, pitfalls) and its ``# TODO`` block\n"
    "lists the steps the reference takes and the grader that scores it;\n"
    "``RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py`` runs everything.\n"
    "Solution: ``rvideo/reference.py`` (resist peeking until a section passes)."
)


def keep(qualname: str) -> bool:
    return qualname in KEEP or f"{qualname.split('.')[0]}.*" in KEEP


def main() -> None:
    src = REF.read_text()
    out, stripped = strip_bodies(src, keep, PROBLEMS, GRADER)
    unclaimed = check_problem_coverage(PROBLEMS, stripped)
    assert not unclaimed, f"stripped functions with no problem: {unclaimed}"
    assert HEADER_OLD in out
    out = out.replace(HEADER_OLD, HEADER_NEW)
    # the stripped bodies used these imports; keep them for the student without lint noise
    out = out.replace("import math\n", "import math  # noqa: F401  (needed by your implementation)\n")
    out = out.replace("import re\n", "import re  # noqa: F401\n")
    out = out.replace("import numpy as np\n", "import numpy as np  # noqa: F401\n")
    out = out.replace("import torch.nn.functional as F\n", "import torch.nn.functional as F  # noqa: F401\n")
    out = out.replace("    psnr, sample_t_logit_normal, ssim,\n)", "    psnr, sample_t_logit_normal, ssim,  # noqa: F401\n)")
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
