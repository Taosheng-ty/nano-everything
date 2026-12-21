"""Generate ``nano_everything/audio/skeleton.py`` from ``audio/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/11_audio/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/audio/reference.py"
OUT = ROOT / "nano_everything/audio/skeleton.py"
GRADER = "AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py"

KEEP = {
    # constructors and plumbing stay; the student writes the mechanisms
    "chars_to_text_ids",
    "CausalConv1d.__init__", "CausalConvTranspose1d.__init__", "ResidualUnit.__init__",
    "EncoderBlock.__init__", "EncoderBlock.forward", "DecoderBlock.__init__", "DecoderBlock.forward",
    "Encoder.__init__", "Decoder.__init__",
    "kmeans", "VectorQuantizer.__init__", "VectorQuantizer.init_from", "VectorQuantizer.dequantize",
    "VectorQuantizer._inited", "ResidualVQ.__init__", "SplitResidualVQ.__init__", "SplitResidualVQ.encode",
    "SplitResidualVQ.decode",
    "Codec.__init__", "Codec._pad", "codec_loss", "snr_db",
    "AudioLMConfig.*", "AudioLM.__init__", "AudioLM.load_base_lm",
    "collate_streams", "sample_logits", "_next_tokens",
}

# The handout's problem boxes (modules/11_audio/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("codec_convs", "§1", 2, "causal or encoder_decoder",
            ["CausalConv1d.forward", "CausalConvTranspose1d.forward", "ResidualUnit.forward",
             "Encoder.forward", "Decoder.forward"]),
    Problem("rvq", "§2", 4, "rvq or vq_ema or codebook_usage or split_rvq",
            ["VectorQuantizer.quantize", "VectorQuantizer.ema_update", "VectorQuantizer.forward",
             "ResidualVQ.forward", "ResidualVQ.encode", "ResidualVQ.decode", "SplitResidualVQ.forward",
             "codebook_usage", "bitrate_bps"]),
    Problem("codec_losses", "§3", 2, "mel_loss or distill or sine",
            ["Codec.forward", "Codec.encode", "Codec.decode", "multi_scale_mel_loss", "distill_loss"]),
    Problem("delay_pattern", "§4", 2, "delay_pattern", ["delay_pattern", "undelay_pattern"]),
    Problem("audio_lm", "§5", 3, "audio_lm or load_base or stream_loss",
            ["AudioLM.embed", "AudioLM.forward", "stream_loss"]),
    Problem("alignment_streams", "§6", 3, "forced_align or word_start or build_tts or build_slm",
            ["ctc_forced_align", "word_start_frames", "monologue_stream", "build_tts_sequence", "build_slm_sequence"]),
    Problem("sampling", "§7", 3, "sample_logits or tts_generate or finish_delay or forced_monologue or fill_acoustic",
            ["finish_delay", "tts_generate", "fill_acoustic", "slm_continue", "tts_forced_monologue"]),
]

HEADER_OLD = "Reference solution for ``modules/11_audio/README.md``. The ideas, in order of the handout:"
HEADER_NEW = (
    "SKELETON for ``modules/11_audio/README.md``. Fill in every ``raise NotImplementedError``. Each stub's\n"
    "docstring is the spec (arguments, shapes, return value, pitfalls) and its ``# TODO`` block lists the\n"
    "steps the reference takes and the grader that scores it;\n"
    "``AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py`` runs everything.\n"
    "Solution: ``audio/reference.py`` (resist peeking until a section passes). The ideas, in order of the handout:"
)
FUTURE = "from __future__ import annotations\n"


def keep(qualname: str) -> bool:
    return qualname in KEEP or f"{qualname.split('.')[0]}.*" in KEEP


def main() -> None:
    src = REF.read_text()
    out, stripped = strip_bodies(src, keep, PROBLEMS, GRADER)
    unclaimed = check_problem_coverage(PROBLEMS, stripped)
    assert not unclaimed, f"stripped functions with no problem: {unclaimed}"
    assert HEADER_OLD in out and FUTURE in out
    out = out.replace(HEADER_OLD, HEADER_NEW)
    # the stripped bodies used these imports; keep them for the student without lint noise
    out = out.replace(FUTURE, FUTURE + "\n# ruff: noqa: F401  (imports kept for the student)\n", 1)
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
