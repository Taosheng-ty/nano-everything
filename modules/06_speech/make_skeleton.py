"""Generate ``nano_everything/speech/skeleton.py`` from ``speech/reference.py``.

Everything not in ``KEEP`` loses its body and becomes a spec'd stub: docstring kept
(``Args`` / ``Returns`` / ``Pitfalls`` are the spec), its ``Steps:`` moved into a ``# TODO``
block, and the grader command of the problem that owns it appended
(see ``scripts/skeleton_tools.py`` and ``docs/STYLE.md``, "Code").

Run from anywhere: ``python modules/06_speech/make_skeleton.py``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from skeleton_tools import Problem, check_problem_coverage, strip_bodies  # noqa: E402

REF = ROOT / "nano_everything/speech/reference.py"
OUT = ROOT / "nano_everything/speech/skeleton.py"
GRADER = "SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py"

# Bodies the student keeps: constructors, the mel-scale pair, the prenet wrapper and the metric.
KEEP = {
    "hz_to_mel", "mel_to_hz", "spectral_convergence",
    "CharVocab.__init__", "CharVocab.__len__",
    "Attention.__init__", "Block.__init__", "ConvSubsample.__init__", "ASRModel.__init__",
    "TTSModel.__init__", "TTSModel._prenet",
}

# The handout's problem boxes (modules/06_speech/README.md): which stub belongs to which problem.
PROBLEMS = [
    Problem("front_end", "§1", 3, "window or frame or spectrogram or filterbank or log_mel or resample",
            ["hann_window", "frame_signal", "stft_magnitude", "mel_filterbank", "log_mel_spectrogram", "resample"]),
    Problem("text_targets", "§2", 1, "vocab",
            ["normalize_text", "CharVocab.encode", "CharVocab.decode"]),
    Problem("asr_encoder", "§3", 3, "subsample or asr_forward",
            ["Attention.forward", "Block.forward", "padding_mask", "ConvSubsample.out_length",
             "ConvSubsample.forward", "ASRModel.forward"]),
    Problem("ctc", "§4", 3, "ctc and not beam", ["ctc_loss", "ctc_greedy_decode"]),
    Problem("ctc_beam", "§4", 1, "beam", ["ctc_prefix_beam_search"]),
    Problem("specaugment_wer", "§5", 1, "spec_augment or wer",
            ["spec_augment", "edit_distance", "word_error_rate"]),
    Problem("tts", "§6", 4, "tts or mel_to_linear or griffin",
            ["TTSModel._run", "TTSModel.forward", "TTSModel.generate", "mel_to_linear", "griffin_lim",
             "log_mel_to_audio"]),
]

HEADER_OLD = (
    '"""Speech models on top of the base Transformer blocks: ASR with CTC, and TTS as its mirror.\n\n'
    "Reference solution for ``modules/06_speech/README.md``. Pure PyTorch; ``torchaudio`` is used\n"
    "only in the tests, as the oracle the from-scratch pieces are checked against."
)
HEADER_NEW = (
    '"""Speech models on top of the base Transformer blocks: ASR with CTC, and TTS as its mirror — SKELETON.\n\n'
    "Fill in every ``raise NotImplementedError`` for ``modules/06_speech/README.md``. Each stub's\n"
    "docstring is the spec (arguments, shapes, return value, pitfalls) and its ``# TODO`` block lists\n"
    "the steps the reference takes and the grader that scores it;\n"
    "``SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py`` runs everything.\n"
    "Solution: ``speech/reference.py`` (resist peeking until a section passes). Pure PyTorch;\n"
    "``torchaudio`` is used only in the tests, as the oracle the from-scratch pieces are checked against."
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
    out = "\n".join(
        line + "  # noqa: F401"
        if line in ("import math", "import torch.nn.functional as F", "    scaled_dot_product_attention,")
        else line
        for line in out.split("\n")
    )
    OUT.write_text(out)
    print(f"stripped {len(stripped)}: " + ", ".join(stripped))


if __name__ == "__main__":
    main()
