# Handouts

The project README (one level up) explains what nano-everything is and how to get started.
![one clip per module](showreel.gif)

This directory holds the handouts, the style guide they follow, and the samples and
results each reference solution produced.

| Module | Handout | Samples / results |
|---|---|---|
| 1 | [Build an LLM Serving Engine](engine_tutorial.md) | "Try it" section in the handout |
| 2 | [Teach Your Language Model to See](vlm_tutorial.md) | [vlm_samples.md](vlm_samples.md) |
| 3 | [Diffusion as a Language Model](dlm_tutorial.md) | [dlm_samples.md](dlm_samples.md) |
| 4 | [Text + Image → Image with a Flow-Matching DiT](imggen_tutorial.md) | [imggen_samples.md](imggen_samples.md) |
| 5 | [Text + Image → Video with a Diffusion Transformer](video_tutorial.md) | [video_results.md](video_results.md) |
| 6 | [Speech: ASR with CTC, and TTS as its Mirror](speech_tutorial.md) | [speech_samples.md](speech_samples.md) |
| 7 | [JEPA World Models](jepa_tutorial.md) | [jepa_results.md](jepa_results.md) |
| 8 | [Decision Models](decision_tutorial.md) | [decision_results.md](decision_results.md) |
| 9 | [Mixture of Experts](moe_tutorial.md) | [moe_results.md](moe_results.md) |
| 10 | [Hear and See: an Omni-Modal LM](omni_tutorial.md) | [omni_samples.md](omni_samples.md) |
| 11 | [Speech In, Speech Out: Neural Codecs and Audio Language Models](audio_tutorial.md) | [audio_samples.md](audio_samples.md) |
| 12 | [Contrastive Vision-Language Pretraining — CLIP and SigLIP](clip_tutorial.md) | [clip_samples.md](clip_samples.md) |
| 13 | [Attention Variants — GQA, MLA, Sliding Window, and State-Space Layers](attn_tutorial.md) | [attn_results.md](attn_results.md) |
| 14 | [Autoregressive Image Generation — a VQ Tokenizer and a Janus-Style Unified Model](arimg_tutorial.md) | [arimg_samples.md](arimg_samples.md) |
| 15 | [Vision-Language-Action — from Pixels and Instructions to Actions](vla_tutorial.md) | [vla_results.md](vla_results.md) |
| 16 | [Quantization — Serving the Base Model in 8 and 4 Bits](quant_tutorial.md) | [quant_results.md](quant_results.md) |
| 17 | [Real Video — Text + Image → Video in the Latent Space of a 3-D Causal VAE](rvideo_tutorial.md) | [rvideo_samples.md](rvideo_samples.md) |

Every handout follows [STYLE.md](STYLE.md): numbered sections, a problem box per section
with a `-k` test filter, a "Notice" paragraph with the researcher's takeaway, a training
section with GPU-hours, a "Try it" section whose output was pasted from a real run, and a
scoring appendix.

Selecting which implementation the tests grade:

```bash
# Module 1 uses the shared harness
python test_with_impl.py mine --engine skeleton tests/test_engine.py -k static_cache

# every other module uses an environment variable; the default is "reference"
VLM_IMPL=skeleton python -m pytest tests/test_vlm.py -k patchify
DLM_IMPL=skeleton python -m pytest tests/test_dlm.py -k forward_process
```

The variable is the upper-cased track name plus `_IMPL`; tracks are `engine`, `vlm`, `dlm`,
`imggen`, `video`, `speech`, `jepa`, `decision`, `moe`, `omni`, `audio`, `clip`, `attn`, `arimg`,
`vla`, `quant`, `rvideo`.
