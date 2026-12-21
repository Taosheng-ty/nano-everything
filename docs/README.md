# Handouts

The project README (one level up) explains what nano-everything is and how to get started.
![one clip per module](showreel.gif)

Each module lives in `modules/NN_<track>/`: the handout (`README.md`), its grader
(`test_<track>.py`), and the samples and results the reference solution produced. This
directory holds the style guide, the hero images and this index.

| Module | Handout | PDF | Samples / results |
|---|---|---|---|
| 1 | [Build an LLM Serving Engine](../modules/01_engine/README.md) | [handout.pdf](../modules/01_engine/handout.pdf) | "Try it" section in the handout |
| 2 | [Teach Your Language Model to See](../modules/02_vlm/README.md) | [handout.pdf](../modules/02_vlm/handout.pdf) | [../modules/02_vlm/samples.md](../modules/02_vlm/samples.md) |
| 3 | [Diffusion as a Language Model](../modules/03_dlm/README.md) | [handout.pdf](../modules/03_dlm/handout.pdf) | [../modules/03_dlm/samples.md](../modules/03_dlm/samples.md) |
| 4 | [Text + Image → Image with a Flow-Matching DiT](../modules/04_imggen/README.md) | [handout.pdf](../modules/04_imggen/handout.pdf) | [../modules/04_imggen/samples.md](../modules/04_imggen/samples.md) |
| 5 | [Text + Image → Video with a Diffusion Transformer](../modules/05_video/README.md) | [handout.pdf](../modules/05_video/handout.pdf) | [../modules/05_video/results.md](../modules/05_video/results.md) |
| 6 | [Speech: ASR with CTC, and TTS as its Mirror](../modules/06_speech/README.md) | [handout.pdf](../modules/06_speech/handout.pdf) | [../modules/06_speech/samples.md](../modules/06_speech/samples.md) |
| 7 | [JEPA World Models](../modules/07_jepa/README.md) | [handout.pdf](../modules/07_jepa/handout.pdf) | [../modules/07_jepa/results.md](../modules/07_jepa/results.md) |
| 8 | [Decision Models](../modules/08_decision/README.md) | [handout.pdf](../modules/08_decision/handout.pdf) | [../modules/08_decision/results.md](../modules/08_decision/results.md) |
| 9 | [Mixture of Experts](../modules/09_moe/README.md) | [handout.pdf](../modules/09_moe/handout.pdf) | [../modules/09_moe/results.md](../modules/09_moe/results.md) |
| 10 | [Hear and See: an Omni-Modal LM](../modules/10_omni/README.md) | [handout.pdf](../modules/10_omni/handout.pdf) | [../modules/10_omni/samples.md](../modules/10_omni/samples.md) |
| 11 | [Speech In, Speech Out: Neural Codecs and Audio Language Models](../modules/11_audio/README.md) | [handout.pdf](../modules/11_audio/handout.pdf) | [../modules/11_audio/samples.md](../modules/11_audio/samples.md) |
| 12 | [Contrastive Vision-Language Pretraining — CLIP and SigLIP](../modules/12_clip/README.md) | [handout.pdf](../modules/12_clip/handout.pdf) | [../modules/12_clip/samples.md](../modules/12_clip/samples.md) |
| 13 | [Attention Variants — GQA, MLA, Sliding Window, and State-Space Layers](../modules/13_attn/README.md) | [handout.pdf](../modules/13_attn/handout.pdf) | [../modules/13_attn/results.md](../modules/13_attn/results.md) |
| 14 | [Autoregressive Image Generation — a VQ Tokenizer and a Janus-Style Unified Model](../modules/14_arimg/README.md) | [handout.pdf](../modules/14_arimg/handout.pdf) | [../modules/14_arimg/samples.md](../modules/14_arimg/samples.md) |
| 15 | [Vision-Language-Action — from Pixels and Instructions to Actions](../modules/15_vla/README.md) | [handout.pdf](../modules/15_vla/handout.pdf) | [../modules/15_vla/results.md](../modules/15_vla/results.md) |
| 16 | [Quantization — Serving the Base Model in 8 and 4 Bits](../modules/16_quant/README.md) | [handout.pdf](../modules/16_quant/handout.pdf) | [../modules/16_quant/results.md](../modules/16_quant/results.md) |
| 17 | [Real Video — Text + Image → Video in the Latent Space of a 3-D Causal VAE](../modules/17_rvideo/README.md) | [handout.pdf](../modules/17_rvideo/handout.pdf) | [../modules/17_rvideo/samples.md](../modules/17_rvideo/samples.md) |
| 18 | [Speculative Decoding — Draft Models, Medusa, EAGLE, and DFlash](../modules/18_specdec/README.md) | [handout.pdf](../modules/18_specdec/handout.pdf) | [../modules/18_specdec/results.md](../modules/18_specdec/results.md) |

Every handout follows [STYLE.md](STYLE.md): numbered sections, a problem box per section
with a `-k` test filter and a **Deliverable** per part, numbered equations, written problems
with answers in an appendix, a "Notice" paragraph with the researcher's takeaway, a training
section with GPU-hours, a "Try it" section whose output was pasted from a real run, a scoring
appendix and references. Each handout is also typeset as `handout.pdf`
(`python scripts/build_pdfs.py <track>`), and `python scripts/check_module.py NN_<track> --tests`
is the gate every module passes.

Selecting which implementation the tests grade:

```bash
# Module 1 uses the shared harness
python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k static_cache

# every other module uses an environment variable; the default is "reference"
VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -k patchify
DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -k forward_process
```

The variable is the upper-cased track name plus `_IMPL`; tracks are `engine`, `vlm`, `dlm`,
`imggen`, `video`, `speech`, `jepa`, `decision`, `moe`, `omni`, `audio`, `clip`, `attn`, `arimg`,
`vla`, `quant`, `rvideo`, `specdec`.
