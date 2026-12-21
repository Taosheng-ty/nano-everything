"""Tests for Module 17 (modules/17_rvideo/README.md): real video in a 3-D causal VAE latent space.

    RVIDEO_IMPL=reference python -m pytest modules/17_rvideo/test_rvideo.py      # default
    RVIDEO_IMPL=skeleton  python -m pytest modules/17_rvideo/test_rvideo.py

CPU-only and fast except the GPU-marked tests (a short VAE training run, and the released checkpoints if
present). The DiT itself is Module 5's and is covered by modules/05_video/test_video.py; here we test what is new:
the data pipeline, the causal VAE and its objective, the latent-space loss / sampler, the judge, the metrics.
"""

from __future__ import annotations

import importlib
import math
import os

import numpy as np
import pytest
import torch

from nano_everything.core.paths import DATA_ROOT, ckpt_path

IMPL = os.environ.get("RVIDEO_IMPL", "reference")
R = importlib.import_module(f"nano_everything.rvideo.{IMPL}")
CUDA = torch.cuda.is_available()


def tiny_vae(**kw):
    base = dict(channels=(8, 16, 32), z_channels=4, frames=9, size=16)
    base.update(kw)
    return R.CausalVAE(R.VAEConfig(**base)).eval()


def smooth_video(B=2, T=9, S=16, seed=0):
    """Low-frequency random video (a VAE can learn it in a few hundred steps)."""
    g = torch.Generator().manual_seed(seed)
    coarse = torch.rand(B, T, 3, 4, 4, generator=g)
    return torch.nn.functional.interpolate(coarse.reshape(B * T, 3, 4, 4), size=(S, S), mode="bilinear",
                                           align_corners=False).reshape(B, T, 3, S, S)


class OracleDiT(torch.nn.Module):
    """Knows z0: returns the exact velocity (x_t - z0) / t of the straight path (no pixel/flow mapping)."""

    def __init__(self, z0):
        super().__init__()
        self.z0 = z0

    def forward(self, x_t, t, text_ids, text_mask, clean_mask=None):
        return (x_t - self.z0) / t.view(-1, 1, 1, 1, 1).clamp_min(1e-6)


# =========================================================================== #
# §1 data: classes, captions, resampling, cropping, the memory-mapped dataset
# =========================================================================== #


def test_classes_and_captions_roundtrip():
    assert len(R.CLASSES) == 101 and R.CLASSES == sorted(R.CLASSES)
    assert R.camel_to_words("ApplyEyeMakeup") == "apply eye makeup"
    assert R.caption("PlayingCello") == "a person playing the cello"
    assert R.caption("BabyCrawling") == "a baby crawling on the floor"            # noun phrase: no "a person"
    for i, c in enumerate(R.CLASSES):
        caps = R.all_captions(c)
        assert len(caps) >= 4 and len(set(caps)) == len(caps)
        for v, cap in enumerate(caps):
            assert R.caption(c, v) == cap and R.class_of_caption(cap) == i, (c, cap)
        assert R.caption(c, len(caps) + 1) == caps[1]                               # variants wrap around
    assert R.class_of_caption("a cat sleeping") is None


def test_resample_indices_nearest_frame():
    idx = R.resample_indices(100, 25.0, 8.0)
    assert idx.dtype == np.int64 and len(idx) == int(math.floor(99 * 8 / 25)) + 1 == 32
    assert idx[0] == 0 and idx[8] == 25 and idx[-1] <= 99 and np.all(np.diff(idx) >= 0)
    idx30 = R.resample_indices(31, 30.0, 8.0)
    assert idx30.tolist() == [round(3.75 * k) for k in range(len(idx30))]
    assert R.resample_indices(10, 8.0, 8.0).tolist() == list(range(10))              # identity at equal rates


def test_windows():
    assert R.windows(100, 33) == [(0, 33), (33, 66), (66, 99)]
    assert R.windows(100, 33, stride=16) == [(0, 33), (16, 49), (32, 65), (48, 81), (64, 97)]
    assert R.windows(32, 33) == [] and R.windows(33, 33) == [(0, 33)]


def test_center_crop_resize():
    frames = np.zeros((2, 240, 320, 3), dtype=np.uint8)
    frames[:, :, 160:] = 255                                                        # left half black, right half white
    out = R.center_crop_resize(frames, 64)
    assert out.shape == (2, 3, 64, 64) and out.dtype == torch.uint8
    assert out[:, :, :, :28].max() == 0 and out[:, :, :, 36:].min() == 255          # crop is centred: the edge stays in the middle
    const = np.full((1, 100, 120, 3), 77, dtype=np.uint8)
    assert torch.equal(R.center_crop_resize(const, 16), torch.full((1, 3, 16, 16), 77, dtype=torch.uint8))


def test_clip_dataset_and_augment(tmp_path):
    vid = (np.random.default_rng(0).random((6, 5, 3, 8, 8)) * 255).astype(np.uint8)
    labels = np.array([3, 1, 4, 1, 5, 9])
    np.save(tmp_path / "v.npy", vid)
    np.save(tmp_path / "l.npy", labels)
    ds = R.ClipDataset(tmp_path / "v.npy", tmp_path / "l.npy")
    assert len(ds) == 6 and ds.T == 5
    x, y = ds.batch([4, 0, 2])
    assert x.shape == (3, 5, 3, 8, 8) and x.dtype == torch.float32 and y.tolist() == [5, 3, 4]
    torch.testing.assert_close(x[1], torch.from_numpy(vid[0]).float() / 255)         # order of idx preserved
    g = torch.Generator().manual_seed(0)
    v, lab, caps, idx = ds.sample(4, g)
    assert v.shape[0] == 4 and len(caps) == 4
    for c, cap in zip(lab.tolist(), caps):
        assert R.class_of_caption(cap) == R.CLASSES.index(R.CLASSES[c]) if c < 101 else True
    flipped = R.augment(x, torch.Generator().manual_seed(1))
    for a, b in zip(flipped, x):
        assert torch.equal(a, b) or torch.equal(a, b.flip(-1))


# =========================================================================== #
# §2 the causal 3-D VAE
# =========================================================================== #


def test_causal_conv3d_is_causal_and_keeps_length():
    torch.manual_seed(0)
    conv = R.CausalConv3d(3, 5, 3)
    x = torch.randn(1, 3, 7, 8, 8)
    y = conv(x)
    assert y.shape == (1, 5, 7, 8, 8)
    x2 = x.clone()
    x2[:, :, 4:] = torch.randn_like(x2[:, :, 4:])
    y2 = conv(x2)
    assert torch.equal(y[:, :, :4], y2[:, :, :4]) and not torch.allclose(y[:, :, 4:], y2[:, :, 4:])
    down = R.CausalConv3d(3, 3, 3, stride=(1, 2, 2))
    assert down(x).shape == (1, 3, 7, 4, 4)
    # time stride 1 and a (3, 1, 1) kernel: output t sees t-2 .. t (zero past before the clip)
    k311 = R.CausalConv3d(1, 1, (3, 1, 1))
    with torch.no_grad():
        k311.conv.weight.fill_(1.0)
        k311.conv.bias.zero_()
    seq = torch.arange(1.0, 6.0).view(1, 1, 5, 1, 1)
    assert k311(seq).flatten().tolist() == [1, 3, 6, 9, 12]


def test_channel_rmsnorm_is_per_position():
    norm = R.ChannelRMSNorm(6)
    x = torch.randn(2, 6, 4, 3, 3) * 5
    y = norm(x)
    torch.testing.assert_close(y.pow(2).mean(1), torch.ones(2, 4, 3, 3), atol=1e-4, rtol=0)
    x2 = x.clone()
    x2[:, :, 1:] = 100.0                                                             # future frames change ...
    assert torch.equal(norm(x2)[:, :, 0], y[:, :, 0])                                # ... frame 0 does not (GroupNorm would)


def test_temporal_down_and_up_keep_the_first_frame_and_are_causal():
    torch.manual_seed(0)
    down, up = R.TemporalDown(4), R.TemporalUp(4)
    x = torch.randn(2, 4, 9, 3, 3)
    y = down(x)
    assert y.shape == (2, 4, 5, 3, 3) and torch.equal(y[:, :, 0], x[:, :, 0])
    x2 = x.clone()
    x2[:, :, 5:] = torch.randn_like(x2[:, :, 5:])                                    # frames 5.. belong to output 3+
    y2 = down(x2)
    assert torch.equal(y[:, :, :3], y2[:, :, :3]) and not torch.allclose(y[:, :, 3:], y2[:, :, 3:])
    assert torch.equal(down(x[:, :, :1]), x[:, :, :1])                              # a single frame passes through
    z = up(y)
    assert z.shape == (2, 4, 9, 3, 3) and torch.equal(z[:, :, 0], y[:, :, 0])
    y3 = y.clone()
    y3[:, :, 3:] = torch.randn_like(y3[:, :, 3:])                                    # latent frames 3.. → pixel frames 5..
    z3 = up(y3)
    assert torch.equal(z[:, :, :5], z3[:, :, :5]) and not torch.allclose(z[:, :, 5:], z3[:, :, 5:])


def test_vae_shapes_and_latent_grid():
    vae = tiny_vae()
    assert vae.cfg.latent_frames == 3 and vae.cfg.latent_size == 4
    x = torch.rand(2, 9, 3, 16, 16)
    mu, logvar = vae.encode(x)
    assert mu.shape == logvar.shape == (2, 3, 4, 4, 4)
    assert vae.decode(mu).shape == (2, 9, 3, 16, 16)
    recon, mu2, lv2 = vae(x, torch.Generator().manual_seed(0))
    assert recon.shape == x.shape and torch.equal(mu, mu2)
    mu17, _ = vae.encode(torch.rand(1, 17, 3, 16, 16))
    assert mu17.shape[1] == 5                                                         # 1 + 16/4
    assert [R.latent_frame_of(t) for t in range(9)] == [0, 1, 1, 1, 1, 2, 2, 2, 2]


def test_vae_encoder_is_causal_in_time():
    vae = tiny_vae(frames=17)
    x = torch.rand(1, 17, 3, 16, 16)
    mu, _ = vae.encode(x)
    for t in (1, 4, 5, 9, 16):
        x2 = x.clone()
        x2[:, t] = torch.rand_like(x2[:, t])
        mu2, _ = vae.encode(x2)
        j = R.latent_frame_of(t)
        assert torch.equal(mu[:, :j], mu2[:, :j]), f"frame {t} leaked into latents < {j}"
        assert not torch.allclose(mu[:, j], mu2[:, j]), f"frame {t} must influence latent {j}"


def test_first_frame_is_encoded_alone_like_an_image():
    vae = tiny_vae()
    x = torch.rand(2, 9, 3, 16, 16)
    mu, _ = vae.encode(x)
    mu1, _ = vae.encode(x[:, :1])
    assert mu1.shape == (2, 1, 4, 4, 4)
    torch.testing.assert_close(mu1[:, 0], mu[:, 0], atol=1e-5, rtol=0)
    assert vae.decode(mu1).shape == (2, 1, 3, 16, 16)
    torch.testing.assert_close(vae.decode(mu1)[:, 0], vae.decode(mu)[:, 0], atol=1e-5, rtol=0)


def test_vae_decoder_is_causal_in_time():
    vae = tiny_vae(frames=17)
    z = torch.randn(1, 5, 4, 4, 4)
    y = vae.decode(z)
    for j in (1, 2, 4):
        z2 = z.clone()
        z2[:, j] += 1.0
        y2 = vae.decode(z2)
        first_changed = 4 * j - 3                                                     # latent j covers pixel frames 4j-3 .. 4j
        assert torch.equal(y[:, :first_changed], y2[:, :first_changed])
        assert not torch.allclose(y[:, first_changed], y2[:, first_changed])


def test_reparameterize_and_kl():
    mu, logvar = torch.randn(3, 2, 4, 2, 2), torch.full((3, 2, 4, 2, 2), -40.0)
    torch.testing.assert_close(R.reparameterize(mu, logvar, torch.Generator().manual_seed(0)), mu, atol=1e-6, rtol=0)
    z1 = R.reparameterize(mu, torch.zeros_like(mu), torch.Generator().manual_seed(0))
    z2 = R.reparameterize(mu, torch.zeros_like(mu), torch.Generator().manual_seed(0))
    assert torch.equal(z1, z2) and not torch.allclose(z1, mu)
    assert R.kl_divergence(torch.zeros(5), torch.zeros(5)).item() == 0.0
    assert abs(R.kl_divergence(torch.ones(5), torch.zeros(5)).item() - 0.5) < 1e-6
    assert abs(R.kl_divergence(torch.zeros(5), torch.full((5,), math.log(4.0))).item() - 0.5 * (4 - 1 - math.log(4))) < 1e-5


# =========================================================================== #
# §3 the objective
# =========================================================================== #


def test_gradient_difference_loss():
    x = smooth_video(1, 4, 16)
    assert R.gradient_difference_loss(x, x).item() == 0.0
    assert R.gradient_difference_loss(x, x + 0.1).item() < 1e-6                     # a constant offset has no gradient
    blurred = torch.nn.functional.avg_pool3d(x.transpose(1, 2), (1, 5, 5), stride=1, padding=(0, 2, 2)).transpose(1, 2)
    assert R.gradient_difference_loss(x, blurred).item() > 1e-3
    flat = torch.full_like(x, 0.5)
    assert R.gradient_difference_loss(x, flat).item() > R.gradient_difference_loss(x, blurred).item()


def test_vae_loss_terms_add_up():
    x, y = smooth_video(1, 5, 16, 0), smooth_video(1, 5, 16, 1)
    mu, lv = torch.randn(1, 2, 4, 4, 4), torch.randn(1, 2, 4, 4, 4)
    terms = R.vae_loss(x, y, mu, lv, lambda_gdl=0.5, beta=1e-3)
    assert set(terms) >= {"total", "l1", "gdl", "kl"}
    torch.testing.assert_close(terms["total"], terms["l1"] + 0.5 * terms["gdl"] + 1e-3 * terms["kl"])
    torch.testing.assert_close(terms["l1"], (x - y).abs().mean())
    torch.testing.assert_close(terms["kl"], R.kl_divergence(mu, lv))


def test_bilinear_baseline():
    x = smooth_video(2, 9, 16)
    b = R.bilinear_baseline(x)
    assert b.shape == x.shape and b.min() >= 0 and b.max() <= 1
    assert torch.equal(b[:, 1], b[:, 4]) and torch.equal(b[:, 5], b[:, 8]) and not torch.equal(b[:, 0], b[:, 1])
    const = torch.full((1, 9, 3, 16, 16), 0.3)
    torch.testing.assert_close(R.bilinear_baseline(const), const, atol=1e-6, rtol=0)
    assert R.psnr(b, x).mean() > 10.0                                                # spatially smooth video survives 4x


# =========================================================================== #
# §4 the latent DiT: one config change, loss and sampler without the pixel mapping
# =========================================================================== #


def test_latent_dit_config_is_module5_with_the_latent_grid():
    cfg = R.latent_dit_config(R.VAEConfig(), vocab_size=10000)
    assert (cfg.frame_size, cfg.num_frames, cfg.channels, cfg.patch) == (16, 9, 8, 2)
    assert cfg.num_video_tokens == 9 * 64 and cfg.text_len == R.TEXT_LEN
    small = R.latent_dit_config(R.VAEConfig(channels=(8, 16, 32), z_channels=4, frames=9, size=16), 50, text_len=5,
                                patch=2, d_model=32, num_layers=1, num_heads=2, d_ff=64)
    dit = R.VideoDiT(small)
    z = torch.randn(2, 3, 4, 4, 4)
    out = dit(z, torch.rand(2), torch.zeros(2, 5, dtype=torch.long), torch.ones(2, 5, dtype=torch.bool))
    assert out.shape == z.shape


def test_latent_stats_roundtrip_and_fit():
    mu = torch.randn(50, 3, 4, 4, 4) * torch.tensor([1.0, 2.0, 3.0, 4.0]).view(1, 1, 4, 1, 1) + 5.0
    st = R.LatentStats.from_latents(mu)
    assert st.mean.shape == st.std.shape == (4,)
    n = st.normalize(mu)
    torch.testing.assert_close(n.transpose(2, 0).reshape(4, -1).mean(1), torch.zeros(4), atol=1e-4, rtol=0)
    torch.testing.assert_close(n.transpose(2, 0).reshape(4, -1).std(1), torch.ones(4), atol=1e-4, rtol=0)
    torch.testing.assert_close(st.denormalize(n), mu, atol=1e-4, rtol=1e-4)


def test_latent_flow_loss_is_zero_for_the_oracle_and_skips_clean_frames():
    z0 = torch.randn(2, 4, 3, 4, 4) * 3                                              # latents are not in [0, 1]
    oracle = OracleDiT(z0)
    seen = []

    class Spy(torch.nn.Module):
        def forward(self, x_t, t, ids, mask, clean_mask=None):
            seen.append(x_t.clone())
            return (torch.randn_like(x_t) if False else oracle.z0.new_zeros(x_t.shape)) + (x_t - oracle.z0) / t.view(-1, 1, 1, 1, 1)

    ids, mask = torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool)
    cm = R.make_clean_mask(2, 4, 1)
    g = torch.Generator().manual_seed(0)
    t = torch.tensor([0.3, 0.7])
    eps = torch.randn(z0.shape, generator=g)
    loss = R.latent_flow_loss(Spy(), z0, ids, mask, cm, t=t, eps=eps)
    assert torch.equal(seen[0][:, 0], z0[:, 0]), "clean frames must enter as z0"
    torch.testing.assert_close(seen[0][:, 1:], ((1 - t.view(-1, 1, 1, 1, 1)) * z0 + t.view(-1, 1, 1, 1, 1) * eps)[:, 1:])
    assert loss.item() < 1e-8                                                        # oracle velocity == eps - z0 exactly
    bad = R.latent_flow_loss(OracleDiT(torch.zeros_like(z0)), z0, ids, mask, cm, t=t, eps=eps)
    assert bad.item() > 1.0


def test_sample_latent_recovers_z0_and_keeps_clean_frames_without_clamping():
    z0 = torch.randn(2, 4, 3, 4, 4) * 4 + 2                                          # far outside [-1, 1]
    cm = R.make_clean_mask(2, 4, 1)
    ids, mask = torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool)
    calls = []

    class Spy(torch.nn.Module):
        def forward(self, x_t, t, ids, mask, clean_mask=None):
            assert clean_mask is not None and torch.equal(x_t[:, 0], z0[:, 0]), "clean frame must stay clean at every call"
            calls.append(float(t[0]))
            return (x_t - z0) / t.view(-1, 1, 1, 1, 1)

    for method in ("euler", "heun"):
        calls.clear()
        out = R.sample_latent(Spy(), ids, mask, z0, cm, steps=4, method=method, generator=torch.Generator().manual_seed(0))
        torch.testing.assert_close(out, z0, atol=1e-4, rtol=1e-4)
        assert torch.equal(out[:, 0], z0[:, 0])
    assert len(calls) == 2 * 4 - 1                                                   # Heun: last step is plain Euler
    # guidance = 1 is the plain conditional pass
    assert torch.equal(R.predict_velocity(OracleDiT(z0), z0 + 1, torch.full((2,), 0.5), ids, mask, 1.0, cm),
                       OracleDiT(z0)(z0 + 1, torch.full((2,), 0.5), ids, mask, cm))


def test_latent_video_model_generate_i2v_and_t2v():
    vae = tiny_vae()
    stats = R.LatentStats(torch.zeros(4), torch.ones(4))
    cfg = R.latent_dit_config(vae.cfg, 50, text_len=5, patch=2, d_model=32, num_layers=1, num_heads=2, d_ff=64)
    dit = R.VideoDiT(cfg).eval()

    class Codec:
        def encode(self, texts, device="cpu"):
            return torch.zeros(len(texts), 5, dtype=torch.long), torch.ones(len(texts), 5, dtype=torch.bool)

    model = R.LatentVideoModel(vae, stats, dit, Codec())
    first = torch.rand(2, 3, 16, 16)
    out = model.generate(["a", "b"], first, steps=2, generator=torch.Generator().manual_seed(0))
    assert out.shape == (2, 9, 3, 16, 16) and torch.equal(out[:, 0], first) and out.min() >= 0 and out.max() <= 1
    out2, z = model.generate(["a", "b"], None, steps=2, generator=torch.Generator().manual_seed(0), return_latent=True)
    assert out2.shape == (2, 9, 3, 16, 16) and z.shape == (2, 3, 4, 4, 4)
    torch.testing.assert_close(model.encode_first_frame(first), stats.normalize(vae.encode(first[:, None])[0]))


# =========================================================================== #
# §5 the judge
# =========================================================================== #


def test_action_classifier_shapes_and_augment():
    clf = R.ActionClassifier(num_classes=7, width=8).eval()
    x = torch.rand(2, 9, 3, 16, 16)
    assert clf(x).shape == (2, 7) and clf.features(x).shape == (2, 64) and clf.feature_dim == 64
    aug = R.classifier_augment(x, torch.Generator().manual_seed(0), pad=2)
    assert aug.shape == x.shape
    aug0 = R.classifier_augment(x, torch.Generator().manual_seed(0), pad=0)
    for a, b in zip(aug0, x):
        assert torch.equal(a, b) or torch.equal(a, b.flip(-1))


def test_judge_reports_accuracy_probabilities_and_features():
    clf = R.ActionClassifier(num_classes=4, width=8).eval()
    x = torch.rand(6, 9, 3, 16, 16)
    with torch.no_grad():
        labels = clf(x).argmax(-1)
    j = R.judge(clf, x, labels, batch=4)
    assert j["top1"] == 1.0 and j["top5"] == 1.0 and j["features"].shape == (6, 64)
    assert j["pred"].tolist() == labels.tolist() and j["p_asked"].shape == (6,) and bool(j["correct"].all())
    wrong = (labels + 1) % 4
    jw = R.judge(clf, x, wrong, batch=4)
    assert jw["top1"] == 0.0 and jw["top5"] == 1.0                                   # 4 classes: everything is in the top 5


# =========================================================================== #
# §6 metrics with baselines
# =========================================================================== #


def test_frechet_distance_matches_the_closed_form():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(20000, 2, generator=g)
    assert R.frechet_distance(a, a) < 1e-6
    b = torch.randn(20000, 2, generator=g) * torch.tensor([1.0, 2.0]) + torch.tensor([3.0, 0.0])
    # diagonal Gaussians: ||mu1 - mu2||^2 + sum (s1 - s2)^2 = 9 + 0 + 1
    assert abs(R.frechet_distance(a, b) - 10.0) < 0.3
    assert R.frechet_distance(b, a) == pytest.approx(R.frechet_distance(a, b), rel=1e-6)


def test_motion_magnitude_and_baselines():
    static = torch.rand(2, 1, 3, 4, 4).expand(2, 5, 3, 4, 4)
    assert R.motion_magnitude(static).tolist() == [0.0, 0.0]
    flicker = torch.zeros(1, 4, 3, 4, 4)
    flicker[:, 1::2] = 1.0
    assert R.motion_magnitude(flicker).item() == pytest.approx(255.0)
    x = torch.rand(3, 5, 3, 8, 8)
    rep = R.repeat_first_frame(x)
    assert rep.shape == x.shape and torch.equal(rep[:, 3], x[:, 0]) and R.motion_magnitude(rep).sum() == 0
    labels = torch.tensor([0, 1, 0])
    pool, pool_labels = torch.rand(10, 5, 3, 8, 8), torch.tensor([0, 1] * 5)
    rnd = R.random_same_class(x, labels, pool, pool_labels, torch.Generator().manual_seed(0))
    assert torch.equal(rnd[:, 0], x[:, 0])                                           # first frame kept
    for i in range(3):
        assert any(torch.equal(rnd[i, 1:], pool[j, 1:]) for j in range(10) if pool_labels[j] == labels[i])
    cs = R.continuation_scores(x, x, k=4)
    assert cs.psnr == pytest.approx(100.0) and cs.ssim == pytest.approx(1.0, abs=1e-5) and cs.k == 4
    assert R.continuation_scores(rep, x).psnr < cs.psnr


# =========================================================================== #
# GPU: a short VAE training must beat the bilinear baseline; released checkpoints must beat baselines
# =========================================================================== #


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_short_vae_training_reduces_loss_and_beats_bilinear():
    dev = "cuda"
    torch.manual_seed(0)
    vae = R.CausalVAE(R.VAEConfig(channels=(16, 32, 64), z_channels=16, frames=9, size=16)).to(dev)
    opt = torch.optim.AdamW(vae.parameters(), lr=3e-4)
    g = torch.Generator(device=dev).manual_seed(0)
    data = smooth_video(64, 9, 16, seed=0).to(dev)                                   # a fixed set of 64 clips
    losses = []
    for step in range(300):
        x = data[torch.randint(0, 64, (16,), generator=g, device=dev)]
        recon, mu, lv = vae(x, g)
        terms = R.vae_loss(x, recon, mu, lv)
        opt.zero_grad(set_to_none=True)
        terms["total"].backward()
        opt.step()
        losses.append(terms["total"].item())
    first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
    assert math.isfinite(last) and last < 0.5 * first, (first, last)
    with torch.no_grad():
        got, base = R.psnr(vae.reconstruct(data[:8]), data[:8]).mean(), R.psnr(R.bilinear_baseline(data[:8]), data[:8]).mean()
    assert got > base + 2.0, (got, base)


VAE_CKPT = os.environ.get("RVIDEO_VAE", str(ckpt_path("rvideo", "vae.pt")))
DIT_CKPT = os.environ.get("RVIDEO_DIT", str(ckpt_path("rvideo", "dit.pt")))
CLF_CKPT = os.environ.get("RVIDEO_CLF", str(ckpt_path("rvideo", "classifier.pt")))
TEST_NPY = DATA_ROOT / "rvideo" / "test_video.npy"
HAVE_RELEASE = all(os.path.exists(p) for p in (VAE_CKPT, DIT_CKPT, CLF_CKPT)) and TEST_NPY.exists()


@pytest.mark.skipif(not CUDA or not HAVE_RELEASE, reason="needs CUDA, the released checkpoints and the decoded test clips")
def test_released_checkpoints_beat_the_baselines():
    from nano_everything.rvideo import train as T
    dev = "cuda"
    model = T.load_model(VAE_CKPT, DIT_CKPT, dev)
    clf, _ = T.load_classifier(CLF_CKPT, dev)
    test = T.load_split("test")
    idx = torch.randperm(len(test), generator=torch.Generator().manual_seed(0))[:64]
    x, y = test.batch(idx, dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        recon = model.vae.reconstruct(x).float()
        out = model.generate([R.caption(R.CLASSES[int(c)]) for c in y.tolist()], x[:, 0], steps=16, guidance=2.0,
                             generator=torch.Generator(device=dev).manual_seed(0)).float()
        j_real, j_gen = R.judge(clf, x, y), R.judge(clf, out, y)
    assert R.psnr(recon, x).mean() > R.psnr(R.bilinear_baseline(x), x).mean() + 2.0
    assert j_real["top1"] > 0.25 and j_gen["top1"] > 0.05 and j_gen["top1"] > 1 / 101 * 3
    assert R.motion_magnitude(out).mean() > 0.3 * R.motion_magnitude(x).mean(), "generated clips must move"
    # the first frame is used: a random real clip of the same class scores ~12 dB on frames 1-4, repeat-first ~22 dB
    # (real motion is stochastic, so a sampled future is *expected* to lose to the frozen frame on PSNR)
    assert R.continuation_scores(out, x).psnr > 15.0
    assert j_gen["top1"] > 0.2 and j_gen["top1"] > 0.5 * j_real["top1"]
