"""
Architecture regression tests for the VAE / WGAN-GP / DDPM comparative study.

Why these tests exist: this project was built and iterated on across many
Kaggle sessions, and at least twice a silent architecture mismatch (wrong
channel count, wrong BatchNorm config) made it all the way to a deployed
checkpoint before being caught by a runtime crash. These tests catch that
class of bug locally, in seconds, before a broken commit ever reaches
deployment.

Run with:  pytest tests/test_architectures.py -v
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

# ============================================================
# Architecture definitions
# (kept in sync with app.py — see CONTRIBUTING.md for the policy
#  on updating both places together)
# ============================================================

class VAEResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, ch), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.GroupNorm(8, ch), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )
    def forward(self, x): return x + self.net(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1), VAEResBlock(out_ch))
    def forward(self, x): return self.net(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_ch, out_ch, 4, 2, 1), VAEResBlock(out_ch))
    def forward(self, x): return self.net(x)


class BetaVAE(nn.Module):
    def __init__(self, base_ch=128, latent_dim=128):
        super().__init__()
        ch, ldim = base_ch, latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(3, ch, 3, 1, 1),
            EncoderBlock(ch, ch), EncoderBlock(ch, ch * 2), EncoderBlock(ch * 2, ch * 4),
        )
        self.fc_mu = nn.Linear(ch * 4 * 4 * 4, ldim)
        self.fc_logvar = nn.Linear(ch * 4 * 4 * 4, ldim)
        self.fc_dec = nn.Linear(ldim, ch * 4 * 4 * 4)
        self.decoder = nn.Sequential(
            DecoderBlock(ch * 4, ch * 2), DecoderBlock(ch * 2, ch), DecoderBlock(ch, ch),
            nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 3, 3, 1, 1), nn.Tanh(),
        )
        self.ch = ch

    def decode(self, z):
        h = self.fc_dec(z).view(z.size(0), -1, 4, 4)
        return self.decoder(h)


class GenResBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.main = nn.Sequential(
            nn.InstanceNorm2d(in_ch, affine=True), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, 1, 1),
            nn.InstanceNorm2d(out_ch, affine=True), nn.ReLU(True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1),
        )
        self.skip = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, 1),
        )
    def forward(self, x): return self.main(x) + self.skip(x)


class Generator(nn.Module):
    def __init__(self, base_ch=128, latent_dim=128):
        super().__init__()
        ch, ldim = base_ch, latent_dim
        self.fc = nn.Linear(ldim, ch * 4 * 4 * 4)
        self.blocks = nn.Sequential(
            GenResBlock(ch * 4, ch * 2),
            GenResBlock(ch * 2, ch),
            GenResBlock(ch, ch // 2),
        )
        self.out = nn.Sequential(
            nn.InstanceNorm2d(ch // 2, affine=True), nn.ReLU(True),
            nn.Conv2d(ch // 2, 3, 3, 1, 1), nn.Tanh(),
        )
        self.ch = ch

    def forward(self, z):
        h = self.fc(z).view(z.size(0), self.ch * 4, 4, 4)
        return self.out(self.blocks(h))


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim=512, groups=32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb_proj(F.silu(emb)).chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, ch, groups=32):
        super().__init__()
        self.norm = nn.GroupNorm(groups, ch)
        self.qkv = nn.Conv1d(ch, ch * 3, 1)
        self.proj = nn.Conv1d(ch, ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x).reshape(B, C, H * W)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        attn = torch.softmax(torch.bmm(q.transpose(1, 2), k) / math.sqrt(C), dim=-1)
        h = torch.bmm(v, attn.transpose(1, 2))
        h = self.proj(h).reshape(B, C, H, W)
        return x + h


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
    def forward(self, x): return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)
    def forward(self, x): return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class TimeEmbedding(nn.Module):
    def __init__(self, dim=128, out_dim=512):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class ClassEmbedding(nn.Module):
    def __init__(self, num_classes=11, out_dim=512):
        super().__init__()
        self.emb = nn.Embedding(num_classes, out_dim)
    def forward(self, y): return self.emb(y)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_emb = TimeEmbedding()
        self.cls_emb = ClassEmbedding()
        self.comb = nn.Sequential(nn.SiLU(), nn.Linear(512, 512))
        self.in_conv = nn.Conv2d(3, 128, 3, padding=1)
        self.enc = nn.ModuleList([
            ResBlock(128, 128), ResBlock(128, 128), ResBlock(128, 256),
            AttnBlock(256), ResBlock(256, 256), AttnBlock(256),
            ResBlock(256, 256), ResBlock(256, 256),
        ])
        self.down = nn.ModuleList([Downsample(128), Downsample(256)])
        self.mid = nn.ModuleList([ResBlock(256, 256), AttnBlock(256), ResBlock(256, 256)])
        self.up = nn.ModuleList([Upsample(256), Upsample(256)])
        self.dec = nn.ModuleList([
            ResBlock(512, 256), ResBlock(512, 256), ResBlock(512, 256), ResBlock(512, 256),
            AttnBlock(256), ResBlock(512, 256), AttnBlock(256), ResBlock(384, 256),
            AttnBlock(256), ResBlock(384, 128), ResBlock(256, 128), ResBlock(256, 128),
        ])
        self.out = nn.Sequential(nn.GroupNorm(32, 128), nn.SiLU(), nn.Conv2d(128, 3, 3, padding=1))

    def forward(self, x, t, y):
        emb = self.comb(self.time_emb(t) + self.cls_emb(y))
        h0 = self.in_conv(x)
        s_enc0 = self.enc[0](h0, emb)
        s_enc1 = self.enc[1](s_enc0, emb)
        pre_enc2 = self.down[0](s_enc1)
        s_enc2 = self.enc[2](pre_enc2, emb)
        s_enc3 = self.enc[3](s_enc2)
        s_enc4 = self.enc[4](s_enc3, emb)
        s_enc5 = self.enc[5](s_enc4)
        s_enc6 = self.enc[6](s_enc5, emb)
        s_enc7 = self.enc[7](s_enc6, emb)
        h = self.down[1](s_enc7)
        h = self.mid[0](h, emb); h = self.mid[1](h); h = self.mid[2](h, emb)
        h = self.up[0](h)
        h = self.dec[0](torch.cat([h, s_enc7], 1), emb)
        h = self.dec[1](torch.cat([h, s_enc6], 1), emb)
        h = self.dec[2](torch.cat([h, s_enc5], 1), emb)
        h = self.dec[3](torch.cat([h, s_enc4], 1), emb)
        h = self.dec[4](h)
        h = self.dec[5](torch.cat([h, s_enc3], 1), emb)
        h = self.dec[6](h)
        h = self.dec[7](torch.cat([h, pre_enc2], 1), emb)
        h = self.dec[8](h)
        h = self.up[1](h)
        h = self.dec[9](torch.cat([h, h0], 1), emb)
        h = self.dec[10](torch.cat([h, s_enc1], 1), emb)
        h = self.dec[11](torch.cat([h, s_enc0], 1), emb)
        return self.out(h)


# ============================================================
# Tests
# ============================================================

def test_vae_forward_shape():
    vae = BetaVAE()
    z = torch.randn(2, 128)
    out = vae.decode(z)
    assert out.shape == (2, 3, 32, 32)


def test_vae_param_count():
    vae = BetaVAE()
    n_params = sum(p.numel() for p in vae.parameters())
    # Locks in the known-good param count so an accidental architecture
    # edit is caught immediately, not after a failed checkpoint load.
    assert n_params == 16_901_123


def test_wgan_generator_forward_shape():
    gen = Generator()
    z = torch.randn(4, 128)  # batch > 1 required: BatchNorm uses live batch stats
    out = gen(z)
    assert out.shape == (4, 3, 32, 32)


def test_wgan_generator_no_running_stats_buffers():
    """The real checkpoint has no BatchNorm running_mean/var — the
    architecture must match that (track_running_stats=False) or
    load_state_dict will fail with a 'Missing key(s)' error."""
    gen = Generator()
    sd = gen.state_dict()
    leaked_buffers = [k for k in sd if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k]
    assert leaked_buffers == [], f"Unexpected BatchNorm buffers present: {leaked_buffers}"


def test_wgan_generator_param_count():
    gen = Generator()
    n_params = sum(p.numel() for p in gen.parameters())
    assert n_params == 3_557_123  # will change if this test is updated after a real architecture change


def test_ddpm_unet_forward_shape():
    unet = UNet()
    x = torch.randn(2, 3, 32, 32)
    t = torch.tensor([500, 100])
    y = torch.tensor([3, 10])  # 10 = the null/unconditional class for classifier-free guidance
    out = unet(x, t, y)
    assert out.shape == (2, 3, 32, 32)


def test_ddpm_unet_tensor_and_param_count():
    unet = UNet()
    sd = unet.state_dict()
    assert len(sd) == 247, "Tensor count drifted from the verified checkpoint-matching architecture"
    n_params = sum(p.numel() for p in unet.parameters())
    assert n_params == 28_011_139


@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_ddpm_unet_handles_various_batch_sizes(batch_size):
    unet = UNet()
    x = torch.randn(batch_size, 3, 32, 32)
    t = torch.randint(0, 1000, (batch_size,))
    y = torch.randint(0, 11, (batch_size,))
    out = unet(x, t, y)
    assert out.shape == (batch_size, 3, 32, 32)
