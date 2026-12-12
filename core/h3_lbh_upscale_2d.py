"""LBH 2D Conv v1 推理。适配 ComfyUI 权重托管，沿用上游的空间和时间计算。

来源为 LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler
f34cadb19f10fee7e36091b690cac39b4eb40573 的 minimax_h3_latent_upscaler_2d.py。
"""

# MIT License
#
# Copyright (c) 2026 LBH-123-AI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

from comfy.ops import disable_weight_init as ops


class FourierScaleEmbedding2D(nn.Module):
    def __init__(self, embed_dim, tier_dim):
        super().__init__()
        self.tier_dim = tier_dim
        self.linear = nn.Sequential(
            ops.Linear(64 + tier_dim, embed_dim), nn.SiLU(), ops.Linear(embed_dim, embed_dim)
        )

    def forward(self, scale_h, scale_w, reference):
        # 锐度 1 对应上游的零相位。倍数相位先用 FP32 算，避免高频因半精度舍入失真。
        frequencies = 2.0 ** torch.arange(16, device=reference.device, dtype=torch.float32)
        angles = frequencies * torch.tensor([[scale_h], [scale_w]], device=reference.device, dtype=torch.float32)
        encoded = torch.cat((angles.sin(), angles.cos()), dim=1).reshape(1, 64)
        if self.tier_dim:
            tier = torch.cat((torch.zeros_like(frequencies), torch.ones_like(frequencies))).view(1, 32)
            encoded = torch.cat((encoded, tier), dim=1)
        return self.linear(encoded.to(dtype=reference.dtype))


class ResBlock2D(nn.Module):
    def __init__(self, channels, embed_dim):
        super().__init__()
        self.in_layers = nn.Sequential(ops.GroupNorm(32, channels), nn.SiLU(), ops.Conv2d(channels, channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), ops.Linear(embed_dim, 2 * channels))
        self.out_norm = ops.GroupNorm(32, channels)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Identity(), ops.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x, embedding):
        h = self.in_layers(x)
        scale, shift = self.emb_layers(embedding).to(h.dtype)[:, :, None, None].chunk(2, dim=1)
        return x + self.out_layers(self.out_norm(h) * (1 + scale) + shift)


class TemporalConv2D(nn.Module):
    def __init__(self, channels, kernel):
        super().__init__()
        self.norm = ops.GroupNorm(32, channels)
        self.dwconv = ops.Conv3d(channels, channels, (kernel, 1, 1), padding=(kernel // 2, 0, 0), groups=channels)
        self.pwconv = ops.Conv3d(channels, channels, 1)

    def forward(self, video):
        # 与训练一致，GroupNorm 按帧执行，之后才混合前后帧。
        batch, _, time, _, _ = video.shape
        h = self.norm(rearrange(video, "b c t h w -> (b t) c h w"))
        h = rearrange(h, "(b t) c h w -> b c t h w", b=batch, t=time)
        return video + self.pwconv(self.dwconv(F.silu(h)))


class LatentResizer2D(nn.Module):
    def __init__(self, channels, embed_dim, tier_dim, in_blocks, out_blocks):
        super().__init__()
        self.embed = FourierScaleEmbedding2D(embed_dim, tier_dim)
        self.conv_in = ops.Conv2d(24, channels, 3, padding=1)
        self.in_blocks = nn.ModuleList(ResBlock2D(channels, embed_dim) for _ in range(in_blocks))
        self.out_blocks = nn.ModuleList(ResBlock2D(channels, embed_dim) for _ in range(out_blocks))
        self.norm_out = ops.GroupNorm(32, channels)
        self.conv_out = ops.Conv2d(channels, 24, 3, padding=1)


class LBHVideoUpscaler2D(nn.Module):
    """公开版 LBH 2D Conv v1 的视频网络。"""

    temporal_every = 2

    def __init__(self, weights):
        super().__init__()
        channels = weights["resizer.conv_in.weight"].shape[0]
        embed_dim, embed_inputs = weights["resizer.embed.linear.0.weight"].shape
        kernel = weights["temporal_blocks.0.dwconv.weight"].shape[2]
        if embed_inputs not in (64, 96):
            raise ValueError("该 2D 放大权重的倍率编码与 LBH 2D Conv v1 不兼容。")
        in_blocks = sum(key.endswith(".out_norm.weight") and key.startswith("resizer.in_blocks.") for key in weights)
        out_blocks = sum(key.endswith(".out_norm.weight") and key.startswith("resizer.out_blocks.") for key in weights)
        if not in_blocks or not out_blocks:
            raise ValueError("LBH 2D 放大权重缺少空间残差层。")
        self.resizer = LatentResizer2D(channels, embed_dim, embed_inputs - 64, in_blocks, out_blocks)
        self.temporal_blocks = nn.ModuleList(TemporalConv2D(channels, kernel) for _ in range(2))
        self.context = (kernel // 2) * ((in_blocks + 1) // 2 + (out_blocks + 1) // 2)
        self.channels = channels

    def forward(self, video, target_hw):
        batch, _, time, height, width = video.shape
        frames = rearrange(video, "b c t h w -> (b t) c h w")
        embedding = self.resizer.embed(target_hw[0] / height, target_hw[1] / width, frames)
        embedding = embedding.expand(batch * time, -1)
        features = self.resizer.conv_in(frames)
        for index, block in enumerate(self.resizer.in_blocks):
            features = block(features, embedding)
            if index % self.temporal_every == 0:
                volume = rearrange(features, "(b t) c h w -> b c t h w", b=batch, t=time)
                features = rearrange(self.temporal_blocks[0](volume), "b c t h w -> (b t) c h w")
        features = F.interpolate(features, size=target_hw, mode="bilinear", align_corners=False)
        for index, block in enumerate(self.resizer.out_blocks):
            features = block(features, embedding)
            if index % self.temporal_every == 0:
                volume = rearrange(features, "(b t) c h w -> b c t h w", b=batch, t=time)
                features = rearrange(self.temporal_blocks[1](volume), "b c t h w -> (b t) c h w")
        frames = self.resizer.conv_out(F.silu(self.resizer.norm_out(features)))
        return rearrange(frames, "(b t) c h w -> b c t h w", b=batch, t=time)


def upscale_video_2d(model, video, target_hw, mean, std, chunk, output_device):
    # 只搬一次输入。裁掉上下文后才写回，避免重复搬运重叠帧，也不保留整段高分特征。
    source = video.to(device=mean.device, dtype=mean.dtype)
    source = (source - mean) / std
    batch, channels, frames = source.shape[:3]
    output = torch.empty((batch, channels, frames, *target_hw), device=output_device, dtype=video.dtype)
    for start in range(0, frames, chunk):
        stop = min(frames, start + chunk)
        left = max(0, start - model.context)
        right = min(frames, stop + model.context)
        pixels = model(source[:, :, left:right].contiguous(), target_hw)
        pixels = pixels[:, :, start - left:stop - left]
        output[:, :, start:stop].copy_(pixels * std + mean)
    return output
