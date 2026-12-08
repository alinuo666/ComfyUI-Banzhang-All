# -*- coding: utf-8 -*-
"""BEN3 (Background Erase Network v3 / MHFNet + DINOv3) 推理运行时。

改编自 MIT 协议上游仓库:
- PramaLLC/BEN3 (Copyright (c) 2026 Prama LLC)
- yebisu0529-ship-it/ComfyUI-BEN3 (Copyright (c) 2026 yebisu0529-ship-it)
- KupynOrest/s3od (MIT) & Intel ISL DPT (MIT)
权重需另行下载并遵循 Meta DINOv3 License，本文件不含模型权重。
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
except ImportError as exc:
    raise ImportError(
        "ComfyUI-BEN3 requires transformers>=4.56.0 (for DINOv3ViTConfig and DINOv3ViTModel). "
        "Please run: pip install -U 'transformers>=4.56.0'"
    ) from exc

try:
    from safetensors.torch import load_file as load_safetensors_file
except ImportError:
    load_safetensors_file = None


ENCODER_NAME = "facebook/dinov3-vitb16-pretrain-lvd1689m"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PrecisionSpec:
    model_dtype: torch.dtype
    use_autocast: bool


def resolve_precision(mode: str, device: torch.device) -> PrecisionSpec:
    """Resolve runtime dtype and autocast policy for a target device."""
    if device.type != "cuda":
        return PrecisionSpec(model_dtype=torch.float32, use_autocast=False)

    bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    mapping: Dict[str, PrecisionSpec] = {
        "auto": PrecisionSpec(model_dtype=torch.float16, use_autocast=True),
        "fp16": PrecisionSpec(model_dtype=torch.float16, use_autocast=True),
        "bf16": PrecisionSpec(
            model_dtype=torch.bfloat16 if bf16_supported else torch.float16,
            use_autocast=True,
        ),
        "fp32": PrecisionSpec(model_dtype=torch.float32, use_autocast=False),
    }
    if mode not in mapping:
        raise ValueError(f"Unsupported precision mode: {mode}")
    return mapping[mode]


BACKGROUND_PRESETS: Dict[str, Tuple[float, float, float]] = {
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
    "green": (0.0, 1.0, 0.0),
}


def parse_background_color(background: str, custom_color_hex: str) -> Optional[Tuple[float, float, float]]:
    """Return normalized RGB tuple for solid backgrounds, or None for transparent."""
    if background == "transparent":
        return None
    if background in BACKGROUND_PRESETS:
        return BACKGROUND_PRESETS[background]
    if background != "custom":
        raise ValueError(f"Unsupported background mode: {background}")

    raw = custom_color_hex.strip().lstrip("#")
    if len(raw) != 6:
        raise ValueError(f"Expected 6-digit hex color like #00FF00, got '{custom_color_hex}'")
    try:
        r = int(raw[0:2], 16) / 255.0
        g = int(raw[2:4], 16) / 255.0
        b = int(raw[4:6], 16) / 255.0
    except ValueError as exc:
        raise ValueError(f"Invalid hex color '{custom_color_hex}'") from exc
    return (r, g, b)


def load_state_dict_file(checkpoint_path: str | Path) -> Dict[str, torch.Tensor]:
    """Load a BEN3 state dict from .safetensors or .pth/.pt checkpoint."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    if path.suffix.lower() == ".safetensors":
        if load_safetensors_file is None:
            raise ImportError(
                "safetensors is required to load .safetensors weights. "
                "Please run: pip install 'safetensors>=0.4.0'"
            )
        return load_safetensors_file(str(path), device="cpu")

    loaded = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected state_dict mapping in {path}, got {type(loaded).__name__}")
    return loaded


def normalize_state_dict_keys(
    state_dict: Dict[str, torch.Tensor],
    target_keys,
) -> Dict[str, torch.Tensor]:
    """Align DINOv3 encoder layer key prefixes across transformers 4.56.x and 5.x."""
    target_set = set(target_keys)
    has_model_prefix = any(k.startswith("encoder.model.layer.") for k in target_set)
    ckpt_has_model_prefix = any(k.startswith("encoder.model.layer.") for k in state_dict)
    ckpt_has_plain_prefix = any(k.startswith("encoder.layer.") for k in state_dict)

    if has_model_prefix and ckpt_has_plain_prefix and not ckpt_has_model_prefix:
        return {
            (k.replace("encoder.layer.", "encoder.model.layer.", 1) if k.startswith("encoder.layer.") else k): v
            for k, v in state_dict.items()
        }
    if not has_model_prefix and ckpt_has_model_prefix and not ckpt_has_plain_prefix:
        return {
            (k.replace("encoder.model.layer.", "encoder.layer.", 1) if k.startswith("encoder.model.layer.") else k): v
            for k, v in state_dict.items()
        }
    return state_dict


class BaseDPTSegmentation(nn.Module):
    def __init__(
        self,
        num_classes: int = 1,
        num_outputs: int = 3,
        encoder_name: str = ENCODER_NAME,
        features: int = 256,
        out_channels: Optional[List[int]] = None,
        use_bn: bool = True,
        use_clstoken: bool = False,
    ):
        super().__init__()
        self.patch_size = 16
        self.encoder_name = encoder_name
        if encoder_name != ENCODER_NAME:
            raise ValueError(f"This BEN3 checkpoint is built for {ENCODER_NAME}.")

        encoder_config = DINOv3ViTConfig(
            patch_size=16,
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
            hidden_act="gelu",
            attention_dropout=0.0,
            initializer_range=0.02,
            layer_norm_eps=1e-5,
            rope_theta=100.0,
            image_size=224,
            num_channels=3,
            query_bias=True,
            key_bias=False,
            value_bias=True,
            proj_bias=True,
            mlp_bias=True,
            layerscale_value=1.0,
            drop_path_rate=0.0,
            use_gated_mlp=False,
            num_register_tokens=4,
            pos_embed_shift=None,
            pos_embed_jitter=None,
            pos_embed_rescale=2.0,
        )
        self.encoder = DINOv3ViTModel(encoder_config)
        self.intermediate_layer_idx = {ENCODER_NAME: [2, 5, 8, 11]}
        dim = self.encoder.config.hidden_size
        self.n_register_tokens = getattr(self.encoder.config, "num_register_tokens", 4)
        out_channels = out_channels or [256, 512, 1024, 1024]
        self.seg_head = self._create_segmentation_head(
            nclass=num_classes,
            num_outputs=num_outputs,
            in_channels=dim,
            features=features,
            use_bn=use_bn,
            out_channels=out_channels,
            use_clstoken=use_clstoken,
            patch_size=self.patch_size,
        )

    def _create_segmentation_head(self, **kwargs):
        raise NotImplementedError

    def extract_intermediate_features(self, x: torch.Tensor):
        layer_indices = self.intermediate_layer_idx.get(self.encoder_name, [2, 5, 8, 11])
        outputs = self.encoder(pixel_values=x, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states
        features = []
        for layer_idx in layer_indices:
            hidden_state = hidden_states[layer_idx]
            if self.seg_head.use_clstoken:
                cls_token = hidden_state[:, 0]
                patch_tokens = hidden_state[:, 1 + self.n_register_tokens :]
                features.append((patch_tokens, cls_token))
            else:
                patch_tokens = hidden_state[:, 1 + self.n_register_tokens :]
                features.append((patch_tokens,))
        return features


class DPTSegmentation(BaseDPTSegmentation):
    def _create_segmentation_head(self, **kwargs):
        return DPTSegmentationHead(**kwargs)

    def forward(self, x: torch.Tensor):
        h, w = x.shape[-2:]
        features = self.extract_intermediate_features(x)
        patch_h, patch_w = (h // 16, w // 16)
        return self.seg_head(features, patch_h, patch_w)


class BaseDPTSegmentationHead(nn.Module):
    def __init__(
        self,
        nclass: int,
        in_channels: int,
        num_outputs: int = 3,
        features: int = 256,
        use_bn: bool = False,
        out_channels: Optional[List[int]] = None,
        use_clstoken: bool = False,
        patch_size: int = 16,
    ):
        super().__init__()
        if out_channels is None:
            out_channels = [256, 512, 1024, 1024]
        self.nclass = nclass
        self.patch_size = patch_size
        self.use_clstoken = use_clstoken
        self._init_projections(in_channels, out_channels)
        self._init_resize_layers(out_channels)
        self._init_readout_projections(in_channels, use_clstoken)
        self._init_dpt_components(out_channels, features, use_bn)
        self._init_output_heads(features, num_outputs)

    def _init_projections(self, in_channels: int, out_channels: List[int]):
        self.projects = nn.ModuleList(
            [nn.Conv2d(in_channels, out_channel, kernel_size=1, stride=1, padding=0) for out_channel in out_channels]
        )

    def _init_resize_layers(self, out_channels: List[int]):
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0),
                nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0),
                nn.Identity(),
                nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
            ]
        )

    def _init_readout_projections(self, in_channels: int, use_clstoken: bool):
        if use_clstoken:
            self.readout_projects = nn.ModuleList(
                [nn.Sequential(nn.Linear(2 * in_channels, in_channels), nn.GELU()) for _ in range(4)]
            )
        else:
            self.readout_projects = None

    def _init_dpt_components(self, out_channels: List[int], features: int, use_bn: bool):
        self.scratch = _make_scratch(out_channels, features, groups=1, expand=False)
        self.scratch.refinenet1 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)

    def _init_output_heads(self, features: int, num_outputs: int):
        self.mask_head = MultiMaskHead(features, num_outputs, inter_features=32)
        self.classifier_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(features, 64),
            nn.ReLU(True),
            nn.Linear(64, num_outputs),
        )

    def process_encoder_features(self, out_features, patch_h: int, patch_w: int):
        processed_features = []
        for i, feature_tuple in enumerate(out_features):
            if self.use_clstoken:
                patch_tokens, cls_token = (feature_tuple[0], feature_tuple[1])
                readout = cls_token.unsqueeze(1).expand_as(patch_tokens)
                x = self.readout_projects[i](torch.cat((patch_tokens, readout), -1))
            else:
                x = feature_tuple[0]
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], patch_h, patch_w)
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            processed_features.append(x)
        return processed_features


class DPTSegmentationHead(BaseDPTSegmentationHead):
    def forward(self, out_features, patch_h: int, patch_w: int):
        processed_features = self.process_encoder_features(out_features, patch_h, patch_w)
        layer_1_rn = self.scratch.layer1_rn(processed_features[0])
        layer_2_rn = self.scratch.layer2_rn(processed_features[1])
        layer_3_rn = self.scratch.layer3_rn(processed_features[2])
        layer_4_rn = self.scratch.layer4_rn(processed_features[3])
        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
        aux_out = self.classifier_head(path_1)
        pred_masks = self.mask_head(path_1, (int(patch_h * self.patch_size), int(patch_w * self.patch_size)))
        return (pred_masks, aux_out)


def _make_scratch(in_shape: List[int], out_shape: int, groups: int = 1, expand: bool = False):
    scratch = nn.Module()
    out_shape1 = out_shape
    out_shape2 = out_shape
    out_shape3 = out_shape
    out_shape4 = out_shape if len(in_shape) >= 4 else None
    if expand:
        out_shape1 = out_shape
        out_shape2 = out_shape * 2
        out_shape3 = out_shape * 4
        out_shape4 = out_shape * 8 if len(in_shape) >= 4 else None
    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape1, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape2, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape3, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    if len(in_shape) >= 4:
        scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape4, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    return scratch


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int, activation: nn.Module, bn: bool):
        super().__init__()
        self.bn = bn
        self.groups = 1
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        if self.bn:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.conv1(out)
        if self.bn:
            out = self.bn1(out)
        out = self.activation(out)
        out = self.conv2(out)
        if self.bn:
            out = self.bn2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(
        self,
        features: int,
        activation: nn.Module,
        deconv: bool = False,
        bn: bool = False,
        expand: bool = False,
        align_corners: bool = False,
        size=None,
    ):
        super().__init__()
        self.deconv = deconv
        self.align_corners = align_corners
        self.groups = 1
        self.expand = expand
        self.size = size
        out_features = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True, groups=1)
        self.resConfUnit1 = ResidualConvUnit(features, activation, bn)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn)

    def forward(self, *xs: torch.Tensor, size=None) -> torch.Tensor:
        output = xs[0]
        if len(xs) == 2:
            res = self.resConfUnit1(xs[1])
            output = output + res
        output = self.resConfUnit2(output)
        if size is not None:
            modifier = {"size": size}
        elif self.size is not None:
            modifier = {"size": self.size}
        else:
            modifier = {"scale_factor": 2}
        output = F.interpolate(output, **modifier, mode="bilinear", align_corners=self.align_corners)
        return self.out_conv(output)


def _make_fusion_block(features: int, use_bn: bool, size=None) -> FeatureFusionBlock:
    return FeatureFusionBlock(
        features,
        nn.ReLU(False),
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=False,
        size=size,
    )


class MultiMaskHead(nn.Module):
    def __init__(self, in_features: int, n_masks: int, inter_features: int = 32):
        super().__init__()
        self.output_conv1 = nn.Conv2d(in_features, in_features // 2, kernel_size=3, stride=1, padding=1)
        self.upsample_2x = nn.Sequential(
            nn.ConvTranspose2d(in_features // 2, inter_features * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_features * 2, inter_features * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.mask_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(inter_features * 2, inter_features, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(inter_features, 1, kernel_size=1, stride=1, padding=0),
                )
                for _ in range(n_masks)
            ]
        )

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        feat = self.output_conv1(x)
        feat = self.upsample_2x(feat)
        feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False, antialias=False)
        masks = [head(feat) for head in self.mask_heads]
        return torch.cat(masks, dim=1)


class BEN3Runner:
    """Wrapper around DPTSegmentation for ComfyUI tensor inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        precision: str = "auto",
        image_size: int = 1024,
        device: Optional[torch.device] = None,
    ):
        if image_size <= 0 or image_size % 16 != 0:
            raise ValueError(f"image_size must be a positive multiple of 16, got {image_size}")

        self.checkpoint_path = Path(checkpoint_path)
        self.precision = precision
        self.image_size = int(image_size)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.spec = resolve_precision(precision, self.device)

        self.model = DPTSegmentation()
        raw_state = load_state_dict_file(self.checkpoint_path)
        state_dict = normalize_state_dict_keys(raw_state, self.model.state_dict().keys())
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(device=self.device, dtype=self.spec.model_dtype).eval()

        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    def to(self, device: torch.device) -> "BEN3Runner":
        if device == self.device:
            return self
        self.device = device
        self.spec = resolve_precision(self.precision, self.device)
        self.model.to(device=self.device, dtype=self.spec.model_dtype)
        self._mean = self._mean.to(self.device)
        self._std = self._std.to(self.device)
        return self

    def _preprocess_comfy_batch(self, images_bhwc: torch.Tensor) -> torch.Tensor:
        """Resize ComfyUI [B, H, W, 3] float32 [0, 1] images with Lanczos4 to match upstream BEN3."""
        rgb_np = (
            images_bhwc[..., :3]
            .detach()
            .cpu()
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .byte()
            .numpy()
        )
        resized = [
            cv2.resize(frame, (self.image_size, self.image_size), interpolation=cv2.INTER_LANCZOS4)
            for frame in rgb_np
        ]
        batch_np = np.stack(resized, axis=0)
        return torch.from_numpy(batch_np).permute(0, 3, 1, 2).contiguous().float().div_(255.0)

    @torch.inference_mode()
    def predict_masks_bhw(self, images_bhwc: torch.Tensor) -> torch.Tensor:
        """Predict alpha masks [B, H, W] in float32 [0, 1] for a ComfyUI IMAGE chunk."""
        if images_bhwc.ndim != 4 or images_bhwc.shape[-1] < 3:
            raise ValueError(f"Expected ComfyUI IMAGE [B, H, W, 3|4], got {tuple(images_bhwc.shape)}")

        orig_h, orig_w = int(images_bhwc.shape[1]), int(images_bhwc.shape[2])
        model_input = self._preprocess_comfy_batch(images_bhwc).to(
            device=self.device,
            dtype=torch.float32,
            non_blocking=True,
        )
        normalized = (model_input - self._mean) / self._std

        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=self.spec.model_dtype)
            if self.spec.use_autocast
            else nullcontext()
        )
        with autocast_ctx:
            pred_masks, aux_out = self.model(normalized)
            pred_masks = torch.sigmoid(pred_masks)
            best_idx = aux_out.argmax(dim=1)
            batch_idx = torch.arange(pred_masks.shape[0], device=pred_masks.device)
            best_mask = pred_masks[batch_idx, best_idx].unsqueeze(1)

        resized_mask = F.interpolate(
            best_mask.float(),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        )
        return resized_mask[:, 0].clamp_(0.0, 1.0).cpu()

    @torch.inference_mode()
    def remove_background(
        self,
        images_bhwc: torch.Tensor,
        batch_size: int = 4,
        background: str = "transparent",
        custom_color_hex: str = "#00FF00",
        invert_mask: bool = False,
        on_chunk_start=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run chunked background removal and return (IMAGE, MASK) tensors for ComfyUI."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        bg_color = parse_background_color(background, custom_color_hex)
        total = int(images_bhwc.shape[0])
        rgb_src = images_bhwc[..., :3].detach().cpu().float().clamp(0.0, 1.0)

        mask_chunks: List[torch.Tensor] = []
        for start in range(0, total, batch_size):
            if on_chunk_start is not None:
                on_chunk_start(start, total)
            chunk = images_bhwc[start : start + batch_size]
            mask_chunks.append(self.predict_masks_bhw(chunk))

        masks = torch.cat(mask_chunks, dim=0)
        if invert_mask:
            masks = 1.0 - masks

        alpha = masks.unsqueeze(-1)
        if bg_color is None:
            # Keep straight (unmultiplied) RGB for standard RGBA output; zero only fully transparent pixels.
            fg_rgb = torch.where(alpha > 0.0, rgb_src, torch.zeros_like(rgb_src))
            output_images = torch.cat([fg_rgb, alpha], dim=-1)
        else:
            bg_tensor = torch.tensor(bg_color, dtype=torch.float32).view(1, 1, 1, 3)
            output_images = rgb_src * alpha + bg_tensor * (1.0 - alpha)

        return output_images.clamp_(0.0, 1.0), masks
