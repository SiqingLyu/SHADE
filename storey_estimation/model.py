"""Minimal SEASONet storey-estimation model definition used for inference."""

from __future__ import annotations

import torch
from torch import nn
import segmentation_models_pytorch as smp


class UnetResNet50(nn.Module):
    """U-Net with an SE-ResNet-50 encoder, matching the training code."""

    def __init__(self, in_channels: int, out_channels: int = 1) -> None:
        super().__init__()
        backbone = smp.Unet(
            encoder_name="se_resnet50",
            encoder_weights=None,
            encoder_depth=5,
            decoder_channels=(256, 128, 64, 32, 16),
            in_channels=in_channels,
        )
        self.uencoder1 = backbone.encoder
        self.udecoder1 = backbone.decoder
        self.final_blk = nn.Conv2d(16, out_channels, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.uencoder1(inputs)
        decoded = self.udecoder1(*features)
        return self.final_blk(decoded)


class SEASON_UNET(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 1) -> None:
        super().__init__()
        self.body = UnetResNet50(in_channels=in_channels, out_channels=out_channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.body(inputs)
