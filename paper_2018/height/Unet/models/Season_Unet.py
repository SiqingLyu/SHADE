import torch
from .sup_models import *

class SEASON_UNET(nn.Module):
    def __init__(self, config):
        super(SEASON_UNET, self).__init__()
        self.body = UnetResNet50(in_channels=config["model"]["in_channels"], n_classes=config["model"]["out_class"])

    def forward(self, x_body):
        x = self.body(x_body)  # NoS features from Transformer
        return x
