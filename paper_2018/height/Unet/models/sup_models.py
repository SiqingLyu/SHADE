import torch
from torch import nn
import segmentation_models_pytorch as smp


class UnetResNet50(nn.Module):
    def __init__(self, in_channels=None, n_classes=1):
        super(UnetResNet50, self).__init__()
        if in_channels is None:
            in_channels = 32
        self.in_channels = in_channels
        # downsampling

        # filters = [int(x / self.feature_scale) for x in filters]
        filters = [256, 128, 64, 32, 16]

        model1 = smp.Unet(encoder_name="se_resnet50", encoder_weights=None, encoder_depth=5,
                          decoder_channels=filters,
                          in_channels=self.in_channels)
        # model1.decoder.blocks[0].conv1[0] = nn.Conv2d(7168, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1),
        #                                               bias=False)
        # model2 = smp.Unet(encoder_name="se_resnet50", encoder_weights=None,  encoder_depth=5,
        #                   decoder_channels=filters,
        #                   in_channels=self.in_channels["Other"])
        self.uencoder1 = model1.encoder
        # self.uencoder2 = model2.encoder
        # upsampling
        self.udecoder1 = model1.decoder
        self.final_blk = nn.Conv2d(filters[-1], n_classes, 1)

    def forward(self, inputs):
        # encoder 1 & 2
        features1 = self.uencoder1(inputs)  # whole year Satellite Images
        final = self.udecoder1(*features1)  # SSN+MUX height
        final = self.final_blk(final)

        return final
