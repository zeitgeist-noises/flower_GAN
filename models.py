import torch
import torch.nn as nn
import math


class Generator(nn.Module):
    def __init__(self, latent_dim, image_size=32):
        super(Generator, self).__init__()
        
        num_upsamples = int(math.log2(image_size // 8))

        # bring latent dim to 8x8 image with 128 channels
        layers = [
            nn.Linear(latent_dim, 128 * 8 * 8),
            nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8))
        ]

        # add upsampling and conv steps
        in_channels = 128
        for i in range(num_upsamples):
            out_channels = 64 if i ==num_upsamples - 1 else 128
            layers.extend([
                nn.Upsample(scale_factor=2),
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels, momentum=0.78),
                nn.ReLU()
            ])

            in_channels = out_channels

        # project to RGB
        layers.extend([
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Tanh()
        ])
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, z):
        img = self.model(z)
        return img


class Discriminator(nn.Module):
    def __init__(self, image_size=32):
        super(Discriminator, self).__init__()

        num_downsamples = int(math.log2(image_size // 4))

        layers = []
        in_channels = 3
        out_channels = 32

        for i in range(num_downsamples):
            # construct convolution layers
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.25)
            ])

            # insert batchnorm into all but first layer
            if i > 0:
                layers.insert(-2, nn.BatchNorm2d(out_channels, momentum=0.82))

            in_channels = out_channels
            out_channels = min(out_channels * 2, 256)

        # flatten 4x4 to 1 probability
        layers.extend([
            nn.Flatten(),
            nn.Linear(in_channels * 4 * 4, 1),
            nn.Sigmoid()
        ])
        
        self.model = nn.Sequential(*layers)
     
    def forward(self, img):
        validity = self.model(img)
        return validity


# Upscalers
class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type='prelu'):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()

        # First convolution
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat) if act_type == 'prelu' else nn.ReLU(inplace=True))

        # Body convolutions (all computed at low-res 128x128 for maximum speed)
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat) if act_type == 'prelu' else nn.ReLU(inplace=True))

        # Final projection to sub-pixel channels
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        # Residual connection from nearest-neighbor base
        base = nn.functional.interpolate(x, scale_factor=self.upscale, mode='nearest')
        return out + base
