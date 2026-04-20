import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import torchvision
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.transforms import transforms
import numpy as np
import torchvision.utils as vutils
import PIL.Image as Image

class Decoder(nn.Module):
    def __init__(self, compress_dim = 32):
        super(Decoder, self).__init__()

        self.up1 = nn.ConvTranspose2d(compress_dim, compress_dim, kernel_size=4, stride=2, padding=1)
        self.conv1 = nn.Conv2d(compress_dim * 2, compress_dim, kernel_size=3, padding=1)

        self.up2 = nn.ConvTranspose2d(compress_dim, compress_dim, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(compress_dim * 2, compress_dim, kernel_size=3, padding=1)

        self.up3 = nn.ConvTranspose2d(compress_dim, compress_dim, kernel_size=4, stride=2, padding=1)
        self.conv3 = nn.Conv2d(compress_dim * 2, compress_dim, kernel_size=3, padding=1)

        self.up4 = nn.ConvTranspose2d(compress_dim, compress_dim, kernel_size=4, stride=2, padding=1)

        self.final_conv = nn.Conv2d(compress_dim, 3, kernel_size=3, padding=1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, compact_features):
        c1, c2, c3, c4 = compact_features

        x = self.up1(c4)
        x = torch.cat([x, c3], dim=1)
        x = F.relu(self.conv1(x))

        x = self.up2(x)
        x = torch.cat([x, c2], dim=1)
        x = F.relu(self.conv2(x))

        x = self.up3(x)
        x = torch.cat([x, c1], dim=1)
        x = F.relu(self.conv3(x))

        x = self.up4(x)
        x = self.final_conv(x)
        recon_x = self.sigmoid(x)

        return recon_x