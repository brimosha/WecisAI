"""
EcoNet: a small MobileNet-style CNN for the EcoSort challenge.
Input : (batch, 3, 96, 96) float32
Output: (batch, 6) raw scores (logits) - no softmax here, CrossEntropyLoss adds it.
Parameters: 245,638 (limit is 350,000).
"""

import torch
import torch.nn as nn


class DSBlock(nn.Module):
    """Depthwise-separable block: depthwise 3x3 -> BN -> ReLU -> pointwise 1x1 -> BN,
    with a skip connection when the shape does not change."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        # groups=c_in is what makes this convolution "depthwise"
        self.dw = nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False)
        self.bn1 = nn.BatchNorm2d(c_in)
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=True)
        self.use_res = (stride == 1 and c_in == c_out)

    def forward(self, x):
        out = self.act(self.bn1(self.dw(x)))
        out = self.bn2(self.pw(out))
        if self.use_res:
            out = out + x
        return self.act(out)


class Intelli(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.blocks = nn.Sequential(
            DSBlock(32, 64, stride=2),  
            DSBlock(64, 64),
            DSBlock(64, 128, stride=2),  
            DSBlock(128, 128),
            DSBlock(128, 128),
            DSBlock(128, 128),
            DSBlock(128, 256, stride=2),
            DSBlock(256, 256),
            DSBlock(256, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)   # average each channel to one number
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.drop(x)
        return self.fc(x)