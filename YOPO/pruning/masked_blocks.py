import torch
import torch.nn as nn
import torch.nn.functional as F

# -------- Masked Layers -------- #
class MaskedLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super(MaskedLinear, self).__init__(in_features, out_features, bias)
        self.register_buffer('mask', torch.ones_like(self.weight))

    def set_mask(self, mask):
        self.mask = mask.clone()

    def apply_mask(self):
        self.weight.data *= self.mask

    def forward(self, x):
        return F.linear(x, self.weight * self.mask, self.bias)


class MaskedConv2d(nn.Conv2d):
    def __init__(self, *args, **kwargs):
        super(MaskedConv2d, self).__init__(*args, **kwargs)
        self.register_buffer('mask', torch.ones_like(self.weight))

    def set_mask(self, mask):
        self.mask = mask.clone()

    def apply_mask(self):
        self.weight.data *= self.mask

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)