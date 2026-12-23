import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def hamilton_weight(r, i, j, k):
    """Block weight of the Hamilton product. Channels are ordered [real | i | j | k], each a contiguous block."""
    rows = [torch.cat([r, -i, -j, -k], dim=1),
            torch.cat([i, r, -k, j], dim=1),
            torch.cat([j, k, r, -i], dim=1),
            torch.cat([k, -j, i, r], dim=1)]
    return torch.cat(rows, dim=0)


class QuatLinear(nn.Module):
    """Quaternion linear layer: (in/4) x (out/4) quaternion weights, i.e. 1/4 of the parameters of a real layer of the same width."""

    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        assert d_in % 4 == 0 and d_out % 4 == 0
        std = init_mult * math.sqrt(2.0 / d_in)
        self.w = nn.Parameter(torch.randn(4, d_out // 4, d_in // 4) * std)
        self.bias = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):
        return F.linear(x, hamilton_weight(*self.w), self.bias)


class QuatConv(nn.Module):
    def __init__(self, c_in, c_out, k=3, padding=1):
        super().__init__()
        assert c_in % 4 == 0 and c_out % 4 == 0
        std = math.sqrt(2.0 / (c_in * k * k))
        self.w = nn.Parameter(torch.randn(4, c_out // 4, c_in // 4, k, k) * std)
        self.padding = padding

    def forward(self, x):
        return F.conv2d(x, hamilton_weight(*self.w), padding=self.padding)


ARMS = {  # (quaternion layers?, width multiplier)
    "real": (False, 1.0),
    "quat": (True, 1.0),
    "real_half": (False, 0.5),
    "quat_w2": (True, 2.0),
}


class Net(nn.Module):
    """CNN of E000001-E000007: conv 64-64-128-128, 2-layer head of width 256, classifier. Convs 2-4 and the two head layers are real
    or quaternion according to the arm; the first conv (3 input channels) and the final classifier stay real in every arm.
    Batch normalization is the ordinary real BatchNorm in every arm."""

    def __init__(self, arm, init_mult=1.0):
        super().__init__()
        quat, wm = ARMS[arm]
        c = lambda n: int(round(n * wm))

        def conv(cin, cout, pool):
            L = [QuatConv(cin, cout) if quat else nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            return L + ([nn.MaxPool2d(2)] if pool else [])

        first = [nn.Conv2d(3, c(64), 3, padding=1, bias=False), nn.BatchNorm2d(c(64)), nn.ReLU(inplace=True)]
        self.trunk = nn.Sequential(*first, *conv(c(64), c(64), True), *conv(c(64), c(128), True), *conv(c(128), c(128), True),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
        w = c(256)

        def lin(i, o):
            if quat:
                return QuatLinear(i, o, init_mult)
            layer = nn.Linear(i, o)
            nn.init.normal_(layer.weight, std=init_mult * math.sqrt(2.0 / i)); nn.init.zeros_(layer.bias)
            return layer

        self.head = nn.Sequential(lin(c(128), w), nn.BatchNorm1d(w), nn.ReLU(inplace=True),
                                  lin(w, w), nn.BatchNorm1d(w), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(w, 10)

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))


def param_counts(arm):
    """(total parameters, parameters of the layers that differ between real and quaternion: convs 2-4 and the two head layers)."""
    m = Net(arm)
    total = sum(p.numel() for p in m.parameters())
    trunk_swapped = sum(p.numel() for n, p in m.trunk.named_parameters() if n.split(".")[0] in ("3", "7", "11"))
    head_swapped = sum(p.numel() for n, p in m.head.named_parameters() if n.startswith(("0.", "3.")))
    return total, trunk_swapped + head_swapped
