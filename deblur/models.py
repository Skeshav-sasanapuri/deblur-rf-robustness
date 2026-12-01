"""Small residual CNNs with a controlled receptive field.

Every model is: conv3x3 -> L/2 residual blocks -> conv3x3, and it predicts a
correction that is added to the blurred input. A residual block is
    h + 0.1 * conv(d2)(dropout(relu(conv(d1)(h))))
i.e. the hidden convs (dilations d_1..d_L) are taken two at a time with a skip
connection around each pair. The skips are needed for the deeper models: a plain
20- or 40-layer conv/ReLU stack collapsed to output = input in our first runs
(last hidden layer dead, zero correction). The 0.1 scaling is from EDSR.

Because all convs are 3x3 with stride 1, the theoretical receptive field is
    RF = 1 + 2 * (sum of all dilations)
so it can be set exactly by choosing depth and dilations, while keeping the
width (and so the parameter count per layer) fixed.

Dropout2d inside each block (after the ReLU) is used for Monte Carlo dropout at test time.
"""
import torch
import torch.nn as nn

# name -> list of dilations for the hidden layers (first/last conv have dilation 1)
CONFIGS = {
    "rf21": [1] * 8,                       # RF = 1 + 2*(1+8+1)  = 21
    "rf41": [1] * 18,                      # RF = 1 + 2*(1+18+1) = 41
    "rf81": [1] * 38,                      # RF = 1 + 2*(1+38+1) = 81
    "dil65": [1, 2, 4, 8, 8, 4, 2, 1],     # RF = 1 + 2*(1+30+1) = 65, same depth/params as rf21
}


def theoretical_rf(dilations):
    return 1 + 2 * (1 + sum(dilations) + 1)


class ResBlock(nn.Module):
    def __init__(self, width, d1, d2, dropout, scale=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=d1, dilation=d1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=d2, dilation=d2)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.scale = scale

    def forward(self, h):
        return h + self.scale * self.conv2(self.drop(torch.relu(self.conv1(h))))


class DeblurCNN(nn.Module):
    residual = True  # output = input + learned correction

    def __init__(self, dilations, width=64, dropout=0.1, in_ch=1):
        super().__init__()
        self.dilations = list(dilations)
        self.head = nn.Conv2d(in_ch, width, 3, padding=1)
        assert len(self.dilations) % 2 == 0, "hidden convs are used in pairs"
        self.body = nn.Sequential(*[ResBlock(width, d1, d2, dropout)
                                    for d1, d2 in zip(self.dilations[::2], self.dilations[1::2])])
        self.tail = nn.Conv2d(width, in_ch, 3, padding=1)

    @property
    def rf(self):
        return theoretical_rf(self.dilations)

    def forward(self, x):
        h = self.head(x)
        return x + self.tail(self.body(h))


def build_model(name, **kw):
    if name not in CONFIGS:
        raise ValueError(f"unknown model {name}, choose from {list(CONFIGS)}")
    return DeblurCNN(CONFIGS[name], **kw)


def enable_mc_dropout(model):
    """Eval mode for everything except dropout layers (for MC dropout)."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()
    return model


@torch.no_grad()
def mc_predict(model, x, n_samples=20):
    """Mean prediction and per-pixel std over `n_samples` dropout samples."""
    enable_mc_dropout(model)
    outs = torch.stack([model(x) for _ in range(n_samples)])
    model.eval()
    return outs.mean(0), outs.std(0)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
