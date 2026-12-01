"""Small residual CNNs with a controlled receptive field.

Every model is: conv3x3 -> [conv3x3(dilation d_i) + ReLU (+ dropout)] x L -> conv3x3,
and it predicts a correction that is added to the blurred input.

Because all convs are 3x3 with stride 1, the theoretical receptive field is
    RF = 1 + 2 * (sum of all dilations)
so it can be set exactly by choosing depth and dilations, while keeping the
width (and so the parameter count per layer) fixed.

Dropout2d after the hidden layers is used for Monte Carlo dropout at test time.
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


class DeblurCNN(nn.Module):
    residual = True  # output = input + learned correction

    def __init__(self, dilations, width=64, dropout=0.1, in_ch=1):
        super().__init__()
        self.dilations = list(dilations)
        self.head = nn.Conv2d(in_ch, width, 3, padding=1)
        layers = []
        for d in self.dilations:
            layers += [nn.Conv2d(width, width, 3, padding=d, dilation=d), nn.ReLU(inplace=True)]
            if dropout > 0:
                layers.append(nn.Dropout2d(dropout))
        self.body = nn.Sequential(*layers)
        self.tail = nn.Conv2d(width, in_ch, 3, padding=1)

    @property
    def rf(self):
        return theoretical_rf(self.dilations)

    def forward(self, x):
        h = torch.relu(self.head(x))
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
