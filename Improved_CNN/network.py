"""A compact log-Mel classifier with training-only SpecAugment."""
import torch
from torch import nn


class ImprovedCNN(nn.Module):
    def __init__(self, augment=False):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 1, 64, 1))
        self.register_buffer("std", torch.ones(1, 1, 64, 1))
        self.augment = augment
        blocks = []
        for i, (a, b) in enumerate([(1, 24), (24, 48), (48, 96), (96, 160)]):
            blocks.extend([nn.Conv2d(a, b, 5 if i == 0 else 3, stride=2 if i == 0 else 1,
                                     padding=2 if i == 0 else 1, bias=False),
                           nn.BatchNorm2d(b), nn.ReLU(inplace=True)])
            if i < 3:
                blocks.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.35),
                                  nn.Linear(160, 10))

    @torch.no_grad()
    def fit_stats(self, x):
        std, mean = torch.std_mean(x, dim=(0, 1, 3), correction=0, keepdim=True)
        self.mean.copy_(mean)
        self.std.copy_(std.clamp_min(1e-6))

    @staticmethod
    def mask(batch, length, max_width, device):
        widths = torch.randint(0, max_width + 1, (batch, 1), device=device)
        starts = (torch.rand(batch, 1, device=device) * (length - widths + 1)).long()
        pos = torch.arange(length, device=device) - starts
        return (pos >= 0) & (pos < widths)

    def forward(self, x):
        x = (x - self.mean) / self.std
        if self.training and self.augment:
            b, _, f, t = x.shape
            freq = self.mask(b, f, 7, x.device)[:, None, :, None]
            time = self.mask(b, t, 6, x.device)[:, None, None, :]
            x = x.masked_fill(freq | time, 0.)
        return self.head(self.features(x))


def restore(path):
    model = ImprovedCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(memory_format=torch.channels_last).eval()


@torch.inference_mode()
def infer(model, x):
    model.eval()
    logits = torch.cat([model(part) for part in x.split(64)])
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite evaluation logits.")
    return logits
