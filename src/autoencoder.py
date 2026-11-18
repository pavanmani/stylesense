"""Stretch: a small convolutional autoencoder trained on our own product images.

Unlike the ResNet-50 (pretrained elsewhere), this network is trained here, with no labels:
it learns to squeeze a 64x64 image into 128 numbers (the bottleneck) and rebuild it.
The bottleneck is a learned, non-linear dimensionality reduction; we compare it with
PCA on the same raw pixels (the linear version of the same idea).
"""
import numpy as np
import torch
from torch import nn
from PIL import Image

import config as C
import data as D

SIZE = 64


def load_pixels(article_ids, size=SIZE):
    """(n, 3, size, size) float32 array in [0, 1]."""
    arr = np.stack([np.asarray(Image.open(D.image_path(a)).convert("RGB").resize((size, size), Image.BILINEAR))
                    for a in article_ids])
    return (arr.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)


class ConvAE(nn.Module):
    def __init__(self, code=128):
        super().__init__()
        def down(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        def up(i, o):
            return nn.Sequential(nn.ConvTranspose2d(i, o, 4, stride=2, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        # 64 -> 32 -> 16 -> 8 -> 4
        self.enc = nn.Sequential(down(3, 32), down(32, 64), down(64, 128), down(128, 128), nn.Flatten(),
                                 nn.Linear(128 * 4 * 4, code))
        self.dec_fc = nn.Linear(code, 128 * 4 * 4)
        self.dec = nn.Sequential(up(128, 128), up(128, 64), up(64, 32),
                                 nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid())

    def encode(self, x):
        return self.enc(x)

    def forward(self, x):
        z = self.enc(x)
        return self.dec(self.dec_fc(z).view(-1, 128, 4, 4)), z


def train(pixels, epochs=12, batch=128, lr=2e-3, code=128, log=print):
    torch.manual_seed(C.SEED)
    model = ConvAE(code)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X = torch.from_numpy(pixels)
    gen = torch.Generator().manual_seed(C.SEED)
    history = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=gen)
        total = 0.0
        for s in range(0, len(X), batch):
            xb = X[perm[s:s + batch]]
            if torch.rand(1, generator=gen).item() < 0.5:
                xb = xb.flip(3)                       # mirror augmentation
            rec, _ = model(xb)
            loss = nn.functional.mse_loss(rec, xb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(xb)
        sched.step()
        history.append(total / len(X))
        log(f"epoch {ep + 1}/{epochs}  reconstruction MSE {history[-1]:.5f}")
    return model.eval(), history


@torch.inference_mode()
def encode(model, pixels, batch=512):
    return np.vstack([model.encode(torch.from_numpy(pixels[s:s + batch])).numpy()
                      for s in range(0, len(pixels), batch)])


@torch.inference_mode()
def reconstruct(model, pixels, batch=256):
    """Rebuilt images, in batches (all 12,000 at once would need several GB of activations)."""
    return np.vstack([model(torch.from_numpy(pixels[s:s + batch]))[0].numpy()
                      for s in range(0, len(pixels), batch)])
