"""Segmentasi benda pada latar berderau dengan dan tanpa jalan pintas antara penyandi dan pengurai."""
import numpy as np, torch
from torch import nn
from k09_data import muat

X, _, U, _ = muat(3000, 300)


def adegan(A, benih):
    g = torch.Generator().manual_seed(benih)
    T = (A > 0.1).float()
    latar = 0.5 * torch.rand(len(A), 1, 7, 7, generator=g)
    latar = nn.functional.interpolate(latar, size=28, mode="bilinear", align_corners=False)
    return A * T + latar * (1 - T) + 0.15 * torch.randn(A.shape, generator=g), T


class UNet(nn.Module):
    def __init__(self, pintas):
        super().__init__()
        c = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
        self.pintas, self.a, self.b, self.c = pintas, c(1, 8), c(8, 16), c(16, 32)
        self.d, self.e, self.akhir = c(48, 16), c(24, 8), nn.Conv2d(8, 1, 1)

    def forward(self, x):
        turun, naik = nn.functional.max_pool2d, lambda t: nn.functional.interpolate(t, scale_factor=2)
        p = 1.0 if self.pintas else 0.0
        a = self.a(x)
        b = self.b(turun(a, 2))
        h = self.c(turun(b, 2))
        h = self.d(torch.cat([naik(h), b * p], 1))
        return self.akhir(self.e(torch.cat([naik(h), a * p], 1)))


def dice(p, t):
    return (2 * (p * t).sum((1, 2, 3)) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)))).mean().item()


def latih(pintas, benih=0, langkah=150):
    A, T = adegan(X, 1)
    torch.manual_seed(benih)
    net = UNet(pintas)
    opt = torch.optim.Adam(net.parameters(), 0.005)
    for _ in range(langkah):
        i = torch.randint(0, len(A), (32,))
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(net(A[i]), T[i]).backward()
        opt.step()
    return net.eval()


if __name__ == "__main__":
    B, S = adegan(U, 2)
    print(f"bagian piksel benda {S.mean():.3f}")
    print(f"ambang kecerahan 0,4     Dice {dice((B > 0.4).float(), S):.3f}")
    for nama, p in (("tanpa jalan pintas", False), ("dengan jalan pintas", True)):
        h = [dice((latih(p, s)(B) > 0).float(), S) for s in range(3)]
        print(f"{nama:<20}     Dice {np.mean(h):.3f} ± {np.std(h, ddof=1):.3f}")
