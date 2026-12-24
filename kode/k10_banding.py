"""Tiga susunan jaringan konvolusi pada Fashion-MNIST, yaitu tumpukan, jalan pintas, dan konvolusi terpisah."""
import numpy as np, torch
from torch import nn
from k09_data import muat
from k09_fashion import akurasi


def lapis(a, b, terpisah=False):
    if terpisah:
        return nn.Sequential(nn.Conv2d(a, a, 3, padding=1, groups=a, bias=False),
                             nn.Conv2d(a, b, 1, bias=False),
                             nn.BatchNorm2d(b), nn.ReLU())
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False),
                         nn.BatchNorm2d(b), nn.ReLU())


class Sisa(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.f = nn.Sequential(
            lapis(n, n), nn.Conv2d(n, n, 3, padding=1, bias=False),
            nn.BatchNorm2d(n))

    def forward(self, x):
        return torch.relu(x + self.f(x))


def jaringan(jenis):
    p = jenis == "terpisah"
    isi = (lambda n: Sisa(n)) if jenis == "jalan pintas" else (lambda n: nn.Sequential(lapis(n, n, p), lapis(n, n, p)))
    return nn.Sequential(nn.Conv2d(1, 32, 4, stride=2, padding=1), isi(32), lapis(32, 64, p), nn.MaxPool2d(2), isi(64),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))


def latih(net, X, y, langkah=300):
    opt = torch.optim.Adam(net.parameters(), 0.005)
    jad = torch.optim.lr_scheduler.CosineAnnealingLR(opt, langkah)
    for _ in range(langkah):
        b = torch.randint(0, len(X), (64,))
        opt.zero_grad()
        nn.functional.cross_entropy(net(X[b]), y[b]).backward()
        opt.step()
        jad.step()
    return net.eval()


if __name__ == "__main__":
    X, y, U, u = muat(12000, 2000)
    print("susunan        parameter   akurasi uji")
    for jenis in ("tumpukan", "jalan pintas", "terpisah"):
        h = []
        for s in range(2):
            torch.manual_seed(s)
            net = latih(jaringan(jenis), X, y)
            h.append(akurasi(net, U, u))
        print(f"{jenis:<13} {sum(p.numel() for p in net.parameters()):10d}   " + "  ".join(f"{v:.3f}" for v in h) + f"   rata-rata {np.mean(h):.3f}")
