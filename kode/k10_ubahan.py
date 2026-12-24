"""Pengaruh augmentasi citra ketika foto latih sedikit, diuji pada foto tegak dan foto yang diubah."""
import numpy as np, torch
from torch import nn
from k09_data import muat

X, y, U, u = muat(1000, 2000)


def geser(x):
    d = torch.randint(-3, 4, (2,)).tolist()
    return torch.roll(x, tuple(d), (2, 3))


def balik(x):
    m = torch.rand(len(x)) < 0.5
    return torch.where(m[:, None, None, None], x.flip(3), x)


def campur(x, t):
    """Mixup, dua foto dan labelnya dicampur dengan perbandingan yang sama."""
    a, i = np.random.beta(0.4, 0.4), torch.randperm(len(x))
    return a * x + (1 - a) * x[i], a * t + (1 - a) * t[i]


def latih(cara, benih):
    torch.manual_seed(benih), np.random.seed(benih)
    net = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                        nn.Flatten(), nn.Linear(1568, 10))
    opt = torch.optim.Adam(net.parameters(), 0.002)
    for _ in range(500):
        b = torch.randint(0, len(X), (64,))
        x, t = X[b], nn.functional.one_hot(y[b], 10).float()
        if "balik" in cara:
            x = balik(x)
        if "geser" in cara:
            x = geser(x)
        if "campur" in cara:
            x, t = campur(x, t)
        opt.zero_grad()
        nn.functional.cross_entropy(net(x), t).backward()
        opt.step()
    with torch.no_grad():
        n = lambda V: (net(V).argmax(1) == u).float().mean().item()
        return n(U), n(U.flip(3)), n(torch.roll(U, (2, 3), (2, 3)))


print("augmentasi          foto asli   dicerminkan   digeser")
for c in ("tidak ada", "balik", "geser", "balik dan geser", "campur"):
    h = np.mean([latih(c, s) for s in range(3)], 0)
    print(f"{c:<18} {h[0]:10.3f} {h[1]:13.3f} {h[2]:9.3f}")
