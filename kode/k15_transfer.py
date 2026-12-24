"""Pembelajaran transfer pada Fashion-MNIST, dari enam golongan asal ke empat golongan baru dengan sedikit contoh."""
import copy, numpy as np, torch
from torch import nn
from k09_data import muat

X, y, U, u = muat(12000, 3000)
asal, baru = [0, 1, 3, 4, 7, 8], [2, 5, 6, 9]                    # baru: sweter, sandal, kemeja, bot


def ambil(X, y, gol, n=None):
    i = torch.cat([(y == g).nonzero()[:n, 0] for g in gol])
    return X[i], torch.tensor([gol.index(v) for v in y[i].tolist()])


def badan():
    return nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten())


def latih(net, X, y, langkah, laju=0.002):
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], laju)
    for _ in range(langkah):
        b = torch.randint(0, len(X), (64,))
        opt.zero_grad()
        nn.functional.cross_entropy(net(X[b]), y[b]).backward()
        opt.step()
    return net


if __name__ == "__main__":
    torch.manual_seed(0)
    A, a = ambil(X, y, asal)
    guru = latih(nn.Sequential(badan(), nn.Linear(1568, 6)), A, a, 600)[0]
    V, v = ambil(U, u, baru)
    print("contoh per golongan   dari awal        ciri beku        disetel penuh")
    for n in (5, 20, 100, 500):
        H = [[], [], []]
        for s in range(3):
            g = torch.Generator().manual_seed(s)
            i = torch.randperm(len(X), generator=g)
            C, c = ambil(X[i], y[i], baru, n)
            for k in range(3):
                torch.manual_seed(s)
                b = badan() if k == 0 else copy.deepcopy(guru)
                b.requires_grad_(k != 1)
                net = latih(nn.Sequential(b, nn.Linear(1568, 4)), C, c, 150, 0.0005 if k == 2 else 0.002)
                with torch.no_grad():
                    H[k].append((net(V).argmax(1) == v).float().mean().item())
        print(f"{n:19d}   " + "   ".join(f"{np.mean(h):.3f} ± {np.std(h, ddof=1):.3f}" for h in H))
