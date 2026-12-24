"""Jaringan dangkal dan dalam dengan jumlah parameter setara pada dua pilin yang saling melilit."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, torch
from torch import nn


def pilin(n, benih):
    r = np.random.default_rng(benih)
    t = np.sqrt(r.random(n)) * 3 * np.pi
    y = r.integers(0, 2, n)
    X = np.stack([t * np.cos(t + np.pi * y), t * np.sin(t + np.pi * y)], 1) / 5 + r.normal(0, 0.05, (n, 2))
    return torch.tensor(X).float(), torch.tensor(y)


def buat(lebar, lapis):
    L, a = [], 2
    for _ in range(lapis):
        L += [nn.Linear(a, lebar), nn.ReLU()]
        a = lebar
    return nn.Sequential(*L, nn.Linear(a, 2))


if __name__ == "__main__":
    X, y = pilin(600, 0)
    U, u = pilin(2000, 1)
    fig, ax = plt.subplots(1, 3, figsize=(4.7, 1.65))
    G = torch.stack(torch.meshgrid(*[torch.linspace(-2.1, 2.1, 160)] * 2, indexing="xy"), -1).view(-1, 2)
    for k, (lebar, lapis) in enumerate(((4, 1), (150, 1), (16, 3))):
        a = []
        for s in range(3):
            torch.manual_seed(s)
            net = buat(lebar, lapis)
            opt = torch.optim.Adam(net.parameters(), 0.01)
            for _ in range(1500):
                opt.zero_grad()
                nn.functional.cross_entropy(net(X), y).backward()
                opt.step()
            a.append((net(U).argmax(1) == u).float().mean().item())
        n = sum(p.numel() for p in net.parameters())
        print(f"{lapis} lapisan x {lebar:3d} neuron   {n:4d} parameter   akurasi uji {np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}")
        with torch.no_grad():
            ax[k].contourf(np.linspace(-2.1, 2.1, 160), np.linspace(-2.1, 2.1, 160), net(G).argmax(1).view(160, 160), levels=1, colors=["#ececef", "#ecd3d7"])
        ax[k].scatter(*X.T, s=1, c=["#55555c" if v == 0 else "#7b1e2e" for v in y])
        ax[k].set_title(f"{lapis} lapisan x {lebar}", fontsize=7), ax[k].axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig("../buku/gambar/g03-spiral.pdf", bbox_inches="tight")
