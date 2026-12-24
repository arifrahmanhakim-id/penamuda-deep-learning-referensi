"""Jaringan rapat dan jaringan konvolusi pada Fashion-MNIST menurut banyaknya data latih."""
import numpy as np, torch
from torch import nn
from k09_data import muat


def rapat():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def konvolusi():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10))


def latih(buat, X, y, benih=0, langkah=300):
    torch.manual_seed(benih)
    net = buat()
    opt = torch.optim.Adam(net.parameters(), 0.002)
    for _ in range(langkah):
        b = torch.randint(0, len(X), (64,))
        opt.zero_grad()
        nn.functional.cross_entropy(net(X[b]), y[b]).backward()
        opt.step()
    return net


@torch.no_grad()
def akurasi(net, U, u):
    return (net(U).argmax(1) == u).float().mean().item()


if __name__ == "__main__":
    X, y, U, u = muat(12000, 2000)
    print("parameter: rapat", sum(p.numel() for p in rapat().parameters()), " konvolusi", sum(p.numel() for p in konvolusi().parameters()))
    print("data latih      rapat           konvolusi")
    for n in (500, 2000, 12000):
        h = [[akurasi(latih(f, X[:n], y[:n], s), U, u) for s in range(3)] for f in (rapat, konvolusi)]
        print(f"{n:10d}   " + "   ".join(f"{np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}" for a in h))
