"""Serangan FGSM dan pelatihan yang tahan serangan pada Fashion-MNIST."""
import torch
from torch import nn
from k09_data import muat

X, y, U, u = muat(12000, 1000)


def fgsm(net, x, y, eps):
    x = x.clone().requires_grad_()
    g, = torch.autograd.grad(nn.functional.cross_entropy(net(x), y), x)
    return (x + eps * g.sign()).clamp(0, 1).detach()


def latih(tahan):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1),
                        nn.ReLU(), nn.Flatten(), nn.Linear(1568, 10))
    opt = torch.optim.Adam(net.parameters(), 0.002)
    for _ in range(800):
        b = torch.randint(0, len(X), (64,))
        x = fgsm(net, X[b], y[b], 0.05) if tahan else X[b]
        opt.zero_grad()
        nn.functional.cross_entropy(net(x), y[b]).backward()
        opt.step()
    return net


print("besar ubahan   " + "".join(f"{e:8.2f}" for e in (0, 0.02, 0.05, 0.1)))
for nama, t in (("dilatih biasa", False), ("dilatih tahan", True)):
    net = latih(t)
    a = [(net(fgsm(net, U, u, e)).argmax(1) == u).float().mean().item() for e in (0, 0.02, 0.05, 0.1)]
    print(f"{nama:<14} " + "".join(f"{v:8.3f}" for v in a))
    r = (U + 0.05 * torch.randn_like(U).sign()).clamp(0, 1)
    print(f"   derau acak sebesar 0,05 {(net(r).argmax(1) == u).float().mean():.3f}")
