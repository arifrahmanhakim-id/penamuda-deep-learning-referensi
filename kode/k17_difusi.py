"""Model difusi pada delapan gugus, dilatih menebak derau lalu dipakai membuat titik baru."""
import torch
from torch import nn
from k17_data import nilai, titik

torch.set_num_threads(1)
T = 100
beta = torch.linspace(0.001, 0.15, T)
alfa, abar = 1 - beta, (1 - beta).cumprod(0)


class Penebak(nn.Module):
    def __init__(self):
        super().__init__()
        self.t = nn.Embedding(T, 32)
        self.f = nn.Sequential(nn.Linear(34, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, x, t):
        return self.f(torch.cat([x, self.t(t)], 1))


def latih(benih, langkah=4000):
    torch.manual_seed(benih)
    net = Penebak()
    opt = torch.optim.Adam(net.parameters(), 0.002)
    for _ in range(langkah):
        x, t, e = titik(256), torch.randint(0, T, (256,)), torch.randn(256, 2)
        a = abar[t][:, None]
        kotor = a.sqrt() * x + (1 - a).sqrt() * e
        opt.zero_grad()
        nn.functional.mse_loss(net(kotor, t), e).backward()
        opt.step()
    return net


@torch.no_grad()
def buat(net, n, catat=()):
    x = torch.randn(n, 2)
    for t in reversed(range(T)):
        e = net(x, torch.full((n,), t))
        x = (x - beta[t] / (1 - abar[t]).sqrt() * e) / alfa[t].sqrt()
        if t:
            x = x + beta[t].sqrt() * torch.randn_like(x)
        if t in catat:
            print(f"  sisa langkah {t:3d}   dekat gugus {nilai(x)[0]:.3f}")
    return x


if __name__ == "__main__":
    for s in range(3):
        net = latih(s)
        a, b = nilai(buat(net, 2000, (75, 50, 25, 10, 0) if s == 0 else ()))
        print(f"benih {s}   dekat gugus {a:.3f}   gugus terwakili {b}")
