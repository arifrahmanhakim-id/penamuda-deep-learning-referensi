"""Model difusi kecil yang membuat citra sepatu dan tas berukuran 14 x 14 menurut golongan yang diminta."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, torch
from torch import nn
from k09_data import muat

T = 100
beta = torch.linspace(0.001, 0.15, T)
alfa, abar = 1 - beta, (1 - beta).cumprod(0)
GOL = [1, 7, 8, 9]                                       # celana, sepatu kets, tas, bot


class UNet(nn.Module):
    def __init__(self, c=24):
        super().__init__()
        k = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU())
        self.t, self.g = nn.Embedding(T, 2 * c), nn.Embedding(4, 2 * c)
        self.a, self.b, self.c = k(1, c), k(c, 2 * c), k(2 * c, 2 * c)
        self.d, self.e = k(3 * c, c), nn.Conv2d(c, 1, 3, padding=1)

    def forward(self, x, t, g):
        a = self.a(x)
        ket = (self.t(t) + self.g(g))[:, :, None, None]
        h = self.b(nn.functional.max_pool2d(a, 2)) + ket
        h = nn.functional.interpolate(self.c(h) + h, scale_factor=2)
        return self.e(self.d(torch.cat([h, a], 1)))


if __name__ == "__main__":
    X, y, *_ = muat(12000, 10)
    i = torch.isin(y, torch.tensor(GOL))
    X = nn.functional.avg_pool2d(X[i], 2) * 2 - 1
    y = torch.tensor([GOL.index(v) for v in y[i].tolist()])
    torch.manual_seed(0)
    net = UNet()
    opt = torch.optim.Adam(net.parameters(), 0.002)
    r = 0
    print("parameter", sum(p.numel() for p in net.parameters()), " citra latih", len(X))
    for n in range(1, 2001):
        b = torch.randint(0, len(X), (64,))
        t, e = torch.randint(0, T, (64,)), torch.randn(64, 1, 14, 14)
        a = abar[t][:, None, None, None]
        k = nn.functional.mse_loss(net(a.sqrt() * X[b] + (1 - a).sqrt() * e, t, y[b]), e)
        opt.zero_grad()
        k.backward()
        opt.step()
        r += k.item()
        if n % 500 == 0:
            print(f"langkah {n:4d}   rugi {r / 500:.4f}")
            r = 0
    x, g, simpan = torch.randn(32, 1, 14, 14), torch.arange(4).repeat_interleave(8), []
    with torch.no_grad():
        for t in reversed(range(T)):
            x = (x - beta[t] / (1 - abar[t]).sqrt() * net(x, torch.full((32,), t), g)) / alfa[t].sqrt()
            if t:
                x = x + beta[t].sqrt() * torch.randn_like(x)
            if t in (80, 60, 40, 30, 20, 10, 5, 0):
                simpan.append(x[8, 0].clone())
    for nama, B, k in (("g17-citra", x[:, 0], 4), ("g17-langkah", torch.stack(simpan), 1)):
        G = B.view(k, 8, 14, 14).permute(0, 2, 1, 3).reshape(k * 14, 8 * 14)
        fig = plt.figure(figsize=(4.7, 4.7 * k / 8))
        plt.axes([0, 0, 1, 1]).imshow(G, cmap="gray_r", vmin=-1, vmax=1)
        plt.axis("off")
        fig.savefig(f"../buku/gambar/{nama}.pdf")
