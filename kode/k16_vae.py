"""Autoencoder variasional dengan kode dua dimensi, dilatih lalu dipakai membuat citra baru."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, torch
from torch import nn
from k09_data import muat


class VAE(nn.Module):
    def __init__(self, d=2):
        super().__init__()
        self.a = nn.Sequential(nn.Linear(784, 256), nn.ReLU())
        self.m, self.s = nn.Linear(256, d), nn.Linear(256, d)
        self.b = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 784))

    def forward(self, x):
        h = self.a(x)
        m, log_s = self.m(h), self.s(h)
        z = m + log_s.exp() * torch.randn_like(m)   # acak tetapi dapat diturunkan
        return self.b(z), m, log_s


def rugi(net, x):
    t, m, log_s = net(x)
    susun = nn.functional.binary_cross_entropy_with_logits(t, x, reduction="sum") / len(x)
    kl = (0.5 * (m ** 2 + (2 * log_s).exp() - 1) - log_s).sum() / len(x)
    return susun, kl


if __name__ == "__main__":
    X, y, U, u = muat(12000, 2000)
    X, U = X.flatten(1), U.flatten(1)
    torch.manual_seed(0)
    net = VAE()
    opt = torch.optim.Adam(net.parameters(), 0.001)
    print("langkah   rugi susun ulang      KL   jumlah")
    for i in range(3001):
        if i in (0, 100, 500, 1500, 3000):
            with torch.no_grad():
                a, b = rugi(net, U)
            print(f"{i:7d} {a:18.1f} {b:7.2f} {a + b:8.1f}")
        a, b = rugi(net, X[torch.randint(0, len(X), (128,))])
        opt.zero_grad()
        (a + b).backward()
        opt.step()
    with torch.no_grad():
        m = net.m(net.a(U))
        print("rata-rata kode", [round(v, 2) for v in m.mean(0).tolist()], " simpangan", [round(v, 2) for v in m.std(0).tolist()])
        n = 10
        p = torch.distributions.Normal(0, 1).icdf(torch.linspace(0.05, 0.95, n))
        G = torch.stack(torch.meshgrid(p, p, indexing="xy"), -1).view(-1, 2)
        C = net.b(G).sigmoid().view(n, n, 28, 28).permute(0, 2, 1, 3).reshape(n * 28, n * 28)
    fig, ax = plt.subplots(1, 2, figsize=(4.7, 2.35))
    ax[0].imshow(C, cmap="gray_r"), ax[0].axis("off")
    for g, w, t in ((1, "#7b1e2e", "celana"), (8, "#8c8c92", "tas"), (9, "#d08a94", "bot"), (0, "#3a3a40", "kaus")):
        ax[1].scatter(*m[u == g].T, s=2, c=w, label=t)
    ax[1].legend(fontsize=6, markerscale=3, frameon=False), ax[1].tick_params(labelsize=6)
    fig.tight_layout(pad=0.4)
    fig.savefig("../buku/gambar/g16-vae.pdf")
