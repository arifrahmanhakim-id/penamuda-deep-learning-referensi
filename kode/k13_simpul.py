"""Klasifikasi simpul pada graf buatan, jaringan rapat dibandingkan dengan GCN, GraphSAGE, dan GAT."""
import numpy as np, torch
from torch import nn

torch.set_num_threads(1)
F = nn.functional


def graf(benih, n=600, K=4, peluang=(0.03, 0.004), derau=2.0):
    g = torch.Generator().manual_seed(benih)
    y = torch.arange(n) % K
    p = torch.where(y[:, None] == y, *peluang)
    A = torch.triu((torch.rand(n, n, generator=g) < p).float(), 1)
    pusat = torch.randn(K, 16, generator=g)
    return pusat[y] + derau * torch.randn(n, 16, generator=g), A + A.T, y


class Lapis(nn.Module):
    def __init__(self, a, b, jenis):
        super().__init__()
        self.jenis, self.w = jenis, nn.Linear(2 * a if jenis == "SAGE" else a, b)
        self.s, self.t = nn.Linear(b, 1, bias=False), nn.Linear(b, 1, bias=False)

    def forward(self, x, A):
        B = A + torch.eye(len(A))
        if self.jenis == "rapat":
            return self.w(x)
        if self.jenis == "SAGE":
            return self.w(torch.cat([x, A @ x / A.sum(1, keepdim=True).clamp(min=1)], 1))
        h = self.w(x)
        if self.jenis == "GCN":
            d = B.sum(1) ** -0.5
            return (d[:, None] * B * d) @ h
        e = F.leaky_relu(self.s(h) + self.t(h).T, 0.2)   # skor perhatian setiap pasangan simpul
        return e.masked_fill(B == 0, float("-inf")).softmax(1) @ h


class Jaringan(nn.Module):
    def __init__(self, jenis, dalam=2, lebar=32):
        super().__init__()
        u = [16] + [lebar] * (dalam - 1) + [4]
        self.l = nn.ModuleList(Lapis(a, b, jenis) for a, b in zip(u, u[1:]))

    def forward(self, x, A):
        for l in self.l[:-1]:
            x = F.dropout(torch.relu(l(x, A)), 0.5, self.training)
        return self.l[-1](x, A)


def coba(jenis, benih, dalam=2, **k):
    x, A, y = graf(benih, **k)
    torch.manual_seed(benih)
    net = Jaringan(jenis, dalam)
    opt = torch.optim.Adam(net.parameters(), 0.01, weight_decay=5e-4)
    for _ in range(80):
        opt.zero_grad()
        F.cross_entropy(net(x, A)[:80], y[:80]).backward()   # hanya 80 simpul berlabel
        opt.step()
    net.eval()
    return (net(x, A).argmax(1) == y)[80:].float().mean().item()


if __name__ == "__main__":
    print("susunan     tetangga sejenis   tetangga acak")
    for j in ("rapat", "GCN", "SAGE", "GAT"):
        a, b = [coba(j, s) for s in range(3)], [coba(j, s, peluang=(0.0105, 0.0105)) for s in range(3)]
        print(f"{j:<12} {np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}      {np.mean(b):.3f} ± {np.std(b, ddof=1):.3f}")
