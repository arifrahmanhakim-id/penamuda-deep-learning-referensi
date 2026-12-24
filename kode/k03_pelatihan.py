"""Melatih satu neuron dan jaringan kecil pada data mangga rekaan, lalu menilai keduanya pada data uji."""
import numpy as np, torch
from torch import nn

torch.set_num_threads(1)
rng = np.random.default_rng(0)
X = rng.random((600, 2))                                     # kuning, lunak
layak = ((X[:, 0] - 0.7) / 0.28) ** 2 + ((X[:, 1] - 0.5) / 0.3) ** 2 < 1
y = np.where(rng.random(600) < 0.04, ~layak, layak)          # 4% label keliru
X, y = torch.tensor(X).float(), torch.tensor(y).float()
Xl, yl, Xu, yu = X[:400], y[:400], X[400:], y[400:]


def latih(net, langkah=1500, catat=False):
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    for i in range(langkah + 1):
        if catat and i in (0, 100, 300, 1500):
            r = nn.functional.binary_cross_entropy_with_logits(net(Xl)[:, 0], yl).item()
            print(f"  langkah {i:4d}   rugi {r:.3f}   akurasi uji {nilai(net):.3f}")
        taksiran = net(Xl)[:, 0]     # pekerjaan 1
        rugi = nn.functional.binary_cross_entropy_with_logits(taksiran, yl)
        opt.zero_grad()              # pekerjaan 3
        rugi.backward()              # pekerjaan 4
        opt.step()                   # pekerjaan 5


@torch.no_grad()
def nilai(net):
    return ((net(Xu)[:, 0] > 0) == yu.bool()).float().mean().item()


if __name__ == "__main__":
    print(f"layak jual pada data uji {yu.mean():.3f}")
    print("jaringan 2-8-1, benih 0")
    torch.manual_seed(0)
    latih(nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1)), catat=True)
    print("rata-rata lima benih")
    for nama, n in (("satu neuron", 0), ("2-2-1", 2), ("2-4-1", 4), ("2-8-1", 8), ("2-32-1", 32)):
        skor = []
        for s in range(5):
            torch.manual_seed(s)
            net = nn.Sequential(nn.Linear(2, n), nn.ReLU(), nn.Linear(n, 1)) if n else nn.Linear(2, 1)
            latih(net)
            skor.append(nilai(net))
        p = sum(q.numel() for q in net.parameters())
        print(f"  {nama:<12} parameter {p:4d}   akurasi uji {np.mean(skor):.3f} ± {np.std(skor, ddof=1):.3f}")
