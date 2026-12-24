"""Membandingkan dua jaringan dengan banyak benih, selang kepercayaan, dan bootstrap berpasangan."""
import numpy as np, torch
from scipy import stats
from torch import nn
from k05_pengoptimal import Xl, Xu, yl, yu


def latih(lebar, benih):
    torch.manual_seed(benih)
    net = nn.Sequential(nn.Linear(64, lebar), nn.ReLU(), nn.Linear(lebar, 10))
    opt = torch.optim.Adam(net.parameters(), 0.005)
    for _ in range(15):
        for b in torch.randperm(len(Xl)).split(64):
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xl[b]), yl[b]).backward()
            opt.step()
    return (net(Xu).argmax(1) == yu).numpy()


A, B = (np.array([latih(w, s) for s in range(10)]) for w in (16, 64))
for nama, M in (("lebar 16", A), ("lebar 64", B)):
    a = M.mean(1)
    print(f"{nama}   rata-rata {a.mean():.4f}   simpangan {a.std(ddof=1):.4f}   rentang {a.min():.4f} sampai {a.max():.4f}")
d = B.mean(1) - A.mean(1)
h = stats.t.ppf(0.975, 9) * d.std(ddof=1) / 10 ** 0.5
print(f"selisih antarbenih {d.mean():.4f}, selang 95% {d.mean() - h:.4f} sampai {d.mean() + h:.4f}")
a, b, r = A[0], B[0], np.random.default_rng(0)
i = r.integers(0, len(a), (5000, len(a)))
s = b[i].mean(1) - a[i].mean(1)
print(f"benih 0 saja: {a.mean():.4f} dan {b.mean():.4f}, bootstrap 95% {np.quantile(s, .025):.4f} sampai {np.quantile(s, .975):.4f}")
print(f"hanya lebar 16 benar {(a & ~b).sum()}, hanya lebar 64 benar {(b & ~a).sum()}")
