"""Menggabungkan beberapa jaringan dengan merata-ratakan peluangnya."""
import numpy as np, torch
from torch import nn
from k09_data import muat

X, y, U, u = muat(1000, 3000)
X, U = X.flatten(1), U.flatten(1)
P = []
for s in range(10):
    torch.manual_seed(s)
    net = nn.Sequential(nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = torch.optim.Adam(net.parameters(), 0.002)
    for _ in range(400):
        b = torch.randint(0, len(X), (64,))
        opt.zero_grad()
        nn.functional.cross_entropy(net(X[b]), y[b]).backward()
        opt.step()
    with torch.no_grad():
        P.append(net(U).softmax(1))
P = torch.stack(P)
rugi = lambda p: -p[torch.arange(len(u)), u].clamp_min(1e-12).log().mean().item()
print("banyak jaringan   akurasi   entropi silang")
for m in (1, 2, 5, 10):
    G = [P[i:i + m].mean(0) for i in range(0, 10, m)]
    print(f"{m:15d} {np.mean([(p.argmax(1) == u).float().mean() for p in G]):9.3f} {np.mean([rugi(p) for p in G]):16.3f}")
beda = np.mean([(P[i].argmax(1) != P[j].argmax(1)).float().mean() for i in range(10) for j in range(i)])
print(f"dua jaringan memberi jawaban berbeda pada {beda:.3f} bagian foto")
r = np.random.default_rng(0)
for rho in (0.0, 0.5):
    z = np.sqrt(rho) * r.normal(size=(100000, 1)) + np.sqrt(1 - rho) * r.normal(size=(100000, 10))
    print(f"ragam rata-rata sepuluh galat, korelasi {rho:.1f}   {z.mean(1).var():.3f}")
