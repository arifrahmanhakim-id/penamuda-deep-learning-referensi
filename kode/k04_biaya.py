"""Waktu menghitung semua gradien dengan beda hingga dan dengan propagasi balik."""
import time, torch
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(0)
X, y = torch.randn(64, 20, dtype=torch.float64), torch.randn(64, 1, dtype=torch.float64)
print("parameter   maju saja   maju + mundur   beda hingga   selisih terbesar")
for n in (4, 16, 64, 256):
    net = nn.Sequential(nn.Linear(20, n), nn.Tanh(), nn.Linear(n, 1)).double()
    rugi = lambda: ((net(X) - y) ** 2).mean()

    def waktu(f, ulang=200):
        f()
        t = time.perf_counter()
        for _ in range(ulang):
            f()
        return (time.perf_counter() - t) / ulang * 1000

    maju = waktu(rugi)
    mundur = waktu(lambda: torch.autograd.grad(rugi(), net.parameters()))
    g = torch.cat([v.flatten() for v in torch.autograd.grad(rugi(), net.parameters())])
    t, numerik = time.perf_counter(), []
    with torch.no_grad():
        for p in net.parameters():
            v = p.view(-1)
            for i in range(len(v)):
                asal = v[i].item()
                v[i] = asal + 1e-5
                a = rugi()
                v[i] = asal - 1e-5
                numerik.append((a - rugi()).item() / 2e-5)
                v[i] = asal
    beda = (time.perf_counter() - t) * 1000
    print(f"{len(g):9d} {maju:8.3f} ms {mundur:12.3f} ms {beda:10.1f} ms {(g - torch.tensor(numerik)).abs().max():15.0e}")
