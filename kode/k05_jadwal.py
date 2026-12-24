"""Jadwal laju belajar tetap, bertahap, dan kosinus dengan pemanasan pada data bulan sabit yang berderau."""
import math, numpy as np, torch
from sklearn.datasets import make_moons
from torch import nn

torch.set_num_threads(1)
X, y = make_moons(2000, noise=0.25, random_state=0)
X, y = torch.tensor(X).float(), torch.tensor(y).float()
N = 1500
jadwal = {"tetap": lambda i: 1.0, "bertahap": lambda i: 0.1 ** (i // 500),
          "kosinus + pemanasan": lambda i: i / 100 if i < 100
              else 0.5 * (1 + math.cos(math.pi * (i - 100) / (N - 100)))}
for nama, f in jadwal.items():
    akhir, goyah = [], []
    for s in range(3):
        torch.manual_seed(s)
        net = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 1))
        opt = torch.optim.SGD(net.parameters(), 0.5, momentum=0.9)
        jad = torch.optim.lr_scheduler.LambdaLR(opt, f)
        catat = []
        for i in range(N):
            b = torch.randint(0, 2000, (16,))
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(net(X[b])[:, 0], y[b]).backward()
            opt.step()
            jad.step()
            if i >= N - 100:
                with torch.no_grad():
                    catat.append(nn.functional.binary_cross_entropy_with_logits(net(X)[:, 0], y).item())
        akhir.append(np.mean(catat))
        goyah.append(np.std(catat))
    print(f"{nama:<20} rugi 100 langkah terakhir {np.mean(akhir):.3f}   goyangan {np.mean(goyah):.4f}")
