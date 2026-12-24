"""Peramalan permintaan harian buatan, tebakan musiman dibandingkan dengan regresi linear dan GRU."""
import numpy as np, torch
from sklearn.linear_model import Ridge
from torch import nn

torch.set_num_threads(1)
r = np.random.default_rng(0)
t = np.arange(1100)
promo = (r.random(1100) < 0.08).astype(float)
dasar = 100 + 0.02 * t + 15 * np.sin(2 * np.pi * t / 7) + 10 * np.sin(2 * np.pi * t / 365)
d = dasar * (1 + 0.4 * promo - 0.2 * np.roll(promo, 1)) + r.normal(0, 4, 1100)
P, akhir = 28, 900
S = lambda v: (v - d[:akhir].mean()) / d[:akhir].std()
# jadwal promosi pada hari yang diramalkan sudah diketahui
X = np.stack([np.stack([S(d[i - P:i]), promo[i - P + 1:i + 1]], 1)
              for i in range(P, 1100)])
y, n = S(d[P:]), akhir - P
mae = lambda p: np.abs(p - y[n:]).mean() * d[:akhir].std()
print(f"hari yang sama pekan lalu   MAE {mae(X[n:, -7, 0]):.2f}")
print(f"regresi linear              MAE {mae(Ridge(1.0).fit(X[:n].reshape(n, -1), y[:n]).predict(X[n:].reshape(len(X) - n, -1))):.2f}")
A, b = torch.tensor(X).float(), torch.tensor(y).float()
h = []
for s in range(3):
    torch.manual_seed(s)
    g, k = nn.GRU(2, 32, batch_first=True), nn.Linear(32, 1)
    opt = torch.optim.Adam([*g.parameters(), *k.parameters()], 0.005)
    for _ in range(60):
        for i in torch.randperm(n).split(64):
            opt.zero_grad()
            nn.functional.smooth_l1_loss(k(g(A[i])[0][:, -1])[:, 0], b[i]).backward()
            opt.step()
    with torch.no_grad():
        h.append(mae(k(g(A[n:])[0][:, -1])[:, 0].numpy()))
print(f"GRU, tiga benih             MAE {np.mean(h):.2f} ± {np.std(h, ddof=1):.2f}")
