"""Kalibrasi peluang jaringan yang terlalu yakin, sebelum dan sesudah penskalaan suhu."""
import numpy as np, torch
from torch import nn
from k09_data import muat

X, y, U, u = muat(2000, 3000)
torch.manual_seed(0)
net = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
opt = torch.optim.Adam(net.parameters(), 0.001)
for _ in range(60):
    for b in torch.randperm(len(X)).split(64):
        opt.zero_grad()
        nn.functional.cross_entropy(net(X[b]), y[b]).backward()
        opt.step()
with torch.no_grad():
    z = net(U)
zv, yv, zu, yu = z[:1000], u[:1000], z[1000:], u[1000:]       # validasi dan uji
suhu = min(np.arange(0.5, 10, 0.05), key=lambda t: nn.functional.cross_entropy(zv / t, yv).item())


def ece(p, y, cetak=False):
    yakin, benar = p.max(1).values, (p.argmax(1) == y).float()
    total = 0
    for a in np.arange(0, 1, 0.2):
        m = (yakin > a) & (yakin <= a + 0.2)
        if m.any():
            total += m.float().mean() * (yakin[m].mean() - benar[m].mean()).abs()
            if cetak:
                print(f"  {a:.1f} sampai {a + 0.2:.1f}   banyak {int(m.sum()):4d}   keyakinan {yakin[m].mean():.3f}   akurasi {benar[m].mean():.3f}")
    return total.item()


for nama, t in (("sebelum", 1.0), ("sesudah", suhu)):
    p = (zu / t).softmax(1)
    print(f"{nama}, suhu {t:.2f}, akurasi {(p.argmax(1) == yu).float().mean():.3f}, rugi {nn.functional.cross_entropy(zu / t, yu):.3f}")
    print(f"  ECE {ece(p, yu, True):.3f}")
