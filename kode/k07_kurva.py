"""Rugi latih dan validasi sepanjang pelatihan, serta jaringan yang menghafal label acak."""
import torch
from torch import nn
from k07_regularisasi import data

X, y, Xv, yv = data(0)
for judul, label in (("label asli (10% keliru)", y), ("label acak", torch.randint(0, 10, y.shape, generator=torch.Generator().manual_seed(1)))):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    opt = torch.optim.Adam(net.parameters(), 0.001)
    print(judul)
    print("  langkah   rugi latih   rugi validasi   akurasi latih   akurasi validasi")
    for i in range(401):
        if i in (0, 10, 20, 40, 80, 160, 400):
            with torch.no_grad():
                a, b = net(X), net(Xv)
                print(f"  {i:7d} {nn.functional.cross_entropy(a, label):12.3f} {nn.functional.cross_entropy(b, yv):15.3f} {(a.argmax(1) == label).float().mean():15.3f} {(b.argmax(1) == yv).float().mean():18.3f}")
        opt.zero_grad()
        nn.functional.cross_entropy(net(X), label).backward()
        opt.step()
