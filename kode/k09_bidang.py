"""Ukuran bidang pandang, dihitung dengan rumus dan diperiksa lewat gradien."""
import torch
from torch import nn

lapisan = [(3, 1), (2, 2), (3, 1), (2, 2), (3, 1)]       # (ukuran kernel, langkah)
r, j, net = 1, 1, []
print("lapisan  kernel  langkah  bidang pandang  jarak antarunsur")
for i, (k, s) in enumerate(lapisan, 1):
    r, j = r + (k - 1) * j, j * s
    c = nn.Conv2d(1, 1, k, s, bias=False, dtype=torch.float64)
    nn.init.ones_(c.weight)
    net.append(c)
    x = torch.ones(1, 1, 40, 40, dtype=torch.float64, requires_grad=True)
    nn.Sequential(*net)(x)[0, 0, 2, 2].backward()
    n = int((x.grad[0, 0].sum(0) > 0).sum())
    print(f"{i:7d} {k:7d} {s:8d} {r:15d} {j:17d}   gradien: {n}")
