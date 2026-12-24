"""Simpangan baku sinyal pada setiap kedalaman untuk beberapa simpangan bobot awal."""
import torch

torch.manual_seed(0)
n, dalam = 256, 50
x = torch.randn(1000, n)
print("aktivasi    bobot   lapisan 1   lapisan 5  lapisan 20  lapisan 50")
for nama, f, daftar in (("tanh", torch.tanh, (0.01, (1 / n) ** 0.5, 0.2)), ("ReLU", torch.relu, ((1 / n) ** 0.5, (2 / n) ** 0.5, 0.1))):
    for s in daftar:
        h, catat = x, []
        for i in range(1, dalam + 1):
            h = f(h @ (torch.randn(n, n) * s))
            if i in (1, 5, 20, 50):
                catat.append(h.std().item())
        print(f"{nama:<9}{s:8.4f}" + "".join(f"{c:12.1e}" for c in catat))
