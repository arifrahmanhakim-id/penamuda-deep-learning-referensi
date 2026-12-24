"""Jadwal penambahan derau pada model difusi dan besar sinyal yang tersisa."""
import torch

T = 100
beta = torch.linspace(0.001, 0.15, T)
abar = (1 - beta).cumprod(0)
print("langkah    beta   alfa bar   bagian sinyal   bagian derau")
for t in (1, 2, 10, 25, 50, 100):
    a = abar[t - 1]
    print(f"{t:7d} {beta[t - 1]:7.4f} {a:10.4f} {a.sqrt():15.4f} {(1 - a).sqrt():14.4f}")
g = torch.Generator().manual_seed(0)
x = torch.full((200000,), 2.0)
for t in range(25):
    x = (1 - beta[t]).sqrt() * x + beta[t].sqrt() * torch.randn(x.shape, generator=g)
print(f"25 langkah satu per satu   rata-rata {x.mean():.3f}   simpangan {x.std():.3f}")
print(f"rumus langsung             rata-rata {2 * abar[24].sqrt():.3f}   simpangan {(1 - abar[24]).sqrt():.3f}")
