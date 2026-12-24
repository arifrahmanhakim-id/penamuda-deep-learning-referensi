"""Delapan gugus titik yang tersusun melingkar serta ukuran mutu dan keragaman contoh buatan."""
import math, torch

SUDUT = torch.arange(8) * math.pi / 4
PUSAT = 2 * torch.stack([SUDUT.cos(), SUDUT.sin()], 1)


def titik(n):
    return PUSAT[torch.randint(0, 8, (n,))] + 0.1 * torch.randn(n, 2)


def nilai(X):
    """Bagian titik yang dekat dengan suatu gugus dan banyaknya gugus yang terwakili."""
    d, i = torch.cdist(X, PUSAT).min(1)
    baik = d < 0.4
    return baik.float().mean().item(), int((torch.bincount(i[baik], minlength=8) >= len(X) / 80).sum())


if __name__ == "__main__":
    torch.manual_seed(0)
    a, b = nilai(titik(2000))
    print(f"data asli      dekat gugus {a:.3f}   gugus terwakili {b}")
    a, b = nilai(4 * torch.rand(2000, 2) - 2)
    print(f"titik acak     dekat gugus {a:.3f}   gugus terwakili {b}")
