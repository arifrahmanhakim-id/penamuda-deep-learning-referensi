"""Jarak Frechet antara data asli dan buatan, serta kepekaannya terhadap mutu dan keragaman."""
import torch
from k17_data import PUSAT, titik


def akar(A):
    n, V = torch.linalg.eigh(A)
    return V @ torch.diag(n.clamp_min(0).sqrt()) @ V.T


def frechet(X, Y):
    m, n = X.mean(0), Y.mean(0)
    A, B = X.T.cov(), Y.T.cov()
    a = akar(A)
    sebaran = torch.trace(A + B - 2 * akar(a @ B @ a))
    return (((m - n) ** 2).sum() + sebaran).item()


g = lambda m, s: (m[0] - m[1]) ** 2 + (s[0] - s[1]) ** 2
print(f"satu dimensi, rata-rata 0 dan 1, simpangan 1 dan 0,5   jarak {g((0, 1), (1, 0.5)):.2f}")
torch.manual_seed(0)
X = titik(5000)
H = {"data asli lain": titik(5000), "sedikit kabur": titik(5000) + 0.3 * torch.randn(5000, 2),
     "hanya satu gugus": PUSAT[0] + 0.1 * torch.randn(5000, 2),
     "empat gugus berseling": PUSAT[2 * torch.randint(0, 4, (5000,))] + 0.1 * torch.randn(5000, 2),
     "satu awan lebar": X.mean(0) + torch.randn(5000, 2) * X.std(0)}
for n, Y in H.items():
    print(f"{n:<22} jarak {frechet(X, Y):.3f}")
