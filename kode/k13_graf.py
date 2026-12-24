"""Klasifikasi seluruh graf, membedakan cincin tunggal dan dua cincin terpisah serta pohon dan cincin."""
import torch
from torch import nn


def cincin(n, geser=0):
    return [(geser + i, geser + (i + 1) % n) for i in range(n)]


def matriks(sisi, n):
    A = torch.zeros(n, n)
    for i, j in sisi:
        A[i, j] = A[j, i] = 1
    return A


class GIN(nn.Module):
    def __init__(self, gabung):
        super().__init__()
        self.gabung = gabung
        self.a, self.b = nn.Linear(1, 16), nn.Linear(16, 16)

    def forward(self, A):
        h = torch.ones(len(A), 1)
        for l in (self.a, self.b):
            p = A @ h
            if self.gabung == "rata-rata":
                p = p / A.sum(1, keepdim=True)
            h = torch.relu(l(h + p))
        return h.sum(0) if self.gabung == "jumlah" else h.mean(0)


pasangan = {"cincin 8 dan garis 8": (matriks(cincin(8), 8), matriks(cincin(8)[:-1], 8)),
            "cincin 8 dan dua cincin 4": (matriks(cincin(8), 8), matriks(cincin(4) + cincin(4, 4), 8))}
torch.manual_seed(1)
for nama, (P, Q) in pasangan.items():
    for g in ("rata-rata", "jumlah"):
        net = GIN(g)
        beda = (net(P) - net(Q)).abs().max().item()
        print(f"{nama:<27} {g:<10} selisih wakil graf {beda:.4f}")
