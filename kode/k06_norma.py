"""Normalisasi kelompok dan normalisasi lapisan pada data kecil, saat pelatihan dan saat pemakaian."""
import torch
from torch import nn

X = torch.tensor([[1.0, 50.0], [2.0, 70.0], [3.0, 60.0], [6.0, 100.0]])
bn, ln = nn.BatchNorm1d(2, momentum=0.1), nn.LayerNorm(2)
bulat = lambda t: "  ".join("(" + "; ".join(f"{v:.2f}" for v in b) + ")" for b in t.tolist())
print("kelompok, pelatihan ", bulat(bn(X)))
print("rata-rata berjalan  ", bulat(bn.running_mean[None]))
bn.eval()
print("kelompok, pemakaian ", bulat(bn(X)))
print("lapisan             ", bulat(ln(X)))
g = torch.tensor([3.0, 4.0], requires_grad=True)
g.grad = torch.tensor([30.0, 40.0])
print("norma sebelum potong", nn.utils.clip_grad_norm_([g], 5.0).item(), "  gradien sesudah", bulat(g.grad[None]))
