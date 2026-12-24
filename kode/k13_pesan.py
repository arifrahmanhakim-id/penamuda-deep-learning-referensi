"""Satu putaran pengiriman pesan pada graf empat simpul dengan tiga cara penggabungan dan bobot GCN."""
import torch

nama = ["Ani", "Budi", "Citra", "Dedi"]
A = torch.zeros(4, 4)
for i, j in ((0, 1), (0, 2), (1, 2), (2, 3)):
    A[i, j] = A[j, i] = 1
x = torch.tensor([[1.0], [2.0], [3.0], [6.0]])
print("derajat      ", A.sum(1).tolist())
print("jumlah       ", (A @ x)[:, 0].tolist())
print("rata-rata    ", [round(v, 3) for v in (A @ x / A.sum(1, keepdim=True))[:, 0].tolist()])
print("maksimum     ", (A * x.T).max(1).values.tolist())
B = A + torch.eye(4)
d = B.sum(1) ** -0.5
G = d[:, None] * B * d
print("bobot GCN\n" + "\n".join(f"  {n:<6}" + "".join(f"{v:8.4f}" for v in b) for n, b in zip(nama, G.tolist())))
print("keluaran GCN ", [round(v, 4) for v in (G @ x)[:, 0].tolist()])
