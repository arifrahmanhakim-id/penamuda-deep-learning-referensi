"""Menyimpan key dan value lama agar pembuatan teks tidak menghitung ulang dari awal."""
import torch
from torch import nn

torch.manual_seed(0)
d, T = 16, 12
Wq, Wk, Wv = (nn.Linear(d, d, bias=False) for _ in range(3))
X = torch.randn(T, d)
with torch.no_grad():
    S = (Wq(X) @ Wk(X).T / d ** 0.5).masked_fill(torch.ones(T, T).triu(1).bool(), -torch.inf)
    penuh = S.softmax(1) @ Wv(X)
    K, V, hasil = torch.empty(0, d), torch.empty(0, d), []
    for x in X:                                              # satu kata setiap kali
        K, V = torch.cat([K, Wk(x)[None]]), torch.cat([V, Wv(x)[None]])
        hasil.append((Wq(x) @ K.T / d ** 0.5).softmax(0) @ V)
print("hasil sama dengan hitungan penuh:", (torch.stack(hasil) - penuh).abs().max().item() < 1e-6)
print("panjang   tanpa simpanan   dengan simpanan   perbandingan")
for n in (10, 100, 1000):
    a, b = sum(t * t for t in range(1, n + 1)), sum(range(1, n + 1))
    print(f"{n:7d} {a:16,d} {b:17,d} {a / b:14.0f}")
lapis, kepala, panjang = 32, 32, 128
print(f"simpanan model 32 lapisan untuk 4.096 token: {2 * lapis * 4096 * kepala * panjang * 2 / 2 ** 30:.0f} GB")
