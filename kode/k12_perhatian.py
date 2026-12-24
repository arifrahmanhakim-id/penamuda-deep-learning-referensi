"""Perhatian diri pada tiga kata dengan vektor dua dimensi, diperiksa dengan fungsi PyTorch."""
import torch
import torch.nn.functional as F

X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # kemasan, tidak, rusak
cetak = lambda n, T: print(n + "\n" + "\n".join("  " + " ".join(f"{v:7.4f}" for v in b) for b in T.tolist()))
S = X @ X.T / 2 ** 0.5
cetak("skor yang diskalakan", S)
A = S.softmax(1)
cetak("bobot perhatian", A)
cetak("keluaran", A @ X)
print("selisih dengan PyTorch", (F.scaled_dot_product_attention(X[None], X[None], X[None])[0] - A @ X).abs().max().item())
tutup = torch.triu(torch.ones(3, 3), 1).bool()
cetak("bobot dengan topeng sebab-akibat", S.masked_fill(tutup, float("-inf")).softmax(1))
i = torch.tensor([2, 0, 1])
B = (X[i] @ X[i].T / 2 ** 0.5).softmax(1) @ X[i]
print("urutan ditukar, keluaran ikut tertukar saja:", torch.allclose(B, (A @ X)[i]))
r = torch.Generator().manual_seed(0)
for d in (4, 64, 1024):
    q, k = torch.randn(2000, d, generator=r), torch.randn(2000, 8, d, generator=r)
    s = torch.einsum("nd,nkd->nk", q, k)
    print(f"d = {d:4d}  simpangan {s.std():6.2f}   terbesar tanpa skala {s.softmax(1).max(1).values.mean():.3f}   dengan skala {(s / d ** .5).softmax(1).max(1).values.mean():.3f}")
