"""Pengaruh suhu, top-k, dan top-p terhadap peluang kata berikutnya."""
import torch

kata = ["bagus", "cepat", "rapi", "rusak", "biru"]
z = torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0])
cetak = lambda n, p: print(f"{n:<14}" + "".join(f"{v:8.4f}" for v in p.tolist()))
print(" " * 14 + "".join(f"{k:>8}" for k in kata))
for t in (0.5, 1.0, 2.0):
    cetak(f"suhu {t}", (z / t).softmax(0))
p = z.softmax(0)
cetak("top-k, k = 2", torch.where(torch.arange(5) < 2, p, 0) / p[:2].sum())
n = int((p.cumsum(0) < 0.9).sum()) + 1
print("jumlah berjalan", [round(v, 4) for v in p.cumsum(0).tolist()], " kata yang dipertahankan", n)
cetak("top-p, p = 0.9", torch.where(torch.arange(5) < n, p, 0) / p[:n].sum())
