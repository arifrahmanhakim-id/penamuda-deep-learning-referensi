"""Gambar contoh citra, hasil kernel klasik, dan peta ciri jaringan konvolusi yang sudah dilatih."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from k09_data import NAMA, muat
from k09_fashion import konvolusi, latih

X, y, U, u = muat(6000, 500)
abu = "gray_r"
dua = LinearSegmentedColormap.from_list("m", ["#4a4a4f", "white", "#7b1e2e"])


def simpan(nama, gambar, judul, kolom, warna, tinggi):
    baris = -(-len(gambar) // kolom)
    fig, ax = plt.subplots(baris, kolom, figsize=(4.7, tinggi))
    for a in ax.flat:
        a.axis("off")
    for a, g, j in zip(ax.flat, gambar, judul):
        b = g.abs().max() if warna is dua else None
        a.imshow(g, cmap=warna, vmin=-b if b is not None else 0, vmax=b)
        a.set_title(j, fontsize=7, pad=2)
    fig.tight_layout(pad=0.4)
    fig.savefig(f"../buku/gambar/{nama}.pdf")


simpan("g09-contoh", [X[(y == i).nonzero()[0, 0], 0] for i in range(10)], NAMA, 5, abu, 2.1)
x = X[(y == 9).nonzero()[0, 0]][None]
K = {"tegak": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], "mendatar": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
     "perataan": [[1 / 9] * 3] * 3, "penajaman": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]}
simpan("g09-kernel", [x[0, 0]] + [F.conv2d(x, torch.tensor(k).float()[None, None], padding=1)[0, 0] for k in K.values()], ["asli", *K], 5, dua, 1.15)
net = latih(konvolusi, X, y)
with torch.no_grad():
    a, b = net[1](net[0](x))[0], net[4](net[3](net[2](net[1](net[0](x)))))[0]
pilih = lambda p: p[p.mean((1, 2)).argsort(descending=True)[:5]]
simpan("g09-peta", [*pilih(a), *pilih(b)], ["lapisan 1"] * 5 + ["lapisan 2"] * 5, 5, abu, 2.1)
print("lapisan 1", tuple(a.shape), " lapisan 2", tuple(b.shape))
