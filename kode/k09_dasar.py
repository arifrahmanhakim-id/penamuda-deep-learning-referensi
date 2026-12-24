"""Konvolusi, bantalan, langkah, dan penggabungan pada citra 5 x 5."""
import torch
import torch.nn.functional as F

X = torch.tensor([[0, 0, 1, 1, 1]] * 5).float()[None, None]
K = torch.tensor([[-1, 0, 1]] * 3).float()[None, None]
cetak = lambda n, t: print(f"{n} {tuple(t.shape[2:])}\n" + "\n".join("  " + " ".join(f"{v:4.0f}" for v in b) for b in t[0, 0].tolist()))
Y = F.conv2d(X, K)
cetak("tanpa bantalan", Y)
cetak("bantalan 1", F.conv2d(X, K, padding=1))
cetak("bantalan 1, langkah 2", F.conv2d(X, K, padding=1, stride=2))
P = torch.tensor([[1, 3, 2, 0], [4, 2, 1, 1], [0, 1, 5, 6], [2, 2, 7, 8]]).float()[None, None]
cetak("maksimum 2 x 2", F.max_pool2d(P, 2))
cetak("rata-rata 2 x 2 (dibulatkan)", F.avg_pool2d(P, 2))
