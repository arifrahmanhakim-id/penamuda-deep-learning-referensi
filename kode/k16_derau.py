"""Membersihkan citra berderau dengan autoencoder, dibandingkan dengan perataan tetangga."""
import torch
from k09_data import muat
from k16_ae import buat, latih

X, _, U, _ = muat(12000, 1000)
g = torch.Generator().manual_seed(0)
kotor = lambda A: (A + 0.3 * torch.randn(A.shape, generator=g)).clamp(0, 1)
A, B = kotor(X), kotor(U)
galat = lambda P: ((P - U) ** 2).mean().item()
print(f"citra berderau            galat {galat(B):.4f}")
print(f"perataan 3 x 3            galat {galat(torch.nn.functional.avg_pool2d(B, 3, 1, 1)):.4f}")
torch.manual_seed(0)
net = latih(buat(32), A.flatten(1), X.flatten(1))
with torch.no_grad():
    print(f"autoencoder pembersih     galat {galat(net(B.flatten(1)).view_as(U)):.4f}")
