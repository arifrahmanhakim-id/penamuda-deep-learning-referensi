"""Mencari foto serupa dengan piksel, kode PCA, dan kode autoencoder."""
import torch
from k09_data import muat
from k16_ae import buat, latih

X, y, U, u = muat(12000, 1000)
X, U = X.flatten(1), U.flatten(1)
rata = X.mean(0)
V = torch.linalg.svd(X - rata, full_matrices=False)[2]


def tepat(A, B):
    """Bagian dari sepuluh foto terdekat yang segolongan dengan foto pencari."""
    d = torch.cdist(B, A)
    return (y[d.topk(10, largest=False).indices] == u[:, None]).float().mean().item()


print("yang dibandingkan      bilangan per foto   ketepatan 10 teratas")
print(f"piksel asli {784:28d} {tepat(X, U):22.3f}")
for d in (4, 16):
    torch.manual_seed(0)
    net = latih(buat(d), X)
    with torch.no_grad():
        P, Q = (X - rata) @ V[:d].T, (U - rata) @ V[:d].T
        print(f"kode PCA {d:31d} {tepat(P, Q):22.3f}")
        print(f"kode autoencoder {d:23d} {tepat(net[:3](X), net[:3](U)):22.3f}")
