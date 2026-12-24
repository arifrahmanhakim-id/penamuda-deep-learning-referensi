"""Galat susun ulang PCA dan autoencoder menurut ukuran kode pada Fashion-MNIST."""
import torch
from torch import nn
from k09_data import muat


def buat(d):
    return nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, d),
                         nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 784))


def latih(net, X, sasaran=None, langkah=1000):
    sasaran = X if sasaran is None else sasaran
    opt = torch.optim.Adam(net.parameters(), 0.002)
    jad = torch.optim.lr_scheduler.CosineAnnealingLR(opt, langkah)
    for _ in range(langkah):
        b = torch.randint(0, len(X), (128,))
        opt.zero_grad()
        nn.functional.mse_loss(net(X[b]), sasaran[b]).backward()
        opt.step()
        jad.step()
    return net


if __name__ == "__main__":
    X, _, U, _ = muat(12000, 2000)
    X, U = X.flatten(1), U.flatten(1)
    rata = X.mean(0)
    V = torch.linalg.svd(X - rata, full_matrices=False)[2]
    print(f"menebak citra rata-rata  galat {((U - rata) ** 2).mean():.4f}")
    print("ukuran kode     PCA    autoencoder")
    for d in (2, 8, 32):
        pca = (U - rata) @ V[:d].T @ V[:d] + rata
        torch.manual_seed(0)
        net = latih(buat(d), X)
        with torch.no_grad():
            print(f"{d:11d} {((U - pca) ** 2).mean():7.4f} {((U - net(U)) ** 2).mean():14.4f}")
