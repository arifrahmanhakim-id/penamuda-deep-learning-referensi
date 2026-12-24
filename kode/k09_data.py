"""Pemuat sebagian citra Fashion-MNIST yang disertakan pada folder data."""
import numpy as np, torch

NAMA = ["kaus", "celana", "sweter", "gaun", "mantel", "sandal", "kemeja", "sepatu kets", "tas", "bot"]


def muat(n=6000, m=2000):
    torch.set_num_threads(1)
    d = np.load("../data/fashion.npz")
    f = lambda a: torch.tensor(a).float()[:, None] / 255
    yl, yu = (torch.tensor(a).long() for a in (d["y"][:n], d["u"][:m]))
    return f(d["X"][:n]), yl, f(d["U"][:m]), yu


if __name__ == "__main__":
    X, y, U, u = muat(12000, 3000)
    print("latih", tuple(X.shape), " uji", tuple(U.shape), f" rata-rata {X.mean():.4f}  simpangan {X.std():.4f}")
    for i, n in enumerate(NAMA):
        print(f"{i} {n:<12} latih {int((y == i).sum()):5d}   uji {int((u == i).sum()):4d}")
