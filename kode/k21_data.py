"""Foto pakaian dengan cacat buatan berupa lubang atau goresan untuk contoh pemeriksaan mutu."""
import torch
from k09_data import muat


def foto(X, y, benih=0):
    """Mengambil pakaian atasan, lalu memberi cacat pada separuhnya."""
    g = torch.Generator().manual_seed(benih)
    X = X[torch.isin(y, torch.tensor([0, 2, 4, 6]))].clone()
    cacat = torch.rand(len(X), generator=g) < 0.5
    for i in cacat.nonzero()[:, 0]:
        b, k = torch.randint(8, 19, (2,), generator=g).tolist()
        kuat = 0.25 + 0.75 * torch.rand(1, generator=g).item()  # cacat samar sampai jelas
        if torch.rand(1, generator=g) < 0.5:
            X[i, 0, b:b + 3, k:k + 3] *= 1 - kuat                # lubang
        else:
            for j in range(6):
                X[i, 0, b + j - 2, k + j - 2] = (X[i, 0, b + j - 2, k + j - 2] + kuat) % 1    # goresan
    return X, cacat.long()


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    X, y, U, u = muat(12000, 3000)
    A, a = foto(X, y)
    print(f"foto latih {len(A)}, cacat {a.float().mean():.3f}")
    fig, ax = plt.subplots(1, 6, figsize=(4.7, 0.9))
    for k, i in enumerate([*(a == 0).nonzero()[:2, 0], *(a == 1).nonzero()[2:6, 0]]):
        ax[k].imshow(A[i, 0], cmap="gray_r"), ax[k].axis("off")
        ax[k].set_title("cacat" if a[i] else "baik", fontsize=7)
    fig.tight_layout(pad=0.2)
    fig.savefig("../buku/gambar/g21-foto.pdf", bbox_inches="tight")
