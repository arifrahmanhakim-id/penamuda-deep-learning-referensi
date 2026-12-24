"""Grad-CAM membuka jalan pintas, jaringan yang mengandalkan tanda di sudut foto."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, torch
from torch import nn
from k09_data import muat


def dua(X, y):
    i = (y == 2) | (y == 4)                              # sweter dan mantel
    return X[i].clone(), (y[i] == 4).long()


def tandai(X, i):
    X[i, :, 1:5, 1:5] = 1.0
    return X


def latih(X, y):
    torch.manual_seed(0)
    k = lambda a, b: [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU()]
    net = nn.Sequential(nn.Sequential(*k(1, 24), nn.MaxPool2d(2), *k(24, 48), *k(48, 48)),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, 2))
    opt = torch.optim.Adam(net.parameters(), 0.003)
    jad = torch.optim.lr_scheduler.OneCycleLR(opt, 0.01, 300)
    for _ in range(300):
        b = torch.randint(0, len(X), (64,))
        opt.zero_grad()
        nn.functional.cross_entropy(net(X[b]), y[b]).backward()
        opt.step()
        jad.step()
    return net.eval()


def gradcam(net, x):
    peta = net[0](x).detach().requires_grad_()
    z = net[1:](peta)
    (z[:, 1] - z[:, 0]).sum().backward()                 # alasan memilih mantel, bukan sweter
    bobot = peta.grad.mean((2, 3), keepdim=True)         # pentingnya setiap peta
    return (bobot * peta).sum(1).relu().detach()


if __name__ == "__main__":
    X, y, U, u = muat(12000, 3000)
    A, a = dua(X, y)
    V, v = dua(U, u)
    kotor = tandai(A.clone(), a == 1)                    # semua mantel pada data latih bertanda
    jaring = {"foto bertanda": latih(kotor, a), "foto bersih": latih(A, a)}
    fig, ax = plt.subplots(1, 3, figsize=(4.4, 1.6))
    M = tandai(V[v == 1].clone(), slice(None))           # semua mantel uji, diberi tanda
    C = [gradcam(net, M) for net in jaring.values()]
    pilih = torch.stack([c.flatten(1).sum(1) for c in C]).min(0).values.argmax()
    x = M[pilih:pilih + 1]
    ax[0].imshow(x[0, 0], cmap="gray_r"), ax[0].set_title("masukan", fontsize=7)
    for k, (n, net) in enumerate(jaring.items(), 1):
        with torch.no_grad():
            t = lambda Z: (net(Z).argmax(1) == v).float().mean().item()
            print(f"dilatih dengan {n}")
            print(f"   akurasi bila mantel uji bertanda   {t(tandai(V.clone(), v == 1)):.3f}")
            print(f"   akurasi bila tidak ada tanda       {t(V):.3f}")
            print(f"   akurasi bila sweter yang bertanda  {t(tandai(V.clone(), v == 0)):.3f}")
        c = C[k - 1]
        print(f"   bagian perhatian di sudut          {c[:, :4, :4].sum() / c.sum():.3f}")
        c = c[pilih]
        ax[k].imshow(x[0, 0], cmap="gray_r")
        ax[k].imshow(c, cmap="Reds", alpha=0.6, extent=(-0.5, 27.5, 27.5, -0.5)), ax[k].set_title(n, fontsize=7)
    [b.axis("off") for b in ax]
    fig.tight_layout(pad=0.3)
    fig.savefig("../buku/gambar/g20-gradcam.pdf", bbox_inches="tight")
