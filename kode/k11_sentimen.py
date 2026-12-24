"""Menilai arah ulasan dengan kantong kata, rata-rata embedding, dan LSTM."""
import numpy as np, torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from torch import nn
from k11_data import buat

torch.set_num_threads(1)
L, U = buat(800, 1), buat(500, 2)
latih_set = {t for t, _ in L}
U = [b for b in U if b[0] not in latih_set]              # ulasan uji harus benar-benar baru
kamus = {k: i for i, k in enumerate(["<isi>"] + sorted({k for t, _ in L for k in t.split()}))}
P = max(len(t.split()) for t, _ in L + U)
nomor = lambda D: torch.tensor([[0] * (P - len(t.split())) + [kamus[k] for k in t.split()] for t, _ in D])
yl, yu = (torch.tensor([y for _, y in D]) for D in (L, U))
Xl, Xu = nomor(L), nomor(U)
print(f"kamus {len(kamus)} kata, ulasan uji {len(U)}, contoh {Xl[0].tolist()}")


class Model(nn.Module):
    def __init__(self, lstm):
        super().__init__()
        self.e, self.k = nn.Embedding(len(kamus), 16, padding_idx=0), nn.Linear(32 if lstm else 16, 2)
        self.r = nn.LSTM(16, 32, batch_first=True) if lstm else None

    def forward(self, x):
        e = self.e(x)
        if self.r:
            return self.k(self.r(e)[0][:, -1])
        return self.k(e.sum(1) / (x > 0).sum(1, keepdim=True))


def latih(lstm, benih):
    torch.manual_seed(benih)
    net = Model(lstm)
    opt = torch.optim.Adam(net.parameters(), 0.005)
    for _ in range(20):
        for i in torch.randperm(len(Xl)).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xl[i]), yl[i]).backward()
            opt.step()
    return net


if __name__ == "__main__":
    v = CountVectorizer().fit([t for t, _ in L])
    m = LogisticRegression().fit(v.transform([t for t, _ in L]), yl)
    print(f"kantong kata          {m.score(v.transform([t for t, _ in U]), yu):.3f}")
    for nama, l in (("rata-rata embedding", False), ("LSTM", True)):
        N = [latih(l, s) for s in range(3)]
        a = [(n(Xu).argmax(1) == yu).float().mean().item() for n in N]
        print(f"{nama:<20}  {np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}")
    for t in ("barang tidak bagus", "barang tidak jelek", "kemasan rapi dan tidak rusak"):
        print(f"  {t:<30} peluang positif {N[0](nomor([(t, 0)])).softmax(1)[0, 1]:.3f}")
    E = nn.functional.normalize(N[0].e.weight.detach(), dim=1)
    for k in ("bagus", "jelek"):
        d = (E @ E[kamus[k]]).argsort(descending=True)[1:4]
        print(f"  tetangga {k}: " + ", ".join(list(kamus)[i] for i in d))
