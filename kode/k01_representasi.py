"""Keterpisahan kelas pada masukan dan pada setiap lapisan tersembunyi."""
import numpy as np, torch
from sklearn.datasets import make_circles
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(1)
X, y = make_circles(1000, noise=0.12, factor=0.5, random_state=0)
Xl, Xu, yl, yu = [torch.tensor(a) for a in train_test_split(X, y, test_size=0.4, random_state=0)]
Xl, Xu = Xl.float(), Xu.float()
lapis = ["masukan", "lapisan 1", "lapisan 2", "lapisan 3"]
hasil = {k: {a: [] for a in lapis} for k in ("sebelum", "sesudah")}


def periksa(net, tahap):
    a, b = Xl, Xu
    for i, nama in enumerate(lapis):
        if i:
            lapisan = net[2 * i - 2:2 * i]      # linear lalu tanh
            a, b = lapisan(a).detach(), lapisan(b).detach()
        m = LogisticRegression(max_iter=5000).fit(a.numpy(), yl)
        hasil[tahap][nama].append(m.score(b.numpy(), yu))


for s in range(5):
    torch.manual_seed(s)
    net = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 4), nn.Tanh(),
                        nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 1))
    periksa(net, "sebelum")
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(800):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(net(Xl)[:, 0], yl.float()).backward()
        opt.step()
    periksa(net, "sesudah")
print("bagian       sebelum dilatih   sesudah dilatih")
for a in lapis:
    p, q = hasil["sebelum"][a], hasil["sesudah"][a]
    print(f"{a:<12} {np.mean(p):.3f} ± {np.std(p, ddof=1):.3f}     {np.mean(q):.3f} ± {np.std(q, ddof=1):.3f}")
