"""Tiga keluarga model pada tiga jenis data, lima pembagian acak."""
import numpy as np, torch
from torch import nn
from sklearn.datasets import load_digits, make_classification, make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(1)


def jaringan(Xl, yl, Xu, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xl.shape[1], 64), nn.ReLU(),
                        nn.Linear(64, 64), nn.ReLU(),
                        nn.Linear(64, int(yl.max()) + 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    X, y = torch.tensor(Xl).float(), torch.tensor(yl)
    for _ in range(200):
        opt.zero_grad()
        nn.functional.cross_entropy(net(X), y).backward()
        opt.step()
    return net(torch.tensor(Xu).float()).argmax(1).numpy()


def klasik(model):
    return lambda Xl, yl, Xu, seed: model(seed).fit(Xl, yl).predict(Xu)


data = {
    "tabel linear": make_classification(600, 10, n_informative=5, random_state=0),
    "bulan sabit": make_moons(600, noise=0.25, random_state=0),
    "citra digit": load_digits(return_X_y=True),
}
model = {
    "logistik": klasik(lambda s: LogisticRegression(max_iter=2000)),
    "hutan acak": klasik(lambda s: RandomForestClassifier(200, random_state=s)),
    "jaringan": jaringan,
}
print(f"{'data':<14}" + "".join(f"{m:>16}" for m in model))
for nama, (X, y) in data.items():
    baris = f"{nama:<14}"
    for f in model.values():
        skor = []
        for s in range(5):
            Xl, Xu, yl, yu = train_test_split(X, y, test_size=0.3, random_state=s, stratify=y)
            sk = StandardScaler().fit(Xl)
            skor.append((f(sk.transform(Xl), yl, sk.transform(Xu), s) == yu).mean())
        baris += f"{np.mean(skor):>9.3f} ± {np.std(skor, ddof=1):.3f}"[-16:].rjust(16)
    print(baris)
