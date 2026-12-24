"""Empat model pada data tabel, yaitu regresi logistik, pohon bertahap, jaringan satu-panas, dan jaringan embedding."""
import numpy as np, torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from k14_data import pinjaman

torch.set_num_threads(1)


class Tabel(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.kota, self.usaha = nn.Embedding(30, d), nn.Embedding(12, d)
        self.f = nn.Sequential(nn.Linear(3 + 2 * d, 64), nn.ReLU(), nn.Dropout(0.2),
                               nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, angka, kode):
        e = [angka, self.kota(kode[:, 0]), self.usaha(kode[:, 1])]
        return self.f(torch.cat(e, 1))[:, 0]


def latih(A, K, y, benih, putaran=30):
    torch.manual_seed(benih)
    net = Tabel()
    opt = torch.optim.AdamW(net.parameters(), 0.002, weight_decay=0.01)
    A, K, y = torch.tensor(A).float(), torch.tensor(K), torch.tensor(y).float()
    for _ in range(putaran):
        for i in torch.randperm(len(y)).split(64):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(net(A[i], K[i]), y[i]).backward()
            opt.step()
    return net.eval()


if __name__ == "__main__":
    H = {"regresi logistik": [], "pohon bertahap": [], "jaringan dan embedding": []}
    for s in range(5):
        A, K, y = pinjaman(benih=s)
        l, u = slice(0, 3000), slice(3000, None)
        X = np.hstack([A, K])
        ubah = ColumnTransformer([("angka", StandardScaler(), [0, 1, 2]), ("kode", OneHotEncoder(handle_unknown="ignore"), [3, 4])])
        m = make_pipeline(ubah, LogisticRegression(max_iter=1000)).fit(X[l], y[l])
        H["regresi logistik"].append(roc_auc_score(y[u], m.predict_proba(X[u])[:, 1]))
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, categorical_features=[3, 4], random_state=s).fit(X[l], y[l])
        H["pohon bertahap"].append(roc_auc_score(y[u], m.predict_proba(X[u])[:, 1]))
        Z = StandardScaler().fit(np.log1p(A[l])).transform(np.log1p(A))
        net = latih(Z[l], K[l], y[l], s)
        with torch.no_grad():
            H["jaringan dan embedding"].append(roc_auc_score(y[u], net(torch.tensor(Z[u]).float(), torch.tensor(K[u]))))
    for n, v in H.items():
        print(f"{n:<24} ROC-AUC {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}")
