"""Akurasi pada citra digit menurut banyaknya contoh latih."""
import numpy as np, torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = X / 16


def konvolusi(Xl, yl, Xu, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Flatten(), nn.Linear(128, 10))
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    A = torch.tensor(Xl).float().view(-1, 1, 8, 8)
    b = torch.tensor(yl)
    for _ in range(150):
        opt.zero_grad()
        nn.functional.cross_entropy(net(A), b).backward()
        opt.step()
    with torch.no_grad():
        return net(torch.tensor(Xu).float().view(-1, 1, 8, 8)).argmax(1).numpy()


print("contoh  logistik         konvolusi")
for n in (50, 100, 200, 400, 800, 1200):
    a, b = [], []
    for s in range(5):
        Xl, Xu, yl, yu = train_test_split(X, y, train_size=n, test_size=500,
                                          random_state=s, stratify=y)
        m = LogisticRegression(max_iter=2000).fit(Xl, yl)
        a.append((m.predict(Xu) == yu).mean())
        b.append((konvolusi(Xl, yl, Xu, s) == yu).mean())
    print(f"{n:>6}  {np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}   {np.mean(b):.3f} ± {np.std(b, ddof=1):.3f}")
