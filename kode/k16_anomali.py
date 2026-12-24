"""Menemukan barang asing dengan galat susun ulang autoencoder yang hanya mengenal alas kaki."""
import numpy as np, torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from k09_data import NAMA, muat
from k16_ae import buat, latih

X, y, U, u = muat(12000, 3000)
X, U = X.flatten(1), U.flatten(1)
normal = [5, 7, 9]                                       # sandal, sepatu kets, bot
A = X[torch.isin(y, torch.tensor(normal))]
torch.manual_seed(0)
net = latih(buat(8), A, langkah=600)
with torch.no_grad():
    galat = ((U - net(U)) ** 2).mean(1)
    batas = ((A - net(A)) ** 2).mean(1).quantile(0.95).item()
asing = ~torch.isin(u, torch.tensor(normal))
hutan = -IsolationForest(random_state=0).fit(A.numpy()).score_samples(U.numpy())
print(f"citra normal untuk latihan {len(A)}, batas galat {batas:.4f}")
print(f"ROC-AUC autoencoder {roc_auc_score(asing, galat):.3f}   hutan isolasi {roc_auc_score(asing, hutan):.3f}")
for i, n in enumerate(NAMA):
    m = u == i
    print(f"  {n:<12} galat rata-rata {galat[m].mean():.4f}   ditandai asing {(galat[m] > batas).float().mean():.2f}" + ("   (normal)" if i in normal else ""))
