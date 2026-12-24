"""Softmax langsung dan softmax yang distabilkan"""
import numpy as np

np.seterr(all="ignore")
for z in ([1., 2., 3.], [1000., 1001., 1002.], [-1000., -999., -998.]):
    z = np.array(z)
    langsung = np.exp(z) / np.exp(z).sum()
    g = z - z.max()
    stabil = np.exp(g) / np.exp(g).sum()
    print(f"{str(z):<22} langsung {np.round(langsung, 2)}  stabil {np.round(stabil, 2)}")
print("0.1 + 0.2 == 0.3 ?", 0.1 + 0.2 == 0.3)
for t in (np.float16, np.float32, np.float64):
    i = np.finfo(t)
    print(f"{t.__name__:<8} terbesar {float(i.max):.2e}  jarak relatif {float(i.eps):.2e}")
