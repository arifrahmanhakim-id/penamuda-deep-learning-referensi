"""Jaringan yang sama ditulis dengan Keras, dari penyusunan sampai penyimpanan."""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras, numpy as np
from keras import layers

keras.utils.set_random_seed(0)
d = np.load("../data/fashion.npz")
X, U = d["X"][:6000, ..., None] / 255, d["U"][:, ..., None] / 255
y, u = d["y"][:6000], d["u"]
net = keras.Sequential([
    layers.Input((28, 28, 1)),
    layers.Conv2D(16, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dropout(0.2),
    layers.Dense(10)])
net.compile(keras.optimizers.Adam(0.001), metrics=["accuracy"],
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
henti = keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)
r = net.fit(X, y, validation_split=0.1, epochs=6,
            batch_size=64, callbacks=[henti], verbose=0)
print("parameter", net.count_params())
print("akurasi validasi tiap putaran", [round(v, 3) for v in r.history["val_accuracy"]])
print("akurasi uji", round(net.evaluate(U, u, verbose=0)[1], 3))
