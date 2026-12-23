"""Yapay Sinir Ağı ile El Yazısı Rakam Tanıma (MNIST)."""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Pencere açmadan grafikleri dosyaya kaydeder
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

KOK = Path(__file__).resolve().parent
SONUC = KOK / "results"
EPOCH = 5
BATCH = 64


def veri_hazirla():
    """Aşama 1: veriyi yükle, boyutları yazdır, 5 örnek göster, normalize et."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    print("Eğitim verisi:", x_train.shape, " Etiket:", y_train.shape)
    print("Test verisi  :", x_test.shape, " Etiket:", y_test.shape)

    plt.figure(figsize=(10, 2.5))
    for i in range(5):
        plt.subplot(1, 5, i + 1)
        plt.imshow(x_train[i], cmap="gray")
        plt.title(f"Etiket: {y_train[i]}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(SONUC / "ornek_goruntuler.png", dpi=150)
    plt.close()

    # Piksel değerlerini 0-255 aralığından 0-1 aralığına çek
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    return x_train, y_train, x_test, y_test


def model_olustur():
    """Aşama 2: iki gizli katmanlı yapay sinir ağı."""
    model = keras.Sequential([
        keras.Input(shape=(28, 28)),
        layers.Flatten(),                        # 28x28 -> 784
        layers.Dense(128, activation="relu"),    # 1. gizli katman
        layers.Dense(64, activation="relu"),     # 2. gizli katman
        layers.Dense(10, activation="softmax"),  # çıkış katmanı (0-9)
    ])
    model.summary()
    with open(SONUC / "model_ozeti.txt", "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda satir, **_: f.write(satir + "\n"))
    return model


def egit(model, x_train, y_train):
    """Aşama 3: modeli eğit. Etiketler tam sayı olduğu için sparse kayıp kullanılır."""
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model.fit(x_train, y_train, epochs=EPOCH, batch_size=BATCH, verbose=2)


def grafik_ciz(gecmis):
    plt.figure(figsize=(10, 4))
    epochlar = range(1, len(gecmis.history["loss"]) + 1)
    for sira, (anahtar, baslik) in enumerate(
        [("accuracy", "Eğitim Doğruluğu"), ("loss", "Eğitim Kaybı")], start=1
    ):
        plt.subplot(1, 2, sira)
        plt.plot(epochlar, gecmis.history[anahtar], marker="o")
        plt.title(baslik)
        plt.xlabel("Epoch")
        plt.xticks(list(epochlar))
        plt.grid(True)
    plt.tight_layout()
    plt.savefig(SONUC / "egitim_grafikleri.png", dpi=150)
    plt.close()


def test_et(model, gecmis, x_test, y_test):
    """Aşama 4: test sonuçları ve 5 örnek tahmin."""
    kayip, dogruluk = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test kaybı    : {kayip:.4f}")
    print(f"Test doğruluğu: %{dogruluk * 100:.2f}")

    secilen = np.random.default_rng(42).choice(len(x_test), size=5, replace=False)
    tahminler = np.argmax(model.predict(x_test[secilen], verbose=0), axis=1)

    satirlar = []
    plt.figure(figsize=(10, 2.8))
    for i, (idx, tahmin) in enumerate(zip(secilen, tahminler)):
        satirlar.append(f"Görüntü {idx}: Tahmin = {tahmin}, Gerçek = {y_test[idx]}")
        plt.subplot(1, 5, i + 1)
        plt.imshow(x_test[idx], cmap="gray")
        plt.title(f"Tahmin: {tahmin}\nGerçek: {y_test[idx]}",
                  color="green" if tahmin == y_test[idx] else "red")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(SONUC / "tahminler.png", dpi=150)
    plt.close()
    print("\n".join(satirlar))

    egitim = "\n".join(
        f"Epoch {i + 1}: doğruluk = {a:.4f}, kayıp = {l:.4f}"
        for i, (a, l) in enumerate(
            zip(gecmis.history["accuracy"], gecmis.history["loss"]))
    )
    (SONUC / "sonuclar.txt").write_text(
        f"EĞİTİM\n{egitim}\n\nTEST\nKayıp: {kayip:.4f}\n"
        f"Doğruluk: %{dogruluk * 100:.2f}\n\nTAHMİNLER\n" + "\n".join(satirlar) + "\n",
        encoding="utf-8",
    )
    return kayip, dogruluk


def readme_guncelle(kayip, dogruluk):
    """Gerçek test sonucunu README.md içine yazar."""
    yol = KOK / "README.md"
    metin = yol.read_text(encoding="utf-8")
    yeni = (f"<!-- SONUC -->Test doğruluğu **%{dogruluk * 100:.2f}**, "
            f"test kaybı **{kayip:.4f}**<!-- /SONUC -->")
    metin = re.sub(r"<!-- SONUC -->.*?<!-- /SONUC -->", lambda _: yeni, metin, flags=re.S)
    yol.write_text(metin, encoding="utf-8")


def main():
    keras.utils.set_random_seed(42)
    SONUC.mkdir(exist_ok=True)
    x_train, y_train, x_test, y_test = veri_hazirla()
    model = model_olustur()
    gecmis = egit(model, x_train, y_train)
    grafik_ciz(gecmis)
    kayip, dogruluk = test_et(model, gecmis, x_test, y_test)
    readme_guncelle(kayip, dogruluk)
    print("\nTamamlandı. Çıktılar 'results' klasöründe.")


if __name__ == "__main__":
    main()
