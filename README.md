# ✍️ Yapay Sinir Ağı ile El Yazısı Rakam Tanıma (MNIST)

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-97.45%25-brightgreen)
![License](https://img.shields.io/badge/Status-Completed-success)

Bu proje, **MNIST** el yazısı rakam veri seti kullanılarak 0–9 arasındaki rakamları sınıflandırabilen bir **Yapay Sinir Ağı (YSA)** modelinin geliştirilmesi, eğitilmesi, test edilmesi ve sonuçlarının analiz edilmesi amacıyla hazırlanmıştır.

---

## 👤 Öğrenci Bilgileri

| Bilgi | Detay |
| :--- | :--- |
| **Ad Soyad** | Ayşegül Duran |
| **Öğrenci Numarası** | `25019921045` |
| **Repository** | `YSA-Quiz-25019921045` |

---

## 📌 Proje Özeti

* **Amaç:** 28×28 piksel gri tonlamalı el yazısı rakam görüntülerini 10 sınıfa (0–9) ayırabilen çok katmanlı bir Yapay Sinir Ağı (MLP) modeli kurmak.
* **Veri Seti:** [MNIST](https://keras.io/api/datasets/mnist/)
  * **Eğitim Seti:** `60.000` görüntü `(60000, 28, 28)` | Etiketler: `(60000,)`
  * **Test Seti:** `10.000` görüntü `(10000, 28, 28)` | Etiketler: `(10000,)`
  * **Normalizasyon:** Piksel değerleri `[0, 255]` aralığından `[0.0, 1.0]` aralığına ölçeklenmiştir.

---

## 🛠️ Kullanılan Teknolojiler ve Kütüphaneler

* **Dil & Ortam:** Python, Google Colab
* **Derin Öğrenme:** TensorFlow / Keras
* **Veri İşleme:** NumPy
* **Görselleştirme:** Matplotlib

---

## 🧠 Model Mimarisi ve Eğitim Parametreleri

### Katman Yapısı

| Katman (Layer) | Çıkış Boyutu (Output Shape) | Aktivasyon | Parametre Sayısı |
| :--- | :--- | :---: | ---: |
| `flatten` (`Flatten`) | `(None, 784)` | — | `0` |
| `dense` (`Dense`) | `(None, 128)` | `ReLU` | `100.480` |
| `dense_1` (`Dense`) | `(None, 64)` | `ReLU` | `8.256` |
| `dense_2` (`Dense`) | `(None, 10)` | `Softmax` | `650` |

* **Toplam Parametre Sayısı:** `109.386` (`427.29 KB`)
* **Eğitilebilir Parametre Sayısı:** `109.386` (`427.29 KB`)
* **Eğitilemeyen Parametre Sayısı:** `0` (`0.00 B`)

### Eğitim Hiperparametreleri

| Parametre | Değer |
| :--- | :--- |
| **Optimizer** | `Adam` |
| **Loss Function** | `sparse_categorical_crossentropy` |
| **Epoch** | `5` |
| **Batch Size** | `64` |
| **Validation Split** | `0.1` |
| **Değerlendirme Metriği** | `Accuracy` |

---

## 📊 Eğitim ve Test Sonuçları

### Epoch Bazlı Performans

| Epoch | Eğitim Doğruluğu (`accuracy`) | Eğitim Kay
