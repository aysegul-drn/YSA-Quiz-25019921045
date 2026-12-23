# YSA-Quiz-25019921045

# Yapay Sinir Ağı ile El Yazısı Rakam Tanıma (MNIST)

- **Ad Soyad:** Ayşegül Duran
- **Öğrenci No:** 25019921045

## Projenin Amacı
MNIST veri seti kullanılarak 0–9 arasındaki el yazısı rakamları sınıflandırabilen bir Yapay Sinir Ağı (YSA) modeli geliştirmek, eğitmek ve test sonuçlarını analiz etmek.

## Veri Seti
- **MNIST** (El yazısı rakamlar veri seti, 28×28 piksel gri tonlamalı görüntüler)
  - Eğitim görüntüleri boyutu: `(60000, 28, 28)` | Etiketler: `(60000,)`
  - Test görüntüleri boyutu: `(10000, 28, 28)` | Etiketler: `(10000,)`
  - Normalizasyon sonrası piksel aralığı: `min=0.0, max=1.0`

## Kullanılan Teknolojiler ve Kütüphaneler
- Python
- Google Colab
- TensorFlow / Keras
- NumPy
- Matplotlib

## Model Mimarisi ve Eğitim Parametreleri

| Katman (Layer) | Çıkış Boyutu (Output Shape) | Parametre Sayısı |
| :--- | :--- | ---: |
| `flatten` (Flatten) | `(None, 784)` | 0 |
| `dense` (Dense - ReLU) | `(None, 128)` | 100.480 |
| `dense_1` (Dense - ReLU) | `(None, 64)` | 8.256 |
| `dense_2` (Dense - Softmax) | `(None, 10)` | 650 |

- **Toplam Parametre Sayısı:** 109.386 (427.29 KB)
- **Eğitilebilir Parametre Sayısı:** 109.386 (427.29 KB)
- **Eğitilemeyen Parametre Sayısı:** 0 (0.00 B)
- **Optimizer:** Adam
- **Loss Function:** `sparse_categorical_crossentropy`
- **Epoch:** 5
- **Batch Size:** 64
- **Validation Split:** 0.1
- **Metrik:** Accuracy

## Eğitim Sonuçları (5 Epoch)

| Epoch | Eğitim Doğruluğu (`accuracy`) | Eğitim Kaybı (`loss`) | Doğrulama Doğruluğu (`val_accuracy`) | Doğrulama Kaybı (`val_loss`) |
| :---: | :---: | :---: | :---: | :---: |
| 1/5 | 0.9136 | 0.2970 | 0.9685 | 0.1171 |
| 2/5 | 0.9638 | 0.1218 | 0.9740 | 0.0887 |
| 3/5 | 0.9751 | 0.0826 | 0.9790 | 0.0779 |
| 4/5 | 0.9806 | 0.0621 | 0.9778 | 0.0728 |
| 5/5 | 0.9850 | 0.0487 | 0.9792 | 0.0752 |

## Model Başarı Oranı (Test Seti)
- **Test Doğruluğu (Accuracy):** 0.9745 (**%97.45**)
- **Test Kayıp Değeri (Loss):** **0.0791**

## Grafikler ve Çıktılar

### Eğitim Setinden 5 Örnek Görüntü
Gösterilen örnek etiketler: `5, 0, 4, 1, 9`
![Örnek Görüntüler](ornek_goruntuler.png)

### Eğitim Doğruluğu ve Kayıp Grafikleri
![Eğitim Grafikleri](egitim_grafikleri.png)

### Test Setinden 5 Tahmin Sonucu
Model, seçilen ilk 5 test görüntüsünün tamamını doğru tahmin etmiştir (**5/5**):
- **Görüntü 1:** Tahmin: `7` | Gerçek: `7`
- **Görüntü 2:** Tahmin: `2` | Gerçek: `2`
- **Görüntü 3:** Tahmin: `1` | Gerçek: `1`
- **Görüntü 4:** Tahmin: `0` | Gerçek: `0`
- **Görüntü 5:** Tahmin: `4` | Gerçek: `4`

![Tahmin Sonuçları](tahmin_sonuclari.png)

## Aşama 5 – Soruların Cevapları

1. **Görüntüleri neden normalize ettiniz?**
   Orijinal piksel değerleri 0–255 aralığındadır. Bu değerleri 255'e bölerek `0.0–1.0` aralığına çekmek, yapay sinir ağının ağırlık güncellemelerini daha dengeli yapmasını sağlar, gradyanların aşırı büyümesini önler ve modelin daha hızlı öğrenmesine yardımcı olur.

2. **Çıkış katmanında neden 10 nöron kullandınız?**
   MNIST veri setinde 0'dan 9'a kadar toplam 10 farklı rakam sınıfı bulunduğu için her bir sınıf adına ayrı bir olasılık değeri üretebilmek amacıyla çıkış katmanında 10 nöron kullanılmıştır.

3. **Softmax aktivasyon fonksiyonunun görevi nedir?**
   Çıkış katmanındaki 10 nörondan gelen ham skorları 0 ile 1 arasında olasılık değerlerine dönüştürür ve bu olasılıkların toplamını 1'e eşitler. En yüksek olasılığa sahip sınıf modelin tahmini olarak seçilir.

4. **İterasyon sayısı hesabı (60.000 eğitim örneği, 64 batch size, 5 epoch):**
   - **1 epoch içerisindeki iterasyon sayısı:** `60.000 / 64 = 937.5` → Son eksik batch (32 örnek) de işlendiği için **938 iterasyon / epoch**.
   - **5 epoch sonunda toplam iterasyon sayısı:** `938 × 5 =` **4.690 iterasyon**.

5. **Modelinizin başarı oranı nedir? Modelinizin performansını artırmak için neler yapılabilir?**
   Modelin 5. epoch sonunda eğitim doğruluğu **%98.50**, doğrulama doğruluğu **%97.92** ve test veri seti üzerindeki başarı oranı **%97.45** (`loss: 0.0791`) olarak elde edilmiştir. Performansı daha da artırmak için:
   - Klasik tam bağlı katmanlar yerine görüntü işlemede daha başarılı olan **Evrişimli Sinir Ağları (CNN - Conv2D/MaxPooling)** kullanılabilir.
   - **Epoch sayısı** artırılabilir.
   - Aşırı öğrenmeyi (overfitting) önlemek amacıyla **Dropout** katmanları eklenebilir.
   - **Veri artırma (Data Augmentation)** uygulanabilir.
