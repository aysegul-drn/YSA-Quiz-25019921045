# El Yazısı Rakam Tanıma (Yapay Sinir Ağı)

**Ad Soyad:** [AD SOYAD]
**Öğrenci Numarası:** [OGRENCI_NO]

## Amaç
MNIST veri setiyle eğitilen bir yapay sinir ağı kullanarak el yazısı rakamları (0–9) tanımak.

## Veri Seti
MNIST: 28×28 piksel, gri tonlamalı; 60.000 eğitim ve 10.000 test görüntüsü.

## Teknolojiler ve Kütüphaneler
Python, TensorFlow/Keras, NumPy, Matplotlib

## Model Mimarisi

| Katman | Çıkış | Aktivasyon | Parametre |
|---|---|---|---|
| Giriş + Flatten | 784 | - | 0 |
| Gizli 1 (Dense) | 128 | ReLU | 100.480 |
| Gizli 2 (Dense) | 64 | ReLU | 8.256 |
| Çıkış (Dense) | 10 | Softmax | 650 |

Toplam parametre: **109.386**

## Eğitim Parametreleri
Optimizer: Adam · Epoch: 5 · Batch size: 64 · Kayıp: Sparse Categorical Crossentropy · Metrik: Accuracy

## Başarı Oranı
<!-- SONUC -->(main.py çalıştırılınca otomatik yazılır)<!-- /SONUC -->

## Çalıştırma
```bash
pip install -r requirements.txt
python main.py
```

## Sonuçlar
Metin çıktıları: [sonuclar.txt](results/sonuclar.txt), [model_ozeti.txt](results/model_ozeti.txt)

![Örnek görüntüler](results/ornek_goruntuler.png)
![Eğitim grafikleri](results/egitim_grafikleri.png)
![Tahminler](results/tahminler.png)

## Sorular ve Cevaplar

**1. Görüntüleri neden normalize ettiniz?**
Piksel değerleri 0–255 arasındadır. 255'e bölerek 0–1 aralığına çektim. Küçük ve benzer ölçekli girdiler eğitimi daha kararlı yapar ve modelin daha hızlı öğrenmesini sağlar.

**2. Çıkış katmanında neden 10 nöron kullandınız?**
0'dan 9'a kadar 10 sınıf olduğu için. Her nöron bir rakamı temsil eder.

**3. Softmax aktivasyon fonksiyonunun görevi nedir?**
Çıkıştaki 10 ham değeri, toplamı 1 olan olasılıklara dönüştürür. En yüksek olasılıklı sınıf modelin tahmini olur.

**4. İterasyon sayısı**
Bir epoch: ⌈60000 / 64⌉ = ⌈937,5⌉ = **938** iterasyon (son batch 32 örnek).
Toplam: 938 × 5 = **4690** iterasyon.

**5. Başarı oranı ve geliştirme önerileri**
Test sonucu yukarıdaki "Başarı Oranı" bölümündedir. Performansı artırmak için evrişimli sinir ağı (CNN) kullanılabilir, veri artırma (küçük döndürme ve kaydırma) yapılabilir, Dropout ile aşırı öğrenme azaltılabilir, epoch sayısı early stopping ile artırılabilir ve katman/nöron sayısı ile öğrenme oranı ayarlanabilir.
