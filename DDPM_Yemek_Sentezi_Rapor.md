# DDPM ile Yemek Görüntüsü Sentezi Projesi

> Yemek Teslimat Platformları için Denoising Diffusion Probabilistic Model Tabanlı Sentetik Görüntü Üretimi

---

## 1. Proje Kimlik Bilgileri

| Alan | Değer |
|------|-------|
| **Proje Adı** | DDPM ile Yemek Görüntüsü Sentezi |
| **Proje Kodu** | `DDPM_Yemek_Sentezi` |
| **Araştırmacı** | Efe Koç |
| **Domain** | Yemek Teslimat Platformları için Sentetik Görüntü Üretimi |
| **Model Mimarisi** | Denoising Diffusion Probabilistic Model (DDPM) |
| **Backbone** | U-Net (Sinusoidal Time Embeddings + ResNet Blokları) |
| **Veri Seti** | Food-101 (101 sınıf, 101.000 görüntü, ~5GB) |
| **Çerçeve** | PyTorch + Torchvision |
| **Geliştirme Ortamı** | Jupyter Notebook |

---

## 2. Problem Tanımı

Yemek teslimat platformları (Yemeksepeti, Getir Yemek, Trendyol Yemek, Uber Eats vb.) her gün binlerce restoranın menüsündeki yüzlerce ürün için kaliteli ve tutarlı görsel içeriğe ihtiyaç duymaktadır. Sektördeki mevcut sorunlar şu şekilde özetlenebilir:

1. **Yüksek Maliyet:** Profesyonel fotoğraf çekimi, küçük ve orta ölçekli restoranlar için ekonomik olarak sürdürülebilir değildir.
2. **Tutarsızlık:** Farklı zamanlarda, farklı aydınlatma koşullarında ve farklı cihazlarla çekilen fotoğraflar, platformun genel estetiğini bozmaktadır.
3. **Yetersiz Envanter:** Menü genişletmelerinde veya yeni ürün lansmanlarında, mevcut görsel envanteri yetersiz kalmaktadır.
4. **Soğuk Başlangıç (Cold-Start):** Platforma yeni katılan restoranların görsel veri tabanı boştur.

Bu projede amaç, **Denoising Diffusion Probabilistic Models (DDPM)** mimarisi kullanılarak Food-101 veri seti üzerinde eğitilen bir üretici model geliştirmektir. Model, gerçekçi ve görsel olarak tutarlı yemek görüntüleri sentezleyerek yukarıdaki sorunlara çözüm üretmeyi hedeflemektedir.

---

## 3. Yöntem

DDPM, 2020 yılında Ho ve ark. tarafından önerilen, görüntü üretiminde GAN'lara güçlü bir alternatif sunan olasılıksal bir üretici modeldir. İki temel süreçten oluşur: **ileri difüzyon** ve **ters difüzyon**.

### 3.1. İleri Difüzyon Süreci (Forward Process)

Temiz görüntü $x_0$'a, $T$ adım boyunca aşamalı olarak küçük miktarda Gauss gürültüsü eklenerek $x_T \approx \mathcal{N}(0, \mathbf{I})$ saf gürültü dağılımına dönüştürülür. Tek adımlık geçiş:

$$q(x_t \mid x_{t-1}) = \mathcal{N}\bigl(x_t;\ \sqrt{1-\beta_t}\, x_{t-1},\ \beta_t \mathbf{I}\bigr)$$

burada $\beta_t \in (0, 1)$ önceden belirlenmiş bir **gürültü çizelgesi (beta schedule)** içinden gelir.

**Reparameterizasyon Hilesi (Kapalı Form):** Tüm adımları tek tek hesaplamak yerine, herhangi bir $t$ adımındaki görüntü doğrudan örneklenebilir:

$$q(x_t \mid x_0) = \mathcal{N}\bigl(x_t;\ \sqrt{\bar{\alpha}_t}\, x_0,\ (1-\bar{\alpha}_t)\mathbf{I}\bigr)$$

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1-\bar{\alpha}_t}\, \epsilon,\qquad \epsilon \sim \mathcal{N}(0, \mathbf{I})$$

burada $\alpha_t = 1 - \beta_t$ ve $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$ olarak tanımlanır. Bu kapalı form, eğitim sırasında her batch için rastgele bir $t$ seçip tek hamlede $x_t$ üretmemizi sağlar.

### 3.2. Ters Difüzyon Süreci (Reverse Process)

Saf gürültü $x_T$'den başlayarak, U-Net tabanlı parametrize bir sinir ağı $\epsilon_\theta(x_t, t)$ adım adım gürültüyü tahmin eder ve geri çıkarır:

$$p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\bigl(x_{t-1};\ \mu_\theta(x_t, t),\ \Sigma_\theta(x_t, t)\bigr)$$

Ho ve ark. (2020) basit ve etkili bir parametrelendirme önermiştir:

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\, \epsilon_\theta(x_t, t) \right)$$

### 3.3. Kayıp Fonksiyonu

Eğitim hedefi, tahmin edilen gürültü ile gerçek gürültü arasındaki **Mean Squared Error**'ı minimize etmektir:

$$\mathcal{L}_{\text{simple}} = \mathbb{E}_{t,\, x_0,\, \epsilon} \Bigl[ \bigl\| \epsilon - \epsilon_\theta\bigl(\sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1-\bar{\alpha}_t}\, \epsilon,\ t\bigr) \bigr\|^2 \Bigr]$$

### 3.4. U-Net Mimarisi

Model mimarisi aşağıdaki bileşenlerden oluşur:

- **Sinusoidal Position Embeddings:** Transformers'tan ödünç alınan bu yapı, skaler $t$ zamanını yüksek boyutlu bir vektöre yansıtarak modelin zaman koşullu çalışmasını sağlar.
- **ResNet Blokları:** Her blok iki konvolüsyon, GroupNorm ve SiLU aktivasyonu içerir. Zaman embedding'i her bloğa enjekte edilir.
- **Encoder–Bottleneck–Decoder Yapısı:** Klasik U-şeklinde, encoder'da uzamsal boyut azalır, decoder'da geri kazanılır.
- **Skip Connections:** Encoder ve decoder arasındaki bağlantılar, düşük seviyeli uzamsal detayların korunmasını sağlar.

**Veri Akışı:**

```
        [Input x_t, t]
              |
        [Time Embedding]   (sin/cos → MLP)
              |
   +----------+----------+
   |    Init Conv 3×3   |
   +---------+-----------+
             |
   +---------v-----------+  ── skip1 ──┐
   |   ResBlock (ch1)   |              │
   +---------+-----------+              │
             | down (stride 2)          │
   +---------v-----------+  ── skip2 ──┐│
   |   ResBlock (ch2)   |              ││
   +---------+-----------+              ││
             | down (stride 2)          ││
   +---------v-----------+              ││
   |  Bottleneck (ch3)  |              ││
   +---------+-----------+              ││
             | upsample 2×              ││
       cat(., skip2) <───────────────────┘│
   +---------v-----------+               │
   |   Dec ResBlock     |               │
   +---------+-----------+               │
             | upsample 2×               │
       cat(., skip1) <────────────────────┘
   +---------v-----------+
   |   Dec ResBlock     |
   +---------+-----------+
             |
   +---------v-----------+
   |     Output 1×1     |  →  ε_θ(x_t, t)
   +---------------------+
```

---

## 4. Deneysel Plan

### 4.1. Hiperparametreler

| Parametre | Değer | Gerekçe |
|-----------|-------|---------|
| Görüntü boyutu | 64×64 | Hızlı prototipleme; 128×128'e ölçeklenebilir |
| Batch size | 32 | Çoğu GPU bellek tavanına uygun |
| Optimizer | Adam | Diffusion eğitiminde standart, kararlı |
| Learning rate | 1e-4 | Ho ve ark. (2020) önerisi |
| Diffusion adım sayısı (T) | 300 | Demo için yeterli; 1000'e çıkarılabilir |
| Beta schedule | Linear (1e-4 → 0.02) | En basit ve yaygın seçim |
| Time embedding boyutu | 256 | Sinusoidal + MLP çıktı boyutu |
| Base channel | 64 | U-Net giriş kanal sayısı |

### 4.2. Eğitim Fazları

| Faz | Açıklama | Tahmini Süre |
|-----|----------|--------------|
| 1 | Ortam kurulumu & Food-101 indirme | ~10-15 dk (ilk seferde) |
| 2 | Veri pipeline kurulumu | ~5 dk |
| 3 | U-Net implementasyonu ve smoke-test | ~30 dk |
| 4 | Beta schedule ve forward process doğrulaması | ~10 dk |
| 5 | Eğitim döngüsü | GPU'ya bağlı (1-12 saat) |
| 6 | Sampling (ters difüzyon) | Batch başına 1-5 dk |
| 7 | Görselleştirme ve analiz | ~10 dk |

### 4.3. Donanım Stratejisi

Notebook dinamik cihaz seçimi yapar: **CUDA → MPS → CPU**. Üretim kalitesi eğitim için CUDA destekli GPU önerilir. CPU yalnızca kod doğrulaması içindir.

---

## 5. Beklenen Çıktılar

1. **Eğitilmiş DDPM modeli:** Food-101 dağılımından sentetik yemek görüntüleri üretebilen U-Net ağırlıkları.
2. **Eğitim kayıp eğrileri:** Loss'un epoch ve batch boyunca azalışını gösteren log çıktıları.
3. **İleri difüzyon görselleştirmesi:** Tek bir gerçek yemek görüntüsünün $t = 0, 30, 60, \dots, T$ adımlarındaki gürültülenmiş halleri.
4. **Sentezlenmiş görüntü grid'i:** Eğitilmiş modelin saf gürültüden ürettiği 4×4 (16 adet) sentetik görüntü.
5. **Akademik dokümantasyon:** Bu raporun yanı sıra, notebook içinde her bir kod hücresinden önce Türkçe akademik açıklamalar.
6. **Kaynak kod:** Yeniden üretilebilir, tek başına çalıştırılabilir Jupyter Notebook.

---

## 6. Kaynakça

- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. Advances in Neural Information Processing Systems (NeurIPS).
- Bossard, L., Guillaumin, M., & Van Gool, L. (2014). *Food-101 — Mining Discriminative Components with Random Forests*. European Conference on Computer Vision (ECCV).
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
- Vaswani, A. et al. (2017). *Attention Is All You Need*. NeurIPS. (Sinusoidal position embeddings kaynağı.)
- Nichol, A. & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models*. ICML.

### Resmi Dokümantasyon Bağlantıları

- PyTorch: https://pytorch.org/docs/stable/
- Torchvision Food101 Dataset: https://pytorch.org/vision/stable/generated/torchvision.datasets.Food101.html
- Food-101 Orijinal Kaynak: https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/
