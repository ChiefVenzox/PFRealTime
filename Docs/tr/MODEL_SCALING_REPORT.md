# PFRealTime — 1 Milyar Parametreye Doğru Model Ölçekleme Yol Haritası Raporu

> **Languages / Diller:** [English](../en/MODEL_SCALING_REPORT.md) | [Türkçe](MODEL_SCALING_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 9 (Model Ölçekleme ve Birleşik Bellek Planlaması — Öncelik 6)  
**Tarih:** 27 Kasım 2026  
**Durum:** Mimari Olarak Formüle Edildi ve Matematiksel Olarak Doğrulandı  

---

## 1. Birleşik Bellek Donanım Kısıtları

Fiziksel Apple Silicon MacBook Pro M5 üzerinde sinirsel mimarileri ölçeklerken şu bellek sınırları geçerlidir:

- **Toplam Kullanılabilir Birleşik Bellek:** 24,0 GB (LPDDR5X, CPU, GPU ve macOS tarafından paylaşımlı)
- **macOS Sistem Payı:** $\approx 4,0\text{--}6,0$ GB
- **PFRealTime İçin Ayrılmış Güvenli Eğitim Bütçesi:** $\approx 18,0\text{--}20,0$ GB

Ayrık GPU kümelerinden farklı olarak (tensörlerin ana bellek ile VRAM arasında PCIe üzerinden kopyalanması gerekir), Apple Silicon Birleşik Bellek mimarisinde Metal GPU ve CPU tensörlere aynı adres uzayından kopyasız erişir.

---

## 2. Eksiksiz Model Ölçekleme Tablosu

Aşağıdaki tablo parametre sayılarını, FP32 ana ağırlıkları, BF16 hesaplama ağırlıklarını, AdamW durum belleklerini ve 24 GB Birleşik Bellek üzerindeki uygulanabilirlik durumunu göstermektedir:

| Model Profili | Parametre Sayısı | FP32 Ağırlıklar | BF16 Ağırlıklar | AdamW Durumları (1. + 2. Momentler) | Toplam Eğitim Belleği (FP32 + AdamW + Gradyan) | 24 GB Birleşik Bellekte Uygulanabilirlik |
| :--- | ---:| ---:| ---:| ---:| ---:| :--- |
| **PFRT-Micro** | 117.192 | 0,45 MB | 0,22 MB | 0,89 MB | **1,79 MB** | Yerel Gerçek Zamanlı (<2 GB) |
| **PFRT-1M** | 1.032.904 | 3,94 MB | 1,97 MB | 7,88 MB | **15,76 MB** | Yerel Gerçek Zamanlı (<2 GB) |
| **PFRT-10M** | 10.321.640 | 39,37 MB | 19,69 MB | 78,75 MB | **157,50 MB** | Yerel Gerçek Zamanlı (<2 GB) |
| **PFRT-50M** | 50.407.016 | 192,29 MB | 96,14 MB | 384,58 MB | **769,16 MB** | Yerel Gerçek Zamanlı (<2 GB) |
| **PFRT-124M** | 123.676.792 | 471,79 MB | 235,89 MB | 943.58 MB | **1,88 GB** | Yerel Gerçek Zamanlı (<2 GB) |
| **PFRT-500M** | 500.751.240 | 1.910,21 MB | 955,11 MB | 3.820,43 MB | **7,64 GB** | Rahat Çalışır (<10 GB) |
| **PFRT-1B** | 1.005.169.704 | 3.834,42 MB | 1.917,21 MB | 7.668,84 MB | **15,34 GB** | FP32'de Uygulanabilir / BF16'da İdeal (~8 GB) |

---

## 3. Mühendislik Yol Haritası: 1M'den 1 Milyar Parametreye

### Aşama A: 10M'den 50M Parametreye (FP32 Yerel)
- **Katmanlar:** $L = 8 \to 12$
- **Gizli Boyut:** $d_h = 560 \to 1.024$
- **Bellek Ayak İzi:** Toplam eğitim için $< 800$ MB.
- **Strateji:** Tam FP32 ağırlıklar ve FP32 AdamW. Blok uzunluğu $T = 128$.

### Aşama B: 124M Parametre (GPT-2 Small Eşdeğeri Bütçe)
- **Katmanlar:** $L = 12$, Gizli Boyut: $d_h = 1.536$, Gömme: $d_{emb} = 1.024$.
- **Bellek Ayak İzi:** $\approx 1,88$ GB.
- **Verim Projeksiyonu:** M5 Metal GPU üzerinde $\approx 450$ Bayt/saniye.

### Aşama C: 500M'den 1 Milyar Parametreye (BF16 Karışık Duyarlılık)
- **Gereken Bellek Optimizasyonları:**
  1. **BF16 Hesaplama:** Ağırlık ve aktivasyonları Bfloat16 formatında tutarak bellek bant genişliğini yarıya indirme ve GPU hızını ikiye katlama.
  2. **Birleştirilmiş (Fused) Metal Çekirdekleri:** Afin durum geçişini $(a_t \odot S_{t-1} + b_t)$ doğrudan Metal shading language (MSL) ile tek çekirdekte birleştirerek ara bellek tahsislerini sıfırlama.
  3. **Aktivasyon Kontrol Noktaları (Activation Checkpointing):** İleri geçişteki ara durum tensörlerini hafızada tutmayıp geri yayılım sırasında anında yeniden hesaplayarak aktivasyon belleğini $O(L \cdot T \cdot d_h)$ yerine $O(\sqrt{T} \cdot d_h)$ seviyesine indirme.
  4. **Dinamik Seyrek Yönlendirme (PFAdaptiveCompute):** Uzman sayısını 4'ten 16'ya çıkarıp Top-2 yönlendirme kullanarak olay başına sadece $\approx 125\text{M}$ parametre çalıştırmak; bu sayede 1 milyar parametrelik modelde dahi milisaniye altı çıkarım gecikmesini korumak.
