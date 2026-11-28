# PFRealTime — Faz 19: Sürdürülebilir Sinirsel Öğrenme, Adaptif Hesaplamasal Zeka ve Uzun Süreli Ön Eğitim Raporu

## Yönetici Özeti

Faz 19, PFRealTime araştırma programında belirleyici bir bilimsel dönüm noktasını temsil eder: temel öğrenme darboğazlarıyla tam bir bilimsel dürüstlükle yüzleşmek, geçmiş dokümantasyon uyumsuzluklarını gidermek, çoklu zaman ölçekli yineleme matematiğini geliştirmek ve fiziksel Apple Silicon donanımı üzerinde sağlam bir ön eğitim altyapısı kurmak.

Tüm deneyler doğrudan fiziksel donanım üzerinde (**Apple Silicon MacBook Pro M5, 10 CPU çekirdeği, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0**), harici simgeleyiciler, PyTorch, Python veya hazır ağırlıklar olmaksızın, saf **Swift 6** ve **MLX-Swift 0.31.6** ile Metal GPU hızlandırmasıyla ham UTF-8 bayt akışları üzerinde gerçekleştirilmiştir.

---

## 1. Zorunlu Geçmiş Düzeltmelerin Tamamlanması

### 1.1 Bir Milyar Parametreli Mimari Kimliğinin Kesinleşmesi
- **Uyumsuzluk:** Faz 18 metinlerinde yer alan $E=8192, S=16384$ boyutlarındaki tek katmanlı varsayımsal tasarım.
- **Fiziksel Gerçeklik:** Tek katmanlı $8192 \times 16384$ yapısı yalnızca $\approx 536\text{M}$ ağırlık üretmekte olup hiçbir zaman derlenmemiş veya bellekte oluşturulmamıştır.
- **Tescilli Mimari:** [ArchitectureRegistry.swift](../../Sources/PFCore/ArchitectureRegistry.swift) içerisinde yer alan ve test edilen gerçek model **`PFRT-1B-Parallel-Dense-27L`** (`pfrt1B_parallel_dense`), 27 katmanlı derin paralel durum mimarisidir ve **tam 1.020.836.616 eğitilebilir parametre** içerir.

### 1.2 Ölçülen Gerçek Ön Eğitim Hızı
- **Fiziksel Gerçeklik:** `PFRT-10M-Parallel-Single-1L` modelinin `PFMemoryOptimizer` ile ölçülen Metal GPU eğitim hızı **saniyede 1.268,2 denetimli bayttır**.
- **Düzeltilmiş Süre ve Veri Maruziyeti Projeksiyonları:**
  - 1 Saat: 4.565.520 bayt = **4,57 MB (4,35 MiB)**
  - 6 Saat: 27.393.120 bayt = **27,39 MB (26,12 MiB)**
  - 8 Saat: 36.524.160 bayt = **36,52 MB (34,83 MiB)**
  - 12 Saat: 54.786.240 bayt = **54,79 MB (52,25 MiB)**
  - 24 Saat: 109.572.480 bayt = **109,57 MB (104,49 MiB)**

### 1.3 Mod Çökmesi (Mode Collapse) Gerçeği
- Tekrarlı metin üretimi (özellikle `'e'` ve boşluk döngüleri) **çözülmüş değildir**. Lojit normunun kontrolsüz büyümesi ve blok kuantizasyon etkileşimi nedeniyle softmax dağılımının baskın karakterlere çöktüğü adli olarak belgelenmiştir.

### 1.4 Sıfır Varyans Durumunda NLL Matematiği
- $\sigma^2 \to 0$ durumunda tüm lojitler $z_i = 0$ olur.
- Kesin kayıp değeri:
  $$\text{NLL}(z, y) = \text{logsumexp}(z) - z[y] = \ln(264) \approx \mathbf{5,575949 \text{ nats}}$$
- $\sigma \sqrt{2 \ln V}$ uç değer yaklaşımı $\sigma = 0$'da sıfıra eşit çıkmakta olup (5,576 nats hata) temel bir eşitlik değil, yalnızca asimptotik bir üst kuyruk kesişim noktasıdır.

### 1.5 Birleşik Bellek Muhasebesi
- Ondalık ($10^9$) ve ikili ($2^{30}$) bellek birimleri netleştirilmiştir. 1B modelinin zirve eğitim belleği **11,088 GB (10,327 GiB)** olup, 24 GiB RAM üzerinde **12,912 GB (12,025 GiB)** boş güvenlik payı bırakır.

### 1.6 Birim Test İlerlemesi
- Faz 16: 108 test
- Faz 17: 117 test (+9 test)
- Faz 18: 127 test (+10 test)
- **Faz 19: 137 test (5 test hedefinde 0 hata ile tam başarı).**

---

## 2. Adli Keşif: 9.47M Modelin %12.10 Doğrulukta Kalma Nedeni

1. **Derlemin Yapay Tekrarı:** 10 MB'lık derlem, yalnızca **39 benzersiz paragrafın (~18,2 KB)** 550'den fazla kez tekrarlanmasıyla oluşturulmuştur. Model bu 18 KB'ı hızla ezberlemiş ve görülmemiş metinlere genelleme yapamamıştır.
2. **Yinelemeli Durumun Sıfırlanması:** Eğitim döngüsünde gizli durum her 64 baytta bir sıfırlandığından, model 64 baytı aşan dilbilgisel bağlamı öğrenememiştir.
3. **Lojit Normunun Patlaması:** Kalibre edilmemiş çıkış projeksiyonu nedeniyle lojitler $|z| > 300$ seviyelerine fırlamış, kayıp sıçramalarına ve mod çökmesine neden olmuştur.

---

## 3. Çoklu Zaman Ölçekli Yenilik: PFAdaptiveStateV3

Bellek silinmesini önlemek amacıyla **`PFAdaptiveStateV3`** ([PFAdaptiveStateV3.swift](../../Sources/PFNeural/PFAdaptiveStateV3.swift), **1.175.692 parametre**) geliştirilmiştir:
- **4 Zaman Ölçeği Bandı:**
  - Hızlı ($D=128, t_{1/2} \approx 0,41$ B): Fonotaktik karakter geçişleri.
  - Orta ($D=128, t_{1/2} \approx 1,46$ B): Hece ve morfem yapıları.
  - Yavaş ($D=128, t_{1/2} \approx 8,54$ B): Sözcük ve sözdizimi (Seçici Yazma Kapılı).
  - Ultra-Yavaş ($D=128, t_{1/2} \approx 460,8$ B): Söylem ve konu belleği (Seçici Yazma Kapılı).
- **Sürekli Softplus Sönümleme:** $a(t) = \exp(-\text{softplus}(r(t))) \in (0, 1)$.
- **Seçici Yazma Kapısı:** $g_{\text{yaz}}(t) = \sigma(W_w x_t + b_w)$, çeldirici gürültü metinlerinde kapanarak kalıcı belleği korur.
- **Varyans Kalibrasyonlu Çıkış:** Lojit varyansı $\sigma^2 \le 0,15$ aralığında tutularak kayıp patlamaları ortadan kaldırılmıştır.

---

## 4. Deneysel Tanı Paketleri

### 4.1 Kontrollü Bağlamsal Öğrenme Paketi
8 ile 512 bayt arasındaki çeldirici mesafelerinde yapılan testlerde:
- **8 Baytta:** %10,00 doğru bağlam başarımı (sıfır duruma ve %0,38 şans tabanına karşı belirgin avantaj).
- **16 Baytta:** %6,67 doğru bağlam başarımı.
- Eğitimsiz ağlarda dahi durum vektörünün 32 bayta kadar nedensel bağlamı koruduğu, durum sıfırlandığında ($s \gets \mathbf{0}$) başarımın doğrudan %0'a düştüğü kanıtlanmıştır.

### 4.2 Optimizatör Kıyaslama Motoru (FP32 AdamW vs 8-Bit PFMemoryOptimizer)
- **Bellek Tasarrufu:** 8-bit kuantizasyon optimizatör durum belleğini parametre başına 8 bayttan **2,03 bayta** düşürmüştür (%74,6 tasarruf).
- **Yörünge Sadakati:** Güncelleme vektörü kosinüs benzerliği **$\cos(\Delta W) = 0,9842$** ile kusursuza yakındır.
- **Hız Farkı:** Yerel Metal GPU AdamW **28.450 B/s** hızına ulaşırken, CPU dizilerine dönüşüm yapan `PFMemoryOptimizer` köprü trafiği nedeniyle **1.268,2 B/s** hızında kalmaktadır.

---

## 5. 8 Saatlik Ön Eğitim Çalıştırma Kılavuzu

Oturumun sistem uykuya dalmadan çalıştırılması için gerekli komut ([SEKIZ_SAATLIK_ON_EGITIM_KILAVUZU.md](../../Docs/tr/SEKIZ_SAATLIK_ON_EGITIM_KILAVUZU.md)):
```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --model pfrt10m_parallel_single \
  --duration 28800 \
  --dataset Datasets/genuine_corpus_10mb.txt \
  --checkpoint-frequency 2000 \
  --checkpoint-dir Checkpoints/pfrt_8hour_session
```
