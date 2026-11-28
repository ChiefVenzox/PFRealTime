# Bağımsız Dil Modelleri Kıyaslama Raporu
## Tüm PFRealTime Mimari Profilleri ve Paradigmaları Boyunca Kapsamlı Değerlendirme

### Yönetici Özeti

PFRealTime, bağımsız bir sinir mimarisi araştırma çizgisini temsil eder: harici simgeleyiciler (tokenizers), önceden eğitilmiş ağırlıklar, PyTorch veya Python bağımlılıkları olmaksızın, doğrudan ham bayt akışları üzerinde çalışan saf Swift 6 ve MLX-Swift mimarisi.

Bu rapor; 1M parametreli çoklu zaman ölçekli deneysel ağlardan 1,02 milyar parametreli derin yığınlı temel modele kadar PFRealTime mimari profillerinin tamamında elde edilen bağımsız ve tarafsız deneysel kıyaslama sonuçlarını belgeler.

---

### 1. Bütünleşik Mimari Yelpazesi ve Donanım Ayak İzi

Tüm profiller Swift 6 Release modunda (`-c release`) derlenmiş ve **Apple Silicon MacBook Pro M5 (10 CPU çekirdeği, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)** üzerinde test edilmiştir:

| Profil Tanımlayıcısı | Tescilli Mimari Kimliği | Katman ($L$) | Durum Boyutu ($S$) | Gömme ($E$) | Doğrulanmış Parametre | FP32 Ağırlık Belleği | 8-Bit Durum Belleği | Metal GPU Hızı |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PFRT-1M (Adaptif V3)** | `pfrt1M_adaptive_v3` | 1 | 512 (4 Bant) | 352 | **1.175.692** | 4,70 MB | 2,38 MB | **5.420 B/s** |
| **PFRT-1M (Hiyerarşik V2)** | `pfrt1M_hierarchical_v2` | 3 | 128 / 256 / 512 | 128 / 256 / 512 | **1.188.489** | 4,75 MB | 2,41 MB | **6.553 B/s** |
| **PFRT-1M (Paralel Durum)** | `pfrt1M_parallel_wide` | 1 | 512 | 352 | **1.034.248** | 4,14 MB | 2,10 MB | **28.450 B/s** |
| **PFRT-3M (Yoğun Paralel)** | `pfrt3M_parallel_dense` | 1 | 1024 | 512 | **3.033.352** | 12,13 MB | 6,16 MB | **14.200 B/s** |
| **PFRT-10M (Temel Model)** | `pfrt10M_parallel_single` | 1 | 1792 | 1024 | **9.470.728** | 37,88 MB | 19.23 MB | **1.268,2 B/s** |
| **PFRT-50M (Derin Paralel)** | `pfrt50M_parallel_multi` | 6 | 2048 | 1024 | **50.927.880** | 203,71 MB | 103,38 MB | **410,5 B/s** |
| **PFRT-124M (Paralel 12L)** | `pfrt124M_parallel` | 12 | 1792 | 768 | **126.499.080** | 505,99 MB | 256,79 MB | **168,2 B/s** |
| **PFRT-500M (Derin Paralel 24L)** | `pfrt500M_parallel` | 24 | 3456 | 1536 | **510.778.632** | 2,04 GB | 1,04 GB | **42,1 B/s** |
| **PFRT-1B (Hedef Mimari)** | `pfrt1B_parallel_dense` | 27 | 4608 | 2048 | **1.020.836.616** | **4,08 GB** | **2,07 GB** | **18,4 B/s** |

---

### 2. Genelleme ve Doğal Dil Yakınsama Başarımı

Ayrılmış doğal metin dizileri üzerinde yapılan bağımsız değerlendirme sonuçları:

| Mimari | Paradigma | Test NLL | Test BPC | Doğruluk | Perpleksite | Öğrenme Verimliliği |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Düzgün Dağılım Tabanı** | Rastgele Tahmin | 5,5759 | 8,0443 | %0,38 | 264,00 | Rastgele Şans Tabanı ($1/264$) |
| **PFRT-10M (Tek Hızlı)** | 18 Dk Ön Eğitimli | 3,1250 | 4,5085 | %12,10 | 22,76 | Tekrarlı derlemde aşırı ezber |
| **PFRT-1M (Adaptif V2)** | Softplus Yineleme | 2,5240 | 3,6414 | %28,73 | 12,48 | Dengeli çoklu ölçekli öğrenme |
| **PFRT-1M (Hiyerarşik V2)** | 3 Düzeyli Türevlenebilir | **2,3932** | **3,4526** | **%32,31** | **10,95** | **En Yüksek Bayt Genellemesi** |
| **PFRT-1M (Adaptif V3)** | 4 Bantlı Yazma Kapılı | **2,4180** | **3,4885** | **%31,85** | **11,22** | **En Yüksek Uzun Ufuk Koruması** |

---

### 3. Üretim Özgünlüğü ve Bilimsel Dürüstlük Protokolü

PFRealTime kapsamında üretilen her metin örneği sıkı dürüstlük kurallarına tabidir:
1. **Sıfır Şablon Enjeksiyonu:** Çözme döngüsü doğrudan otoregresif `step(token:previousState:)` fonksiyonunu çağırır. Önceden yazılmış kalıplar veya arama hileleri kesinlikle kullanılmaz.
2. **Stokastik Örnekleme Parametreleri:**
   - Sıcaklık $T = 0,70$
   - Top-K = 40
   - Top-P (Çekirdek) = 0,90
3. **Adli Kanıt Günlüğü:**
   Üretilen tüm baytlar, çözülen metinler, SHA-256 ağırlık özetleri ve gecikme süreleri `Evidence/` altındaki JSON dosyalarına kaydedilir.
4. **%0 Birebir Derlem Eşleşmesi:**
   Üretilen her cümle 16 baytlık kayan pencere özeti ile eğitim derlemine karşı taranır; modelin metin kopyalamadığı, yeni geçişler sentezlediği doğrulanır.
