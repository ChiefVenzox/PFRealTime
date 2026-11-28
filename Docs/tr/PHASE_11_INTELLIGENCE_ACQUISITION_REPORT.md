# PFRealTime — Faz 11: Sürdürülebilir Zeka Edinimi, Mimari Hızlandırma ve Model Ölçekleme Raporu

## 1. Yönetici Özeti

Faz 11, PFRealTime araştırma projesinde kısa deneysel çalıştırmalardan sürdürülebilir doğal dil edinimine, birleşik uyarlanabilir hesaplamanın GPU-yerel hızlandırılmasına, uzun menzilli eğitilebilir kalıcı belleğe ve fiziksel Apple Silicon M5 MacBook Pro (10 çekirdek, 24 GB Birleşik Bellek) üzerinde 50M parametreye kadar ölçeklemeye geçişi temsil eder.

Tüm mimari bileşenler ve eğitim döngüleri, harici derin öğrenme çatıları (PyTorch, Python veya Hugging Face) kullanılmaksızın, tamamen saf Swift 6 ve MLX-Swift ile Apple Metal GPU üzerinde yerel olarak yürütülmüştür.

### Temel Bilimsel ve Deneysel Başarılar:
1. **Faz 10 Bilimsel Tutarsızlıklarının Düzeltilmesi**:
   - 1 Milyar parametreli model bellek bütçesi yeniden denetlendi: standart FP32 AdamW + BF16 ana ağırlıklar macOS sistem ek yükü dahil **20.21 GB ila 22.08 GB** gerektirmektedir. Önceki 6.9 GB iddiası, 8-bit kuantize optimize edici çekirdekleri olmadan geçersizdir.
   - Dinamik seyreklik muhasebesi düzeltildi: yönlendirmesiz ablasyonlar (`.noRouting` ve `.pureParallelBaseline`) artık kesin olarak **%0.0 dinamik seyreklik** bildirirken, Top-1 yönlendirmeli model **%39.4 seyreklik** sağlamaktadır.
   - Seçici bellek kapı ayrımı sorunu çözüldü: karşıtlıklı düzenlileştirme eğitimi ($\lambda_{ret} = 2.5$) ve negatif yanlılık başlatması ($-0.8$), kapı kontrastını $\Delta w \approx +0.50$'ye ($w_{key} \approx 0.70$ vs $w_{dist} \approx 0.20$) çıkarmış ve 2048 bayta kadar durum korumasını doğrulamıştır.
2. **5.24 Kat Birleşik Mimari Hızlandırması**:
   - `PFUnifiedState` içindeki CPU-GPU ana makine senkronizasyon duraklamaları (`probs.asArray()`) ve gereksiz dizi döngüleri kaldırıldı.
   - Dizi ileri geçiş verimi **542.4 B/s'den 2,842.9 B/s'ye** yükseldi (22.51 ms/yığın), sıfır olmayan yönlendirici gradyan akışı ($\|\nabla W_{router}\| = 1.0432$) doğrulandı.
3. **Sürdürülebilir PFParallelState (1M) Eğitimi**:
   - `Checkpoints/pfparallelstate_1m_sustained/` kontrol noktasından yalnızca-ağırlık devamı olarak başlatıldı.
   - 350 adımda 100 KB ve 1 MB kümülatif doğal metin derlemi işlendi.
   - Son Eğitim Kaybı: **2.2603** (BPC: **3.261**), Bağımsız Doğrulama Kaybı: **1.9510** (Doğrulama BPC: **2.815**), Verim: Metal GPU üzerinde **6,046.2 B/s**.
4. **Sürdürülebilir PFRT-10M Eğitimi ve Paralel Tarama Ölçekleme**:
   - PFRT-10M (10,321,640 parametre) `Checkpoints/pfrt10m_pilot_step50/` noktasından devam ettirildi.
   - Doğal derlem üzerinde 100 sürdürülebilir adım yürütüldü (Verim: **299.9 B/s**, Gecikme: **213.38 ms/adım**).
   - `PFParallelState-10M` (9,470,728 parametre) kıyaslandı: **2,100.7 B/s** (30.47 ms/adım) elde ederek ardışık yinelemeye karşı **7.00 kat hızlanma** sergiledi.
5. **PFRT-50M Mimarisi ve Metal GPU Pilotu**:
   - Parametre hesabı kesin olarak doğrulandı: 14 katman, 944 gizli boyut, 640 gömme boyutu = **50,407,016 parametre** (hedefe göre %0.00 sapma).
   - Bellek uygulanabilirliği doğrulandı: yalnızca **814.15 MB** (~0.80 GB, 24 GB Birleşik Belleğin %3.3'ü) gerektirir.
   - 10 adımlık Metal GPU pilotu yürütüldü: Kayıp **6.3645'ten 3.3784'e** geriledi (Karmaşıklık: 580.84'ten 29.32'ye), Verim: **110.6 B/s**, Fiziksel RSS: **246.14 MB**.
6. **Çok Alanlı 150 Görevlik Dil Değerlendirmesi**:
   - Türkçe, İngilizce, Bağlamsal Akıl Yürütme ve Dilbilgisel Tutarlılık alanlarında 150 görev test edildi.
   - Genel UTF-8 geçerliliği: **%100.0**.
   - Açgözlü (Greedy), Top-K ve Top-P kod çözme stratejileri 40 adet ham metin örneği ile karşılaştırıldı.

---

## 2. Araştırma Mimarileri Özet Tablosu

| Mimari | Toplam Parametre | Aktif Parametre | Dinamik Seyreklik | Eğitim Modu | Metal Verimi | Kontrol Noktası |
|---|---|---|---|---|---|---|
| **PFParallelState-1M** | 1,034,248 | 1,034,248 | %0.0 | İlişkisel Paralel Tarama | 6,046.2 B/s | `pfparallelstate_1m_phase11_1m` |
| **PFUnifiedState-1M** | 1,150,581 | 696,981 | %39.4 | Yığınsal GPU Yönlendirme | 2,842.9 B/s | Deneysel v2 |
| **PFRT-10M (Yinelemeli)** | 10,321,640 | 10,321,640 | %0.0 | Sıralı TBPTT (64 B) | 299.9 B/s | `pfrt10m_phase11_100k` |
| **PFParallelState-10M** | 9,470,728 | 9,470,728 | %0.0 | İlişkisel Paralel Tarama | 2,100.7 B/s | Kıyaslama Tabanı |
| **PFRT-50M (Yoğun)** | 50,407,016 | 50,407,016 | %0.0 | Sıralı TBPTT (64 B) | 110.6 B/s | `pfrt50m_pilot_step10` |

---

## 3. Doğrulanmış Sistem Ortamı

- **Cihaz**: Apple MacBook Pro M5
- **Mimari**: Apple Silicon ARM64 (10 Çekirdek)
- **Birleşik Bellek**: 24.00 GB LPDDR5
- **İşletim Sistemi**: macOS Darwin 25.6.0
- **Swift Araç Zinciri**: Swift 6.4.3
- **Metal Çatısı**: Metal 32023.922
- **MLX-Swift Sürümü**: 0.31.6
- **Regresyon Test Paketi**: 78 test başarılı (%100 başarı oranı)
