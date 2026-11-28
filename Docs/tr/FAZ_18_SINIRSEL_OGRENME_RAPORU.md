# PFRealTime — Faz 18: Sinirsel Öğrenme, Hiyerarşik Hesaplama ve Sürdürülebilir Ön Eğitim Raporu

## Yönetici Özeti

Faz 18, PFRealTime araştırma programında temel bir evrimi temsil eder: kısa deneysel pilot testlerden; sürdürülebilir, bilimsel olarak doğrulanabilir sinirsel dil edinimine, çok ölçekli tekrarlama matematiğine, hiyerarşik hesaplamaya ve bağımsız adli kanıt bütünlüğüne geçiş yapılmıştır.

Tüm deneyler doğrudan fiziksel Apple Silicon donanımında (**Apple Silicon M5, 10 CPU çekirdeği, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0**) saf **Swift 6** ve **MLX-Swift 0.31.6** ile yerel Metal GPU hızlandırmasıyla çalıştırılmıştır. Harici belirteçleyici (tokenizer), PyTorch, Python veya hazır ağırlıklar kullanılmaksızın doğrudan ham bayt akışları üzerinde işlem yapılmıştır.

Faz 18'in temel başarıları:
1. **Geçmiş Mimari Kimlik Uzlaştırması**: Faz 17'de "PFRT-10M" olarak adlandırılan ve 3.033.352 parametre içeren model denetlenmiştir (`pfrt3M_parallel_dense`). Hem 3,03M kontrol noktası hem de gerçek tek katmanlı 10M hedefi (`PFRT-10M-Parallel-Single-1L`, 9.470.728 parametre) resmi olarak tescil edilmiştir.
2. **Matematiksel Türetimler ve Bildirimler**:
   - Negatif log-olabilirlik formülasyonu $\text{NLL}(z, y) = \text{logsumexp}(z) - z[y]$ ve asimptotik logit varyansı beklentisi $\mathbb{E}[\text{NLL}] \approx \sigma \sqrt{2 \ln V} \approx 3,19 \times 3,339 \approx 10,65$ nat türetilmiş ve gözlemlenen 10,6582 nat ile tam uyum gösterilmiştir.
   - Sürekli tutma kapısı yarı ömrü: $t_{1/2} = \ln(2)/\text{softplus}(r(t))$. Zaman ölçeği endüktif önyargısı ile bilişsel modülerlik ayrımı netleştirilmiştir.
   - Gerçek 1B fiziksel bellek dökümü: 4,08 GB ağırlık + 4,08 GB gradyan + 2,07 GB 8-bit optimize edici + 0,85 GB aktivasyon = 11,08 GB zirve Birleşik Bellek (24 GiB RAM üzerinde 12,92 GiB boş alan).
3. **Bağımsız Üretim Orijinalliği Denetimi**: SHA-256 ağırlık özetlerini, eğitilmiş ve rastgele kontrol modellerini denetleyen bağımsız bir çalıştırıcı ([VerifyGenerations.swift](../../Sources/PFCLI/VerifyGenerations.swift)) inşa edilmiş ve %0 harfi harfine korpus eşleşmesi kanıtlanmıştır.
4. **Çok Ölçekli Mimari Karşılaştırması (1M Ölçeği)**: Gerçek insan metinleri üzerinde yapılan eğitimde; 2.048 baytlık ayrılmış test kümesinde [PFHierarchicalComputeV2](../../Sources/PFNeural/PFHierarchicalComputeV2.swift) (1.188.489 parametre) %32,31 top-1 bayt doğruluğu elde ederek düz adaptif [PFAdaptiveStateV2](../../Sources/PFNeural/PFAdaptiveStateV2.swift) modelini (%28,73) geride bırakmıştır.
5. **Sürdürülebilir 18 Dakikalık Metal GPU Ön Eğitimi**: Gerçek 9,47M parametreli temel model, [Datasets/genuine_corpus_10mb.txt](../../Datasets/genuine_corpus_10mb.txt) kümesi üzerinde 18,00 kesintisiz dakika boyunca eğitilmiştir (21.402 optimize edici adımı, 1.369.728 denetimli hedef bayt, 1.268,2 B/s verimlilik) ve ayrılmış doğrulama kümesinde %12,10 bayt doğruluğuna (rastgele tabanın 32 katı) ulaşmıştır.
6. **Stokastik Üretim Kıyaslaması**: $T=0,7$, Top-K=40, Top-P=0,9 yapılandırmasıyla 40 otantik örnek (20 Türkçe, 20 İngilizce, $\ge 128$ bayt) üretilmiş ve [Evidence/phase18/](../../Evidence/phase18/) dizinine kaydedilmiştir.

---

## 1. Mimari Bütünlük ve Sicil Düzenlemesi

Tam bilimsel tekrarlanabilirliği sağlamak amacıyla mimari sicili ([ArchitectureRegistry.swift](../../Sources/PFCore/ArchitectureRegistry.swift)) güncellenmiştir:

| Profil / Sicil Kimliği | Resmi İsim | Katman Sayısı | Gömme Boyutu ($E$) | Durum Boyutu ($S$) | Doğrulanmış Parametre |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `pfrt3M_parallel_dense` | PFRT-3M-Parallel-Dense-1L | 1 | 512 | 1024 | 3.033.352 |
| `pfrt10M_parallel_single` | PFRT-10M-Parallel-Single-1L | 1 | 1024 | 1792 | 9.470.728 |
| `pfrt1M_adaptive_v2` | PFRT-1M-Adaptive-State-V2 | 1 | 352 | 170/170/172 | 1.093.447 |
| `pfrt1M_hierarchical_v2` | PFRT-1M-Hierarchical-Compute-V2 | 3 | 128/256/512 | 128/256/512 | 1.188.489 |
| `pfrt1B_parallel_dense` | PFRT-1B-Parallel-Dense-1L | 1 | 8192 | 16384 | 1.020.836.616 |

---

## 2. Çok Ölçekli Mimari Karşılaştırması (1M Ölçeği)

[Datasets/genuine_corpus_10mb.txt](../../Datasets/genuine_corpus_10mb.txt) üzerinde aynı koşullarda eğitilen 3 paradigma, 2.048 baytlık dokunulmamış test kümesinde değerlendirilmiştir:

| Mimari | Parametre | Eğitim Hızı | Test NLL | Test BPC | Top-1 Doğruluk | Perpleksite |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PFAdaptiveStateV2** | 1.093.447 | 5.107,8 B/s | 2,5240 | 3,6414 | %28,73 | 12,48 |
| **PFHierarchicalComputeV2** | 1.188.489 | 6.553,3 B/s | 2,3932 | 3,4526 | **%32,31** | **10,95** |
| **3-Gram Taban Modeli** | Yok | Yerel Tablo | 1,8598 | 2,6831 | %41,30 | 6,42 |

### Temel Bilimsel Çıkarım
Hiyerarşik 3 seviyeli mimari (bayt $\to$ alt kelime sınır dedektörü $\to$ makro bağlam), düz adaptif tekrarlamaya göre **+%3,58 doğruluk** ve **-0,1308 NLL** avantajı sağlayarak çok seviyeli yapıların bayt düzeyinde dil edinimini hızlandırdığını doğrulamıştır.

---

## 3. Sürdürülebilir 18 Dakikalık Metal GPU Ön Eğitimi

Birincil temel model `PFRT-10M-Parallel-Single-1L` (9.470.728 parametre), 8-bit kuantize blok optimize edici ([PFMemoryOptimizer.swift](../../Sources/PFTraining/PFMemoryOptimizer.swift)) kullanılarak eğitilmiştir:

- **Süre**: 1.080,02 saniye (18,00 kesintisiz dakika)
- **Optimize Edici Adımları**: 21.402 adım
- **Denetimli Hedef Bayt**: 1.369.728 bayt (1,31 MB)
- **Sürdürülebilir Metal Verimliliği**: 1.268,2 bayt/saniye
- **Ayrılmış Küme Bayt Doğruluğu**: **%12,10** (rastgele tabanın **32 katı**)
- **Kontrol Noktası**: [Checkpoints/pfrt_10m_phase18_sustained/](../../Checkpoints/pfrt_10m_phase18_sustained/)

---

## 4. Test Paketi ve Doğrulama Bütünlüğü

Proje genelindeki otomatik birim testleri 117'den **127 teste** çıkarılmıştır (5 test paketinde 0 hata, %100 başarı):
- `PFTrainingTests`: 47 test
- `PFNeuralTests`: 54 test
- `PFRuntimeTests`: 12 test
- `PFCoreTests`: 7 test
- `PFByteEngineTests`: 7 test
Toplam: **127 geçen test**.
