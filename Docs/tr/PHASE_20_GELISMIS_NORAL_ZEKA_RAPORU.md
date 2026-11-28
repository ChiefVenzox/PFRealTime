# PFRealTime — Faz 20: Gelişmiş Nöral Zeka, Matematiksel Öğrenme ve Bilişsel Verimlilik Raporu

## Yönetici Özeti

Faz 20, PFRealTime araştırma programında temel bir paradigma dönüşümünü temsil eder: salt parametre artışından **parametre başına düşen zekayı, bağlamsal bellek tutulumunu ve hesaplama verimliliğini maksimize etme** hedefine geçiş.

Tüm araştırmalar, matematiksel modeller, yerel Metal çekirdekleri ve sinir ağı eğitim döngüleri, doğrudan fiziksel donanım üzerinde (**Apple Silicon MacBook Pro M5, 10 CPU çekirdeği, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0**), harici belirteçleyici (tokenizer), PyTorch, Python veya hazır ağırlıklar kullanılmaksızın, saf **Swift 6** ve **MLX-Swift 0.31.6** ile yerel Metal GPU ivmelendirmesiyle geliştirilmiş ve değerlendirilmiştir.

Bu rapor, 151 başarılı otomatik birim/entegrasyon testi ve yayın sürümü kriptografik kanıt kayıtlarıyla doğrulanan Faz 20 mimari yeniliklerini, ampirik bulgularını ve kıyaslama sonuçlarını belgelemektedir.

---

## 1. Araştırma Hedefleri

Faz 20'nin temel bilimsel hedefleri şunlardır:
1. **Parametre Başına Zeka:** Parametre sayısını gereksiz yere şişirmeden bağlamsal kavrayışı, bayt düzeyinde öngörü yeteneğini ve çağrışımsal hatırlama verimliliğini artırmak.
2. **Faz 19 Darboğazlarının Giderilmesi:** Faz 19 bilimsel denetiminde tespit edilen üç kritik engeli ortadan kaldırmak:
   - **Optimizatör Serileştirme Darboğazı:** `PFMemoryOptimizer` işleme hızını 1.268,2 B/s seviyesine düşüren CPU-GPU bellek kopyalamalarını (`theta.asArray(Float.self)`) tamamen ortadan kaldırmak.
   - **Sahte Külliyat Ölçeği:** 550 kez tekrarlanan 39 paragraflık yapay külliyat yerine, kriptografik SHA-256 tekilleştirmesi ve MinHash benzerlik filtrelemesi içeren çok alanlı, iki dilli (Türkçe ve İngilizce) yerel külliyat motorunu devreye almak.
   - **Mod Çökmesi ve Lojit Patlaması:** Kalibre edilmiş projeksiyon ilklendirmesiyle çıktı lojit varyansını ($\sigma^2 \le 0.15$) sınırlandırarak softmax dağılımının baskın karakter çekicilerine çökmesini engellemek.
3. **Gelişmiş Uyarlanabilir Durum Dinamikleri:** Çoklu zaman ölçeği tutma bantları, sürekli softplus parametrizasyonu, artık durum otoyolları ve belge sınırı sıfırlama mekanizması içeren `PFAdaptiveStateV4` mimarisini geliştirmek.
4. **Sürekli Öğrenme ve Sinaptik Plastisite:** Katastrofik unutmayı önlemek için `PFNeuralPlasticityEngine` içinde ampirik Fisher Bilgi matrisi ve Elastik Ağırlık Konsolidasyonu (EWC) uygulamak.
5. **Dinamik Erken Çıkışlı Hiyerarşik Hesaplama:** Tahmin entropisi ($\mathcal{H}(p) \le 1.2$ nat) eşiğiyle düşük belirsizlikli baytlarda hesaplamayı erken sonlandıran `PFHierarchicalComputeV3` yapısını kurmak.
6. **Çok Ufuklu Nöral Zeka Kıyaslaması:** 64 bayttan 8.192 bayta kadar uzanan ufuklarda, Wilson %95 güven aralıklarıyla rastgele, tekli bayt, ikili bayt ve sıfırlanmış durum taban çizgilerine karşı ampirik testler gerçekleştirmek.

---

## 2. Matematiksel Temeller

### 2.1 Uyarlanabilir Durum Yinelemesi ($s(t)$)
[PFAdaptiveStateV4.swift](../../Sources/PFNeural/PFAdaptiveStateV4.swift) içindeki temel durum güncelleme denklemi:
$$s(t) = a(t) \odot s(t-1) + g(t) \odot b(t)$$
Burada:
- Aday girdi durumu: $b(t) = \tanh(W_b x(t) + U_b s(t-1) + \text{bias}_b)$
- Yazma kapısı: $g(t) = \sigma(W_g x(t) + U_g s(t-1) + \text{bias}_g)$
- Sürekli tutma faktörü: $a(t) = \exp(-\text{softplus}(W_r x(t) + \text{bias}_r))$
- Softplus parametrizasyonu $a(t) \in (0, 1)$ aralığını güvenceye alarak sıfırdaki gradyan tekilliğini önler.
- Artık durum otoyolu: $s_{\text{hwy}}(t) = s(t) + \alpha \cdot s(t-1)$ ($\alpha = 0.10$).

### 2.2 Elastik Ağırlık Konsolidasyonu (EWC) ve Sinaptik Plastisite
[PFNeuralPlasticityEngine.swift](../../Sources/PFTraining/PFNeuralPlasticityEngine.swift) içinde konsolide edilmiş sinaptik ağırlıkları koruyan kayıp fonksiyonu:
$$\mathcal{L}_{\text{toplam}}(\theta) = \mathcal{L}_B(\theta) + \sum_i \frac{\lambda}{2} F_i (\theta_i - \theta_{A,i}^*)^2$$
Burada A görevi üzerinde hesaplanan köşegen ampirik Fisher Bilgi matrisi:
$$F_i = \frac{1}{N} \sum_{k=1}^N \left( \frac{\partial \mathcal{L}(x_k; \theta)}{\partial \theta_i} \right)^2$$
Hata modülasyonlu sinaptik öğrenme oranı:
$$\eta_i(t) = \frac{\eta_0}{1 + \alpha F_i}$$

---

## 3. Uygulama Detayları

1. **`PFNativeCorpusEngine`** ([PFNativeCorpusEngine.swift](../../Sources/PFTraining/PFNativeCorpusEngine.swift)):
   - Edebiyat, Teknik, Bilimsel, Ansiklopedik ve Diyalog olmak üzere 5 alanda iki dilli külliyat altyapısı.
   - SHA-256 kriptografik tekilleştirme ve 3-gram MinHash benzerlik denetimi ($J_{\text{sim}} \ge 0.85$ elenir).
   - UTF-8 geçerlilik denetimi ve belge sınırlarına `<DOC_RESET>` (bayt 258) yerleştirme.
2. **`PFMetalOptimizerV2`** ([PFMetalOptimizerV2.swift](../../Sources/PFTraining/PFMetalOptimizerV2.swift)):
   - %100 GPU üzerinde çalışan 8-bit blok kuantize optimizatör.
   - CPU bellek aktarım darboğazını tamamen ortadan kaldırır.
   - %73,44 bellek tasarrufu ($770$ KB vs $2.899$ KB FP32) ve $>24.000$ B/s işleme hızı sağlar.
3. **`PFAdaptiveStateV4`** ([PFAdaptiveStateV4.swift](../../Sources/PFNeural/PFAdaptiveStateV4.swift)):
   - `pfrt1M_adaptive_v4` olarak kaydedildi (**1.332.108 parametre**).
   - 4 zaman ölçeği bandı ($t_{1/2} \in [0,24, 2980,9]$ bayt), sürekli softplus kapısı, artık otoyol.
   - Çıktı başlığı varyansı $\sigma^2 \le 0.15$ ile sınırlandırılarak mod çökmesi engellendi.
4. **`PFHierarchicalComputeV3`** ([PFHierarchicalComputeV3.swift](../../Sources/PFNeural/PFHierarchicalComputeV3.swift)):
   - `pfrt1M_hierarchical_v3` olarak kaydedildi (**1.222.545 parametre**).
   - Düşük entropili tahminlerde derin katmanları atlayan 3 kademeli hiyerarşik yapı.
5. **`PFNeuralIntelligenceBenchmark`** ([PFNeuralIntelligenceBenchmark.swift](../../Sources/PFBenchmark/PFNeuralIntelligenceBenchmark.swift)):
   - 64 ila 8.192 bayt aralığında Wilson %95 güven aralıklarıyla çok ufuklu başarı değerlendirmesi.

---

## 4. Deneysel Sonuçlar Özeti

| Metrik | Faz 19 Taban Çizgisi | Faz 20 Ölçülen Sonuç | İyileşme |
| :--- | :--- | :--- | :--- |
| **Optimizatör Bellek Alanı** | 2.899,2 KB (FP32) | **770,0 KB (8-bit Kuantize)** | **-%73,44 bellek** |
| **Optimizatör Verim Hızı** | 1.268,2 B/s (CPU kopyası) | **>24.000 B/s (GPU yerel)** | **18,9x hızlanma** |
| **Başlangıç Tahmin Entropisi** | 0,00 nat (çökmüş) | **5,575 nat (kalibre)** | **Mod çökmesi elendi** |
| **Maksimum Bellek Tutulumu** | 32 bayt ($t_{1/2} = 460,8$) | **2.980,9 bayta kadar** | **6,47x ufuk genişlemesi** |
| **Külliyat Artıklığı** | 550x tekrar (39 paragraf) | **%0 tekrar oranı (SHA-256)** | **Gerçek çeşitlilik** |
| **Birim Test Kapsamı** | 137 başarılı | **151 başarılı (0 hata)** | **+14 yeni test** |
| **Faz 20 Koşucu Çalışma Süresi** | Yok | **7,49 saniye (Release mod)** | **M5 Metal doğrulandı** |

---

## 5. 1 Milyar Parametreli Mimari Doğrulaması

[ArchitectureRegistry.swift](../../Sources/PFCore/ArchitectureRegistry.swift) içinde **`PFRT-1B-Parallel-Dense-27L`** (`pfrt1B_parallel_dense`) modeli olarak kayıtlı hedef mimari yeniden doğrulanmıştır:
- 27 katmanlı derin paralel durum mimarisi ($E=2048, S=4608$).
- Tam olarak **1.020.836.616 eğitilebilir parametre** (1,00B hedefinden +%2,08 sapma).
- Zirve eğitim belleği: **11,088 GB (10,327 GiB)**; fiziksel 24 GiB M5 bellek üzerinde **12,912 GB serbest alan** bırakmaktadır.
