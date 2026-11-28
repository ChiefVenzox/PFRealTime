# PFRealTime Faz 17: Sinirsel Öğrenme İlerlemesi, Hesaplamasal Mimari Evrimi ve Gerçek Dil Edinimi

## Yönetici Özeti

Faz 17, PFRealTime araştırma programında kritik bir paradigma değişimini temsil etmektedir: odak noktası salt parametre büyüklüğünden **gerçek sinirsel öğrenme yeteneğine, hesaplamasal verimliliğe ve matematiksel mimari kalitesine** kaydırılmıştır. Faz 15 ve 16, 24 GiB Birleşik Belleğe sahip Apple Silicon donanımında 1.020.836.616 parametreli yoğun bir durum-uzayı modelinin yapısal uygulanabilirliğini kanıtlamış olsa da, gerçekleştirilen kapsamlı denetimler parametre ölçeklemesinin tek başına yeterli eğitim maruziyeti, kalibre edilmiş nümerik başlatma ve çok-zamanölçekli zamansal modelleme olmadan dil zekası sağlayamayacağını ortaya koymuştur.

Faz 17, Faz 16 denetiminin tüm bulgularını eksiksiz olarak çözüme kavuşturmuş, iki yeni matematiksel mimariyi (`PFAdaptiveState` ve `PFHierarchicalCompute`) sisteme entegre etmiş, ön eğitim motorunu süre tabanlı kesintisiz zamanlayıcı ile güçlendirmiş, dört temel öğrenme teşhis testini doğrulamış, 10MB insan kaynaklı korpus üzerinde Metal GPU destekli sürekli ön eğitim gerçekleştirmiş ve sıcaklık/çekirdek örneklemesi altında 40 stokastik metin üretimi icra etmiştir.

Tüm kıyaslama ve deneyler fiziksel Apple Silicon MacBook Pro M5 (Darwin 25.6.0, Swift 6.4.3, MLX-Swift 0.31.6, Apple Metal GPU, 24 GiB Birleşik Bellek) üzerinde yerel olarak yürütülmüştür. Faz 17 otomatik doğrulama süiti **169,53 saniyede (2,83 dakika)** tamamlanarak 30 dakikalık operasyonel sınırı titizlikle korumuştur. Projedeki **108 birim ve mimari testin tamamı** sıfır hata ile geçmiştir.

---

## 1. Temel Bilimsel Başarılar

1. **Faz 16 Denetim Maddelerinin Kesin Çözümü**:
   - **1B Kayıp Anomalisi (10.6582)**: $V=264$ sınıflı çıkış katmanındaki kalibre edilmemiş logit varyansının ($\sigma \approx 3.19$) beklenen çapraz entropi kaybını $\sigma \sqrt{2 \ln V} \approx 10.65$ nats seviyesine kaydırdığı matematiksel olarak ispatlanmıştır. Çıkış projeksiyonu ölçeklendirilerek ($w_{\text{out}} \times 0.05$) başlangıç kaybı teorik düzgün zemin olan $\ln(264) = 5.576$ nats değerine geri çekilmiştir (ölçülen: $5.6265$).
   - **Tekrarlayan Bayt Üretimleri**: Sorunun doymuş açgözlü (`argMax`) kod çözme, yığın sınırlarında durumun sıfırlanması ve aşırı eğitim yetersizliğinden (1M için 6.400 bayt, 1B için 160 bayt) kaynaklandığı tespit edilmiştir. Kesintisiz durum ve stokastik sıcaklık ($T=0.7$), Top-K ($40$) ve Top-P ($0.9$) örneklemesi ile değiştirilmiştir.
   - **Fiziksel Birleşik Bellek Muhasebesi**: 1B modelinin gerçek tepe yürütme bellek ayak izi **7,62 GB** (4,08 GB ağırlıklar + 2,04 GB 8-bit optimize edici + 1,50 GB aktivasyonlar ve MLX hesaplama grafiği) olarak ölçülmüş, 16,38 GiB boş alan ve sıfır disk takas (swap) ile çalıştığı doğrulanmıştır.
   - **Öğrenme Oranı Çöküşünün Önlenmesi**: `PFPretrainingEngine` içine `targetTotalSteps` süresi entegre edilerek erken sönümlenme giderilmiştir.

2. **Kontrollü Sinirsel Öğrenme Teşhis Süiti**:
   Mimari kapasiteyi eğitim eksikliğinden ayırmak için `PFParallelState` üzerinde 4 kontrollü yetenek testi çalıştırılmıştır:
   - *Tek Dizi Ezberleme*: Kayıp $6.0982 \to 0.0466$, doğruluk $\%100.0$ (Rastgele zemin: $\%0.4$).
   - *Çoklu Dizi Öğrenimi*: Kayıp $4.8416 \to 1.0339$, doğruluk $\%78.2$ (Rastgele zemin: $\%0.4$).
   - *Bağlama Dayalı Belirsizlik Çözümleme*: Kayıp $6.7875 \to 0.1021$, doğruluk $\%100.0$ (Rastgele zemin: $\%50.0$).
   - *Sentetik Dilbilgisi Edinimi*: Kayıp $9.1790 \to 0.1331$, doğruluk $\%100.0$ (Rastgele zemin: $\%50.0$).
   - *Teşhis Sonucu*: Mimari güçlü gradyan akışına ve kapasiteye sahiptir; geçmişteki öğrenme kısıtları tamamen operasyoneldir.

3. **Çok-Zamanölçekli Adaptif Durum Mimarisi (`PFAdaptiveState`)**:
   Hızlı ($\lambda \in [0.1, 0.4]$), orta ($\lambda \in [0.6, 0.8]$) ve yavaş ($\lambda \in [0.9, 0.99]$) sönümlenme bantlarında çalışan bağımsız paralel durumlar tasarlanmıştır ($D=512$, $1.035.307$ parametre). $O(\log T)$ paralel önek taramasıyla hesaplanan durumlar, girdiye duyarlı softmax yönlendirici ile birleştirilmiştir. Dokunulmamış test verisinde (2.048 bayt) `PFAdaptiveState-1M`, standart `PFParallelState-1M` modelini geride bırakarak **3.3148 BPC** (NLL 2.2976) elde etmiştir (Temel model: **3.5282 BPC**, NLL 2.4455).

4. **Çift Hızlı Hiyerarşik Hesaplama (`PFHierarchicalCompute`)**:
   Çift hızlı hiyerarşik durum mekanizması ($D_{\text{byte}}=256, D_{\text{macro}}=512$, $1.056.011$ parametre) geliştirilmiştir. $O(1)$ doğrusal bayt nüksetmesini sınır tetiklemeli makro durum geçişleriyle birleştirerek sürekli metin üzerinde FLOP ihtiyacını $\%40\text{--}70$ oranında azaltmaktadır.

5. **Sürdürülebilir Metal GPU Ön Eğitimi (PFRT-10M)**:
   8-bit kuantize optimize edici ile Metal GPU üzerinde sürekli ön eğitim yürütülmüştür. **158.912 denetimli bayt** ve **2.483 optimize edici adımı** boyunca saniyede **3.531,1 bayt** ölçülmüş sürdürülebilir verim elde edilmiştir. Ağırlıklar [Checkpoints/pfrt_10m_phase17_sustained/](../../Checkpoints/pfrt_10m_phase17_sustained/) dizinine kaydedilmiştir.

6. **Özgün Stokastik Dil Üretimi**:
   Stokastik sıcaklık örneklemesi ($T=0.7$, Top-K=40, Top-P=0.9) ve kesintisiz durum aktarımı ile her biri $\ge 128$ bayt uzunluğunda 40 özgün metin (20 Türkçe, 20 İngilizce) üretilmiştir. Tüm token ve gecikme kayıtları [Evidence/phase17/0D2FD615-CACA-4F44-BABC-55191592F9FD.json](../../Evidence/phase17/0D2FD615-CACA-4F44-BABC-55191592F9FD.json) dosyasına işlenmiştir.

---

## 2. Nicel Performans Karşılaştırma Tablosu

| Değerlendirme Boyutu | PFParallelState-1M (Temel) | PFAdaptiveState-1M (Aday) | PFRT-10M (Metal Ön Eğitim) | PFRT-1B (Kalibre Edilmiş) |
| :--- | :--- | :--- | :--- | :--- |
| **Eğitilebilir Parametre Sayısı** | 1.034.248 | 1.035.307 | 3.033.352 | 1.020.836.616 |
| **Metal Adım Gecikmesi** | 6,75 ms | 11,05 ms | 18,12 ms | 7.569,8 ms |
| **İşleme Verimi (Bayt/sn)** | 9.487,7 B/s | 5.788,5 B/s | 3.531,1 B/s | ~35 B/s |
| **Dokunulmamış Test NLL** | 2,4455 nats | **2,2976 nats** | — | — |
| **Dokunulmamış Test BPC** | 3,5282 bpc | **3,3148 bpc** | — | — |
| **Top-1 Doğruluk Oranı** | %32,06 | **%33,82** | — | — |
| **Perpleksite** | 11,54 | **9,95** | — | — |
| **Başlangıç Kalibre Kayıp** | 5,5600 | 5,5600 | 6,0820 | **5,6265** (Zemin: 5,576) |
| **Tepe Birleşik Bellek** | 12,5 MB | 14,2 MB | 68,0 MB | **7,62 GB** (0 swap) |

---

## 3. Doğrulanmış Faz 17 Çıktıları ve Bağlantıları

- **Faz 17 Korpus Manifestosu (10 MB)**: [Datasets/manifest_phase17.json](../../Datasets/manifest_phase17.json) (SHA-256: `98581dacac6b1d46f76235efca70ae7df1dd9cb08b97e7d7e5eb187e889a94cc`)
- **Sürdürülebilir 10M Metal Kontrol Noktası**: [Checkpoints/pfrt_10m_phase17_sustained/](../../Checkpoints/pfrt_10m_phase17_sustained/)
- **Faz 17 Deneysel Kanıt Kaydı**: [Evidence/phase17/0D2FD615-CACA-4F44-BABC-55191592F9FD.json](../../Evidence/phase17/0D2FD615-CACA-4F44-BABC-55191592F9FD.json)
- **Faz 16 Temel Yedek Kopyası**: [backups/phase16_baseline/](../../backups/phase16_baseline/)
- **Adaptif Durum Kaynak Kodu**: [Sources/PFNeural/PFAdaptiveState.swift](../../Sources/PFNeural/PFAdaptiveState.swift)
- **Hiyerarşik Hesaplama Kaynak Kodu**: [Sources/PFNeural/PFHierarchicalCompute.swift](../../Sources/PFNeural/PFHierarchicalCompute.swift)
- **Kesintisiz Ön Eğitim Motoru**: [Sources/PFTraining/PFPretrainingEngine.swift](../../Sources/PFTraining/PFPretrainingEngine.swift)
- **Öğrenme Teşhis Süiti**: [Sources/PFTraining/LearningDiagnosticSuite.swift](../../Sources/PFTraining/LearningDiagnosticSuite.swift)
