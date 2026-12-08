# Faz 28 sonrası gelişim: depo öğrenimi ve çalışma zamanı entegrasyonu

**Tarih:** 9 Aralık 2026

**Kapsam:** `structural-integrations` dalındaki `5b08e8a` ve `7b00078` değişiklikleri

**Önceki karar:** [Faz 28 ana raporu](PHASE_28_DELTA_UNIFIED_INTELLIGENCE_REPORT.md) ve [28A-R1 denetimi](PHASE_28A_R1_NUMERICAL_STABILITY_AND_SEMANTIC_RECOVERY.md) geçerlidir; Faz 29 başlatılmadı.

## Yönetici özeti

Son geliştirme iki farklı sorunu ele aldı. İlkinde SwiftCryptEngine ve SwiftState depolarındaki belgelenmiş Swift API'lerinden küçük, kaynak bağlantılı bir soru-cevap derlemi üretildi ve Faz 28'in V3 eğitim karışımına kontrollü biçimde eklendi. İkincisinde aynı depolar **çalışan sistemin yapısında** kullanıldı: SwiftState eğitim işinin durumunu, SwiftCryptEngine SHA-256 ise yazılmış kontrol noktasının bütünlüğünü denetliyor.

Öğrenim denemesi, ayrılmış depo soru-cevaplarında öğretmen zorlamalı NLL değerini **1,8980 → 1,5205** düşürdü; buna karşın açgözlü açık yanıtların tam eşleşmesi eğitimde **0/64**, doğrulamada **0/25** kaldı. Daha yoğun depo eğitimi NLL'yi daha da düşürdü fakat genel doğrulama NLL'sini kötüleştirdi. Bu ölçümler yeni bir programlama veya sohbet yeteneği kanıtlamıyor. Çalışma zamanı entegrasyonu modelin bilgi düzeyini değiştirmedi; süreç izleme ve bozuk ağırlıkları reddetme davranışını ekledi. [Öğrenim pilotunun ölçüm kaydı](../../Evidence/public/REPOSITORY_QA_LEARNING_PILOT.json) ile [kontrol katmanı açıklaması](../../Integrations/PFControlPlane/README.md) iki gelişmenin ayrı kanıtlarıdır.

## 1. Önceki Faz 28 çizgisinden buraya nasıl gelindi?

Ana Faz 28 çalışması, `10.130.713` parametreli V3 Delta Kuralı adayını, iki dilli olgusal derlemi ve Metal eğitim yolunu birleştirdi. Bağlamsal değerlendirmede ilerleme görülse de genel dil koruma kapısı geçilemediğinden V3 otomatik olarak üretim temeli yapılmadı. Daha sonra 28A-R1, TF32 kaynaklı tam dizi/tek adım sayısal farkını giderdi; sayısal kapılar geçti, fakat kilitli semantik kabul **FAIL** kaldı. Bu rapordaki depo denemesi, 28A-R1'de incelenen V2 semantik kollarının devamı değildir: **V3 adım 176.882** kontrol noktasından başlayan ayrı bir pilottur. Bu nedenle iki deneyin ölçüleri aynı kabul sonucu gibi birleştirilmemelidir.

| Aşama | Geliştirme | Sonuç |
| --- | --- | --- |
| Faz 28 | V3 Delta Kuralı mimarisi ve olgusal eğitim | Araştırma adayı; genel dil koruma kapısı açık kaldı |
| 28A-R1 | Hassas Metal yürütme ve semantik tekrar deneyi | Sayısal doğruluk geçti; kilitli semantik kabul başarısız |
| Depo öğrenimi | İki kaynak depodan soru-cevap verisi ve V3 karışım örneklemesi | Depo NLL'si düştü; açık yanıt doğruluğu artmadı |
| Çalışma zamanı | SwiftState kontrol deposu, SwiftCryptEngine SHA-256, V3 yükleme denetimi | Eğitim akışı ve kontrol noktası bütünlüğü doğrulandı |

## 2. Kaynak depoların öğrenim yoluna eklenmesi

[Derlem manifesti](../../Datasets/repository_qa/manifest.json), SwiftCryptEngine'in `7c050df` revizyonundan **69**, SwiftState'in `54de81b` revizyonundan **28** kısa soru-cevap kaydı içerir: toplam **97** kayıt; **64 eğitim / 25 doğrulama / 8 test**. Her kayıtta sabit kaynak URL'si, MIT lisansı, simge kimliği ve içerik özeti vardır. Eğitim ile ayrılmış bölümler aynı depo-simge çiftini paylaşmaz. Bu veri tam kaynak kodun modele yüklenmesi değildir; belgelenmiş tür ve yöntemlerin kısa açıklamalarıdır. [Doğrulayıcı](../../Scripts/verify_repository_qa.py) indeksin SHA-256 özetini, kayıt sayısını, kaynak kimliklerini ve bölüm ayrımını denetler.

V3 eğitim komutuna `--repo-qa-index` ve `--repo-qa-share` seçenekleri eklendi. İndeks yüklenirken SHA-256 eşleşmesi, benzersiz kayıt kimliği ve bölümler arası simge sızıntısı kontrol edilir. [Örnekleyici](../../Sources/PFTraining/PFPhase28MigrationMultiObjectiveAndCurriculum.swift), depo soru-cevaplarını olgusal soru-cevap satırlarının belirlenen payında kullanır ve iki kaynak depoyu ayrı havuzlardan seçer. Genel dil tekrarı, diyalog ve bağlamsal görevler karışımda kalır. Eğitim ve doğrulama NLL'si [CLI](../../Sources/PFCLI/Phase21SustainedTrainingCLI.swift) tarafından ayrıca raporlanır.

### Ölçülen sonuçlar

NLL daha düşük olduğunda modelin **verilmiş doğru yanıtı puanlaması** iyileşir; bu, yanıtı kendi başına doğru üreteceği anlamına gelmez. Aşağıdaki depo NLL değerlendirmesi bölüm başına en çok 24 kaydı öğretmen zorlamasıyla puanlar. Tam eşleşme ise 160 bayta kadar açgözlü üretimde 64 eğitim ve 25 doğrulama sorusunun tümü üzerinden ölçülmüştür. Sayılar [pilot kaydından](../../Evidence/public/REPOSITORY_QA_LEARNING_PILOT.json) alınmıştır.

| V3 durumu | Depo eğitim NLL | Depo doğrulama NLL | Genel doğrulama NLL | Açık yanıt tam eşleşmesi |
| --- | ---: | ---: | ---: | --- |
| Başlangıç, adım 176.882 | 2,0524 | 1,8980 | Ölçüm kaydında yok | Ölçüm kaydında yok |
| Dengeli karışım, +200 adım | 1,9043 | 1,7978 | 1,6574 | Ölçüm kaydında yok |
| Dengeli karışım, toplam +2.200 adım | 1,3929 | **1,5205** | **1,5959** | Eğitim **0/64**, doğrulama **0/25** |
| Odaklı karışım, ayrıca +1.662 adım | 0,7515 | **1,2579** | **1,6329** | Eğitim **0/64**, doğrulama **0/25** |

Dengeli koşuda satır karışımı genel tekrar **%50**, olgusal soru-cevap **%40**, diyalog **%5**, bağlam **%5** idi; depo örnekleri olgusal satırların **%75**'ini oluşturdu. Odaklı koşuda genel tekrar **%25**'e indi, olgusal satırlar **%70**'e ve bunların depo payı **%95**'e çıktı. Son koşu, genel doğrulama NLL'si dengeli kontrol noktasına göre **0,0370** kötüleşince SIGINT ile güvenli biçimde durduruldu. Genel dil açısından tercih edilen araştırma kontrol noktası **adım 179.082** olan yerel `Checkpoints/repository_qa_experiment/best_combined_validation` dizinidir. Ağırlıklar Git'e eklenmedi; bu kontrol noktası üretim modeline yükseltilmedi.

## 3. Depoların çalışma mekanizmasına bağlanması

Öğrenim deneyinden ayrı olarak [PFControlPlane](../../Integrations/PFControlPlane/README.md) adlı Swift paketinde bir kontrol akışı kuruldu:

```text
pfcontrol → pfcli eğitim süreci → Metal/V3 ağırlıkları
     ├─ SwiftState Store → idle / running / verifying / completed / stopped / failed
     └─ SwiftCryptEngine SHA-256 → weights.bin ile metadata özetini karşılaştır
```

`pfcontrol run`, `pfcli` sürecini başlatır, gerçek günlüklerden adımı çıkarır ve durum geçişlerini [SwiftState Store](../../Integrations/PFControlPlane/Sources/PFControlPlane/RunCoordinator.swift) içinde tutar. SIGINT/SIGTERM alt sürece iletilir; eğitim başladıktan sonraki güvenli duruş `stopped` olarak gösterilir. Başarılı bitişte veya güvenli duruşta `<checkpoint-dir>/latest` dizinindeki dosyalar ve `weights.bin` özeti [SwiftCryptEngine tabanlı doğrulayıcı](../../Integrations/PFControlPlane/Sources/PFControlPlane/CheckpointVerifier.swift) tarafından kontrol edilir. Bu özet bozulmayı saptar; kontrol noktasını kimin oluşturduğunu kanıtlamaz.

Ek olarak, [V3 yükleyici](../../Sources/PFNeural/PFUnifiedNeuralArchitectureV3_10M_Delta.swift) artık `metadata.json` içindeki mimari kimliğini ve ağırlık SHA-256 özetini, parametreleri modele aktarmadan **önce** denetler. Böylece değiştirilmiş bir ağırlık dosyası kısmi yüklemeye yol açmadan reddedilir. Bu, `pfcli` doğrudan çağrılsa da V3 yükleme sınırında çalışır; SwiftState süreç takibi ve kayıt sonrası dış doğrulama ise yalnız `pfcontrol` üzerinden başlatılan işlerde devrededir.

Kontrol katmanı ana paketten ayrı derlenir: ana paket Swift 6.0 / macOS 14, kontrol katmanı Swift 6.4 ister. SwiftState sabit Git revizyonlu doğrudan bağımlılıktır. SwiftCryptEngine'in güncel paketi ilan ettiği macOS 14 hedefinde kullanılabilir olmayan `Span` API'si yüzünden derlenmediğinden, yalnız SHA-256 kaynağı MIT lisansıyla [sabit revizyondan alınmış yerel uyumluluk kopyası](../../Integrations/PFControlPlane/Vendor/README.md) olarak kullanıldı. Doğrudan paket bağımlılığına geçiş, kaynak deponun kullanılabilirlik düzeltmesine bağlıdır. Doğrulayıcı tek seferlik özet hesabı nedeniyle **512 MiB** ağırlık dosyası sınırı uygular.

## 4. Yeniden doğrulama ve sınırlar

9 Aralık 2026'da bu rapor için yeniden çalıştırılan kontroller:

- `python3 Scripts/verify_repository_qa.py`: **97 kayıt**, **64/25/8** ayrımı ve indeks bütünlüğü geçti.
- `swift test --package-path Integrations/PFControlPlane --quiet`: **4/4** kontrol katmanı testi geçti; durum geçişi, günlük ayrıştırma, SHA eşleşmesi ve bozulma reddi kapsandı.
- `swift test --filter Phase28ComprehensiveTests/testV3DeltaArchitectureBackboneTransferAndCheckpointRoundTrip --quiet`: seçilen V3 testi **1/1** geçti; değiştirilmiş ağırlık dosyasının reddi de kapsandı.
- `pfcontrol verify-checkpoint` ile yerel V3 adım **176.882** kontrol noktası doğrulandı: **131.695.960** ağırlık baytı, SHA-256 `dac3d207259b74609fc5fe4e626aea4d3336791cfa17459334dd5618ce5d295d`.

Önceki entegrasyon oturumunda iki adımlık gerçek `pfcli` eğitimi `completed` durumunda doğrulandı; ayrı SIGINT denemesi **47. adımda** güvenli kayıt ve özet eşleşmesiyle sonuçlandı. Bunlar süreç akışını gösteren yerel kontrollerdir, model kalitesi kıyaslaması değildir. Tam test takımı bu rapor hazırlanırken yeniden çalıştırılmadı. Tam Faz 26 derlemi ve araştırma ağırlıkları Git indirmesinde bulunmadığından, depo öğrenim koşularının aynısını temiz klonda yalnız bu raporla tekrarlamak mümkün değildir.

## 5. Sonuç ve sonraki geliştirme kararı

Faz 28 sonrası ilerleme **iki alanla sınırlıdır**: kaynak izlenebilirliği olan kontrollü depo verisiyle doğru yanıtın olasılığını iyileştirme ve eğitim/kontrol noktası yaşam döngüsünü daha güvenilir hale getirme. Açık yanıt doğruluğu, bağımsız bağlam kullanımı ve genel dilin korunması için mevcut kanıt üretim kabulünü desteklemiyor. 28A-R1'in semantik **FAIL** kararı değişmedi; Faz 29 kapısı açılmadı.

Sonraki geliştirme, yeni eğitim karışımlarını yalnız NLL ile değil ayrılmış sorularda **açık yanıt doğruluğu** ve genel dil korumasıyla birlikte değerlendirmelidir. Yapısal tarafta SwiftCryptEngine'in macOS kullanılabilirlik düzeltmesi sonrası yerel kaynak kopyası doğrudan paket bağımlılığıyla değiştirilmeli ve Swift 6.4 kontrol katmanı CI içinde sınanmalıdır. Bu raporun konusu olan değişiklikler `structural-integrations` dalındadır; 9 Aralık 2026 itibarıyla `main` dalına birleştirilmemiştir.
