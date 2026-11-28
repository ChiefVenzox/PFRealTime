# Bilimsel Kanıt ve Deneysel Dürüstlük Raporu

## Yönetici Özeti

Bilimsel dürüstlük, PFRealTime araştırma projesinin en temel ve tavizsiz ilkesidir. Faz 16 kapsamında geçmiş deneysel iddialar üzerinde kapsamlı bir denetim gerçekleştirilmiştir. Bu rapor, Faz 14'e ait tarihsel iddiaların (özellikle EN-10 ile EN-20 arasındaki örneklerin) resmen ve kalıcı olarak geçersiz kılındığını belgeler, değerlendirme verileri ile çıkarım çalışma zamanının mimari ayrımını ortaya koyar ve `Evidence/phase16/` altında konuşlandırılan **Yapılandırılmış Bilimsel Kanıt Çerçevesi**'ni açıklar.

---

## 1. Tarihsel İddiaların Resmen Geçersiz Kılınması (Faz 14: EN-10 - EN-20)

### 1.1 Kök Neden ve İptal Gerekçesi
Geçmiş Faz 14 testleri sırasında, referans yanıtların veya bağlamsal tamamlama dizgilerinin istem dışı olarak değerlendirme döngüsü bağlamında erişilebilir kalmasına yol açan mimari bir sapma meydana gelmiştir. Bu durum karşılaştırma amacıyla tasarlanmış olsa da, EN-10 ile EN-20 arasındaki metin tamamlama örneklerinin özhakikiliğine gölge düşürmüştür.

### 1.2 Geçersizlik Kararı
- **Durum**: **KALICI OLARAK GEÇERSİZ KILINDI VE GERİ ÇEKİLDİ**
- **Etkilenen Kimlikler**: `EN-10`, `EN-11`, `EN-12`, `EN-13`, `EN-14`, `EN-15`, `EN-16`, `EN-17`, `EN-18`, `EN-19`, `EN-20`
- **Düzeltici Tedbir**: Model üretim motoru, doğrulama metriklerinden, referans hedef dizgilerden ve puanlama rutinlerinden bütünüyle izole edilmiştir.

```
+---------------------------------------------------------------------------------------+
|                             YALITILMIŞ BİLİMSEL ÇALIŞMA ZAMANI                         |
+------------------------------------+--------------------------------------------------+
|           Çıkarım Döngüsü          |               Değerlendirme Motoru               |
|   - Saf İstem Baytları             |   - Gerçek Referans Dizgileri (Salt Okunur)      |
|   - Yalnızca Model Durumu/Ağırlıklar|  - Levenshtein ve Birebir Eşleşme Denetçileri   |
|   - Sıfır Referans Girişi          |   - Sızıntı ve Sabit Kodlanmış Yanıt Denetçileri |
+------------------------------------+--------------------------------------------------+
                                     |
                                     v
                  [Yapılandırılmış Kanıt Kütüğü: Evidence/phase16/]
```

---

## 2. Yapılandırılmış Kanıt Çerçevesi Mimarisi

Katı ampirik tekrarlanabilirliği temin etmek amacıyla Faz 16, `Sources/PFCore/ExperimentalEvidence.swift` içerisinde `EvidenceLogger` ve `ExperimentalEvidenceRecord` sınıflarını devreye almıştır.

### 2.1 Zorunlu Kayıt Alanları
Yürütülen her deneysel işlem, aşağıdaki doğrulanmış nitelikleri içeren kapsamlı bir JSON manifestosu üretir:
1. `recordID`: Evrensel benzersiz tanımlayıcı (UUID).
2. `architectureID`: `ArchitectureRegistry.swift` içerisindeki standart mimari kimliği.
3. `verifiedParameterCount`: Modelin iç gözlemle sayılan eğitilebilir tensör adedi.
4. `checkpointFingerprint`: Disk üzerindeki model ağırlıklarının SHA-256 özeti.
5. `datasetFingerprint`: Kullanılan eğitim/değerlendirme korpusunun SHA-256 özeti.
6. `randomSeed`: MLX sözde rastgele sayı üreteçleri için açık tohum değeri.
7. `supervisedTargetBytes`: Çapraz entropi kaybında işlenen kesin denetimli hedef bayt sayısı.
8. `top1ByteAccuracy` ve `validationBPC`: Dokunulmamış test kümesinde hesaplanan başarı metrikleri.
9. `generationSamples`: İstem baytlarını, modelin ham çıktı baytlarını, üretim gecikmesini, logit entropisini ve olasılık kütlesini saklayan `GenerationEvidenceSample` dizisi.

### 2.2 Otomatik Bilimsel Koruma Mekanizmaları
Test paketinde (`GenerationIntegrityTests.swift`) üç bağımsız koruma kuralı doğrulanmaktadır:
- **Referans Sızıntısı Dedektörü**: Üretilen dizgilerin sabit referans yanıtlarla yapay biçimde eşleşmediğini denetler.
- **Sabit Kodlanmış Yanıt Dedektörü**: Çıktıların farklı tohum ve istemlerde sabit şablonlar döndürmediğini, nöral hesaplamanın aktif olduğunu doğrular.
- **Rastgele Ağırlık Düşüşü Önleme**: Model kayıp ve doğruluk değerlerinin tekdüze rastgele beklentilerin ($-\ln(1/256) \approx 5,545$ nat, $\approx \%0,39$ doğruluk) üzerinde olduğunu kanıtlar.

---

## 3. Faz 16 Ampirik Kanıt Kütüğü

Faz 16'nın ana kıyaslama kaydı disk üzerinde kalıcı olarak saklanmaktadır:
- **Kayıt UUID**: `2659A47B-CA7B-43C1-8B00-4546403D5659`
- **Dosya**: [Evidence/phase16/2659A47B-CA7B-43C1-8B00-4546403D5659.json](../../Evidence/phase16/2659A47B-CA7B-43C1-8B00-4546403D5659.json)
- **Kümülatif Akış**: [Evidence/phase16/experiments_evidence.jsonl](../../Evidence/phase16/experiments_evidence.jsonl)
- **Veri Kümesi Özeti**: `2f8c47d912613ba2287fd1722eb496c1ad03a5c3339757af1c209e0a4bc16bee`
- **Sızıntı Durumu**: `isReferenceAnswerLeakageDetected: false`
- **Sabit Kodlama Durumu**: `isHardcodedOutputDetected: false`

---

## 4. Gelecek Fazlar İçin Bağlayıcı İlkeler

1. `Evidence/` altında doğrulanabilir bir JSON kaydı bulunmayan hiçbir kıyaslama iddiası geçerli kabul edilmeyecektir.
2. Eğitim kayıp eğrileri, soyut iterasyon sayıları yerine kesin işlenen bayt hacmini raporlayacaktır.
3. Dil üretimi çıktıları, insan eliyle ayıklanmaksızın ham UTF-8 bayt dizileri olarak sunulacaktır.
