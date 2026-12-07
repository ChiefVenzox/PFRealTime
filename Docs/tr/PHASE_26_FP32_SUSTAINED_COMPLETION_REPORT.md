# Faz 26 — FP32 AdamW ile Sürdürülen Eğitimin Teknik Raporu

**Durum:** Eğitim tamamlandı; son checkpoint ve bağımsız test doğrulandı.

## 1. Kaynak ve koruma

- Kaynak: `Checkpoints/phase26_production_10m/latest`, adım **176.382**, toplam **264.045.372** denetimli bayt, **15.832,0158 saniye** birikmiş eğitim.
- Önceden alınmış yedek: `../PFRealTime_Backups/2026-12-07_pre_fp32_adamw`.
- Yeni çalışma: `Checkpoints/phase26_fp32_completion_20261207`. Karşılaştırmalar `Checkpoints/phase26_optimizer_comparison_20261207` altında bağımsız dizinlerde tutulur.
- Kaynak `weights.bin`, `optimizer_8bit.bin`, `scheduler_state.json` ve `metadata.json` dosyalarının SHA-256 değerleri `run_manifest.json` içinde sabitlenmiştir. Kaynak checkpoint'e veya yedeğe eğitim çıktısı yazılmamıştır.

## 2. Optimizer geçişi ve eşit bütçeli kontrol

Kaynak optimizer'ın `β1=0,9`, `β2=0,999`, `ε=1e-8`, `weightDecay=1e-4` ayarları ve 67 tensörlük momentleri FP32 AdamW'ye taşındı. Metal ve Swift mimarisi korundu. Kaynak 8 bit optimizer'daki `max(sqrt(v̂)+ε, 0,05|m̂|)` paydası, FP32 sürümde eşdeğer **20'lik normalize adım sınırı** ile uygulandı.

Üç kol aynı kaynak checkpoint, veri sırası, 400 adım, 797.684 denetimli bayt, batch 2, chunk 1024 ve sabit `2,16e-4` öğrenme oranı ile çalıştırıldı:

| Kol | Son doğrulama NLL | Ortalama eğitim NLL (son) | Hız (B/s) | Ağırlıklar | Kaynağa göre en büyük mutlak değişim |
| --- | ---: | ---: | ---: | --- | ---: |
| Orijinal Metal 8 bit | 1,4590070 | 1,0560886 | 15.379,8 | 10.130.329/10.130.329 sonlu | 1,7281 |
| Sınırsız FP32 AdamW, tanı amaçlı | 1,4589367 | 1,0549662 | 17.550,3 | 10.130.329/10.130.329 sonlu | **8,3067** |
| Sınır 20 ile FP32 AdamW | **1,4562182** | 1,0557494 | **17.226,1** | 10.130.329/10.130.329 sonlu | **0,2574** |

Başlangıç doğrulama NLL'si `1,4461871` idi. 400 adım sonunda **üç kolda da artış** oldu; bu sonucu gizlememek gerekir. Sınırsız FP32 kolunda iki ağırlık koordinatı 5'ten fazla kaydı. Bu nedenle uzun koşuda yalnızca sınır 20 ile FP32 AdamW seçildi. Bu kol orijinalden `0,002789` daha düşük son doğrulama NLL verdi; sonlu olmayan ağırlık, metrik veya checkpoint hash uyuşmazlığı bulunmadı. Ayrı bir kopyadan bir adımlık soğuk devam denemesi `176.782 → 176.783` adımlarında ve aynı veri kümesi devam modunda geçti.

## 3. Uzun eğitim protokolü

- Kaynak adım: **176.382**. Yeni dizin: `Checkpoints/phase26_fp32_completion_20261207`.
- Hedef ek duvar süresi: **12.968 saniye** (yaklaşık 3,60 saat). Üst adım sınırı: 500.000; durdurma esas olarak süreye bağlıdır.
- Batch 2, chunk 1024, başlangıç LR `2,16e-4`, minimum LR `2,5e-5`, warmup 0; doğrulama 500 adımda bir, checkpoint 6.000 adımda bir.
- `production_telemetry.jsonl`: eğitim NLL, hareketli ortalama NLL, doğrulama NLL/BPB/perplexity, gradient norm, RSS/MLX bellek, etkin ve GPU hızı, adım ve zaman. `production_training.log` insan tarafından okunabilir kayıt.
- `caffeinate` ile macOS uyku engellendi; model hesaplaması Swift 6 + MLX/Apple Metal üzerinde tamamlandı.

## 4. Bağımsız test yöntemi ve ara bulgu

Test, eğitimden ayrı `Datasets/corpus_phase26` test bölümündeki belgeleri aralıklı örnekler; 256 baytlık ileri geçiş pencereleriyle sonraki bayt NLL'sini hesaplar. Dil öneki ve reset belirteçleri eğitim denetimiyle uyumlu biçimde hariç tutulur. Genel örneklem 24.576 bayttır ve **23.934 hedef** değerlendirilir; İngilizce ve Türkçe için ayrı 16.384 baytlık örnekler vardır. Bu yöntem önceki Faz 26 denetimindeki `2,1154 BPB` sonucunu kaynak adım 176.382'de yeniden üretti.

Ara checkpoint'lerin aynı bağımsız testteki sonuçları şöyledir:

| Adım | Genel test BPB | İngilizce BPB | Türkçe BPB | Hedef |
| ---: | ---: | ---: | ---: | --- |
| 176.382 (kaynak) | 2,1154 | 2,1182 | 2,0904 | Geçmedi |
| 182.382 | 2,1064 | 2,0892 | 2,0821 | Geçmedi |
| 188.382 | 2,1052 | 2,1086 | 2,0751 | Geçmedi |
| 194.382 | **2,0916** | 2,0935 | 2,0679 | **Ara checkpoint geçti** |

Test bölümünde öğrenme yapılmadı; bu ölçümler yalnızca izleme içindir. Sonuç kararı eğitim sonunda yazılan `latest` checkpoint'in bağımsız testinden verildi. Küçük çevrimiçi doğrulama penceresinde 2,02–2,15 BPB arasında belirgin dalgalanma görüldü; bu pencere genel testin yerine kullanılamaz.

## 5. Eğitim sonu sonuçları

- **Eğitim süresi:** 12968,0 saniye ek süre; hedef 12.968 saniye. Süre tamamlandı.
- **Adım:** 176.382 → **294.860** (+118.478); ek denetimli bayt: **236.421.868**; toplam **500.467.240**.
- **Son doğrulama:** checkpoint kapanışında **1,4121 NLL, 2,0372 BPB, 4,105 perplexity** (EN NLL 1,4043; TR NLL 1,4199). Son telemetri satırı, bitişten 8 adım önce 1,4080 NLL / 2,0313 BPB idi. Bu değerler bağımsız test değildir.
- **Eğitim NLL:** son batch 0,7724; hareketli ortalama 0,9681.
- **Gradient norm:** son 1,052; gözlenen en yüksek 3,967. Güncelleme öncesi norm kırpma sınırı 1,0.
- **Bellek:** en yüksek RSS 2617,3 MB; en yüksek MLX aktif 243,8 MB; en yüksek MLX cache 1844,9 MB.
- **Hız:** son etkin 18231,1 B/sn; aktif GPU 18562,1 B/sn.
- **Telemetri:** 11848 kayıt; sonlu olmayan sayısal metrik 0.
- **Son ağırlık/optimizer denetimi:** 67 tensör, 10.130.329 parametre; sonlu olmayan ağırlık 0. FP32 moment ve varyansların 67'şer tensöründe sonlu olmayan değer 0, negatif varyans 0; boyut uyuşmazlığı 0. Normalize adım sınırı 20; optimizer sayaç adımı 248.260. Kaynaktaki optimizer sayacı 129.782 idi; yeni 118.478 adımla toplam 248.260'a ulaştı. Küresel eğitim adımı bu sayaçtan ayrıdır.

## 6. Bağımsız test hedefi

Aynı yöntemle iki kapsamda ölçüm yapıldı:

| Test kapsamı | Kaynak adım 176.382 | Son adım 294.860 | Fark | Değerlendirilen hedef |
| --- | ---: | ---: | ---: | ---: |
| Önceki Faz 26 raporuyla aynı 24.576 baytlık örneklem | 2,1154 BPB | **2,0611 BPB** | **-0,0543 BPB** | 23.934 |
| 763 test belgesinin tüm içerik baytlarını alan akış | 1,9135 BPB | **1,8283 BPB** | **-0,0852 BPB** | 4.172.663 |

Küçük örneklemde son NLL **1,4286**, perplexity **4,173**; İngilizce **2,0430 BPB**, Türkçe **2,0323 BPB**. Tam test akışında son NLL **1,2673**, perplexity **3,551**, top-1 doğruluk **%62,47**, top-5 doğruluk **%87,48**. Aynı tam akışta kaynak modelin top-1/top-5 doğruluğu **%60,34/%86,66** idi.

**BPB ≤ 2,10 hedefi iki kapsamda da sağlandı.** Tam akışta *kaynak model de* 1,9135 BPB ile bu eşiğin altındaydı; dolayısıyla hedefin yeni eğitimle ilk kez geçildiğini iddia etmek doğru olmaz. Önceki raporla doğrudan karşılaştırılan küçük örneklemde kaynak 2,1154 ile hedefi geçmiyor, son model 2,0611 ile geçiyor. İki kapsam arasındaki büyük mutlak BPB farkı belge uzunluğu ve örnekleme dağılımından kaynaklanabilir; metrikler kendi aralarında aynı kapsamda karşılaştırılmalıdır.

## 7. Türkçe ve İngilizce üretim/sohbet

Aşağıdaki yanıtlar son checkpoint, sabit seed 42, sıcaklık 0,65 ve en çok 160 baytla alınan ham çıktılardır. BPB, anlamlı veya güvenilir sohbet yeteneğini tek başına kanıtlamaz.

**İngilizce metin tamamlama** — girdi: `The scientist opened the notebook and discovered`

> by Belgium is a part of a mathematical process of several elements, and consists of animals in the possibility of some of the operations. The most electron is

**Türkçe metin tamamlama** — girdi: `Bilim insanı defterini açtı ve şunu fark etti:`

> Kuantum mekaniği tam sayıları içinde alabilir. Bunların eklenmesi ile çarpımı da için kullanılmaktadır. Buna rağmen, belirli bir işlem kurumunun s

**İngilizce sohbet** — soru: `What is the difference between a hypothesis and evidence?`

> The unique contains a control of the background is not a single part of the internet and interact in which they will do include concepts in the outer species.

**Türkçe sohbet** — soru: `Bir hipotez ile kanıt arasındaki fark nedir?`

> Bilgisayarlar, bir disk basit tarafından azalması yapmak için bir arada bir dizi ve hayvansal üzerinden biridir. Bilgisayar sistemleri birbirine bağlı bir

Metin tamamlama örnekleri kısmen dilbilgisel olsa da girdilerin anlamını tutarlı biçimde sürdürmüyor. İki sohbet yanıtı da sorulan hipotez–kanıt ayrımını açıklamıyor. Bu nedenle **diyalog kalitesi başarılı sayılmadı**; BPB hedefinin geçilmesi güvenilir sohbet yeteneği anlamına gelmez. Yanıtlar 160 baytta kesildi; bu sınır kesik son sözcüklerin bir nedenidir, konu dışı içeriğin nedeni değildir.

## 8. Bütünlük, sınırlar ve karar

- Orijinal checkpoint kaynak hash eşleşmesi: **evet**. Yeni ağırlık hash eşleşmesi: **evet**. FP32 optimizer durumu: **mevcut**.
- Önceki yedekte manifestteki 2018 dosyanın 2018 tanesi içerik ve boyut kontrolünü geçti; uyuşmazlık sayısı 0.
- Kısa karşılaştırmada tüm kollarda doğrulama NLL artışı görüldü; sınırsız FP32 kolunda iki ağırlık koordinatı 5 üzeri kaydı. Uzun koşu bu kol yerine sınır 20 ile yapıldı.
- 24.576 baytlık aralıklı örneklem kaynak checkpoint üzerinde 2,1154 BPB üretmiştir. Ek tam akış ölçümünde 763 test belgesinin 4.171.964 içerik baytı taranmıştır; değerlendirme pencereleri, belge ayraçları ve dil önekleri nedeniyle sayılan hedef pozisyonları 4.172.663'tür. Dil öneki işleme kuralı önceki Faz 26 denetimiyle aynıdır. Test dağılımı ve metin kalitesi sınırları ayrıca değerlendirilmelidir.
- Faz 27 çalıştırılmadı.

**Sonuç:** Faz 26 ek eğitim süresi tamamlandı; bağımsız BPB hedefi karşılandı.

## 9. Tekrarlanabilir kanıt dosyaları

- Çalışma konfigürasyonu ve kaynak SHA-256: `Checkpoints/phase26_fp32_completion_20261207/run_manifest.json`.
- Eşit bütçeli karşılaştırma: `Checkpoints/phase26_optimizer_comparison_20261207/comparison_telemetry_summary.json`, `capped_comparison_summary.json` ve ağırlık denetimi JSON dosyaları.
- Tüm adım telemetrisi: `Checkpoints/phase26_fp32_completion_20261207/production_telemetry.jsonl`; özet: `final_telemetry_summary.json`; bitiş kaydı: `runner.log`.
- Kaynak ve son modelin karşılaştırılabilir örneklem sonuçları: `source_independent_test.json`, `final_independent_test.json`.
- Tüm test belgeleriyle sonuçlar: `source_complete_test.json`, `final_complete_test.json`.
- Ağırlık, optimizer ve yedek denetimleri: `final_weight_optimizer_audit.json`, `completion_status.json`, `backup_integrity_audit.json`.
- Ham üretim ve sohbet çıktıları: `generation_en.log`, `generation_tr.log`, `chat_en.log`, `chat_tr.log`.
