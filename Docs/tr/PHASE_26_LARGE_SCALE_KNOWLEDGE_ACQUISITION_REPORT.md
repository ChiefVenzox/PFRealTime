# PFRealTime — Faz 26 Yönetici ve Teknik Raporu: Büyük Ölçekli Bilgi Edinimi, Yerel Paralel Öğrenme ve Gerçek Dil Zekâsı

**Tarih**: 29 Kasım 2026  
**Resmî Depo**: `https://github.com/ChiefVenzox/PFRealTime` *(Yerel Faz 26 araştırma durumu — Faz 26 boyunca hiçbir Git işlemi çalıştırılmamıştır)*  
**Birincil Mimari**: `PFUnifiedNeuralArchitectureV2-10M` (`10.130.329` eğitilebilir parametre; yerel `264` sembollü UTF-8 bayt sözlüğü)  
**Donanım Platformu**: Fiziksel Apple Silicon MacBook Pro M5 (`24 GiB` birleşik bellek, yerel Apple Metal GPU, Swift 6.0, `mlx-swift 0.31.6`)  
**Ana Kanıt Kaydı**: `Evidence/phase26/PHASE_26_MASTER_EVIDENCE.json`

---

## 1. Yönetici Özeti ve Bilimsel Sınıflandırma Matrisi

Faz 26, PFRealTime projesini küçük ölçekli (`2,97 MB`) mimari doğrulamadan **büyük ölçekli (`53,86 MB`) iki dilli bilgi edinimine, özel Metal ilişkisel paralel özyineleme hızlandırmasına, açık `<SYSTEM_CONTEXT>` dil koşullandırmasına, gerçek insan diyalog denetimine (`9,07 MB`) ve veri kümesi sürümlü üretim kontrol noktası göçüne** taşımıştır. Bu süreçte Python, hazır ağırlık, alt-kelime belirteçleştirici (tokenizer), öğretmen model damıtması veya `10.130.329` parametrenin ötesinde mimari şişkinlik kesinlikle kullanılmamıştır.

| Araştırma Boyutu | Sınıflandırma | Ölçülen Temel Kanıt |
|---|---|---|
| Kaynak Kontrol Noktası Denetimi ve Yedek | **Doğrulandı** (`Validated`) | `4/4` kontrol noktası doğrulandı (`0` sonlu olmayan değer); SHA-256 `31200665...` (`V2-10M` adım `46.800`); dokunulmamış `corpus_phase25` Val/Test NLL yeniden üretildi (`2,1997` / `2,0984`) |
| `>= 50 MB` Temiz İki Dilli Derlem | **Doğrulandı** (`Validated`) | **`10.280` belgede `56.479.594` özgün temizlenmiş bayt (`53,86 MB`)** (`%53,17` İngilizce / `%46,83` Türkçe), `4 MB` $O(1)$-RAM indeksli disk parçaları |
| `>= 2 MB` Gerçek Çok Turlu Diyalog | **Doğrulandı** (`Validated`) | **`9.509.712` bayt (`9,07 MB`, `%16,84`)**: `9.499.556 B` doğal insan kaynaklı (`OpenAssistant/oasst1`, Apache-2.0, `5.354` diyalog) + `10.156 B` manuel çekirdek |
| Sıfır Bölüm ve Kıyaslama Sızıntısı | **Doğrulandı** (`Validated`) | `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`; Faz 25 bölümleri değiştirilmeden korundu; ayrılmış akıl yürütme anahtarlarıyla `0` örtüşme |
| Yerel Metal Paralel Tarama ve Tam VJP | **Doğrulandı** (`Validated`) | Özel `.metal` ilişkisel afin + `[128 x 256]` matris tarama ve `simd_sum` RMS-bant çekirdekleri; tam `10,13M` bağıl L2 fark `1,45e-4`, VJP kosinüs `0,99999976`, **`5,52x` adım hızlanması** |
| 10M Eğitim Hızı ve Donanım Zarfı | **Doğrulandı** (`Validated`) | `B=2, T=1024` ile **`9.844,7 B/s` efektif duvar saati (`15.194,4 B/s` GPU)** (Faz 25'in `1.934,6 B/s` hızına göre `5,09x`); `B=16, T=1024` ile **`18.421 B/s` duvar (`20.470 B/s` GPU)**; `1,82–2,09 GB` RSS |
| Sürdürülebilir 10M Ön Eğitim (`<= 30 dk`) | **Doğrulandı** (`Validated`) | Toplam `758,94 sn` (`12,65 dk`) otomatik GPU çalışması; `+2.779` adım (`46.800 -> 49.579`); `+5.546.010 B` yeni (`11.010.010 B` kümülatif); `corpus_phase26/test` NLL **`2,3709 -> 2,0792` (`3,000` BPB, `%40,23` İlk-1)** |
| Araştırma Hedefi (`<= 2,10` BPB) | **Kısmen doğrulandı** (`Partially validated`) | `53,86 MB` derlemin `%10,1`'i görüldükten sonra `corpus_phase26/test` üzerinde `3,000` BPB ve `corpus_phase25/test` üzerinde **`2,469` BPB (`1,7114` NLL, `%43,36` İlk-1)** elde edildi; çok saatlik eğitim gereklidir |
| Dil Koşullandırma ve Doğal Dil Üretimi | **Kısmen doğrulandı** (`Partially validated`) | `0` `roff` kalıntısı; `11/12` EN ve `9/12` TR dil tutarlılığı ve geçerli UTF-8 Türkçe ek çekimleri sağlandı; ancak tutarlı olgusal açıklamalar henüz oluşmadı |
| Yanıt Maskeli Diyalog Edinimi | **Deneysel** (`Experimental`) | `<USER_TURN>` (`mask=0`) + `<ASSISTANT_TURN>` (`mask=1`) kayıp maskelemesi ve `pfcli chat --mode dialogue` doğrulandı; açık uçlu soru-cevap henüz istatistiksel metin devamı düzeyindedir |
| Ünsüz Maskeli Morfolojik Temsil Sondajı | **Kısmen doğrulandı** (`Partially validated`) | Maskesiz ünlü uyumu (`%85,2`), 2-baytlık yüzey ipucunun (`%95,2`) gerisindedir; ünsüz maskeli kök (`>= 2` ünsüz) **`%71,9 ± %2,6`** ile yüzey ipucunu (`%68,8`) ve eğitimsiz modeli (`%65,6`) aşmıştır; anlamsal alan `%44,2` (**Başarısız**) |
| 10 Görevli Ayrık Bağlamsal Akıl Yürütme | **Başarısız** (`Unsuccessful`) | **`0 / 40` (`%0,00`) açgözlü tam eşleşme**; buna karşın öğretmen zorlamalı hedef NLL `9 / 10` görevde Faz 25'i ve `10 / 10` görevde durum sıfırlamayı aşmıştır |
| Sürekli Bilgi Tutumu ve Kontrol Noktası Göçü | **Doğrulandı** (`Validated`) | Üst sınırlı dengeli zamanlayıcı `BWT = -0,0316` (pozitif aktarım) sağladı (dengesiz `BWT = +0,0416`); soğuk devam `MaxWeightDiff = 2,98e-8`; canlı `SIGINT` çıkış kodu `0` |
| Tam Otomatik Birim Test Paketi | **Doğrulandı** (`Validated`) | **`177 / 177` başarılı XCTest** (`172` mevcut + 18 zorunlu alanı kapsayan `5` kapsamlı Faz 26 testi) |

---

## 2. Derlem Mühendisliği, Köken Denetimi ve Kalite Kontrolü (`53,86 MB`)

`Sources/PFTraining/PFLargeScaleCorpusAcquisitionEngine.swift` içinde geliştirilen yerel Swift edinim motoru; kaldığı yerden devam edebilen HTTP `Range` indirmeleri, akışlı `zlib` açma, deterministik biçim temizliği (`PFCorpusQualityController`), tam SHA-256 + 8 tohumlu bantlı 64-bit MinHash LSH yakın kopya elemesi, kıyaslama sızıntısı koruması ve $O(1)$-RAM akışı sağlayan `4 MB` ikili parçaları (`shards/shard_0000.bin`..`shard_0014.bin`) birleştirir.

- **Derlem Kimliği**: `corpus_phase26_v2` (Manifesto SHA-256: `179be6b751ea4339b4f401447fd79a42dc3566a84bd558b5e80a3323c9f9932f`)
- **Hacim**: `56.746.223` ham bayt -> **`10.280` özgün belgede `56.479.594` temizlenmiş özgün bayt (`53,86 MB`)** (`361` tam kopya, `56` MinHash yakın kopya ve `2.882` kısa/gürültülü aday elendi; `0` kıyaslama sızıntısı).
- **Dil Dengesi**: İngilizce **`30.032.206 B` (`%53,17`)** | Türkçe **`26.447.388 B` (`%46,83`)**.
- **Gerçek Diyalog**: **`9.509.712 B` (`9,07 MB`, `%16,84`)** — `9.499.556 B` (`%99,89`) doğal insan kaynaklı çok turlu `OpenAssistant/oasst1` ağaçlarından (`Apache-2.0`, `synthetic = false`), `10.156 B` ise açıkça etiketlenmiş manuel çekirdeklerden (`synthetic = true`) oluşur.
- **Ayrık Bölümler**: Eğitim `47.768.880 B` (`8.759` belge) | Doğrulama `4.538.750 B` (`758` belge) | Test `4.171.964 B` (`763` belge); tüm Faz 25 belgelerinin orijinal bölümleri birebir korunmuştur.

---

## 3. Yerel Metal İlişkisel Paralel Tarama, Tam VJP ve 10M Hız Analizi

`Sources/PFNeural/PFMetalAssociativeScan.metal` ve `Sources/PFNeural/PFMetalAssociativeScan.swift` içinde uygulanmıştır:

1. **Kesin Cebirsel Birleşmelilik Sınırı**: Birinci dereceden afin kapılar ($s_t = a_t \odot s_{t-1} + u_t$, belirteç `258` `<DOC_RESET>` anında tam $a_t \leftarrow 0$ maskelemesi dahil) ve `[128 x 256]` seçici silmeli matris bellek ($M_t = M_{t-1} \odot A_t + B_t$), $(a_2, b_2) \otimes (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$ operatörü altında tam birleşmeli monoiddir. Buna karşılık 5 zaman ölçekli vektör bandı, bantlar arası geçişten önce adım bazlı doğrusal olmayan `RMSNorm` uyguladığı için matematiksel olarak birleşmeli değildir. PFRealTime, birleşmeli özyinelemeleri paralel GPU tarama çekirdekleriyle, 5 bağımlı bandı ise atomik işlem içermeyen ters tarama VJP'li iş parçacığı grubu yerleşik `simd_sum` Metal çekirdekleriyle (`pf_rms_band_exact_fwd`/`bwd`) yürüterek CPU tarafındaki `0..<T` MLX döngü yükünü ortadan kaldırır.
2. **Tam `PFUnifiedNeuralArchitectureV2-10M` Sayısal Eşdeğerliği**:
   - İleri yön bağıl L2 lojit farkı: **`1,45e-4`**; özyinelemeli durum maksimum farkı: **`1,49e-3`**; tek adım kayıp: `6,397595` (ardışık) vs `6,398191` (Metal).
   - `10.130.329` parametrenin tamamında geri yayılım gradyan kosinüs benzerliği: **`0,99999976`** (bağıl hata **`7,37e-4`**, 1 adımlık optimizatör ağırlık farkı **`3,94e-4`**).
   - Release modunda adım hızlanması (`[4 x 256]`): **`5,52x`** (`139,35 ms -> 25,22 ms`).
3. **25 Noktalı Yığın x Bağlam Donanım Kalibrasyonu (`B in {1,2,4,8,16} x T in {64,128,256,512,1024}`)**:
   - Güncelleme sıklığı ve bellek güvenliği açısından en dengeli üretim yapılandırmaları: **`B = 2, T = 1024`** (`15.814 B/s` aktif GPU, `10.856 B/s` kalibrasyon duvar saati, `1.432 MB` MLX zirve, `1.933 MB` RSS) ve **`B = 4, T = 512`** (`16.302 B/s` aktif GPU, `10.643 B/s` duvar saati).
   - Yüksek yığın zirve hızı: `B = 16, T = 1024` ile **`18.421 B/s` efektif duvar saati (`20.470 B/s` aktif GPU)** (`9.278 MB` MLX zirve, `nominal` termal durum).

---

## 4. Sürdürülebilir 10M Ön Eğitim ve Ayrılmış Test Kıyaslamaları

`Checkpoints/phase25_unified_10m/best_validation` (Adım `46.800`, `5.464.000 B` kümülatif maruziyet) üzerinden `2_full_state_compatible_optimizer_migration` moduyla başlatılmıştır:

- **Aşama 6A (Dengeli İki Dilli Bilgi Ön Eğitimi)**: `420,11 sn` içinde **`9.844,7 B/s` efektif duvar saati (`15.194,4 B/s` aktif GPU)** hızıyla `+2.059` adım (`46.800 -> 48.859`) ve `+4.135.889` denetimli bayt işlendi — Doğrulama NLL **`2,3381 -> 1,9878`** (`2,868` BPB, PPL `7,30`; EN `1,9365`, TR `2,0391`) düzeyine indi.
- **Aşama 6B (Diyalog ve Bağlamsal Pekiştirme)**: `157,29 sn` içinde `8.965,2 B/s` efektif (`14.849,0 B/s` GPU) hızla `+720` adım (`48.859 -> 49.579`) ve `+1.410.121` bayt işlendi; `best_validation/` `1,9878` NLL seviyesinde korundu (`11.010.010 B` kümülatif maruziyet; `5.723.279` özgün Faz 26 baytı = derlemin `%10,1`'i).
- **Toplam Otomatik GPU Süresi**: **`758,94 sn` (`12,65` dakika <= `30,0` dakika üst sınırı)**.

### Ayrık Test Bölümü Kıyaslama Tablosu

| Model / Taban Çizgisi | `corpus_phase26/test` NLL | `corpus_phase26/test` BPB | İlk-1 / İlk-5 Doğruluk | `corpus_phase25/test` NLL | `corpus_phase25/test` BPB |
|---|---:|---:|---:|---:|---:|
| Bayt Unigram / Bigram / Trigram | `3,4477` / `2,8073` / `2,4864` | `4,974` / `4,050` / `3,587` | — | — | — |
| Eşleştirilmiş Yalın RNN (`PFRT-1M`) | `3,2791` | `4,731` | `%18,36` / `%48,05` | — | — |
| Faz 24 Üretim (`874K`) | `4,8438` | `6,988` | `%33,20` / `%69,53` | `10,2582` | `14,799` |
| Faz 25 İyileştirilmiş (`874K`) | `2,4021` | `3,465` | `%35,55` / `%75,78` | `2,1422` | `3,091` |
| Faz 25 Birleşik (`10,13M`, Faz 26 Öncesi) | `2,3709` | `3,421` | `%35,16` / `%75,78` | `2,0915` | `3,017` |
| **Faz 26 Üretim (`10,13M`)** | **`2,0792`** | **`3,000`** | **`%40,23` / `%77,34`** | **`1,7114`** | **`2,469`** |

---

## 5. Sondaj, Bağlamsal Akıl Yürütme, Bilgi Tutumu ve Üretim Hazırlığı

1. **Temsil Sondajı V2 (`Docs/tr/LANGUAGE_REPRESENTATION_PROBING_V2.md`)**: Belge-ayrık akışlarda 3 rastgele tohum (`[42, 137, 2026]`) ve 2-baytlık anlık karakter taban çizgisine karşı: Bayt Kategorisi `%91,8 ± %0,1` (yüzey `%73,2`), Dil Kimliği **`%93,5 ± %0,6`** (yüzey `%54,3`, `+%39,2` kazanç), Maskesiz Türkçe Ünlü Uyumu `%85,2` vs **`%95,2` yüzey** (maskesiz eklerin yerel karakterlerden tahmin edilebildiğini kanıtlar), Ünsüz Maskeli Kök Ünlü Uyumu (`>= 2` ünsüz) **`%71,9 ± %2,6`** (yüzey `%68,8` ve eğitimsiz `%65,6` üzerinde), 4 sınıflı Anlamsal Alan ise `%44,2 ± %1,7` ile eğitimsiz tabanı (`%47,0`) aşamamıştır.
2. **Bağlamsal Akıl Yürütme (`Docs/tr/CONTEXTUAL_LEARNING_VALIDATION.md`)**: Sıfır örtüşmeli 10 sembolik görevde (`40` görülmemiş deneme) açgözlü tam eşleşme **`0 / 40` (`%0,00`, Başarısız)** kalmıştır; ancak öğretmen zorlamalı hedef NLL `9 / 10` görevde Faz 25'ten daha düşük ve `10 / 10` görevde durum sıfırlamadan (`4,96–37,04` nat) üstündür.
3. **Sürekli Bilgi Tutumu (`Docs/tr/CONTINUAL_RETENTION_ANALYSIS_V2.md`)**: 8 ayrılmış alan üzerinde 3 ardışık geçişte (`EN -> TR -> Diyalog+Kod`), üst sınırlı dengeli zamanlayıcı **`2,8398` ortalama NLL (`BWT = -0,0316` pozitif aktarım)** elde ederek dengesiz geçişteki unutmayı (`2,9175`, `BWT = +0,0416`) önlemiş ve ek `+38,64 MB` çapa belleği gerektirmeden ağırlık pekiştirmeyle (`2,8397`) eşleşmiştir.
4. **Kontrol Noktası Sürekliliği ve Canlı `SIGINT` (`Docs/tr/PRODUCTION_DATASET_MIGRATION.md`)**: Soğuk süreçte `4+4` adımlık devam, kesintisiz `8` adımı **`MaxWeightDiff = 2,98e-8`** (`0,00000003`) hassasiyetle yakalamış; canlı `kill -INT` testi `49.589` numaralı adımı tamamlayıp `graceful_shutdown/` dizinini yazarak `0` koduyla çıkmış ve `--resume` ile kayıpsız devam etmiştir.

---

## 6. Faz 27 İçin Önerilen Araştırma Yönü

1. **Çok Saatlik Tam Derlem Ön Eğitimi (`8+` Saat)**: Mimari denklemleri değiştirmeden önce, hazırlanan `train-sustained` protokolüyle (`Docs/tr/NEXT_SUSTAINED_TRAINING_PROTOCOL.md`) `53,86 MB` derlem üzerinde `~288–350 MB` denetimli maruziyet (`5–6` tam dönem) tamamlanmalıdır.
2. **Delta Kuralı Tabanlı Ortogonal İlişkisel Matris Güncellemesi**: `0/40` tam eşleşme darboğazını aşmak amacıyla `PFMetalAssociativeScan.metal` içinde L2-normalize anahtarlarla $M_t = M_{t-1}(\mathbf{I} - \beta_t k_t k_t^\top) + \beta_t k_t v_t^\top$ kesin anahtar-değer bağlama güncellemesi incelenmelidir.
3. **Derlemin `250 MB+` Ölçeğine Genişletilmesi**: `corpus_phase26_v2` üzerinde çok dönemli yakınsama doygunluğa ulaştığında açık lisanslı Türkçe/İngilizce ders kitabı ve adım adım problem çözme diyalogları eklenmelidir.
