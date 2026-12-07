# Gözetimli Diyalog Pekiştirme Motoru ve Optimizasyon Çalışması

**Kaynak Gerçekleme:** `PFDialogueConsolidationEngine` (`Sources/PFTraining/PFDialogueConsolidationEngine.swift`)  
**Kaydedilen Kontrol Noktası Ailesi:** `Checkpoints/phase27_dialogue_consolidation/{latest,best_general_validation,best_dialogue_validation,best_combined_validation,historical,graceful_shutdown}`

---

## 1. Motor Mimarisi ve Tam Tur `<EOS=257>` Bütünlüğü (Bölüm 9, 16, 19, 20)

`PFDialogueConsolidationEngine`, yalnızca-yanıt maskeli iki dilli diyalog gözetimini `Datasets/corpus_phase26` genel dil tekrarıyla (`replay`) birleştirir:

1. **Tam Tur `<EOS=257>` Paketleme**: Tanısal Çalıştırma #1'de uzun yanıtların sonunda `<EOS=257>` sembolünün parça sınırında kesilmesinin sonlandırma oranını `%3,8`'de tuttuğu saptanmış; `nextMixedBatch` yalnızca `<EOS=257>` ile biten **eksiksiz konuşma turlarını** paketleyecek ve kalan alanı `<PAD=256>` (`lossMask = 0.0`) ile dolduracak biçimde güncellenmiştir.
2. **%50 EN / %50 TR Dengeli Diyalog Şeritleri**: Diyalog şeritleri İngilizce (`1.410` ağaç) ve Türkçe (`189` ağaç) arasında dengeli örnekleme yapar.
3. **Yalnızca Doğrulama Kümesi Seçimi**: Test kümesine dokunmadan genel doğrulama NLL, diyalog yanıt NLL, boş-soru koşullu bilgi kazancı, çapraz-soru Rank-1 doğruluğu ve genel bilgi unutma cezasını (`5.0 * max(0, genVal - (baseGen + 0.020))`) birleştirir.

---

## 2. Öğrenme Oranı, Dondurma ve Diferansiyel Plastisite Karşılaştırması (`80` Adım @ `[4 × 256]`)

| Yapılandırma | LR | Strateji | Genel Val NLL | Diyalog Yanıt Val NLL | Val CondIG (nats) | Birleşik Val Skoru | Hız (`poz/sn`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `lr_1e-5_full` | `1e-5` | Tam güncelleme | `1,4566` | `1,5801` | `+0,0545` | `1,2843` | `14.095` |
| `lr_3e-5_full` | `3e-5` | Tam güncelleme | `1,4320` | `1,5444` | `+0,0516` | `1,2465` | `13.660` |
| `lr_5e-5_full` | `5e-5` | Tam güncelleme | `1,4296` | `1,5269` | `+0,0513` | `1,2329` | `13.729` |
| **`lr_1e-4_full` (Seçilen)** | **`1e-4`** | **Tam güncelleme** | **`1,4064`** | **`1,5053`** | **`+0,0466`** | **`1,2075`** | **`14.942`** |
| `lr_2e-4_full` | `2e-4` | Tam güncelleme | `1,4079` | `1,4985` | `+0,0472` | `1,2120` | `14.346` |
| `lr_5e-5_selective_freeze` | `5e-5` | `emb` + `fast/mid` dondurma | `1,4360` | `1,5136` | `+0,0490` | `1,2511` | `15.216` |
| `lr_5e-5_anchor_plasticity` | `5e-5` | `λ_anchor = 0,05` | `1,4302` | `1,5208` | `+0,0474` | `1,2445` | `14.386` |

---

## 3. Gözetimli Diyalog / Genel Tekrar Karışım Çalışması (`100` Adım @ `[4 × 256]`)

| Karışım Oranı | Gözetimli Yanıt Baytı | Genel Tekrar Baytı | Genel Val NLL | Diyalog Yanıt Val NLL | Val `<EOS>` Oranı | Birleşik Val Skoru |
|---|---:|---:|---:|---:|---:|---:|
| `%0` Diyalog / `%100` Genel | `0` | `99.402` | `1,4048` | `1,6056` | `%0,0` | `1,2542` |
| **`%30` Diyalog / `%70` Genel (Seçilen)** | **`11.047`** | **`71.877`** | **`1,4003`** | **`1,5288`** | **`%62,5`** | **`1,1879`** |
| `%60` Diyalog / `%40` Genel | `26.201` | `38.142` | `1,4081` | `1,4915` | `%0,0` | `1,2163` |
| `%90` Diyalog / `%10` Genel | `41.241` | `8.239` | `1,4427` *(sapma)* | `1,4706` | `%12,5` | `1,2213` |

---

## 4. Üretim Pekiştirme Koşusu ve Soğuk Yeniden Yükleme Doğrulaması

- **Seçilen Koşu**: `sustained_p27_lr_1e-4_full_mix_30pct_dialogue_70pct_general` (`anchorLambda = 0,03`, `520` adım @ `[4 × 384]`, `95,52 sn`, `113.269` gözetimli yanıt baytı + `546.160` genel tekrar baytı).
- **Doğrulama İyileşmesi**: Genel Doğrulama NLL **`1,4664 → 1,3832`**, Diyalog Yanıt Doğrulama NLL **`1,5997 → 1,4756`**.
- **Soğuk Yeniden Yükleme Eşdeğerliği**: `coldResumptionMaxWeightDiff = 0,00e+00`, `gracefulShutdownVerified = true`.
