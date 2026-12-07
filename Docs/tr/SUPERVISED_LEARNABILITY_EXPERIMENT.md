# Zorunlu Küçük Veri Gözetimli Öğrenebilirlik Deneyi

**Kaynak Gerçekleme:** `PFSupervisedLearnabilityExperiment` (`Sources/PFTraining/PFDialogueConsolidationEngine.swift`)  
**İzole Deneysel Kontrol Noktası:** `Checkpoints/phase27_supervised_learnability/latest`

---

## 1. Deneysel Amaç ve Protokol (Bölüm 8)

Geniş çaplı diyalog pekiştirmesine geçmeden veya `10.130.329` parametrenin ötesine büyümeyi düşünmeden önce Bölüm 8, `PFUnifiedNeuralArchitectureV2-10M` mimarisinin temiz ve kontrollü `100–200` örneklik iki dilli bir soru-cevap kümesinde yalnızca-yanıt maskeli gözetim altında **`>= %95` tam bayt eşleşmesine** ulaşıp ulaşamadığının kanıtlanmasını ve eğitim ezberlemesi ile görülmemiş test genellemesinin kesin biçimde ayrılmasını şart koşmuştur.

- **Kontrollü Eğitim Kümesi (`160` örnek: `80` EN + `80` TR)**:
  - `32` selamlama ve günlük konuşma (`16` EN + `16` TR)
  - `32` olgusal soru (`16` EN + `16` TR)
  - `32` nedensel/bilimsel açıklama (`16` EN + `16` TR)
  - `32` aritmetik işlem (`16` EN + `16` TR)
  - `32` bağlam içi anahtar-değer geri çağırma örneği (`16` EN + `16` TR)
- **Tamamen Ayrık Görülmemiş Değerlendirme Kümesi (`64` örnek: `32` EN + `32` TR, birim testi ile `%0` sızıntı doğrulandı)**:
  - `16` yeniden ifade edilmiş soru (`paraphrase`)
  - `16` yapısal olarak değiştirilmiş soru (`modified_question`)
  - `16` tanıdık işlemlerin görülmemiş kombinasyonu (`unseen_combination`)
  - `16` tamamen görülmemiş olgu ve yeni anahtar-değer sembolü (`unseen_fact`)

---

## 2. Tanısal Bulgu: 8-Bit Kuantizasyon Tabanı ve FP32 AdamW Farkı

| Çalıştırma | Eniyileyici | Devir / Adım | Süre | Son Eğitim NLL | Tam Eşleşme | Durum |
|---|---|---:|---:|---:|---:|---|
| Tanısal Çalıştırma #1 | 8-bit `PFMetalOptimizerV2` (`blockSize=64`) | `28` / `560` | `45,1 sn` | `0,1243` | `%52,50` (`84/160`) | **`>=%95` hedefinin altında kaldı** (`0,12` NLL altında 8-bit kuantizasyon tabanı) |
| **Doğrulanan Çalıştırma #2** | **Tam FP32 GPU AdamW (`β1=0,9, β2=0,995`)** | **`24` / `480`** | **`59,70 sn`** | **`0,0113`** | **`%96,88` (`155/160`)** | **`>=%95` hedefini geçti (`reached95PercentTarget = true`)** |

---

## 3. Ezberleme ve Görülmemiş Genelleme Sonuçları

| Değerlendirme Bölümü | Örnek Sayısı | Eğitim Öncesi Yanıt NLL | Eğitim Sonrası Yanıt NLL | Eğitim Öncesi Tam Eşleşme | Eğitim Sonrası Tam Eşleşme | Normalize Eşleşme | `<EOS>` Sonlandırma |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Kontrollü Eğitim Kümesi (Ezberleme)** | `160` | `1,6246` | **`0,0113`** | `%0,00` | **`%96,88` (`155/160`)** | **`%96,88`** | **`%100,0`** |
| **Görülmemiş Test Genel (Genelleme)** | `64` | `2,2289` | **`0,9660`** | `%0,00` | **`%7,81` (`5/64`)** | **`%7,81`** | **`%100,0`** |
| ↳ `paraphrase` (Yeniden İfade) | `16` | — | — | `%0,00` | **`%18,75` (`3/16`)** | `%18,75` | `%100,0` |
| ↳ `modified_question` (Değiştirilmiş Soru) | `16` | — | — | `%0,00` | **`%12,50` (`2/16`)** | `%12,50` | `%100,0` |
| ↳ `unseen_combination` (Görülmemiş Kombinasyon) | `16` | — | — | `%0,00` | `%0,00` (`0/16`) | `%0,00` | `%100,0` |
| ↳ `unseen_fact` (Görülmemiş Olgu) | `16` | — | — | `%0,00` | `%0,00` (`0/16`) | `%0,00` | `%100,0` |

### Ham Görülmemiş Başarılar ve Hata Modları
- **Görülmemiş Yeniden İfade Başarıları (`hitEOS = true`)**:
  - `"Which city serves as the capital of Japan?"` → `"The capital city of Japan is Tokyo."`
  - `"Güneş'e en yakın olan gezegenin adı nedir?"` → `"Güneş'e en yakın gezegen Merkür'dür."`
  - `"Günaydın, çalışmaya başlayalım mı?"` → `"Günaydın! Evet, hemen derse başlayabiliriz."`
  - Zorunlu görülmemiş soru `"Hello, how are you?"` → `"Hello! As a neural model I do not have feelings, but I am ready to help."`
- **Gözlenen Hata Modu (En Yakın Şablona Çökme)**:
  - Görülmemiş anahtar-değer sembollerinde (`"KOD_A = yakut ve KOD_B = zümrüt ise KOD_A nedir?"` → `"KOD_A zümrüttür."`) ve görülmemiş olgularda (`"Norveç'in başkenti hangi şehirdir?"` → `"Normal bir yılda 365 gün vardır."`), yalnızca `160` örneğe `24` devir aşırı uyum sağlandığında model ezberlenmiş yanıt şablonlarına kaymaktadır. Bu bulgu doğrudan **genel-dil tekrarı (replay)** ve **Delta Kuralı ilişkisel bellek** tasarımlarını motive etmiştir.
