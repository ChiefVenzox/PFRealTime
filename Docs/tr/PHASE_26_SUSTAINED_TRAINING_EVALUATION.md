# Uzun Süreli Faz 26 Ön Eğitiminin Değerlendirmesi (`Adım 49.579 → 176.382`)

**Denetlenen Kaynak Kontrol Noktaları:** `Checkpoints/phase26_production_10m/{best_validation,latest,graceful_shutdown}`  
**Doğrulanan Değişmez Yedek:** `backups/phase26_sustained_baseline/phase26_production_10m/`

---

## 1. Kontrol Noktası Bütünlüğü ve Durum Denetimi

Üç Faz 26 kontrol noktası da hiçbir ağırlık veya durum dosyası değiştirilmeden `PFPhase27ForensicSuite.auditSustainedPhase26Baseline()` ile denetlenmiştir:

| Kategori | Küresel Adım | `weights.bin` SHA-256 | Sonlu Olmayan Parametre | Kümülatif Gözetimli Bayt | Benzersiz Derlem Maruziyeti | Öğrenme Oranı | Tekrarlayan Durum L2 Normu | TR Diyalog Devri |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `best_validation` | `109.579` | `065b66b152f30a9854950af66065e1a70f196cc14560f13a1a64140854bf75a4` | `0` | `130.750.868 B` | `47.572.487 B` (`%99,59`) | `2,4215e-4` | `228,59` | `22` |
| `latest` | `176.382` | `4a2bbaa70ecb72827fd63eb6077fcf787326c9d84a911325a38b4a0a5e199e4e` | `0` | `264.045.372 B` | `47.768.880 B` (`%100,00`) | `2,1622e-4` | `192,50` | `46` |
| `graceful_shutdown` | `176.382` | `4a2bbaa70ecb72827fd63eb6077fcf787326c9d84a911325a38b4a0a5e199e4e` | `0` | `264.045.372 B` | `47.768.880 B` (`%100,00`) | `2,1622e-4` | `192,50` | `46` |

- `backupWeightsSHA256MatchesSource`: **`true`**
- `preservedSourceCheckpointsUntouched`: **`true`** (Faz 27 sonunda yeniden doğrulandı)
- `optimizer_8bit.bin`, `recurrent_state.bin`, `scheduler_state.json`, `shapes.json` ve `metadata.json`: Üç pakette de eksiksiz ve geçerli.

---

## 2. Bağımsız Test Kümesi Karşılaştırması (`best_validation` ve `latest`)

Bölüm 5 uyarınca hiçbir kontrol noktasının üstün olduğu varsayılmamış; sabit `Datasets/corpus_phase26/test` ve tarihsel `Datasets/corpus_phase25/test` bölümleri üzerinde doğrudan ölçülmüştür:

| Ölçüt | `best_validation` (`Adım 109.579`) | `latest` (`Adım 176.382`) | Fark (`latest - best_val`) |
|---|---:|---:|---:|
| **Faz 26 Bağımsız Genel Test NLL (nats)** | `1,4974` | **`1,4662`** | **`-0,0312`** |
| **Faz 26 Bağımsız Genel Test BPB** | `2,1604` | **`2,1154`** | **`-0,0450`** |
| **Faz 26 Bağımsız Test Perplexity** | `4,470` | **`4,333`** | **`-0,137`** |
| **Faz 26 Test Top-1 / Top-5 Doğruluk** | `%56,67` / `%84,67` | **`%57,60` / `%85,19`** | **`+%0,93` / `+%0,52`** |
| **İngilizce Bağımsız Test NLL / BPB** | `1,4729` / `2,1250` | **`1,4682` / `2,1182`** | **`-0,0047` / `-0,0068`** |
| **Türkçe Bağımsız Test NLL / BPB** | `1,4829` / `2,1394` | **`1,4490` / `2,0904`** | **`-0,0339` / `-0,0490`** |
| **Genel Düzyazı Test NLL** | `1,4349` | **`1,3914`** | **`-0,0435`** |
| **Yalnızca Diyalog Yanıtı Test NLL** | `1,3834` | **`1,3277`** | **`-0,0557`** |
| **Tarihsel Faz 25 Test NLL / BPB** | `1,1256` / `1,6238` | **`1,0656` / `1,5374`** | **`-0,0600` / `-0,0864`** |
| **104 Soruluk Diyalog Rank-1 Doğruluğu** | `%52,88` | **`%68,27`** | **`+%15,39`** |

### Bilimsel Yorum
Küçük çevrimiçi doğrulama penceresinde NLL `Adım 109.579`'da (`1,4190`) biraz daha düşük görünse de genişletilmiş bağımsız test değerlendirmesi, **`Adım 176.382` (`264,05 MB` maruziyet) kontrol noktasının hem Türkçe (`2,090` BPB) hem İngilizce dil modellemede, hem yalnızca-yanıt diyalog NLL değerinde (`1,3277`), hem de aday yanıt ayırt etmede (`%68,27` Rank-1) belirgin biçimde daha güçlü olduğunu** kanıtlamaktadır.

---

## 3. Manuel Türkçe Diyalog Hatalarının Kontrollü Yeniden Üretimi

Geliştiricinin 4 Türkçe sorusu (`T = 0,65`, `top-k = 40`, `top-p = 0,90`, `maxBytes = 256`) hem **izole `<DOC_RESET>` durumuyla** hem de **sıfırlanmamış ardışık durumla** yeniden üretilmiştir:

| Türkçe Soru | `best_validation` (İzole Temiz Durum) | `best_validation` (Sıfırlanmamış Ardışık Durum) | `latest` (`Adım 176.382`, İzole Temiz Durum) |
|---|---|---|---|
| `"Merhaba, nasılsın?"` | `"Toplam karakteri bir yazılım ve antibaşların kullanılan bir taşıma alanlarının yanında eser veri..."` (`EOS=false`) | Tur 1'de aynı (`EOS=false`) | `"Türkiye Tarihi ile ilgili alanları geliştirmek için gereklidir..."` (`EOS=false`) |
| `"Yapay zeka nedir?"` | `"Toplantısı olarak kullanılabilir.\n"` (`EOS=true`) | `"Toplam mekaniğin isimlerin kullanımının kesin bir tarihsel işletmesini..."` (`EOS=false`) | `"Bu sözcük bir örneğin konuları olan bir makine verilebilir..."` (`EOS=false`) |
| `"Türkiye'nin başkenti neresidir?"` | `"Türkiye'de bulunan bir temel olarak göre kozmolojik ölümünün..."` (`EOS=false`) | `"Toplam teknolojisi algoritmaların bu yerindeki bir sayı teori..."` (`EOS=false`) | `"Türk Krallık'ta ilk geometrisi olan Afrika'ya gelmiştir..."` (`EOS=false`) |
| `"Su insanlar için neden önemlidir?"` | `"Topluluğu ve ilk derin ilk olarak adlandırılır..."` (`EOS=false`) | `"Toplam teorisi olarak adlandırılan bir algoritmaların..."` (`EOS=false`) | `"Türkiye'nin kurucularının bir arada ve sesleri için gereklidi..."` (`EOS=false`) |

**Temel Bulgu:** Sıfırlanmamış çok turlu CLI durumu Tur 2–4 arasında tüm yanıt başlangıçlarını `"Toplam ..."` kalıbına kilitleyerek bozulmayı ağırlaştırmaktadır; **ancak her sorudan önce `<DOC_RESET>` uygulandığında dahi ansiklopedik sapma devam etmektedir**. Dolayısıyla CLI durum kirliliği katkıda bulunan bir etkendir, tek kök neden değildir.
