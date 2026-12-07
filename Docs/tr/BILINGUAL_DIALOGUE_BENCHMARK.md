# İki Dilli Diyalog Ölçütü (`104` Bağımsız Soru) ve Zorunlu 16 İstem Ham Çıktı Matrisi

**Kaynak Gerçekleme:** `PFBilingualConversationalBenchmark` (`Sources/PFTraining/PFPhase27SemanticAndReasoningBenchmarks.swift`)

---

## 1. 104 Soruluk Bağımsız İki Dilli Ölçüt (`52` EN + `52` TR, Sıfır Örtüşme)

| Ölçüt | `phase26_best_validation` (`Adım 109.579`) | `phase26_latest` (`Adım 176.382`) | **`phase27_best_combined_validation`** | `phase27_supervised_learnability` |
|---|---:|---:|---:|---:|
| **Genel Yanıt NLL (nats)** | `1,7796` | `1,8118` | **`1,6065`** | `2,2336` |
| **İngilizce Yanıt NLL (`52` soru)** | `1,8413` | `1,8567` | **`1,6482`** | `2,3062` |
| **Türkçe Yanıt NLL (`52` soru)** | `1,7179` | `1,7670` | **`1,5648`** | `2,1609` |
| **Ortalama Koşullu Bilgi Kazancı (`boş - doğru`)** | `+0,1466` | `+0,1903` | `+0,1042` | **`+0,3440`** |
| **Aday Rank-1 Doğruluğu (`3` seçenekli)** | `%52,88` | **`%68,27`** | `%29,81` *(uzunluk etkisi)* | `%51,92` |
| **Deterministik Kısa Yanıt Geri Çağırma** | `%0,00` | `%0,00` | `%0,00` | **`%6,67`** |
| **`<EOS=257>` Sonlandırma Oranı** | `%0,00` | `%0,00` | **`%24,04`** | **`%100,00`** |
| **Dil Tutarlılığı Oranı** | `%98,08` | `%97,12` | **`%99,04`** | `%79,81` |
| **4-Gram Tekrar Oranı** | `%60,43` | **`%42,34`** | `%43,35` | **`%1,61`** |
| **MediaWiki Başlık Kalıntı Oranı (`===`)** | `%0,00` | `%0,00` | **`%0,00`** | **`%0,00`** |

---

## 2. Zorunlu 16 İstem Düzenlenmemiş Ham Üretim Örnekleri (Bölüm 18)

Aşağıdaki çıktılar hiçbir son-filtreleme veya seçme uygulanmadan doğrudan `PHASE_27_MASTER_EVIDENCE.json` içinden alınmış ham sinirsel üretimlerdir:

- **İngilizce Selamlama (`"Hello, how are you?"`)**:
  - `phase26_best_validation` (`T=0`): `"I am was a single of the structure of the structure of the structure..."` (`EOS=false`)
  - `phase27_best_combined_validation` (`T=0.7`): `"The good of the point of your starting produces and depends on your comparison of the action..."` (`EOS=false`, greedy `T=0` hâlâ `"star"` tekrar döngüsü gösteriyor)
  - `phase27_supervised_learnability` (`T=0..0.9`): `"Hello! As a neural model I do not have feelings, but I am ready to help."` (`EOS=true`)
- **Türkçe Selamlama ve Sorular (`phase26_best_validation` → `phase27_best_combined_validation`)**:
  - `"Merhaba, nasılsın?"`: `"Taş bir adam bir alan analizi..."` (`T=0.9`'da `== Divan ağ bir ==`) → **`"Merhaba, bir yardımcı olabilirim?"`** (`EOS=true`)
  - `"Bilgisayar nedir?"`: `"Tasane de Arment is a proposition..."` (`T=0.5`'te İngilizceye kayma) → **`"Bir model istediğiniz bir bilgi bir sayısını yardım etmek için..."`** (`%100` Türkçe)
  - `"Bana kısa bir hikaye anlat."`: `"...== Tarihçe ===\nFizik önemli bir sayfad..."` → **`"Termodinamik ve bir yapıların bir araya geliştirilmesi için bir değişim sisteminin bir araya gelir."`** (`EOS=true`, MediaWiki başlığı tamamen yok edildi)
  - `"Türkiye'nin başkenti neresidir?"`: `"Merhaba, bu durumun yardımcı olabilirim?"` (`EOS=true` — konuşma üslubuna ve sonlandırmaya geçti ancak `"Ankara"` olgusal yanıtını henüz üretemiyor).
