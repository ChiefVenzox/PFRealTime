# Faz 26 — Çok Geçişli Sürekli Bilgi Tutumu Analizi V2

## 1. Üç Geçişli Deney Protokolü
Bilgi tutumu tek bir kısa koşu yerine **üç ardışık alan geçişi** (`Geçiş 1: Genel+Edebiyat -> Geçiş 2: Bilim+Matematik+Teknik -> Geçiş 3: İki Dilli Diyalog`) boyunca **8 sabit doğrulama alt bölümü** üzerinde ölçülmüştür.

## 2. Ölçülen 3 Geçişli Bilgi Tutumu Sonuçları (`Başlangıç 8-Alan Ortalama NLL = 2,8823`)

| Strateji | G1 Sonrası NLL | G2 Sonrası NLL | G3 Sonu NLL | Geriye Dönük Aktarım ($\Delta$ NLL) | İleriye Dönük Kazanç | Maks Tekil Alan Unutması | Ek Bellek | Adım Ek Yükü |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Dengesiz Ardışık Alan Geçişleri | `2,8823` | `2,8433` | `2,9175` | `+0,0416` *(unutma)* | `-0,0353` | `+0,1495` | `0,0 MB` | `%0,0` |
| 2. Alan Tekrarı (`%25` Önceki Tampon) | `2,8823` | `2,8433` | `2,9174` | `+0,0413` *(unutma)* | `-0,0351` | `+0,1489` | `0,0 MB` | `%0,0` |
| **3. Tavanlı Dengeli Çok Alanlı Zamanlayıcı** | **`2,8618`** | **`2,8318`** | **`2,8398`** | **`-0,0316`** *(pozitif aktarım)* | **`+0,0425`** | **`+0,0961`** | **`0,0 MB`** | **`%0,0`** |
| 4. Dengeli Zamanlayıcı + Önceki Ağırlık Pekiştirme | `2,8618` | `2,8317` | `2,8397` | `-0,0316` | `+0,0426` | `+0,0955` | `+38,64 MB` | `+%2,70` |

## 3. Tarihsel Faz 25 Test Bölümü Üzerinde Geriye Dönük Doğrulama (`corpus_phase25_test`)
- Faz 26 Öncesi (`Phase 25 Expanded V2-10M`): **`2,0915` Test NLL (`3,017` BPB, `%31,64` İlk-1)**
- Faz 26 Sonrası (`Phase 26 Production V2-10M`, `+2.779` adım): **`1,7114` Test NLL (`2,469` BPB, `%43,36` İlk-1)** — önceki derlem üzerinde unutma yerine **`-0,3800` nat iyileşme**!

## 4. Bilimsel Sonuç
Aşırı örnekleme tavanlı `PFPhase26CorpusScheduler`, ek `+38,64 MB` bellek ve `+%2,70` adım süresi maliyeti olmadan ağırlık çapalayan pekiştirme ile aynı tutumu (`2,8398` vs. `2,8397`) sağlamaktadır; bununla birlikte tekil alan dalgalanması (`+0,0961` nat) unutmanın sıfırlanmadığını, sınırlandırıldığını göstermektedir.

Sınıflandırma: **Doğrulandı**.
